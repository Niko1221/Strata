use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use strata_gguf::model::{Gguf, Meta, Tensor, Writer};

use crate::Failure;
use crate::files::{failed, remove, rename, with_suffix};

const ALIGN: u64 = 16384;
const SYNC_EVERY: u64 = 1 << 30;
const CHUNK: u64 = 64 << 20;
const GIB: f64 = (1u64 << 30) as f64;
const PLE: &str = "per_layer_token_embd.weight";
const LOCK_SUFFIX: &str = ".repack.lock";
const LAYERS: u64 = 48;
const EXPERTS: u64 = 512;
const ROLES: [&str; 3] = ["gate", "up", "down"];
const EXPERTS_PER_READ: u64 = 64;

/// Writes through `file` skip the page cache (macOS's F_NOCACHE): a repack writes 100+ GB, which through the cache is as many dirty
/// pages competing with everything else for memory.
fn nocache(file: &File) {
    #[cfg(target_vendor = "apple")]
    let _ = rustix::fs::fcntl_nocache(file, true);
    #[cfg(not(target_vendor = "apple"))]
    let _ = file;
}

/// Where F_NOCACHE does not exist (Linux, FreeBSD): the kernel is asked to drop the file's cached pages.
fn drop_cache(file: &File) {
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
    let _ = rustix::fs::fadvise(file, 0, None, rustix::fs::Advice::DontNeed);
    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "freebsd")))]
    let _ = file;
}

fn open(path: &Path) -> Result<File, Failure> {
    File::open(path).map_err(|error| failed(path, &error))
}

fn header(path: &Path) -> Result<Gguf, Failure> {
    Gguf::read(path).map_err(|why| Failure(format!("{}: {why}", path.display())))
}

fn print_flushed(text: &str) {
    print!("{text}");
    let _ = io::stdout().flush();
}

/// The shards of a set named by its first (`<name>-00001-of-0000N.gguf`), or the file alone.
fn shard_paths(shard1: &Path) -> Vec<PathBuf> {
    let name = shard1
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let split = name.strip_suffix(".gguf").and_then(|stem| {
        let (prefix, count) = stem.rsplit_once("-of-")?;
        let prefix = prefix.strip_suffix("-00001")?;
        (count.len() == 5 && count.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| (prefix.to_owned(), count.parse::<u32>().unwrap_or_default()))
    });
    match split {
        Some((prefix, count)) => (1..=count)
            .map(|i| shard1.with_file_name(format!("{prefix}-{i:05}-of-{count:05}.gguf")))
            .collect(),
        None => vec![shard1.to_owned()],
    }
}

/// `<out>.repack.lock`, holding this program's id while the repack runs (setup and the engine look at it), removed when it ends.
struct Lock(PathBuf);

impl Lock {
    fn take(out: &Path) -> Result<Self, Failure> {
        let path = with_suffix(out, LOCK_SUFFIX);
        fs::write(&path, std::process::id().to_string()).map_err(|error| failed(&path, &error))?;
        Ok(Self(path))
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// A tensor of a shard and the file it is read from.
#[derive(Clone, Copy)]
struct Source<'a> {
    tensor: &'a Tensor,
    shard: usize,
}

fn layer_of(name: &str) -> i64 {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .filter(|(digits, _)| {
            !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
        })
        .and_then(|(digits, _)| digits.parse().ok())
        .unwrap_or(-1)
}

fn role_of(name: &str) -> u8 {
    match name.split('.').nth(2) {
        Some("ffn_gate_exps") => 0,
        Some("ffn_up_exps") => 1,
        Some("ffn_down_exps") => 2,
        _ => 9,
    }
}

/// `count` bytes of `file` from `start` (fewer if the file ends first) through `hasher`.
fn feed(
    hasher: &mut Sha256,
    file: &mut File,
    start: u64,
    count: u64,
    path: &Path,
) -> Result<(), Failure> {
    file.seek(SeekFrom::Start(start))
        .map_err(|error| failed(path, &error))?;
    let mut left = count;
    let mut buffer = vec![0; CHUNK.min(count) as usize];
    while left > 0 {
        let size = left.min(CHUNK) as usize;
        let read = file
            .read(&mut buffer[..size])
            .map_err(|error| failed(path, &error))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        left -= read as u64;
    }
    Ok(())
}

/// The SHA-256 of `count` bytes of `file` from `start`.
fn digest(file: &mut File, start: u64, count: u64, path: &Path) -> Result<[u8; 32], Failure> {
    let mut hasher = Sha256::new();
    feed(&mut hasher, file, start, count, path)?;
    Ok(hasher.finalize().into())
}

/// Unsloth's multi-shard GGUF as one file for the Metal engine, which maps a single file into one GPU buffer (or streams its
/// experts from it): shard 1's metadata without the `split.*` keys, every tensor of every shard but the n-gram table (it stays in
/// its shard, read through `--ple-gguf`), byte for byte, the dense tensors first, then each layer's routed experts together, each
/// on a 16 KiB boundary. Written as `<out>.part`, synced every GiB and kept out of the page cache; with `verify`, every tensor of
/// the result is hashed against its source.
pub fn repack(shard1: &Path, out: &Path, verify: bool) -> Result<u8, Failure> {
    let paths = shard_paths(shard1);
    let shards = paths
        .iter()
        .map(|path| header(path))
        .collect::<Result<Vec<_>, _>>()?;
    let first = shards
        .first()
        .ok_or_else(|| Failure(format!("{}: a set of no shards", shard1.display())))?;
    let every: Vec<Source> = shards
        .iter()
        .enumerate()
        .flat_map(|(shard, file)| {
            file.tensors
                .iter()
                .map(move |tensor| Source { tensor, shard })
        })
        .collect();
    let ple = every.iter().find(|source| source.tensor.name == PLE);
    let (mut experts, dense): (Vec<Source>, Vec<Source>) = every
        .iter()
        .filter(|source| source.tensor.name != PLE)
        .copied()
        .partition(|source| source.tensor.name.contains("_exps."));
    experts.sort_by_key(|source| (layer_of(&source.tensor.name), role_of(&source.tensor.name)));
    let (dense_count, expert_count) = (dense.len(), experts.len());
    let order: Vec<Source> = dense.into_iter().chain(experts).collect();

    let mut fields: Vec<(String, Meta)> = first
        .fields
        .iter()
        .filter(|(key, _)| !key.starts_with("split.") && key != "general.alignment")
        .cloned()
        .collect();
    fields.push(("general.alignment".to_owned(), Meta::U32(ALIGN as u32)));
    let mut writer = Writer::with_fields(fields);
    writer.align(ALIGN);
    let mut placed = Vec::with_capacity(order.len());
    let mut end = 0u64;
    for source in &order {
        let tensor = source.tensor;
        writer
            .tensor(&tensor.name, tensor.dims.clone(), tensor.kind)
            .map_err(|why| Failure(why.to_string()))?;
        placed.push(end);
        end += tensor.bytes.div_ceil(ALIGN) * ALIGN;
    }
    let total_bytes: u64 = order.iter().map(|source| source.tensor.bytes).sum();

    let tmp = with_suffix(out, ".part");
    let _lock = Lock::take(out)?;
    let mut sources = paths
        .iter()
        .map(|path| {
            let file = open(path)?;
            nocache(&file);
            Ok(file)
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let cannot = |error: io::Error| failed(&tmp, &error);
    let mut output = writer
        .create(&tmp)
        .map_err(|why| Failure(why.to_string()))?;
    nocache(output.file().map_err(cannot)?);
    let mut done = 0u64;
    let mut since = 0u64;
    let mut buffer = vec![0u8; CHUNK as usize];
    for (index, source) in order.iter().enumerate() {
        let tensor = source.tensor;
        let file = &mut sources[source.shard];
        file.seek(SeekFrom::Start(tensor.start))
            .map_err(|error| failed(&paths[source.shard], &error))?;
        let mut left = tensor.bytes;
        while left > 0 {
            let size = left.min(CHUNK) as usize;
            let read = file
                .read(&mut buffer[..size])
                .map_err(|error| failed(&paths[source.shard], &error))?;
            if read == 0 {
                return Err(Failure(format!(
                    "{}: short read in {}",
                    paths[source.shard].display(),
                    tensor.name
                )));
            }
            output.write(&buffer[..read]).map_err(cannot)?;
            left -= read as u64;
            since += read as u64;
            if since >= SYNC_EVERY {
                let written = output.file().map_err(cannot)?;
                written.sync_all().map_err(cannot)?;
                drop_cache(written);
                drop_cache(file);
                since = 0;
            }
        }
        output.end().map_err(cannot)?;
        done += tensor.bytes;
        if index + 1 == order.len() || tensor.name.ends_with("ffn_down_exps.weight") {
            print_flushed(&format!(
                "\r  {:6.1} / {:.1} GiB",
                done as f64 / GIB,
                total_bytes as f64 / GIB
            ));
        }
    }
    output.file().map_err(cannot)?.sync_all().map_err(cannot)?;
    output.finish().map_err(cannot)?;
    println!();
    let size = fs::metadata(&tmp).map_err(cannot)?.len();
    if verify {
        let data = size - end;
        let written = header(&tmp)?;
        let table: HashMap<&str, &Tensor> = written
            .tensors
            .iter()
            .map(|tensor| (tensor.name.as_str(), tensor))
            .collect();
        let mut result = open(&tmp)?;
        nocache(&result);
        let mut bad: Vec<&str> = Vec::new();
        for (index, (source, at)) in order.iter().zip(&placed).enumerate() {
            let tensor = source.tensor;
            let same = match table.get(tensor.name.as_str()) {
                Some(mine) if mine.start == data + at && mine.bytes == tensor.bytes => {
                    digest(&mut result, mine.start, tensor.bytes, &tmp)?
                        == digest(
                            &mut sources[source.shard],
                            tensor.start,
                            tensor.bytes,
                            &paths[source.shard],
                        )?
                }
                _ => false,
            };
            if !same {
                bad.push(&tensor.name);
            }
            if index % 50 == 0 {
                print_flushed(&format!("\r  verify {} / {}", index + 1, order.len()));
            }
        }
        println!();
        if let Some(first) = bad.first() {
            remove(&tmp)?;
            return Err(Failure(format!(
                "verify FAILED: {} tensors differ from the source, first {first} (output removed)",
                bad.len()
            )));
        }
        println!(
            "verify: {} tensors, SHA-256 identical to the source shards",
            order.len()
        );
    }
    rename(&tmp, out)?;
    println!(
        "{}: {} tensors ({dense_count} dense, {expert_count} expert), {:.2} GiB",
        out.display(),
        order.len(),
        size as f64 / GIB
    );
    if let Some(ple) = ple {
        println!("n-gram table: {}", paths[ple.shard].display());
    }
    Ok(0)
}

/// A layer's three expert tensors and the bytes of one expert's slice of each.
struct Layer<'a> {
    tensors: [&'a Tensor; 3],
    slices: [u64; 3],
    offset: u64,
}

impl Layer<'_> {
    fn step(&self) -> u64 {
        self.slices.iter().sum()
    }
}

/// The layers of a 48-layer, 512-expert GGUF, where each starts in the experts file, and the file's size.
fn plan(gguf: &Gguf) -> Result<(Vec<Layer<'_>>, u64), Failure> {
    let table: HashMap<&str, &Tensor> = gguf
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    let mut at = (64 + LAYERS * 32).div_ceil(ALIGN) * ALIGN;
    let mut layers = Vec::with_capacity(LAYERS as usize);
    for layer in 0..LAYERS {
        let tensors = ROLES
            .map(|role| format!("blk.{layer}.ffn_{role}_exps.weight"))
            .map(|name| {
                table
                    .get(name.as_str())
                    .copied()
                    .ok_or_else(|| Failure(format!("the GGUF has no tensor {name}")))
            });
        let [gate, up, down] = tensors;
        let tensors = [gate?, up?, down?];
        let slices = tensors.map(|tensor| tensor.bytes / EXPERTS);
        let entry = Layer {
            tensors,
            slices,
            offset: at,
        };
        at = (at + EXPERTS * entry.step()).div_ceil(ALIGN) * ALIGN;
        layers.push(entry);
    }
    Ok((layers, at))
}

/// The routed experts of a 48-layer, 512-expert GGUF re-laid for SSD streaming: every expert's gate, up and down slices next to
/// each other, so the Metal engine reads a missed expert with one request instead of three. The file: a 64-byte header ("STRX",
/// version 1, the layers, the experts, the GGUF's size), each layer's offset and three slice sizes, then the experts layer by
/// layer, each byte for byte the GGUF's. With `size`, only the size the file will have is printed; with `verify`, every expert
/// is compared with the GGUF.
pub fn stream_experts(
    gguf: &Path,
    out: Option<&Path>,
    verify: bool,
    size: bool,
) -> Result<u8, Failure> {
    let file = header(gguf)?;
    let (layers, at) = plan(&file)?;
    if size {
        println!("{at}");
        return Ok(0);
    }
    let out = out.map_or_else(|| with_suffix(gguf, ".experts"), Path::to_owned);
    let source_size = fs::metadata(gguf)
        .map_err(|error| failed(gguf, &error))?
        .len();
    let mut head = b"STRX".to_vec();
    for word in [1, LAYERS as u32, EXPERTS as u32] {
        head.extend(word.to_le_bytes());
    }
    head.extend(source_size.to_le_bytes());
    head.resize(64, 0);
    for layer in &layers {
        for word in [
            layer.offset,
            layer.slices[0],
            layer.slices[1],
            layer.slices[2],
        ] {
            head.extend(word.to_le_bytes());
        }
    }
    let data = layers.first().map_or(at, |layer| layer.offset);
    head.resize(data as usize, 0);
    let tmp = with_suffix(&out, ".part");
    let cannot = |error: io::Error| failed(&tmp, &error);
    let mut source = open(gguf)?;
    let mut sink = io::BufWriter::with_capacity(8 << 20, File::create(&tmp).map_err(cannot)?);
    sink.write_all(&head).map_err(cannot)?;
    let mut written = data;
    for (index, layer) in layers.iter().enumerate() {
        sink.write_all(&vec![0; (layer.offset - written) as usize])
            .map_err(cannot)?;
        let mut expert = 0;
        while expert < EXPERTS {
            let count = EXPERTS_PER_READ.min(EXPERTS - expert);
            let parts = layer
                .tensors
                .iter()
                .zip(layer.slices)
                .map(|(tensor, slice)| {
                    let mut part = vec![0; (count * slice) as usize];
                    source
                        .seek(SeekFrom::Start(tensor.start + expert * slice))
                        .and_then(|_| source.read_exact(&mut part))
                        .map_err(|error| failed(gguf, &error))?;
                    Ok(part)
                })
                .collect::<Result<Vec<_>, Failure>>()?;
            for e in 0..count as usize {
                for (part, slice) in parts.iter().zip(layer.slices) {
                    let slice = slice as usize;
                    sink.write_all(&part[e * slice..(e + 1) * slice])
                        .map_err(cannot)?;
                }
            }
            expert += count;
        }
        written = layer.offset + EXPERTS * layer.step();
        print_flushed(&format!("\r  layer {} / {LAYERS}", index + 1));
    }
    let file_out = sink
        .into_inner()
        .map_err(|error| cannot(error.into_error()))?;
    file_out.set_len(at).map_err(cannot)?;
    drop(file_out);
    println!();
    if verify {
        let mut result = open(&tmp)?;
        for (index, layer) in layers.iter().enumerate() {
            let mut theirs: [Sha256; 3] = std::array::from_fn(|_| Sha256::new());
            for (hasher, tensor) in theirs.iter_mut().zip(layer.tensors) {
                feed(hasher, &mut source, tensor.start, tensor.bytes, gguf)?;
            }
            let mut ours: [Sha256; 3] = std::array::from_fn(|_| Sha256::new());
            let step = layer.step();
            let mut expert = 0;
            while expert < EXPERTS {
                let count = EXPERTS_PER_READ.min(EXPERTS - expert);
                let mut block = vec![0; (count * step) as usize];
                result
                    .seek(SeekFrom::Start(layer.offset + expert * step))
                    .and_then(|_| result.read_exact(&mut block))
                    .map_err(|error| failed(&tmp, &error))?;
                for one in block.chunks_exact(step as usize) {
                    let mut at = 0;
                    for (hasher, slice) in ours.iter_mut().zip(layer.slices) {
                        hasher.update(&one[at..at + slice as usize]);
                        at += slice as usize;
                    }
                }
                expert += count;
            }
            let same = ours
                .into_iter()
                .zip(theirs)
                .all(|(ours, theirs)| ours.finalize() == theirs.finalize());
            if !same {
                remove(&tmp)?;
                return Err(Failure(format!(
                    "verify FAILED at layer {index} (output removed)"
                )));
            }
        }
        println!("verify: {LAYERS} layers x {EXPERTS} experts identical to the GGUF");
    }
    rename(&tmp, &out)?;
    println!("{}: {:.2} GiB", out.display(), at as f64 / GIB);
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GGUF of F32 tensors whose values count up from `first`, with the split keys of shard `no` of `count`.
    fn shard(path: &Path, tensors: &[(&str, Vec<u64>)], no: u16, count: u16, first: f32) {
        let mut writer = Writer::new("qwen35moe");
        writer.field("general.name", Meta::Text("Model".into()));
        writer.field("split.no", Meta::U16(no));
        writer.field("split.count", Meta::U16(count));
        for (name, dims) in tensors {
            writer.tensor(name, dims.clone(), 0).unwrap();
        }
        let mut output = writer.create(path).unwrap();
        let mut value = first;
        for (_, dims) in tensors {
            for _ in 0..dims.iter().product::<u64>() {
                output.write(&value.to_le_bytes()).unwrap();
                value += 1.0;
            }
            output.end().unwrap();
        }
        output.finish().unwrap();
    }

    #[test]
    fn a_set_is_named_by_its_first_shard() {
        let names = |path: &str| -> Vec<String> {
            shard_paths(Path::new(path))
                .iter()
                .map(|path| path.to_string_lossy().into_owned())
                .collect()
        };
        assert_eq!(
            names("d/M-00001-of-00003.gguf"),
            [
                "d/M-00001-of-00003.gguf",
                "d/M-00002-of-00003.gguf",
                "d/M-00003-of-00003.gguf"
            ]
        );
        assert_eq!(names("d/model.gguf"), ["d/model.gguf"]);
        assert_eq!(
            names("d/M-00002-of-00003.gguf"),
            ["d/M-00002-of-00003.gguf"]
        );
        assert_eq!(layer_of("blk.12.ffn_up_exps.weight"), 12);
        assert_eq!(layer_of("token_embd.weight"), -1);
    }

    #[test]
    fn the_dense_tensors_come_first_then_each_layers_experts_without_the_ngram_table() {
        let folder = tempfile::tempdir().unwrap();
        let first = folder.path().join("M-00001-of-00002.gguf");
        shard(
            &first,
            &[
                ("token_embd.weight", vec![4]),
                ("blk.1.ffn_down_exps.weight", vec![2, 1, 2]),
                ("blk.0.attn_q.weight", vec![4]),
            ],
            0,
            2,
            0.0,
        );
        shard(
            &folder.path().join("M-00002-of-00002.gguf"),
            &[
                (PLE, vec![4]),
                ("blk.0.ffn_down_exps.weight", vec![2, 1, 2]),
                ("blk.0.ffn_gate_exps.weight", vec![2, 1, 2]),
                ("blk.0.ffn_up_exps.weight", vec![2, 1, 2]),
            ],
            1,
            2,
            100.0,
        );
        let out = folder.path().join("model-metal.gguf");
        assert_eq!(repack(&first, &out, true).ok(), Some(0));
        assert!(!with_suffix(&out, LOCK_SUFFIX).exists());
        assert!(!with_suffix(&out, ".part").exists());
        let file = Gguf::read(&out).unwrap();
        let names: Vec<&str> = file
            .tensors
            .iter()
            .map(|tensor| tensor.name.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "token_embd.weight",
                "blk.0.attn_q.weight",
                "blk.0.ffn_gate_exps.weight",
                "blk.0.ffn_up_exps.weight",
                "blk.0.ffn_down_exps.weight",
                "blk.1.ffn_down_exps.weight",
            ]
        );
        assert_eq!(file.alignment, ALIGN);
        assert!(file.tensors.iter().all(|tensor| tensor.start % ALIGN == 0));
        assert!(file.get("split.no").is_none());
        assert_eq!(file.get("general.name"), Some(&Meta::Text("Model".into())));
        let bytes = fs::read(&out).unwrap();
        let gate = &file.tensors[2];
        let at = gate.start as usize;
        assert_eq!(&bytes[at..at + 4], 108.0f32.to_le_bytes());
        assert_eq!(bytes.len() as u64 % ALIGN, 0);
    }

    #[test]
    fn a_model_without_48_layers_of_experts_has_no_streaming_copy() {
        let folder = tempfile::tempdir().unwrap();
        let gguf = folder.path().join("model.gguf");
        shard(
            &gguf,
            &[("blk.0.ffn_gate_exps.weight", vec![2, 1, 2])],
            0,
            1,
            0.0,
        );
        assert_eq!(
            stream_experts(&gguf, None, false, true)
                .err()
                .map(|failure| failure.0),
            Some("the GGUF has no tensor blk.0.ffn_up_exps.weight".to_owned())
        );
        assert!(!with_suffix(&gguf, ".experts").exists());
    }
}
