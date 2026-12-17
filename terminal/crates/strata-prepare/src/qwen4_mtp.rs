use std::fs;
use std::path::Path;

use clap::ValueEnum;
use serde_json::{Map, Value};
use strata_gguf::model::{Gguf, Meta, Tensor, block, type_name};

use crate::encode::{Rounding, bf16_bytes, iq4_nl, q4_0, q8_0};
use crate::files::{failed, file_name, read_range};
use crate::quants::{BF16, F16, F32, IQ4_NL, Q4_0, Q8_0, dequantize};
use crate::runtime::{Dense, Sink, native_experts, write_dense};
use crate::values::tuple;
use crate::{Failure, shown};

const LAYER: &str = "mtp.layers.0.";

/// The format of the routed experts in the runtime.
#[derive(Clone, Copy, ValueEnum)]
pub enum Experts {
    /// The GGUF's own blocks (GGUF inputs only).
    #[value(name = "native")]
    Native,
    #[value(name = "iq4_nl")]
    Iq4Nl,
    #[value(name = "q4_0")]
    Q4_0,
    #[value(name = "q8_0")]
    Q8_0,
}

impl Experts {
    /// The ggml type the experts are quantized to; None to keep the GGUF's own.
    fn kind(self) -> Option<u32> {
        match self {
            Self::Native => None,
            Self::Iq4Nl => Some(IQ4_NL),
            Self::Q4_0 => Some(Q4_0),
            Self::Q8_0 => Some(Q8_0),
        }
    }
}

/// A matrix in an expert format.
fn quantize(kind: u32, values: &[f32]) -> Vec<u8> {
    match kind {
        IQ4_NL => iq4_nl(values, 2),
        Q4_0 => q4_0(values),
        _ => q8_0(values, Rounding::Away),
    }
}

pub fn finite(name: &str, values: &[f32]) -> Result<(), Failure> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(Failure(format!("{name}: non-finite values detected")))
    }
}

/// Every row of `data` (rows of `row` items) cut at `at`: the left parts, then the right ones.
fn split_rows<T: Copy>(data: &[T], row: usize, at: usize) -> (Vec<T>, Vec<T>) {
    let mut left = Vec::with_capacity(data.len() / 2);
    let mut right = Vec::with_capacity(data.len() / 2);
    for whole in data.chunks_exact(row) {
        left.extend_from_slice(&whole[..at]);
        right.extend_from_slice(&whole[at..]);
    }
    (left, right)
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// What a runtime was made from and holds, for the closing line.
struct Made {
    source: String,
    experts_bytes: u64,
    experts: String,
    dense_bytes: u64,
    dense_tensors: usize,
}

/// The MTP block `blk.<trunk>` of a qwen4exp GGUF.
struct Layer<'a> {
    path: &'a Path,
    file: &'a Gguf,
    prefix: String,
}

impl Layer<'_> {
    fn tensor(&self, suffix: &str) -> Result<&Tensor, Failure> {
        let full = format!("{}{suffix}", self.prefix);
        self.file
            .tensors
            .iter()
            .find(|tensor| tensor.name == full)
            .ok_or_else(|| Failure(format!("missing required MTP tensor: {full}")))
    }

    fn raw(&self, tensor: &Tensor) -> Result<Vec<u8>, Failure> {
        read_range(self.path, tensor.start, tensor.bytes)
    }

    /// A tensor's values as float32, which must be `shape` and finite.
    fn floats(&self, tensor: &Tensor, shape: &[u64]) -> Result<Vec<f32>, Failure> {
        let values = dequantize(tensor.kind, &self.raw(tensor)?).map_err(Failure)?;
        if values.len() as u64 != shape.iter().product::<u64>() {
            return Err(Failure(format!(
                "{}: dequantized size {} != expected {}",
                tensor.name,
                values.len(),
                tuple(shape)
            )));
        }
        finite(&tensor.name, &values)?;
        Ok(values)
    }

    fn values(&self, suffix: &str, shape: &[u64]) -> Result<Vec<f32>, Failure> {
        self.floats(self.tensor(suffix)?, shape)
    }

    /// A matrix as Q8_0: its own blocks when it is Q8_0 already, quantized otherwise.
    fn q8(&self, suffix: &str, rows: u64, cols: u64) -> Result<Vec<u8>, Failure> {
        let tensor = self.tensor(suffix)?;
        if !cols.is_multiple_of(32) {
            return Err(Failure(format!(
                "{}: Q8_0 requires cols % 32 == 0, got {cols}",
                tensor.name
            )));
        }
        if tensor.kind != Q8_0 {
            return Ok(q8_0(&self.floats(tensor, &[rows, cols])?, Rounding::Away));
        }
        let expected = rows * (cols / 32) * 34;
        if tensor.bytes != expected {
            return Err(Failure(format!(
                "{}: Q8_0 raw size {} != {expected}",
                tensor.name, tensor.bytes
            )));
        }
        self.raw(tensor)
    }
}

/// The runtime of the MTP block of a qwen4exp GGUF (a standalone MTP file, or shard 1 of a model that carries it).
fn from_gguf(path: &Path, out: &Path, experts: Experts) -> Result<Made, Failure> {
    let file = Gguf::read(path).map_err(|why| Failure(format!("{}: {why}", path.display())))?;
    match file.get("general.architecture") {
        Some(Meta::Text(arch)) if arch == "qwen4exp" => {}
        other => {
            return Err(Failure(format!(
                "expected general.architecture='qwen4exp', got {}",
                shown(other)
            )));
        }
    }
    let number = |key: &str| file.get(&format!("qwen4exp.{key}")).and_then(Meta::integer);
    let count = |key: &str| {
        number(key)
            .and_then(|value| u64::try_from(value).ok())
            .ok_or_else(|| Failure(format!("missing or negative metadata: qwen4exp.{key}")))
    };
    let blocks = number("block_count")
        .ok_or_else(|| Failure("missing metadata: qwen4exp.block_count".to_owned()))?;
    let nextn = number("nextn_predict_layers").unwrap_or(0);
    if nextn < 1 {
        return Err(Failure(format!(
            "GGUF has no in-file MTP block (nextn_predict_layers={nextn})"
        )));
    }
    let trunk = blocks - nextn;
    let n = count("embedding_length")?;
    let ff = count("expert_feed_forward_length")?;
    let ff_shared = match count("expert_shared_feed_forward_length") {
        Ok(0) | Err(_) => ff,
        Ok(width) => width,
    };
    let ne = count("expert_count")?;
    let hc = count("hyper_connection.count")?;
    let lr = count("hyper_connection.low_rank")?;
    let heads = count("attention.head_count")?;
    let kv_heads = count("attention.head_count_kv")?;
    let head_dim = count("attention.key_length")?;
    let hc_dim = hc * n;
    let layer = Layer {
        path,
        file: &file,
        prefix: format!("blk.{trunk}."),
    };
    fs::create_dir_all(out).map_err(|error| failed(out, &error))?;
    let mut dense = Dense::create(out)?;
    let norm = |dense: &mut Dense, name: &str, suffix: &str, size: u64| {
        dense.add(
            name,
            "f32",
            1,
            size,
            &f32_bytes(&layer.values(suffix, &[size])?),
        )
    };
    let q8 = |dense: &mut Dense, name: &str, suffix: &str, rows: u64, cols: u64| {
        dense.add(name, "q8_0", rows, cols, &layer.q8(suffix, rows, cols)?)
    };
    let bf16 = |dense: &mut Dense, name: &str, rows: u64, cols: u64, values: &[f32]| {
        dense.add(name, "bf16", rows, cols, &bf16_bytes(values))
    };
    let mixer = |dense: &mut Dense, to: &str, from: &str| -> Result<(), Failure> {
        let merged = layer.tensor(&format!("{from}_down_inject.weight"));
        let (down, inject) = match merged {
            Ok(tensor) => {
                let values = layer.floats(tensor, &[lr + hc, hc_dim])?;
                let (down, inject) = values.split_at((lr * hc_dim) as usize);
                (down.to_vec(), inject.to_vec())
            }
            Err(_) => (
                layer.values(&format!("{from}_down.weight"), &[lr, hc_dim])?,
                layer.values(&format!("{from}_inject.weight"), &[hc, hc_dim])?,
            ),
        };
        let up = layer.values(&format!("{from}_up.weight"), &[hc_dim, lr])?;
        bf16(
            dense,
            &format!("{to}.input_mix_weight_down.weight"),
            lr,
            hc_dim,
            &down,
        )?;
        bf16(
            dense,
            &format!("{to}.block_inject_weight.weight"),
            hc,
            hc_dim,
            &inject,
        )?;
        bf16(
            dense,
            &format!("{to}.input_mix_weight_up.weight"),
            hc_dim,
            lr,
            &up,
        )
    };

    norm(
        &mut dense,
        "pre_fc_norm_embedding.weight",
        "nextn.enorm.weight",
        n,
    )?;
    norm(
        &mut dense,
        "pre_fc_norm_hidden.weight",
        "nextn.hnorm.weight",
        hc_dim,
    )?;
    let eh = layer.tensor("nextn.eh_proj.weight")?;
    if !n.is_multiple_of(32) {
        return Err(Failure(format!(
            "n_embd must be a multiple of 32 for Q8_0, got {n}"
        )));
    }
    let (embedding, hidden) = if eh.kind == Q8_0 {
        let row = 2 * n / 32 * 34;
        if eh.bytes != n * row {
            return Err(Failure(format!(
                "{}: Q8_0 raw size {} != {}",
                eh.name,
                eh.bytes,
                n * row
            )));
        }
        split_rows(&layer.raw(eh)?, row as usize, (row / 2) as usize)
    } else {
        let (left, right) = split_rows(
            &layer.floats(eh, &[n, 2 * n])?,
            (2 * n) as usize,
            n as usize,
        );
        (q8_0(&left, Rounding::Away), q8_0(&right, Rounding::Away))
    };
    dense.add("fc_embedding.weight", "q8_0", n, n, &embedding)?;
    dense.add("fc_hidden.weight", "q8_0", n, n, &hidden)?;

    norm(
        &mut dense,
        "attn_hyper_connection.hc_norm.weight",
        "hc_attn_norm.weight",
        hc_dim,
    )?;
    mixer(&mut dense, "attn_hyper_connection", "hc_attn")?;
    q8(
        &mut dense,
        "self_attn.q_proj.weight",
        "attn_q.weight",
        heads * 2 * head_dim,
        n,
    )?;
    q8(
        &mut dense,
        "self_attn.k_proj.weight",
        "attn_k.weight",
        kv_heads * head_dim,
        n,
    )?;
    q8(
        &mut dense,
        "self_attn.v_proj.weight",
        "attn_v.weight",
        kv_heads * head_dim,
        n,
    )?;
    q8(
        &mut dense,
        "self_attn.o_proj.weight",
        "attn_output.weight",
        n,
        heads * head_dim,
    )?;
    norm(
        &mut dense,
        "self_attn.q_norm.weight",
        "attn_q_norm.weight",
        head_dim,
    )?;
    norm(
        &mut dense,
        "self_attn.k_norm.weight",
        "attn_k_norm.weight",
        head_dim,
    )?;

    norm(
        &mut dense,
        "mlp_hyper_connection.hc_norm.weight",
        "hc_ffn_norm.weight",
        hc_dim,
    )?;
    mixer(&mut dense, "mlp_hyper_connection", "hc_ffn")?;
    let gate = layer.values("ffn_gate_inp.weight", &[ne, n])?;
    bf16(&mut dense, "mlp.gate.weight", ne, n, &gate)?;
    let shared_gate = layer.values("ffn_gate_inp_shexp.weight", &[1, n])?;
    bf16(
        &mut dense,
        "mlp.shared_expert_gate.weight",
        1,
        n,
        &shared_gate,
    )?;
    q8(
        &mut dense,
        "mlp.shared_expert.gate_proj.weight",
        "ffn_gate_shexp.weight",
        ff_shared,
        n,
    )?;
    q8(
        &mut dense,
        "mlp.shared_expert.up_proj.weight",
        "ffn_up_shexp.weight",
        ff_shared,
        n,
    )?;
    q8(
        &mut dense,
        "mlp.shared_expert.down_proj.weight",
        "ffn_down_shexp.weight",
        n,
        ff_shared,
    )?;

    norm(
        &mut dense,
        "hyper_connection_mixer.hc_norm.weight",
        "nextn.hc_head_norm.weight",
        hc_dim,
    )?;
    let head_down = layer.values("nextn.hc_head_down.weight", &[lr, hc_dim])?;
    bf16(
        &mut dense,
        "hyper_connection_mixer.input_mix_weight_down.weight",
        lr,
        hc_dim,
        &head_down,
    )?;
    let head_up = layer.values("nextn.hc_head_up.weight", &[hc_dim, lr])?;
    bf16(
        &mut dense,
        "hyper_connection_mixer.input_mix_weight_up.weight",
        hc_dim,
        lr,
        &head_up,
    )?;
    let (dense_bytes, lines) = dense.finish()?;

    let tensors = [
        layer.tensor("ffn_gate_exps.weight")?,
        layer.tensor("ffn_up_exps.weight")?,
        layer.tensor("ffn_down_exps.weight")?,
    ];
    let [gate, up, down] = tensors;
    let (gu_type, d_type, blob, described) = match experts.kind() {
        None => {
            if gate.kind != up.kind {
                return Err(Failure(format!(
                    "native experts require gate_type == up_type, got {} vs {}",
                    gate.kind, up.kind
                )));
            }
            let row = |tensor: &Tensor, width: u64| -> Result<u64, Failure> {
                let [values, bytes] = block(tensor.kind).map_err(|why| Failure(why.to_string()))?;
                Ok(width / values * bytes)
            };
            let per = [ff * row(gate, n)?, ff * row(up, n)?, n * row(down, ff)?];
            for (tensor, per) in tensors.iter().zip(per) {
                if tensor.bytes != ne * per {
                    return Err(Failure(format!(
                        "{}: {} bytes are not {ne} experts of {per} bytes",
                        tensor.name, tensor.bytes
                    )));
                }
            }
            let mut sink = Sink::create(out.join("experts.bin"))?;
            for expert in 0..ne {
                for (tensor, per) in tensors.iter().zip(per) {
                    sink.write(&read_range(path, tensor.start + expert * per, per)?)?;
                }
            }
            sink.close()?;
            (
                gate.kind,
                down.kind,
                per.iter().sum::<u64>(),
                format!("native {}/{}", type_name(gate.kind), type_name(down.kind)),
            )
        }
        Some(kind) => {
            let [values, bytes] = block(kind).map_err(|why| Failure(why.to_string()))?;
            if !n.is_multiple_of(values) || !ff.is_multiple_of(values) {
                return Err(Failure(format!(
                    "dims ({n}, {ff}) not divisible by {} block {values}",
                    type_name(kind)
                )));
            }
            let mut sink = Sink::create(out.join("experts.bin"))?;
            for expert in 0..ne {
                for tensor in tensors {
                    let per = tensor.bytes / ne.max(1);
                    let got = dequantize(
                        tensor.kind,
                        &read_range(path, tensor.start + expert * per, per)?,
                    )
                    .map_err(Failure)?;
                    if got.len() as u64 != ff * n {
                        return Err(Failure(format!(
                            "{}: expert {expert} holds {} values, not {ff} x {n}",
                            tensor.name,
                            got.len()
                        )));
                    }
                    sink.write(&quantize(kind, &got))?;
                }
            }
            sink.close()?;
            (
                kind,
                kind,
                3 * ff * (n / values * bytes),
                format!("native {0}/{0}", type_name(kind)),
            )
        }
    };
    native_experts(out, gu_type, d_type, ne, n, ff, blob)?;
    Ok(Made {
        source: format!("blk.{trunk}"),
        experts_bytes: ne * blob,
        experts: described,
        dense_bytes,
        dense_tensors: lines.len(),
    })
}

/// A Hugging Face safetensors file of an MTP head.
struct Checkpoint<'a> {
    path: &'a Path,
    base: u64,
    tensors: Map<String, Value>,
}

/// Where a tensor of a checkpoint lies and how its values are stored.
struct Stored {
    kind: u32,
    size: u64,
    shape: Vec<u64>,
    start: u64,
}

impl<'a> Checkpoint<'a> {
    fn open(path: &'a Path) -> Result<Self, Failure> {
        let length = read_range(path, 0, 8)?;
        let length = u64::from_le_bytes(length.try_into().unwrap_or_default());
        let size = fs::metadata(path)
            .map_err(|error| failed(path, &error))?
            .len();
        if length > size - 8 {
            return Err(Failure(format!(
                "{}: not a safetensors file",
                path.display()
            )));
        }
        let header = read_range(path, 8, length)?;
        let mut tensors: Map<String, Value> = serde_json::from_slice(&header)
            .map_err(|why| Failure(format!("{}: {why}", path.display())))?;
        tensors.remove("__metadata__");
        Ok(Self {
            path,
            base: 8 + length,
            tensors,
        })
    }

    fn has(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    fn shape(&self, key: &str) -> Result<Vec<u64>, Failure> {
        self.tensors
            .get(key)
            .and_then(|meta| meta["shape"].as_array())
            .and_then(|dims| dims.iter().map(Value::as_u64).collect())
            .ok_or_else(|| Failure(format!("missing required safetensors key: {key}")))
    }

    fn first(&self, key: &str) -> Result<u64, Failure> {
        self.shape(key)?
            .first()
            .copied()
            .ok_or_else(|| Failure(format!("{key}: a tensor without dimensions")))
    }

    /// Where `key` lies, which must hold whole values of `expected` (or any shape).
    fn stored(&self, key: &str, expected: Option<&[u64]>) -> Result<Stored, Failure> {
        let meta = self
            .tensors
            .get(key)
            .ok_or_else(|| Failure(format!("missing required safetensors key: {key}")))?;
        let dtype = meta["dtype"].as_str().unwrap_or_default();
        let (kind, size) = match dtype {
            "BF16" => (BF16, 2),
            "F16" => (F16, 2),
            "F32" => (F32, 4),
            other => {
                return Err(Failure(format!(
                    "{key}: unsupported safetensors dtype '{other}'"
                )));
            }
        };
        let shape = self.shape(key)?;
        let offsets: Option<Vec<u64>> = meta["data_offsets"]
            .as_array()
            .and_then(|pair| pair.iter().map(Value::as_u64).collect());
        let Some([start, end]) = offsets
            .as_deref()
            .and_then(|pair| <[u64; 2]>::try_from(pair).ok())
        else {
            return Err(Failure(format!("{key}: no data_offsets")));
        };
        let count = end.saturating_sub(start) / size;
        if count != shape.iter().product::<u64>() {
            return Err(Failure(format!(
                "{key}: element count {count} != shape {}",
                tuple(&shape)
            )));
        }
        if let Some(expected) = expected.filter(|expected| *expected != shape.as_slice()) {
            return Err(Failure(format!(
                "{key}: shape {} != expected {}",
                tuple(&shape),
                tuple(expected)
            )));
        }
        Ok(Stored {
            kind,
            size,
            shape,
            start: self.base + start,
        })
    }

    /// `count` values of a stored tensor from value `from`, which must be finite.
    fn read(&self, key: &str, stored: &Stored, from: u64, count: u64) -> Result<Vec<f32>, Failure> {
        let bytes = read_range(
            self.path,
            stored.start + from * stored.size,
            count * stored.size,
        )?;
        let values = dequantize(stored.kind, &bytes).map_err(Failure)?;
        finite(key, &values)?;
        Ok(values)
    }

    fn load(&self, key: &str, expected: Option<&[u64]>) -> Result<(Vec<u64>, Vec<f32>), Failure> {
        let stored = self.stored(key, expected)?;
        let count = stored.shape.iter().product();
        Ok((stored.shape.clone(), self.read(key, &stored, 0, count)?))
    }

    fn values(&self, key: &str, shape: &[u64]) -> Result<Vec<f32>, Failure> {
        Ok(self.load(key, Some(shape))?.1)
    }
}

/// The dimensions of a Hugging Face MTP head, read from its tensors' shapes.
pub struct Head {
    n: u64,
    hc: u64,
    hc_dim: u64,
    lr: u64,
    /// The routed experts.
    pub ne: u64,
    ff_shared: u64,
    head_dim: u64,
    heads: u64,
    kv_heads: u64,
    /// The rows of the indexer's projection and the size of its norms, when the head has an indexer.
    indexer: Option<(u64, u64)>,
}

/// A dense tensor of a runtime: its name, kind, rows, columns and bytes.
pub type Entry = (String, &'static str, u64, u64, Vec<u8>);

/// Reads a tensor by key and shape as f32 values.
pub type Values<'a> = &'a dyn Fn(&str, &[u64]) -> Result<Vec<f32>, Failure>;

impl Head {
    /// The dimensions of a head of width `n` and hyper-connection width `hc_dim`; `first(key)` is the first dimension of a tensor,
    /// `has(key)` whether the head has it.
    pub fn read(
        n: u64,
        hc_dim: u64,
        first: &dyn Fn(&str) -> Result<u64, Failure>,
        has: &dyn Fn(&str) -> bool,
    ) -> Result<Self, Failure> {
        if n == 0 || !hc_dim.is_multiple_of(n) {
            return Err(Failure(format!(
                "HC_DIM ({hc_dim}) is not a multiple of N ({n})"
            )));
        }
        let head_dim = first(&format!("{LAYER}self_attn.q_norm.weight"))?;
        let q_out = first(&format!("{LAYER}self_attn.q_proj.weight"))?;
        let kv_out = first(&format!("{LAYER}self_attn.k_proj.weight"))?;
        let (Some(heads), Some(kv_heads)) = (
            q_out.checked_div(2 * head_dim),
            kv_out.checked_div(head_dim),
        ) else {
            return Err(Failure(format!(
                "{LAYER}self_attn.q_norm.weight: a head of no dimensions"
            )));
        };
        let indexer = format!("{LAYER}self_attn.indexer.index_qk_proj.weight");
        Ok(Self {
            n,
            hc: hc_dim / n,
            hc_dim,
            lr: first("mtp.hyper_connection_mixer.input_mix_weight_down.weight")?,
            ne: first(&format!("{LAYER}mlp.gate.weight"))?,
            ff_shared: first(&format!("{LAYER}mlp.shared_expert.gate_proj.weight"))?,
            head_dim,
            heads,
            kv_heads,
            indexer: if has(&indexer) {
                Some((
                    first(&indexer)?,
                    first(&format!("{LAYER}self_attn.indexer.q_layernorm.weight"))?,
                ))
            } else {
                None
            },
        })
    }

    /// The dense tensors in name order: Q8_0 projections, BF16 mixers, router and shared gate, F32 RMSNorm weights moved by
    /// `offset`; `values(key, shape)` reads a tensor.
    pub fn dense(
        &self,
        fc_embedding: &[f32],
        offset: f32,
        values: Values,
    ) -> Result<Vec<Entry>, Failure> {
        let (n, hc_dim, lr, head_dim) = (self.n, self.hc_dim, self.lr, self.head_dim);
        let mut entries: Vec<Entry> = Vec::new();
        let mut norms = vec![
            (
                "pre_fc_norm_embedding.weight".to_owned(),
                "mtp.pre_fc_norm_embedding.weight".to_owned(),
                n,
            ),
            (
                "pre_fc_norm_hidden.weight".to_owned(),
                "mtp.pre_fc_norm_hidden.weight".to_owned(),
                hc_dim,
            ),
            (
                "hyper_connection_mixer.hc_norm.weight".to_owned(),
                "mtp.hyper_connection_mixer.hc_norm.weight".to_owned(),
                hc_dim,
            ),
        ];
        for name in ["attn_hyper_connection", "mlp_hyper_connection"] {
            norms.push((
                format!("{name}.hc_norm.weight"),
                format!("{LAYER}{name}.hc_norm.weight"),
                hc_dim,
            ));
        }
        for name in ["q_norm", "k_norm"] {
            norms.push((
                format!("self_attn.{name}.weight"),
                format!("{LAYER}self_attn.{name}.weight"),
                head_dim,
            ));
        }
        let mut q8 = vec![
            (
                "fc_hidden.weight".to_owned(),
                "mtp.fc_hidden.weight".to_owned(),
                n,
                n,
            ),
            (
                "self_attn.q_proj.weight".to_owned(),
                format!("{LAYER}self_attn.q_proj.weight"),
                self.heads * 2 * head_dim,
                n,
            ),
            (
                "self_attn.k_proj.weight".to_owned(),
                format!("{LAYER}self_attn.k_proj.weight"),
                self.kv_heads * head_dim,
                n,
            ),
            (
                "self_attn.v_proj.weight".to_owned(),
                format!("{LAYER}self_attn.v_proj.weight"),
                self.kv_heads * head_dim,
                n,
            ),
            (
                "self_attn.o_proj.weight".to_owned(),
                format!("{LAYER}self_attn.o_proj.weight"),
                n,
                self.heads * head_dim,
            ),
        ];
        if let Some((rows, dim)) = self.indexer {
            q8.push((
                "self_attn.indexer.index_qk_proj.weight".to_owned(),
                format!("{LAYER}self_attn.indexer.index_qk_proj.weight"),
                rows,
                n,
            ));
            for name in ["q_layernorm", "k_layernorm"] {
                norms.push((
                    format!("self_attn.indexer.{name}.weight"),
                    format!("{LAYER}self_attn.indexer.{name}.weight"),
                    dim,
                ));
            }
        }
        for (name, rows, cols) in [
            ("gate_proj", self.ff_shared, n),
            ("up_proj", self.ff_shared, n),
            ("down_proj", n, self.ff_shared),
        ] {
            q8.push((
                format!("mlp.shared_expert.{name}.weight"),
                format!("{LAYER}mlp.shared_expert.{name}.weight"),
                rows,
                cols,
            ));
        }
        let mut bf16 = vec![
            (
                "hyper_connection_mixer.input_mix_weight_down.weight".to_owned(),
                "mtp.hyper_connection_mixer.input_mix_weight_down.weight".to_owned(),
                lr,
                hc_dim,
            ),
            (
                "hyper_connection_mixer.input_mix_weight_up.weight".to_owned(),
                "mtp.hyper_connection_mixer.input_mix_weight_up.weight".to_owned(),
                hc_dim,
                lr,
            ),
            (
                "mlp.gate.weight".to_owned(),
                format!("{LAYER}mlp.gate.weight"),
                self.ne,
                n,
            ),
            (
                "mlp.shared_expert_gate.weight".to_owned(),
                format!("{LAYER}mlp.shared_expert_gate.weight"),
                1,
                n,
            ),
        ];
        for name in ["attn_hyper_connection", "mlp_hyper_connection"] {
            for (part, rows, cols) in [
                ("input_mix_weight_down", lr, hc_dim),
                ("block_inject_weight", self.hc, hc_dim),
                ("input_mix_weight_up", hc_dim, lr),
            ] {
                bf16.push((
                    format!("{name}.{part}.weight"),
                    format!("{LAYER}{name}.{part}.weight"),
                    rows,
                    cols,
                ));
            }
        }
        for (name, key, size) in norms {
            let moved: Vec<f32> = values(&key, &[size])?
                .iter()
                .map(|value| value + offset)
                .collect();
            entries.push((name, "f32", 1, size, f32_bytes(&moved)));
        }
        if !n.is_multiple_of(32) {
            return Err(Failure(format!(
                "mtp.fc_embedding.weight: Q8_0 requires cols % 32 == 0, got {n}"
            )));
        }
        entries.push((
            "fc_embedding.weight".to_owned(),
            "q8_0",
            n,
            n,
            q8_0(fc_embedding, Rounding::Away),
        ));
        for (name, key, rows, cols) in q8 {
            if !cols.is_multiple_of(32) {
                return Err(Failure(format!(
                    "{key}: Q8_0 requires cols % 32 == 0, got {cols}"
                )));
            }
            entries.push((
                name,
                "q8_0",
                rows,
                cols,
                q8_0(&values(&key, &[rows, cols])?, Rounding::Away),
            ));
        }
        for (name, key, rows, cols) in bf16 {
            entries.push((
                name,
                "bf16",
                rows,
                cols,
                bf16_bytes(&values(&key, &[rows, cols])?),
            ));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(entries)
    }
}

/// The runtime of a Hugging Face MTP head (CodeMTP's mtp-coding-head.safetensors): its geometry read from the shapes, RMSNorm
/// weights stored zero-centred moved by `offset`, the dense tensors in name order.
fn from_safetensors(
    path: &Path,
    out: &Path,
    experts: Experts,
    offset: f32,
) -> Result<Made, Failure> {
    let Some(kind) = experts.kind() else {
        return Err(Failure(
            "--experts native is only supported for GGUF inputs; use q8_0, iq4_nl, or q4_0 for safetensors".to_owned(),
        ));
    };
    let st = Checkpoint::open(path)?;
    let (shape, fc_embedding) = st.load("mtp.fc_embedding.weight", None)?;
    let n = match shape[..] {
        [rows, cols] if rows == cols && rows > 0 => rows,
        _ => {
            return Err(Failure(format!(
                "mtp.fc_embedding.weight: expected square [N, N], got {}",
                tuple(&shape)
            )));
        }
    };
    let head = Head::read(
        n,
        st.first("mtp.pre_fc_norm_hidden.weight")?,
        &|key| st.first(key),
        &|key| st.has(key),
    )?;
    let down_shape = st.shape(&format!("{LAYER}mlp.experts.down_proj"))?;
    let ff = match down_shape[..] {
        [experts, rows, width, ..] if experts == head.ne && rows == n => width,
        _ => {
            return Err(Failure(format!(
                "down_proj shape {} inconsistent with NE={}, N={n}",
                tuple(&down_shape),
                head.ne
            )));
        }
    };
    fs::create_dir_all(out).map_err(|error| failed(out, &error))?;
    let entries = head.dense(&fc_embedding, offset, &|key, shape| st.values(key, shape))?;
    let (dense_bytes, dense_tensors) = write_dense(out, &entries)?;

    let ne = head.ne;
    let [values, bytes] = block(kind).map_err(|why| Failure(why.to_string()))?;
    if !n.is_multiple_of(values) || !ff.is_multiple_of(values) {
        return Err(Failure(format!(
            "dims ({n}, {ff}) not divisible by {} block {values}",
            type_name(kind)
        )));
    }
    let blob = 3 * ff * (n / values * bytes);
    let gate_up_key = format!("{LAYER}mlp.experts.gate_up_proj");
    let down_key = format!("{LAYER}mlp.experts.down_proj");
    let gate_up = st.stored(&gate_up_key, Some(&[ne, 2 * ff, n]))?;
    let down = st.stored(&down_key, Some(&[ne, n, ff]))?;
    let mut sink = Sink::create(out.join("experts.bin"))?;
    let per = ff * n;
    for expert in 0..ne {
        let both = st.read(&gate_up_key, &gate_up, expert * 2 * per, 2 * per)?;
        let (gate, up) = both.split_at(per as usize);
        let down = st.read(&down_key, &down, expert * per, per)?;
        for matrix in [gate, up, &down] {
            sink.write(&quantize(kind, matrix))?;
        }
    }
    sink.close()?;
    native_experts(out, kind, kind, ne, n, ff, blob)?;
    Ok(Made {
        source: file_name(path),
        experts_bytes: ne * blob,
        experts: format!("native {0}/{0}", type_name(kind)),
        dense_bytes,
        dense_tensors,
    })
}

/// The runtime folder of a Qwen4 MTP block (experts.bin, experts.txt, dense.bin, dense.txt), from a qwen4exp GGUF or from a
/// Hugging Face safetensors head.
pub fn runtime(
    gguf: Option<&Path>,
    safetensors: Option<&Path>,
    out: &Path,
    experts: Experts,
    norm_offset: f64,
) -> Result<u8, Failure> {
    let made = match (gguf, safetensors) {
        (_, Some(path)) => from_safetensors(path, out, experts, norm_offset as f32)?,
        (Some(path), None) => from_gguf(path, out, experts)?,
        (None, None) => {
            return Err(Failure(
                "one of --gguf or --safetensors is required".to_owned(),
            ));
        }
    };
    println!(
        "wrote {}: {} -> experts.bin {} B [{}], dense.bin {} B ({} tensors)",
        out.display(),
        made.source,
        made.experts_bytes,
        made.experts,
        made.dense_bytes,
        made.dense_tensors
    );
    Ok(0)
}
