use std::env;
use std::path::PathBuf;
use std::time::Instant;

use half::f16;
use strata_gguf::model::{Meta, Writer};

use crate::Failure;
use crate::encode::{Rounding, bf16_bytes, q8_0};
use crate::files::absolute;
use crate::quants::{BF16, F32, Q4_K, Q8_0};
use crate::qwen4_meta::{diff_template, entries};
use crate::qwen4_mtp::f32_bytes;
use crate::qwen4_strata::{Planned, reversed, write_gguf};
use crate::strata::{Strata, Tensor, decode_sk_parts, exact_codes, fwht128};
use strata_helper::python::tuple;

const LM: &str = "model.language_model.";

/// What `qwen4-strata-gguf` converts and where to.
#[derive(clap::Args)]
pub struct Conversion {
    /// The tier's .strata file (it must stay where it is: its path is in the GGUF).
    #[arg(long)]
    strata: PathBuf,
    /// The GGUF to write.
    #[arg(long)]
    out: PathBuf,
    /// The folder with tokenizer-compat/{tokenizer.json, tokenizer_config.json, chat_template.jinja} and generation_config.json
    /// of Qwen/Qwen4-35B-A3B.
    #[arg(long)]
    hf_dir: PathBuf,
    /// The PLE GGUF, whose keys hold the PLE hash tables.
    #[arg(long)]
    ple_gguf: PathBuf,
    /// The trunk's layers.
    #[arg(long, default_value_t = 40)]
    layers: u64,
    /// Where tensor data starts and how it is padded.
    #[arg(long, default_value_t = 16384, value_parser = clap::value_parser!(u32).range(1..))]
    alignment: u32,
    /// Another qwen4exp GGUF whose header must equal the one written, key by key.
    #[arg(long)]
    check_template: Option<PathBuf>,
    /// A manifest JSON to read in place of the file's own.
    #[arg(long)]
    manifest: Option<PathBuf>,
}
/// The Hugging Face value head that the GGUF's (tiled) head p holds.
const JP: [usize; 32] = {
    let mut heads = [0; 32];
    let mut p = 0;
    while p < 32 {
        heads[p] = 2 * (p % 16) + p / 16;
        p += 1;
    }
    heads
};

/// How the rows of a matrix are taken into the GGUF.
#[derive(Clone, Copy)]
enum Reorder {
    Keep,
    /// GDN qkv: the first 4096 rows kept, the 32 value heads of 128 rows after them in tiled order.
    Qkv,
    /// GDN z: the 32 value heads of 128 rows in tiled order.
    Heads,
    /// GDN out: in every row, the 32 blocks of columns in tiled order.
    Columns,
    /// The first 512 rows (the indexer's queries).
    Front,
    /// The rows after the first 512 (the indexer's keys).
    Back,
}

impl Reorder {
    /// The rows the matrix has after it.
    fn rows(self, rows: u64) -> u64 {
        match self {
            Self::Front => rows.min(512),
            Self::Back => rows.saturating_sub(512),
            _ => rows,
        }
    }

    /// The rows of a matrix of `rows` x `cols` items reordered.
    fn apply<T: Copy>(self, data: Vec<T>, rows: u64, cols: u64) -> Result<Vec<T>, Failure> {
        let (rows, cols) = (rows as usize, cols as usize);
        let wrong = |want: usize| Failure(format!("a GDN matrix of {rows} rows, not {want}"));
        Ok(match self {
            Self::Keep => data,
            Self::Qkv if rows == 8192 => [
                &data[..4096 * cols],
                &heads(&data[4096 * cols..], 128 * cols)[..],
            ]
            .concat(),
            Self::Qkv => return Err(wrong(8192)),
            Self::Heads if rows == 4096 => heads(&data, 128 * cols),
            Self::Heads => return Err(wrong(4096)),
            Self::Columns if rows == 2048 && cols.is_multiple_of(32) => {
                let width = cols / 32;
                data.chunks_exact(cols)
                    .flat_map(|row| {
                        JP.iter()
                            .flat_map(move |p| row[p * width..(p + 1) * width].to_vec())
                    })
                    .collect()
            }
            Self::Columns => return Err(wrong(2048)),
            Self::Front => data[..rows.min(512) * cols].to_vec(),
            Self::Back => data[rows.min(512) * cols..].to_vec(),
        })
    }
}

/// The 32 runs of `unit` items of `data` in tiled order (run `p` of the result is run `JP[p]`); `data` holds at least 32 runs.
fn heads<T: Copy>(data: &[T], unit: usize) -> Vec<T> {
    JP.iter()
        .flat_map(|p| data[p * unit..(p + 1) * unit].to_vec())
        .collect()
}

/// The values un-rotated: the file stores W H128 on the K axis.
fn unrot(mut values: Vec<f32>) -> Result<Vec<f32>, Failure> {
    if !values.len().is_multiple_of(128) {
        return Err(Failure(format!(
            "{} values are not runs of 128 to rotate",
            values.len()
        )));
    }
    fwht128(&mut values);
    Ok(values)
}

fn plus_one(values: Vec<f32>) -> Vec<f32> {
    values.into_iter().map(|value| 1.0 + value).collect()
}

/// Rows of a value-per-head vector (or matrix of `cols`) taken in tiled order: the first 32.
fn tiled(values: Vec<f32>, cols: usize, name: &str) -> Result<Vec<f32>, Failure> {
    if values.len() < 32 * cols {
        return Err(Failure(format!("{name}: fewer than 32 heads")));
    }
    Ok(heads(&values, cols))
}

/// Exact Q8_0 blocks: 32 codes each, with the scale of their 64-group rounded to fp16.
fn exact_q8(codes: &[i8], scales: &[f32], rows: u64, cols: u64) -> Vec<u8> {
    let (rows, cols) = (rows as usize, cols as usize);
    let mut out = Vec::with_capacity(rows * cols / 32 * 34);
    for r in 0..rows {
        for b in 0..cols / 32 {
            out.extend(
                f16::from_f32(scales[r * (cols / 64) + b / 2])
                    .to_bits()
                    .to_le_bytes(),
            );
            out.extend(
                codes[r * cols + b * 32..r * cols + (b + 1) * 32]
                    .iter()
                    .map(|code| *code as u8),
            );
        }
    }
    out
}

/// What a tensor class the Q4S_Q8 switch names: `hc`, `shared`, `gdn` or `qsa`.
fn class(name: &str) -> &'static str {
    if name.contains("hc_") {
        "hc"
    } else if name.contains("shexp") {
        "shared"
    } else if ["attn_qkv", "attn_gate", "ssm_"]
        .iter()
        .any(|part| name.contains(part))
    {
        "gdn"
    } else {
        "qsa"
    }
}

/// The tensors of the GGUF being planned, and how its dense matrices are written.
struct Plan<'a> {
    strata: &'a Strata,
    rot: bool,
    q8: bool,
    classes: Vec<String>,
    planned: Vec<Planned<'a>>,
}

impl<'a> Plan<'a> {
    fn source(&self, name: &str) -> Result<&'a Tensor, Failure> {
        self.strata
            .tensor(name)
            .ok_or_else(|| Failure(format!("{name}: not in the .strata file")))
    }

    fn push(
        &mut self,
        name: String,
        dims: Vec<u64>,
        kind: u32,
        bytes: impl Fn() -> Result<Vec<u8>, Failure> + 'a,
    ) {
        self.planned.push(Planned {
            name,
            dims,
            kind,
            bytes: Box::new(bytes),
        });
    }

    /// After the last planned tensor is made, `line(seconds)` is said.
    fn say_after(&mut self, started: Instant, line: impl Fn(f64) -> String + 'a) {
        if let Some(last) = self.planned.last_mut() {
            let made = std::mem::replace(&mut last.bytes, Box::new(|| Ok(Vec::new())));
            last.bytes = Box::new(move || {
                let bytes = made()?;
                println!("{}", line(started.elapsed().as_secs_f64()));
                Ok(bytes)
            });
        }
    }

    fn f32(
        &mut self,
        name: String,
        shape: &[u64],
        values: impl Fn() -> Result<Vec<f32>, Failure> + 'a,
    ) {
        self.push(name, reversed(shape), F32, move || {
            Ok(f32_bytes(&values()?))
        });
    }

    fn bf16(
        &mut self,
        name: String,
        shape: &[u64],
        values: impl Fn() -> Result<Vec<f32>, Failure> + 'a,
    ) {
        self.push(name, reversed(shape), BF16, move || {
            Ok(bf16_bytes(&values()?))
        });
    }

    /// A dense matrix: Q8_0 when the tier's dense format, `forced` or its class asks for it and its rows are whole blocks, else BF16.
    fn mat(
        &mut self,
        name: String,
        shape: &[u64],
        forced: bool,
        values: impl Fn() -> Result<Vec<f32>, Failure> + 'a,
    ) {
        let wanted = self.q8 || forced || self.classes.iter().any(|wanted| wanted == class(&name));
        if wanted && shape.last().is_some_and(|cols| cols.is_multiple_of(32)) {
            self.push(name, reversed(shape), Q8_0, move || {
                Ok(q8_0(&values()?, Rounding::Away))
            });
        } else {
            self.bf16(name, shape, values);
        }
    }

    /// A tensor's values as float32 with its shape.
    fn plain(&self, name: &str) -> Result<(&'a Tensor, Vec<u64>), Failure> {
        let tensor = self.source(&format!("{LM}{name}"))?;
        Ok((tensor, tensor.shape.clone()))
    }

    /// `1 + w` of a norm stored zero-centred.
    fn norm(&mut self, to: String, from: &str) -> Result<(), Failure> {
        let (tensor, shape) = self.plain(from)?;
        let strata = self.strata;
        self.f32(to, &shape, move || Ok(plus_one(strata.get(tensor)?)));
        Ok(())
    }

    /// An un-rotated dense matrix (the hyper-connections, the output mixer).
    fn dense(&mut self, to: String, from: &str) -> Result<(), Failure> {
        let tensor = self.source(from)?;
        let strata = self.strata;
        self.mat(to, &tensor.shape.clone(), false, move || {
            unrot(strata.get(tensor)?)
        });
        Ok(())
    }

    /// A rotated-domain trunk matrix: exact Q8_0 of the file's codes in the rotated domain (Q4S_ROT=1 and an S_K tensor), the
    /// file's own values in that domain (Q4S_ROT=1), or un-rotated.
    fn matrix(&mut self, to: String, from: &str, how: Reorder) -> Result<(), Failure> {
        let (tensor, shape) = self.plain(from)?;
        let strata = self.strata;
        let two_d = || match shape[..] {
            [rows, cols] => Ok((rows, cols)),
            _ => Err(Failure(format!(
                "{from}: shape {} is not a matrix",
                tuple(&shape)
            ))),
        };
        let reshaped = |rows: u64, cols: u64| match how {
            Reorder::Keep => shape.clone(),
            _ => vec![how.rows(rows), cols],
        };
        if self.rot && exact_codes(&tensor.format) {
            let (rows, cols) = two_d()?;
            self.push(to, vec![cols, how.rows(rows)], Q8_0, move || {
                let (codes, scales) = decode_sk_parts(&strata.raw(tensor)?, &tensor.format)?;
                let codes = how.apply(codes, rows, cols)?;
                let scales = how.apply(scales, rows, cols / 64)?;
                Ok(exact_q8(&codes, &scales, how.rows(rows), cols))
            });
            return Ok(());
        }
        let (rows, cols) = match how {
            Reorder::Keep => (0, 0),
            _ => two_d()?,
        };
        let rot = self.rot;
        self.mat(to, &reshaped(rows, cols), false, move || {
            let values = strata.get(tensor)?;
            how.apply(if rot { values } else { unrot(values)? }, rows, cols)
        });
        Ok(())
    }

    /// The first 32 rows of a tensor in tiled order (one row per value head), as float32 made by `made` from the stored values.
    fn tiled(
        &mut self,
        to: String,
        from: &str,
        made: impl Fn(Vec<f32>) -> Vec<f32> + 'a,
    ) -> Result<(), Failure> {
        let (tensor, mut shape) = self.plain(from)?;
        let cols = shape
            .get(1..)
            .map_or(1, |rest| rest.iter().product::<u64>()) as usize;
        if let Some(rows) = shape.first_mut() {
            *rows = 32;
        }
        let strata = self.strata;
        self.f32(to, &shape, move || {
            tiled(made(strata.get(tensor)?), cols, &tensor.name)
        });
        Ok(())
    }
}

/// The dense half of a Qwen4-35B-A3B .strata tier (Compact / Balanced / Ultra) as a qwen4exp GGUF for the Metal window and the main
/// engine: the dense tensors decoded, un-rotated and laid out as Unsloth's file has them (GDN value heads tiled, norms as 1 + w,
/// fused tensors apart) in BF16, F32 or Q8_0; the routed experts left in the .strata (key qwen4exp.strata_experts) behind
/// placeholders. The header comes from the .strata's config, the Hugging Face files in `hf` and the PLE GGUF. The environment's
/// Q4S_ROT=1 keeps the activation GEMMs' matrices in the file's rotated domain as exact Q8_0, Q4S_DENSE (auto, bf16, q8_0) picks the
/// dense format and Q4S_Q8 lists classes kept as Q8_0.
pub fn strata_gguf(conversion: &Conversion) -> Result<u8, Failure> {
    let Conversion {
        strata: path,
        out,
        hf_dir: hf,
        ple_gguf: ple,
        layers,
        alignment,
        check_template: template,
        manifest: json,
    } = conversion;
    let (layers, alignment) = (*layers, *alignment);
    let strata = Strata::open(path, json.as_deref())?;
    let tier = strata.manifest["tier"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    let header = entries(&strata.manifest, hf, ple, &tier, alignment)?;
    if let Some(template) = template {
        let bad = diff_template(&header, template)?;
        for line in &bad {
            println!("HEADER DIFFERENCE: {line}");
        }
        if !bad.is_empty() {
            return Err(Failure(format!(
                "the header differs from the template in {} keys",
                bad.len()
            )));
        }
        println!(
            "header: every key equals the template's ({} keys)",
            header.len()
        );
    }
    let mut writer = Writer::new("qwen4exp");
    writer.align(u64::from(alignment));
    for (key, value) in header {
        writer.field(&key, value);
    }
    writer.field(
        "qwen4exp.strata_experts",
        Meta::Text(absolute(path)?.to_string_lossy().into_owned()),
    );
    writer.field("qwen4exp.strata_tier", Meta::Text(tier.clone()));
    let rot = env::var("Q4S_ROT").is_ok_and(|value| value == "1");
    if rot {
        writer.field("qwen4exp.dense_rot", Meta::Text("1".to_owned()));
    }
    let dense = env::var("Q4S_DENSE").unwrap_or_else(|_| "auto".to_owned());
    let q8 = if dense == "auto" {
        tier != "ultra"
    } else {
        dense == "q8_0"
    };
    let classes = env::var("Q4S_Q8")
        .unwrap_or_default()
        .split(',')
        .filter(|class| !class.is_empty())
        .map(str::to_owned)
        .collect();
    let started = Instant::now();
    let mut plan = Plan {
        strata: &strata,
        rot,
        q8,
        classes,
        planned: Vec::new(),
    };
    let strata = &strata;
    for layer in 0..layers {
        let (p, b) = (format!("layers.{layer}."), format!("blk.{layer}."));
        for (hf_name, gg) in [
            ("attn_hyper_connection", "hc_attn"),
            ("mlp_hyper_connection", "hc_ffn"),
        ] {
            plan.norm(
                format!("{b}{gg}_norm.weight"),
                &format!("{p}{hf_name}.hc_norm.weight"),
            )?;
            plan.dense(
                format!("{b}{gg}_down.weight"),
                &format!("{LM}{p}{hf_name}.input_mix_weight_down.weight"),
            )?;
            plan.dense(
                format!("{b}{gg}_up.weight"),
                &format!("{LM}{p}{hf_name}.input_mix_weight_up.weight"),
            )?;
            plan.dense(
                format!("{b}{gg}_inject.weight"),
                &format!("{LM}{p}{hf_name}.block_inject_weight.weight"),
            )?;
        }
        let (gate, shape) = plan.plain(&format!("{p}mlp.gate.weight"))?;
        let rotk = plan.rot;
        plan.f32(format!("{b}ffn_gate_inp.weight"), &shape, move || {
            let values = strata.get(gate)?;
            if rotk { unrot(values) } else { Ok(values) }
        });
        let (shared_gate, shape) = plan.plain(&format!("{p}mlp.shared_expert_gate.weight"))?;
        plan.f32(
            format!("{b}ffn_gate_inp_shexp.weight"),
            &[shape.iter().product()],
            move || {
                let values = strata.get(shared_gate)?;
                if rotk { unrot(values) } else { Ok(values) }
            },
        );
        for (to, from) in [
            ("gate", "gate_proj"),
            ("up", "up_proj"),
            ("down", "down_proj"),
        ] {
            plan.matrix(
                format!("{b}ffn_{to}_shexp.weight"),
                &format!("{p}mlp.shared_expert.{from}.weight"),
                Reorder::Keep,
            )?;
        }
        if (layer + 1) % 4 != 0 {
            let q = format!("{p}linear_attn.");
            plan.matrix(
                format!("{b}attn_qkv.weight"),
                &format!("{q}in_proj_qkv.weight"),
                Reorder::Qkv,
            )?;
            plan.matrix(
                format!("{b}attn_gate.weight"),
                &format!("{q}in_proj_z.weight"),
                Reorder::Heads,
            )?;
            plan.matrix(
                format!("{b}ssm_out.weight"),
                &format!("{q}out_proj.weight"),
                Reorder::Columns,
            )?;
            for (to, from) in [("ssm_alpha", "in_proj_a"), ("ssm_beta", "in_proj_b")] {
                let name = format!("{q}{from}.weight");
                let (tensor, shape) = plan.plain(&name)?;
                let cols = shape
                    .get(1..)
                    .map_or(1, |rest| rest.iter().product::<u64>())
                    as usize;
                let mut kept = shape.clone();
                if let Some(rows) = kept.first_mut() {
                    *rows = 32;
                }
                let rot = plan.rot;
                plan.mat(format!("{b}{to}.weight"), &kept, false, move || {
                    let values = tiled(strata.get(tensor)?, cols, &name)?;
                    if rot { unrot(values) } else { Ok(values) }
                });
            }
            plan.tiled(format!("{b}ssm_a"), &format!("{q}A_log"), |values| {
                values
                    .iter()
                    .map(|value| -(f64::from(*value).exp() as f32))
                    .collect()
            })?;
            plan.tiled(
                format!("{b}ssm_dt.bias"),
                &format!("{q}dt_bias"),
                |values| values,
            )?;
            let (conv, _) = plan.plain(&format!("{q}conv1d.weight"))?;
            plan.f32(format!("{b}ssm_conv1d.weight"), &[8192, 4], move || {
                let values = strata.get(conv)?;
                if values.len() != 8192 * 4 {
                    return Err(Failure(format!(
                        "{}: {} values, not 8192 x 4",
                        conv.name,
                        values.len()
                    )));
                }
                Ok([
                    &values[..4096 * 4],
                    &heads(&values[4096 * 4..], 128 * 4)[..],
                ]
                .concat())
            });
            let (norm, shape) = plan.plain(&format!("{q}norm.weight"))?;
            plan.f32(format!("{b}ssm_norm.weight"), &shape, move || {
                strata.get(norm)
            });
        } else {
            let a = format!("{p}self_attn.");
            for (to, from) in [
                ("attn_q", "q_proj"),
                ("attn_k", "k_proj"),
                ("attn_v", "v_proj"),
                ("attn_output", "o_proj"),
            ] {
                plan.matrix(
                    format!("{b}{to}.weight"),
                    &format!("{a}{from}.weight"),
                    Reorder::Keep,
                )?;
            }
            plan.norm(
                format!("{b}attn_q_norm.weight"),
                &format!("{a}q_norm.weight"),
            )?;
            plan.norm(
                format!("{b}attn_k_norm.weight"),
                &format!("{a}k_norm.weight"),
            )?;
            plan.matrix(
                format!("{b}indexer.q_proj.weight"),
                &format!("{a}indexer.index_qk_proj.weight"),
                Reorder::Front,
            )?;
            plan.matrix(
                format!("{b}indexer.k_proj.weight"),
                &format!("{a}indexer.index_qk_proj.weight"),
                Reorder::Back,
            )?;
            plan.norm(
                format!("{b}indexer.q_norm.weight"),
                &format!("{a}indexer.q_layernorm.weight"),
            )?;
            plan.norm(
                format!("{b}indexer.k_norm.weight"),
                &format!("{a}indexer.k_layernorm.weight"),
            )?;
        }
        if layer == 1 {
            let pp = format!("{p}ple.");
            for (to, from) in [("ple_key", "key_proj"), ("ple_value", "value_proj")] {
                let (tensor, shape) = plan.plain(&format!("{pp}{from}.weight"))?;
                plan.bf16(format!("{b}{to}.weight"), &shape, move || {
                    unrot(strata.get(tensor)?)
                });
            }
            let (conv, _) = plan.plain(&format!("{pp}conv1d.weight"))?;
            plan.f32(format!("{b}ple_conv1d.weight"), &[8192, 4], move || {
                let values = strata.get(conv)?;
                if values.len() != 8192 * 4 {
                    return Err(Failure(format!(
                        "{}: {} values, not 8192 x 4",
                        conv.name,
                        values.len()
                    )));
                }
                Ok(values)
            });
            for n in ["norm_key", "norm_query", "norm_conv"] {
                plan.norm(format!("{b}ple_{n}.weight"), &format!("{pp}{n}.weight"))?;
            }
        }
        for g in ["gate", "up", "down"] {
            plan.push(
                format!("{b}ffn_{g}_exps.weight"),
                vec![256, 1, 256],
                Q4_K,
                || Ok(vec![0; 256 * 144]),
            );
        }
        plan.say_after(started, move |seconds| {
            format!("layer {layer} done, {seconds:.0} s")
        });
    }
    let m = format!("{LM}hyper_connection_mixer.");
    plan.norm(
        "output_hc_norm.weight".to_owned(),
        "hyper_connection_mixer.hc_norm.weight",
    )?;
    plan.dense(
        "output_hc_down.weight".to_owned(),
        &format!("{m}input_mix_weight_down.weight"),
    )?;
    plan.dense(
        "output_hc_up.weight".to_owned(),
        &format!("{m}input_mix_weight_up.weight"),
    )?;
    let (embed, shape) = plan.plain("embed_tokens.weight")?;
    plan.bf16("token_embd.weight".to_owned(), &shape, move || {
        unrot(strata.get(embed)?)
    });
    plan.say_after(started, |seconds| format!("embed done {seconds:.0} s"));
    let head = plan.source("lm_head.weight")?;
    plan.mat(
        "output.weight".to_owned(),
        &head.shape.clone(),
        true,
        move || unrot(strata.get(head)?),
    );
    plan.say_after(started, |seconds| format!("head done {seconds:.0} s"));
    let written = write_gguf(writer, &plan.planned, out)?;
    println!(
        "wrote {}: {written} tensors, {:.0} s",
        out.display(),
        started.elapsed().as_secs_f64()
    );
    Ok(0)
}
