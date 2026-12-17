use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::Failure;
use crate::files::{failed, read_json};

const FILES: [&str; 3] = ["dense.bin", "embd.bin", "experts.bin"];
const VERBATIM: u8 = 0;
const BF16_IN_F32: u8 = 1;
const F32_COPY: u8 = 2;
const F16_IN_F32: u8 = 3;
/// The activation a weight wants: the legacy formats take Q8_0 (0), the K-quants and IQ4_XS Q8_K (1). Nothing in the S-form tells
/// them apart, so the index says it.
const Q8_K_TYPES: [&str; 5] = ["Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS"];
/// The manifest's plane keys, in the order they sit in a quantized tensor's span.
const PLANES: [&str; 3] = ["codes", "scales", "offsets"];
const GIB: f64 = (1u64 << 30) as f64;

/// A value as Python's `bool()` takes it.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64() != Some(0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(fields)) => !fields.is_empty(),
    }
}

/// A value as Python's `int()` takes it.
fn int(value: Option<&Value>, what: &str) -> Result<i64, Failure> {
    let number = match value {
        Some(Value::Number(number)) => number
            .as_i64()
            .or_else(|| number.as_f64().map(|float| float.trunc() as i64)),
        Some(Value::Bool(flag)) => Some(i64::from(*flag)),
        Some(Value::String(text)) => text.trim().parse().ok(),
        _ => None,
    };
    number.ok_or_else(|| Failure(format!("{what} is not a number")))
}

/// `int(v.get(key) or 0)`.
fn int_or_zero(fields: &Map<String, Value>, key: &str, name: &str) -> Result<i64, Failure> {
    if truthy(fields.get(key)) {
        int(fields.get(key), &format!("{name}: {key}"))
    } else {
        Ok(0)
    }
}

fn plane<'a>(
    fields: &'a Map<String, Value>,
    key: &str,
    name: &str,
) -> Result<&'a Map<String, Value>, Failure> {
    fields
        .get(key)
        .and_then(Value::as_object)
        .ok_or_else(|| Failure(format!("{name}: no {key} plane")))
}

fn plane_bytes(fields: &Map<String, Value>, key: &str, name: &str) -> Result<i64, Failure> {
    match fields.get(key).and_then(Value::as_object) {
        Some(plane) if plane.contains_key("bytes") => {
            int(plane.get("bytes"), &format!("{name}: {key}.bytes"))
        }
        _ => Ok(0),
    }
}

/// One row of the index, its columns in order.
type Row = (String, [i64; 18]);

/// The pack's dense tensors (manifest.json, written by tools/strata_pack.py) as the flat index the engine's loader reads: one line per
/// tensor, with the engine form spelled out (`kind`), the three plane sizes in the engine's widths, and the activation each weight wants.
/// A refusal (said on the error output) leaves the index as it was.
pub fn index(pack: &Path, out: Option<PathBuf>) -> Result<u8, Failure> {
    let out = out.unwrap_or_else(|| pack.join("index.txt"));
    let path = pack.join("manifest.json");
    let manifest = read_json(&path)
        .ok_or_else(|| Failure(format!("{}: not a JSON manifest", path.display())))?;
    let align = if manifest.get("align").is_some() {
        int(manifest.get("align"), "align")?
    } else {
        64
    };
    let tensors = manifest
        .get("tensors")
        .and_then(Value::as_object)
        .ok_or_else(|| Failure(format!("{}: no tensors", path.display())))?;
    let refuse = |why: String| -> Result<u8, Failure> {
        eprintln!("{why}");
        Ok(1)
    };
    let mut rows: Vec<Row> = Vec::new();
    let mut dst = 0i64;
    let (mut reduced, mut saved, mut widened, mut wide) = (0, 0i64, 0i64, 0);
    let mut kinds: BTreeMap<u8, usize> = BTreeMap::new();
    for (name, value) in tensors {
        let fields = value
            .as_object()
            .ok_or_else(|| Failure(format!("{name}: not an object")))?;
        let file = fields.get("file");
        let Some(file_id) = file
            .and_then(Value::as_str)
            .and_then(|file| FILES.iter().position(|known| *known == file))
        else {
            let shown = match file {
                Some(Value::String(text)) => format!("'{text}'"),
                None | Some(Value::Null) => "None".to_owned(),
                Some(other) => other.to_string(),
            };
            return refuse(format!("unknown file {shown} for {name}"));
        };
        let shape: Vec<Value> = match fields.get("shape") {
            Some(Value::Array(items)) if !items.is_empty() => items.clone(),
            _ => vec![Value::from(0), Value::from(0)],
        };
        let ne0 = shape
            .first()
            .map_or(Ok(0), |dim| int(Some(dim), &format!("{name}: shape")))?;
        let ne1 = shape
            .get(1)
            .map_or(Ok(0), |dim| int(Some(dim), &format!("{name}: shape")))?;
        let elements = if fields.contains_key("elements") {
            int(fields.get("elements"), &format!("{name}: elements"))?
        } else {
            0
        };
        let source = match fields.get("source_type") {
            Some(Value::String(text)) if !text.is_empty() => text.clone(),
            _ => "?".to_owned(),
        };
        let (mut codes, mut scales, mut offsets, mut scales_fp16, mut widen, mut act) =
            (0, 0, 0, 0, 0, 0);
        let (src_off, src_bytes);
        if let Some(values) = fields.get("values") {
            src_off = int(values.get("offset"), &format!("{name}: values.offset"))?;
            src_bytes = int(values.get("bytes"), &format!("{name}: values.bytes"))?;
        } else {
            let present: Vec<&str> = PLANES
                .into_iter()
                .filter(|key| fields.get(*key).is_some_and(Value::is_object))
                .collect();
            if present.is_empty() {
                return Err(Failure(format!("{name}: neither values nor planes")));
            }
            let mut spans = Vec::new();
            for key in &present {
                let found = plane(fields, key, name)?;
                let offset = int(found.get("offset"), &format!("{name}: {key}.offset"))?;
                spans.push((offset, offset + plane_bytes(fields, key, name)?));
            }
            src_off = spans.iter().map(|span| span.0).min().unwrap_or(0);
            src_bytes = spans.iter().map(|span| span.1).max().unwrap_or(0) - src_off;
            let mut expect = src_off;
            for (key, (offset, end)) in present.iter().zip(&spans) {
                if *offset != expect {
                    return refuse(format!(
                        "{name}: plane '{key}' starts at {offset} but {expect} was expected - planes are not contiguous"
                    ));
                }
                expect = *end;
            }
            if expect != src_off + src_bytes {
                return refuse(format!(
                    "{name}: plane span {expect} does not end at {}",
                    src_off + src_bytes
                ));
            }
            let has_offset = truthy(fields.get("has_offset"));
            if has_offset && !present.contains(&"offsets") {
                let found: Vec<String> = present.iter().map(|key| format!("'{key}'")).collect();
                return refuse(format!(
                    "{name} says has_offset but has no `offsets` plane (found [{}])",
                    found.join(", ")
                ));
            }
            act = i64::from(Q8_K_TYPES.contains(&source.as_str()));
            let code_bits = int_or_zero(fields, "code_bits", name)?;
            let group = int_or_zero(fields, "group_elems", name)?;
            if code_bits == 0 || group == 0 {
                return refuse(format!(
                    "{name}: a quantized tensor with code_bits={code_bits} group_elems={group}"
                ));
            }
            if ne0.rem_euclid(group) != 0 {
                return refuse(format!(
                    "{name}: ne0 {ne0} is not a multiple of group_elems {group}"
                ));
            }
            let groups = ne0.div_euclid(group);
            codes = (elements * code_bits).div_euclid(8);
            scales_fp16 = i64::from(truthy(fields.get("scales_fp16")));
            let offsets_fp16 = truthy(fields.get("offsets_fp16"));
            scales = ne1 * groups * 4;
            offsets = if has_offset { ne1 * groups * 4 } else { 0 };
            let width = |fp16: bool| if fp16 { 2 } else { 4 };
            let planes = codes
                + ne1 * groups * width(scales_fp16 == 1)
                + if has_offset {
                    ne1 * groups * width(offsets_fp16)
                } else {
                    0
                };
            let recorded = int(
                plane(fields, "codes", name)?.get("bytes"),
                &format!("{name}: codes.bytes"),
            )? + int(
                plane(fields, "scales", name)?.get("bytes"),
                &format!("{name}: scales.bytes"),
            )? + plane_bytes(fields, "offsets", name)?;
            if planes != recorded {
                return refuse(format!(
                    "{name}: derived planes {planes} disagree with the manifest's own plane bytes {recorded}"
                ));
            }
            if planes != src_bytes {
                return refuse(format!(
                    "{name}: derived planes {planes} do not fill the span {src_bytes}"
                ));
            }
            if scales_fp16 == 1 {
                widen = scales - ne1 * groups * 2;
                widened += widen;
                wide += 1;
            }
        }
        let values_fp16 = truthy(fields.get("values_fp16"));
        let (kind, dst_bytes) = match source.as_str() {
            "BF16" => (BF16_IN_F32, elements * 2),
            "F16" if !values_fp16 => (F16_IN_F32, elements * 2),
            "F16" => (VERBATIM, src_bytes),
            "F32" => (F32_COPY, elements * 4),
            _ => {
                let dst_bytes = codes + scales + offsets;
                if dst_bytes != src_bytes + widen {
                    return refuse(format!(
                        "{name}: engine form {dst_bytes} != pack {src_bytes} + widening {widen}"
                    ));
                }
                (VERBATIM, dst_bytes)
            }
        };
        if kind == BF16_IN_F32 || kind == F16_IN_F32 {
            saved += src_bytes - dst_bytes;
            reduced += 1;
        }
        let codebook = fields.get("codebook").and_then(Value::as_str) == Some("IQ4NL");
        rows.push((
            name.clone(),
            [
                file_id as i64,
                i64::from(kind),
                src_off,
                src_bytes,
                dst,
                dst_bytes,
                ne0,
                ne1,
                int_or_zero(fields, "code_bits", name)?,
                int_or_zero(fields, "code_bias", name)?,
                int_or_zero(fields, "group_elems", name)?,
                i64::from(codebook),
                i64::from(truthy(fields.get("has_offset"))),
                codes,
                scales,
                offsets,
                scales_fp16,
                act,
            ],
        ));
        dst = (dst + dst_bytes + align - 1).div_euclid(align) * align;
        *kinds.entry(kind).or_default() += 1;
    }
    let mut text = format!(
        "# strata pack index v3  --  generated by strata-prepare pack-index; do not hand-edit\n# align {align} pool {dst} tensors {}\n\
         # name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits code_bias group_elems codebook has_offset codes_bytes \
         scales_bytes offset_bytes scales_fp16 act_kind\n",
        rows.len()
    );
    for (name, columns) in &rows {
        let columns: Vec<String> = columns.iter().map(i64::to_string).collect();
        text.push_str(&format!("{name} {}\n", columns.join(" ")));
    }
    fs::write(&out, text).map_err(|error| failed(&out, &error))?;
    println!(
        "{}: {} tensors, engine pool {dst} B ({:.3} GiB)",
        out.display(),
        rows.len(),
        dst as f64 / GIB
    );
    for (kind, count) in &kinds {
        let label = ["VERBATIM", "BF16_IN_F32", "F32", "F16_IN_F32"][usize::from(*kind)];
        println!("   kind {label:<12} {count:4} tensors");
    }
    println!(
        "   {reduced} tensors re-rounded to 16 bits, saving {saved} B ({:.3} GiB)",
        saved as f64 / GIB
    );
    println!(
        "   {wide} tensors widened fp16 scales -> f32, costing {widened} B ({:.3} GiB)",
        widened as f64 / GIB
    );
    println!(
        "   compare with tools/pack_budget.py: the pack's dense+embd engine figure should match this pool"
    );
    Ok(0)
}
