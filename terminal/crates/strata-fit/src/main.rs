mod figures;
mod gpu;
mod label;
mod own_path;
mod vram;

use serde_json::Value;
use strata_helper::python::{float_of, int, text, truthy};
use strata_helper::{Refusal, serve};

const USAGE: &str = "usage: strata-fit --strata-protocol 1 session | <question> <json arguments>";

/// The arguments of one question: the named values the Python function was given.
pub struct Args<'a>(&'a Value);

impl<'a> Args<'a> {
    /// The value of `name`; None when it was not given.
    pub fn get(&self, name: &str) -> Option<&'a Value> {
        self.0.get(name)
    }

    /// `float(name)`.
    pub fn float(&self, name: &str) -> Result<f64, String> {
        float_of(self.get(name), name)
    }

    /// `name` in arithmetic: a number or a bool, anything else refused.
    pub fn number(&self, name: &str) -> Result<f64, String> {
        number(self.get(name), name)
    }

    /// `float(name or 0)`.
    pub fn float_or_zero(&self, name: &str) -> Result<f64, String> {
        or_zero(self.get(name), name)
    }

    /// `int(name)`.
    pub fn int(&self, name: &str) -> Result<i64, String> {
        int(self.get(name), name)
    }

    /// `bool(name)`.
    pub fn truthy(&self, name: &str) -> bool {
        truthy(self.get(name))
    }

    /// `str(name or "")`.
    pub fn text_or_empty(&self, name: &str) -> String {
        text_or_empty(self.get(name))
    }

    /// `name or []`: a list of values.
    pub fn list(&self, name: &str) -> Result<&'a [Value], String> {
        list(self.get(name), name)
    }
}

/// `value` in arithmetic: a number or a bool, anything else refused.
pub fn number(value: Option<&Value>, what: &str) -> Result<f64, String> {
    match value {
        Some(Value::Number(number)) => number
            .as_f64()
            .ok_or_else(|| format!("{what} is not a number")),
        Some(Value::Bool(flag)) => Ok(f64::from(u8::from(*flag))),
        _ => Err(format!("{what} is not a number")),
    }
}

/// `float(value or 0)`.
pub fn or_zero(value: Option<&Value>, what: &str) -> Result<f64, String> {
    if truthy(value) {
        float_of(value, what)
    } else {
        Ok(0.0)
    }
}

/// `str(value or "")`.
pub fn text_or_empty(value: Option<&Value>) -> String {
    match value {
        Some(value) if truthy(Some(value)) => text(value),
        _ => String::new(),
    }
}

/// `value or []`, a list.
pub fn list<'a>(value: Option<&'a Value>, what: &str) -> Result<&'a [Value], String> {
    match value {
        Some(Value::Array(items)) => Ok(items),
        Some(value) if truthy(Some(value)) => Err(format!("{what} is not a list")),
        _ => Ok(&[]),
    }
}

/// `round(value * 10) / 10`: one decimal, ties to even.
pub fn round1(value: f64) -> f64 {
    (value * 10.0).round_ties_even() / 10.0
}

fn main() {
    serve(USAGE, |question, args| {
        let args = Args(args);
        let answer = match question {
            "gpu.pick_vendor" => gpu::pick_vendor_of(&args),
            "gpu.for_vendor" => gpu::for_vendor_of(&args),
            "gpu.strix_q4_stall_note" => gpu::strix_q4_stall_note(&args),
            "gpu.other_vendor_note" => gpu::other_vendor_note_of(&args),
            "gpu.memory_needed" => gpu::memory_needed_of(&args),
            "gpu.fit" => gpu::fit_of(&args),
            "gpu.shares_memory" => gpu::shares_memory_of(&args),
            "gpu.usable_cards" => gpu::usable_cards_of(&args),
            "gpu.own_memory_gb" => gpu::own_memory_gb_of(&args),
            "gpu.options" => gpu::options_of(&args),
            "gpu.recommended_cards" => gpu::recommended_cards(&args),
            "gpu.ssd_streaming_plan" => gpu::ssd_streaming_plan(&args),
            "gpu.unsloth_kv_default" => gpu::unsloth_kv_default_of(&args),
            "gpu.unsloth_kv_resident_default" => gpu::unsloth_kv_resident_default_of(&args),
            "gpu.adaptive_cache_defaults" => gpu::adaptive_cache_defaults_of(&args),
            "gpu.unsloth_tier_plan" => gpu::unsloth_tier_plan(&args),
            "label.files_gb" => label::files_gb(&args),
            "label.card_room_gb" => label::card_room_gb(&args),
            "label.label" => label::label(&args),
            "vram.plan" => vram::plan_of(&args),
            "vram.fit_start" => vram::fit_start(&args),
            "vram.room_mib" => vram::room_mib(&args),
            "vram.engine_stop_reason" => vram::engine_stop_reason(&args),
            "own_path.inputs" => own_path::inputs_of(&args),
            "own_path.from_model_name" => own_path::from_model_name(&args),
            "own_path.recommended" => own_path::recommended(&args),
            "own_path.warning" => own_path::warning(&args),
            _ => return None,
        };
        Some(answer.map_err(|why| Refusal::new(3, why)))
    });
}
