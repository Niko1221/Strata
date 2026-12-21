use std::sync::LazyLock;

use regex::{Regex, RegexBuilder};
use serde_json::{Value, json};
use strata_helper::python::{fixed, float_of, int, parse_int, strip, text, truthy};

use crate::figures::FIGURES;
use crate::{Args, number, text_or_empty};

type Answer = Result<Value, String>;

const MIB_BYTES: f64 = 1_048_576.0;

/// One start as the rule prices it: what `plan` is given, with Python's conversions done.
struct Start {
    model: String,
    vram_gb: Option<f64>,
    ctx: i64,
    kv: Value,
    reserve_mib: i64,
    prefill: Value,
    vendor: String,
    title: Value,
    reserve_fixed: bool,
    prefill_fixed: bool,
    slots: i64,
    kv_resident: Value,
    drafter: Value,
    kv_fixed: bool,
}

impl Start {
    fn name(&self) -> String {
        self.model.to_lowercase().replace('_', "-")
    }

    fn base_mib(&self) -> f64 {
        let figures = &FIGURES.vram;
        let name = self.name();
        figures
            .base_mib
            .iter()
            .find(|base| name.contains(&base.model))
            .map_or(figures.base_generic_mib, |base| base.mib)
    }

    fn slotted_base_mib(&self) -> Option<f64> {
        let figures = &FIGURES.vram;
        let name = self.name();
        let delta = self
            .drafter
            .as_str()
            .and_then(|drafter| figures.drafter_delta_mib.get(drafter))
            .copied()
            .unwrap_or(0.0);
        figures
            .base_slotted_mib
            .iter()
            .find(|base| base.vendor == self.vendor && name.contains(&base.model))
            .map(|base| base.mib + delta)
    }

    fn single_measured(&self) -> bool {
        FIGURES.vram.single_measured_vendors.contains(&self.vendor)
    }

    fn measured(&self) -> bool {
        self.slotted_base_mib().is_some() && (self.slots >= 2 || self.single_measured())
    }

    fn slack_mib(
        &self,
        reserve_mib: i64,
        prefill: &Value,
        kv_resident: &Value,
    ) -> Result<f64, String> {
        let figures = &FIGURES.vram;
        let gap = figures
            .gap_mib
            .get(&self.vendor)
            .copied()
            .unwrap_or(figures.gap_other_mib);
        let mut base = self.base_mib();
        let mut extra = 0.0;
        let mut main = session_mib(self.ctx, &self.kv, &Value::Null)?;
        if self.measured() {
            base = self.slotted_base_mib().unwrap_or(base);
            main = session_mib(self.ctx, &self.kv, kv_resident)?;
            if self.slots >= 2 {
                extra = self.slots.min(figures.slots_max) as f64 * main;
            }
        }
        let card = self.vram_gb.unwrap_or_default() * 1024.0;
        Ok(room(
            card,
            gap,
            base,
            main,
            extra,
            reserve_mib.max(0) as f64,
            prompt_mib(prefill),
        ))
    }

    fn needed_mib(&self) -> f64 {
        let figures = &FIGURES.vram;
        if !self.measured() {
            return figures.min_slots * figures.slot_mib + figures.margin_mib;
        }
        let working = &figures.working_cache;
        if self.slots >= 2 && working.vendors.contains(&self.vendor) {
            return working.slots * working.blob_mib + figures.margin_mib;
        }
        figures.slot_run_min * figures.slot_slotted_mib + figures.margin_mib
    }
}

/// What the card leaves for the expert cache once everything else has its share.
fn room(card: f64, gap: f64, base: f64, main: f64, extra: f64, reserve: f64, prompt: f64) -> f64 {
    card - gap - base - main - extra - FIGURES.vram.head_mib - reserve - prompt
}

/// The prompt buffers at the chunk `prefill` comes to.
fn prompt_mib(prefill: &Value) -> f64 {
    let figures = &FIGURES.vram;
    figures.prompt_base_mib + figures.prompt_per_token_mib * chunk_of(prefill) as f64
}

/// The prompt chunk in tokens: a number as given; `auto`, `auto:N` or anything else is what auto came to on the 8 GB card.
fn chunk_of(prefill: &Value) -> i64 {
    parse_int(&text(prefill)).map_or(FIGURES.vram.auto_chunk, |chunk| chunk.max(1))
}

/// A session's VRAM; with KV streaming the pool holds the window's cells, and what scales with the whole context stays.
fn session_mib(ctx: i64, kv: &Value, kv_resident: &Value) -> Result<f64, String> {
    let figures = &FIGURES.vram;
    let per_cell = i128::from(figures.attention_layers)
        * i128::from(
            kv.as_str()
                .and_then(|kv| figures.kv_bytes.get(kv))
                .copied()
                .unwrap_or(1056),
        );
    let cache =
        |cells: i64| (i128::from(cells) * per_cell) as f64 * figures.kv_measured_factor / MIB_BYTES;
    if truthy(Some(kv_resident)) {
        let window = number(Some(kv_resident), "kv_resident")?;
        if 0.0 < window && window < ctx as f64 {
            let cells = int(Some(kv_resident), "kv_resident")?.max(figures.kv_resident_min);
            if cells < ctx {
                let streamed =
                    (i128::from(ctx) * i128::from(figures.stream_extra_bytes)) as f64 / MIB_BYTES;
                return Ok(figures.session_fixed_mib + cache(cells) + streamed);
            }
        }
    }
    Ok(figures.session_fixed_mib + cache(ctx))
}

/// The start that runs on this card, as close to the one asked for as possible; the same values back when that one fits.
fn plan(start: &Start) -> Answer {
    let figures = &FIGURES.vram;
    let mut kept = json!({
        "ctx": start.ctx, "reserve_mib": start.reserve_mib, "prefill": null, "changed": false, "fits": true, "slack_mib": 0.0,
        "line": "", "changes": [], "kv_resident": null, "slots": start.slots,
    });
    let Some(vram_gb) = start.vram_gb.filter(|gb| *gb >= figures.min_card_gb) else {
        return Ok(kept);
    };
    if (start.slots != 0 || start.single_measured()) && !start.measured() {
        return Ok(kept);
    }
    let need = start.needed_mib();
    let slack = start.slack_mib(start.reserve_mib, &start.prefill, &start.kv_resident)?;
    kept["slack_mib"] = json!(slack);
    if slack >= need {
        return Ok(kept);
    }
    let knobs = figures
        .knobs
        .get(&start.vendor)
        .or_else(|| figures.knobs.get("other"))
        .map_or(&[][..], Vec::as_slice);
    let first_window = if truthy(Some(&start.kv_resident)) {
        int(Some(&start.kv_resident), "kv_resident")?
    } else {
        0
    };
    let (mut window, mut chunk, mut reserve) =
        (first_window, start.prefill.clone(), start.reserve_mib);
    let now =
        |window: i64, chunk: &Value, reserve: i64| start.slack_mib(reserve, chunk, &json!(window));
    for knob in knobs {
        let steps: Vec<i64> = match knob.as_str() {
            "kv_resident" => {
                let current = if window != 0 { window } else { start.ctx };
                let steps: Vec<i64> = figures
                    .kv_resident_steps
                    .iter()
                    .copied()
                    .filter(|step| *step < current && *step < start.ctx)
                    .collect();
                if start.kv_fixed || steps.is_empty() || !start.measured() {
                    continue;
                }
                steps
            }
            "chunk" if start.prefill_fixed => Vec::new(),
            "chunk" => {
                let current = chunk_of(&chunk);
                figures
                    .chunk_steps
                    .iter()
                    .copied()
                    .filter(|step| *step < current)
                    .collect()
            }
            _ if start.reserve_fixed || reserve <= figures.reserve_floor_mib => Vec::new(),
            _ => vec![figures.reserve_floor_mib],
        };
        for step in steps {
            match knob.as_str() {
                "kv_resident" => window = step,
                "chunk" => chunk = json!(step),
                _ => reserve = step,
            }
            if now(window, &chunk, reserve)? >= need {
                break;
            }
        }
        if now(window, &chunk, reserve)? >= need {
            break;
        }
    }
    let slack = now(window, &chunk, reserve)?;
    let mut changes = Vec::new();
    let window_moved = window != first_window;
    if window_moved {
        changes.push(format!(
            "KV window {window} tokens in VRAM, the rest read from RAM"
        ));
    }
    let chunk_moved = text(&chunk) != text(&start.prefill);
    if chunk_moved {
        changes.push(format!("prompts read in chunks of {}", text(&chunk)));
    }
    if reserve != start.reserve_mib {
        changes.push(format!("memory kept free for other programs {reserve} MiB"));
    }
    let fits = slack >= need;
    let line = if changes.is_empty() && fits {
        String::new()
    } else {
        let name = if truthy(Some(&start.title)) {
            text(&start.title)
        } else {
            "This model".to_owned()
        };
        let said = if changes.is_empty() {
            String::new()
        } else {
            format!(" ({})", changes.join(", "))
        };
        format!(
            "{name} on this {} GB card: {}{said}",
            fixed(vram_gb, 0),
            figures.note_slow
        )
    };
    Ok(json!({
        "ctx": start.ctx, "reserve_mib": reserve, "prefill": chunk_moved.then(|| text(&chunk)), "changed": !changes.is_empty(),
        "fits": fits, "slack_mib": slack, "line": line, "changes": changes, "kv_resident": window_moved.then_some(window),
        "slots": start.slots,
    }))
}

/// `plan` with the arguments the Python function takes.
pub fn plan_of(args: &Args) -> Answer {
    let given = |name: &str, default: Value| args.get(name).cloned().unwrap_or(default);
    let slots = if truthy(args.get("slots")) {
        args.int("slots")?
    } else {
        0
    };
    let vram_gb = args.get("vram_gb");
    plan(&Start {
        model: text_or_empty(args.get("model")),
        vram_gb: if truthy(vram_gb) {
            Some(number(vram_gb, "vram_gb")?)
        } else {
            None
        },
        ctx: args.int("ctx")?,
        kv: given("kv", json!("int8")),
        reserve_mib: int(Some(&given("reserve_mib", json!(300))), "reserve_mib")?,
        prefill: given("prefill", json!("auto")),
        vendor: text_or_empty(Some(&given("vendor", json!("intel")))).to_lowercase(),
        title: given("title", json!("")),
        reserve_fixed: args.truthy("reserve_fixed"),
        prefill_fixed: args.truthy("prefill_fixed"),
        slots: if slots >= 2 { slots } else { 0 },
        kv_resident: given("kv_resident", json!(0)),
        drafter: given("drafter", json!("mtp")),
        kv_fixed: args.truthy("kv_fixed"),
    })
}

/// The values of a list of arguments, or of what Python iterates in `value or []`.
fn items(value: Option<&Value>, what: &str) -> Result<Vec<Value>, String> {
    match value {
        Some(Value::Array(items)) => Ok(items.clone()),
        Some(Value::String(text)) => Ok(text.chars().map(|c| json!(c.to_string())).collect()),
        Some(Value::Object(fields)) => Ok(fields.keys().map(|key| json!(key)).collect()),
        Some(value) if truthy(Some(value)) => Err(format!("{what} is not a list")),
        _ => Ok(Vec::new()),
    }
}

/// The value after `name` in engine arguments, when there is one.
fn flag<'a>(engine: &'a [Value], name: &str) -> Option<&'a Value> {
    let at = engine.iter().position(|arg| arg.as_str() == Some(name))?;
    engine.get(at + 1)
}

/// `int(value)` when `str(value)` is all digits, as the start's flags are read.
fn digits(value: Option<&Value>) -> Result<Option<i64>, String> {
    let Some(value) = value.filter(|value| truthy(Some(value))) else {
        return Ok(None);
    };
    let spelled = text(value);
    if spelled.is_empty() || !spelled.bytes().all(|byte| byte.is_ascii_digit()) {
        return Ok(None);
    }
    int(Some(value), &spelled).map(Some)
}

/// Which drafter a start loads, from its engine arguments.
fn drafter_of(engine: &[Value]) -> &'static str {
    let spelled: Vec<String> = engine.iter().map(text).collect();
    let head = &spelled[..spelled.len().saturating_sub(1)];
    let value = |name: &str| {
        head.iter()
            .position(|arg| arg == name)
            .map(|at| spelled[at + 1].as_str())
    };
    if value("--draft") == Some("dflash2") {
        return if value("--draft-fallback") == Some("none") {
            "dflash2"
        } else {
            "dflash2+mtp"
        };
    }
    if head.iter().any(|arg| arg == "--mtp") {
        "mtp"
    } else {
        "none"
    }
}

/// The engine arguments of one start, moved off the GPU where the card is short: the new arguments (null when they stay) and the note.
pub fn fit_start(args: &Args) -> Answer {
    let figures = &FIGURES.vram;
    let cfg = args.get("cfg").unwrap_or(&Value::Null);
    let engine = items(args.get("args"), "args")?;
    let unchanged = |note: String| -> Answer { Ok(json!({"args": null, "note": note})) };
    let mut slots = cfg
        .get("parallel")
        .and_then(Value::as_i64)
        .filter(|slots| *slots >= 2)
        .unwrap_or(0);
    let vram_mib = args.get("vram_mib");
    let backend = args.get("backend").unwrap_or(&Value::Null);
    if !truthy(vram_mib) || backend.is_null() || matches!(backend.as_str(), Some("" | "metal")) {
        return unchanged(String::new());
    }
    let has = |name: &str| engine.iter().any(|arg| arg.as_str() == Some(name));
    if truthy(cfg.get("layer_split")) || has("--layer-split") {
        return unchanged(String::new());
    }
    let kv_resident = digits(flag(&engine, "--kv-resident"))?.unwrap_or(0);
    let ctx = digits(flag(&engine, "--max-context"))?.unwrap_or(figures.default_context);
    let reserve =
        digits(flag(&engine, "--vram-reserve-mib"))?.unwrap_or(figures.default_reserve_mib);
    let user: Vec<String> = items(cfg.get("user_args"), "user_args")?
        .iter()
        .map(text)
        .collect();
    let chosen = |name: &str| user.iter().any(|arg| arg == name);
    let model = [cfg.get("model_name"), flag(&engine, "--native")]
        .into_iter()
        .find(|value| truthy(*value))
        .flatten()
        .map_or_else(String::new, text);
    let vendor = match text(backend).as_str() {
        "sycl" => "intel",
        "cuda" => "cuda",
        "hip" => "hip",
        _ => "other",
    }
    .to_owned();
    if slots == 0 && (has("--batch") || has("--slots")) {
        let asked = [flag(&engine, "--batch"), flag(&engine, "--slots")]
            .into_iter()
            .find(|value| truthy(*value))
            .flatten()
            .cloned()
            .unwrap_or_else(|| json!("0"));
        slots = digits(Some(&asked))?
            .filter(|slots| *slots >= 2)
            .unwrap_or(0);
    }
    let prefill = flag(&engine, "--prefill")
        .filter(|value| truthy(Some(value)))
        .cloned()
        .unwrap_or_else(|| json!("auto"));
    let start = Start {
        model,
        vram_gb: Some(float_of(vram_mib, "vram_mib")? / 1024.0),
        ctx,
        kv: flag(&engine, "--kv")
            .filter(|value| truthy(Some(value)))
            .cloned()
            .unwrap_or_else(|| json!("int8")),
        reserve_mib: reserve,
        prefill: prefill.clone(),
        title: json!(text(
            cfg.get("model_name")
                .filter(|value| truthy(Some(value)))
                .unwrap_or(&json!("This model"))
        )),
        reserve_fixed: figures.single_measured_vendors.contains(&vendor)
            || chosen("--vram-reserve-mib"),
        prefill_fixed: !text(&prefill).starts_with("auto"),
        slots,
        kv_resident: json!(kv_resident),
        drafter: json!(drafter_of(&engine)),
        kv_fixed: chosen("--kv-resident"),
        vendor,
    };
    let fitted = plan(&start)?;
    let note = fitted["line"].as_str().unwrap_or_default().to_owned();
    if fitted["changed"] != json!(true) {
        return unchanged(note);
    }
    let mut out = engine;
    if let Some(window) = fitted["kv_resident"].as_i64()
        && !replace(&mut out, "--kv-resident", window.to_string())?
    {
        out.extend([json!("--kv-resident"), json!(window.to_string())]);
    }
    if let Some(chunk) = fitted["prefill"].as_str() {
        replace(&mut out, "--prefill", chunk.to_owned())?;
    }
    let reserved = fitted["reserve_mib"].as_i64().unwrap_or(reserve);
    if reserved != reserve
        && !start.single_measured()
        && !replace(&mut out, "--vram-reserve-mib", reserved.to_string())?
    {
        out.extend([json!("--vram-reserve-mib"), json!(reserved.to_string())]);
    }
    Ok(json!({"args": out, "note": note}))
}

/// Puts `value` after `name` in engine arguments; false when `name` is not there.
fn replace(out: &mut [Value], name: &str, value: String) -> Result<bool, String> {
    let Some(at) = out.iter().position(|arg| arg.as_str() == Some(name)) else {
        return Ok(false);
    };
    let slot = out
        .get_mut(at + 1)
        .ok_or_else(|| format!("{name} is the last argument"))?;
    *slot = json!(value);
    Ok(true)
}

/// The free MiB of a card of `card_mib` before the expert cache, for a start priced like an unmeasured one with `base_mib` of its own.
pub fn room_mib(args: &Args) -> Answer {
    let figures = &FIGURES.vram;
    let ctx = args.int("ctx")?;
    let kv = args.get("kv").cloned().unwrap_or(json!("int8"));
    let main = session_mib(ctx, &kv, &Value::Null)?;
    Ok(json!(room(
        args.float("card_mib")?,
        figures.gap_other_mib,
        args.number("base_mib")?,
        main,
        0.0,
        args.int("reserve_mib")? as f64,
        prompt_mib(args.get("prefill").unwrap_or(&Value::Null)),
    )))
}

/// The engine's own lines that say a card ran out of memory, and those that only report what the walk did.
struct Stops {
    stops: Vec<Regex>,
    line: Regex,
    not_a_stop: Regex,
}

static STOPS: LazyLock<Stops> = LazyLock::new(|| {
    let figures = &FIGURES.vram;
    let compiled = |pattern: &str| {
        RegexBuilder::new(pattern)
            .case_insensitive(true)
            .build()
            .expect("data/fit.json holds valid patterns")
    };
    Stops {
        stops: figures
            .stop_patterns
            .iter()
            .map(|pattern| compiled(pattern))
            .collect(),
        line: compiled(&figures.engine_line),
        not_a_stop: compiled(&figures.not_a_stop),
    }
});

/// The engine's own last line saying a card was out of memory, without its prefix; null when the start stopped for another reason.
pub fn engine_stop_reason(args: &Args) -> Answer {
    let lines = items(args.get("lines"), "lines")?;
    let stops = &*STOPS;
    let reason = lines.iter().rev().find_map(|line| {
        let spelled = text(line);
        let raw = strip(&spelled);
        let stopped = stops.line.is_match(raw)
            && !stops.not_a_stop.is_match(raw)
            && stops.stops.iter().any(|stop| stop.is_match(raw));
        stopped.then(|| strip(&stops.line.replacen(raw, 1, "")).to_owned())
    });
    Ok(json!(reason))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{Start, chunk_of, drafter_of, session_mib};
    use crate::Args;
    use crate::figures::FIGURES;

    const FLASH_NEXT: &str = "qwen3.8-flash-next-iq3_xxs";

    fn start(
        model: &str,
        vram_gb: f64,
        ctx: i64,
        vendor: &str,
        slots: i64,
        kv_resident: i64,
        drafter: &str,
    ) -> Start {
        Start {
            model: model.to_owned(),
            vram_gb: Some(vram_gb),
            ctx,
            kv: json!("int8"),
            reserve_mib: 300,
            prefill: json!("auto"),
            vendor: vendor.to_owned(),
            title: json!(""),
            reserve_fixed: false,
            prefill_fixed: false,
            slots,
            kv_resident: json!(kv_resident),
            drafter: json!(drafter),
            kv_fixed: false,
        }
    }

    fn slack(start: &Start, reserve: i64, prefill: Value) -> f64 {
        start
            .slack_mib(reserve, &prefill, &start.kv_resident)
            .unwrap()
    }

    fn session(ctx: i64, kv_resident: i64) -> f64 {
        session_mib(ctx, &json!("int8"), &json!(kv_resident)).unwrap()
    }

    fn near(value: f64, want: f64, delta: f64) {
        assert!(
            (value - want).abs() <= delta,
            "{value} is not {want} +- {delta}"
        );
    }

    #[test]
    fn the_session_matches_the_engines_three_numbers() {
        for (ctx, mib) in [(8192, 234.0), (16384, 347.0), (32768, 573.0)] {
            near(session(ctx, 0), mib, 8.0);
        }
    }

    #[test]
    fn the_a750_starts_are_priced_as_the_engine_found_them() {
        let gyro = |ctx| start("Gyro-M", 8.0, ctx, "intel", 0, 0, "mtp");
        near(slack(&gyro(32768), 300, json!("auto")), -747.0, 40.0);
        near(slack(&gyro(16384), 300, json!("auto")), -497.0, 40.0);
        near(slack(&gyro(8192), 100, json!("auto")), -171.0, 40.0);
        let slot = FIGURES.vram.slot_mib;
        near(slack(&gyro(8192), 100, json!(1024)), 412.0 * slot, 60.0);
        near(slack(&gyro(32768), 100, json!(1024)), 107.0 * slot, 60.0);
        near(slack(&gyro(8192), 100, json!(512)), 683.0 * slot, 60.0);
        near(slack(&gyro(8192), 100, json!(256)), 820.0 * slot, 60.0);
        let small = start("Gyro-S", 8.0, 32768, "intel", 0, 0, "mtp");
        assert!(slack(&small, 300, json!("auto")) >= small.needed_mib());
    }

    #[test]
    fn kv_streaming_caps_what_a_session_keeps_in_vram() {
        near(session(131072, 0), 1929.0, 15.0);
        near(session(131072, 32768), 748.0, 15.0);
        assert_eq!(session(8192, 32768), session(8192, 0));
        near(
            session(131072, 4096),
            session(131072, FIGURES.vram.kv_resident_min),
            0.01,
        );
    }

    #[test]
    fn request_slots_are_sessions_and_the_engines_minimum_is_the_threshold() {
        let one = start(FLASH_NEXT, 8.0, 8192, "intel", 0, 0, "mtp");
        let figures = &FIGURES.vram;
        assert_eq!(
            one.needed_mib(),
            figures.min_slots * figures.slot_mib + figures.margin_mib
        );
        let two = start(FLASH_NEXT, 8.0, 8192, "intel", 2, 0, "mtp");
        near(
            two.needed_mib(),
            figures.slot_run_min * figures.slot_slotted_mib + figures.margin_mib,
            0.01,
        );
        assert!(slack(&two, 1024, json!("auto")) < 0.0);
        let streamed = start(FLASH_NEXT, 12.0, 131072, "intel", 2, 32768, "mtp");
        assert!(slack(&streamed, 700, json!("auto")) > 2000.0);
        let whole = start(FLASH_NEXT, 12.0, 131072, "intel", 2, 0, "mtp");
        assert!(slack(&whole, 700, json!("auto")) < 0.0);
    }

    #[test]
    fn the_cuda_base_reproduces_the_engines_cache_room() {
        let card = |free: f64| (free + FIGURES.vram.gap_other_mib) / 1024.0;
        let model = "qwen3.8-flash-next-iq3_s";
        let at = |free, slots| {
            slack(
                &start(model, card(free), 131072, "cuda", slots, 32768, "mtp"),
                700,
                json!("auto"),
            )
        };
        near(at(12000.0, 2), 3615.0 - 700.0 - 218.0 - 256.0, 60.0);
        near(at(12000.0, 4), 2120.0 - 700.0 - 218.0 - 256.0, 60.0);
        near(
            at(7800.0, 2),
            850.0 - 835.0 - 598.0 - 700.0 - 218.0 - 256.0,
            60.0,
        );
        let eight = |window, drafter| {
            let alone = start(model, card(7942.0), 131072, "cuda", 0, window, drafter);
            slack(&alone, 700, json!("auto")) - alone.needed_mib()
        };
        assert!(eight(32768, "dflash2") < 0.0);
        assert!(eight(20480, "dflash2") >= 0.0);
        assert!(eight(32768, "mtp") < 0.0);
    }

    #[test]
    fn the_hip_base_is_its_own_measurement() {
        let base = |vendor| {
            start("qwen3.8-flash-next-iq3_s", 8.0, 8192, vendor, 2, 0, "mtp")
                .slotted_base_mib()
                .unwrap()
        };
        near(base("cuda") - base("hip"), 1090.0, 200.0);
    }

    #[test]
    fn the_apps_reserve_leaves_a_12_gib_card_a_cache_at_256k() {
        for vendor in ["cuda", "hip"] {
            let card = |gb| {
                let mut wide = start("Qwen3.8-Flash-Next-IQ3_S", gb, 262144, vendor, 0, 0, "mtp");
                wide.kv = json!("q4_0");
                wide
            };
            let twelve = card(12.0);
            assert!(
                slack(&twelve, 1536, json!("auto")) > twelve.needed_mib() + 1000.0,
                "{vendor}"
            );
            for (gb, old) in [(12.0, 2457), (15.9, 3256)] {
                let wide = card(gb);
                near(
                    slack(&wide, 1536, json!("auto")) - slack(&wide, old, json!("auto")),
                    (old - 1536) as f64,
                    1.0,
                );
            }
        }
        let cuda = {
            let mut wide = start(
                "Qwen3.8-Flash-Next-IQ3_S",
                12.0,
                262144,
                "cuda",
                0,
                0,
                "mtp",
            );
            wide.kv = json!("q4_0");
            wide
        };
        assert!(slack(&cuda, 3256, json!("auto")) - cuda.needed_mib() < 100.0);
    }

    #[test]
    fn the_chunk_is_a_number_or_what_auto_came_to() {
        assert_eq!(chunk_of(&json!("512")), 512);
        assert_eq!(chunk_of(&json!(" 1_024 ")), 1024);
        assert_eq!(chunk_of(&json!(0)), 1);
        for auto in [
            json!("auto"),
            json!("auto:32768"),
            json!(512.0),
            Value::Null,
        ] {
            assert_eq!(chunk_of(&auto), FIGURES.vram.auto_chunk);
        }
    }

    #[test]
    fn the_drafter_is_read_from_the_arguments() {
        let args = |list: &[&str]| list.iter().map(|arg| json!(arg)).collect::<Vec<Value>>();
        let base = ["--native", "/m/q.gguf"];
        let with = |more: &[&str]| args(&[&base[..], more].concat());
        assert_eq!(
            drafter_of(&with(&[
                "--draft",
                "dflash2",
                "--draft-model",
                "/p",
                "--draft-fallback",
                "none"
            ])),
            "dflash2"
        );
        assert_eq!(
            drafter_of(&with(&[
                "--mtp",
                "/m",
                "--draft",
                "dflash2",
                "--draft-model",
                "/p"
            ])),
            "dflash2+mtp"
        );
        assert_eq!(drafter_of(&with(&["--mtp", "/m/rt", "--spec", "4"])), "mtp");
        assert_eq!(drafter_of(&with(&["--mtp"])), "none");
        assert_eq!(drafter_of(&args(&base)), "none");
    }

    #[test]
    fn the_last_line_that_says_out_of_memory_is_the_reason() {
        let ask =
            |lines: Value| super::engine_stop_reason(&Args(&json!({ "lines": lines }))).unwrap();
        let lines = json!([
            "strata generate: expert cache: no room for 12 slots",
            "  [strata] strata serve: layer split, CUDA1 expert cache: no room  ",
            "strata generate: short of GPU memory: trying a smaller window",
            "ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device",
        ]);
        assert_eq!(
            ask(lines),
            json!("layer split, CUDA1 expert cache: no room")
        );
        assert_eq!(
            ask(json!(["strata generate: something else is wrong"])),
            Value::Null
        );
        assert_eq!(ask(Value::Null), Value::Null);
    }
}
