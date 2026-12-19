use std::cmp::Ordering;

use serde_json::{Map, Value, json};
use strata_helper::json::general;
use strata_helper::python::{
    fixed, float_of, int, max, min, repr, round, round_even, sum, text, title, truthy,
};

use crate::figures::FIGURES;
use crate::{Args, number, or_zero, round1, text_or_empty};

type Answer = Result<Value, String>;

/// `float(card.get(key) or 0)`.
fn card_gb(card: &Value, key: &str) -> Result<f64, String> {
    or_zero(card.get(key), key)
}

/// The make a card names, in lower case.
fn vendor(card: &Value) -> Option<String> {
    let named = card.get("vendor");
    truthy(named).then(|| named.map(text).unwrap_or_default().to_lowercase())
}

/// The name a make is shown by, or `fallback`.
fn vendor_name(vendor: &str, fallback: impl FnOnce() -> String) -> String {
    FIGURES
        .gpu
        .vendor_name
        .get(vendor)
        .cloned()
        .unwrap_or_else(fallback)
}

/// The make of card an engine backend drives.
fn vendor_of_backend(backend: Option<&Value>) -> Option<String> {
    FIGURES
        .gpu
        .backend_vendor
        .get(&text_or_empty(backend).to_lowercase())
        .cloned()
}

/// A card with `key` set to `value` (its other fields kept, in their order).
fn with(card: &Value, key: &str, value: Value) -> Value {
    let mut fields = card.as_object().cloned().unwrap_or_default();
    fields.insert(key.to_owned(), value);
    Value::Object(fields)
}

fn optional(value: Option<String>) -> Value {
    value.map_or(Value::Null, Value::String)
}

/// The make of card the engine drives: the backend's, else the only make among the cards that count; with more than one, NVIDIA, else the
/// make of the card with the most memory.
fn pick_vendor(cards: &[Value], backend: Option<&Value>) -> Result<Option<String>, String> {
    if let Some(named) = vendor_of_backend(backend) {
        return Ok(Some(named));
    }
    let (keep, _) = usable_cards(cards)?;
    let mut makes: Vec<String> = Vec::new();
    for card in &keep {
        if let Some(make) = vendor(card)
            && !makes.contains(&make)
        {
            makes.push(make);
        }
    }
    Ok(match makes.len() {
        0 | 1 => makes.pop(),
        _ if makes.iter().any(|make| make == "nvidia") => Some("nvidia".to_owned()),
        _ => keep.first().and_then(vendor),
    })
}

pub fn pick_vendor_of(args: &Args) -> Answer {
    pick_vendor(args.list("cards")?, args.get("backend")).map(optional)
}

/// The cards the engine of `vendor` can drive (a card that names no make among them), and the cards of other makes.
fn for_vendor(cards: &[Value], vendor_of: Option<&str>) -> (Vec<Value>, Vec<Value>) {
    let Some(wanted) = vendor_of.filter(|wanted| !wanted.is_empty()) else {
        return (cards.to_vec(), Vec::new());
    };
    cards
        .iter()
        .cloned()
        .partition(|card| vendor(card).is_none_or(|make| make == wanted))
}

pub fn for_vendor_of(args: &Args) -> Answer {
    let wanted = args.text_or_empty("vendor");
    let (mine, others) = for_vendor(args.list("cards")?, Some(&wanted));
    Ok(json!([mine, others]))
}

fn short_name(card: &Value, make: &str) -> String {
    let named = card.get("name");
    let mut name = if truthy(named) {
        named.map(text).unwrap_or_default()
    } else {
        "graphics card".to_owned()
    };
    for junk in [
        "NVIDIA GeForce ",
        "NVIDIA ",
        "AMD Radeon ",
        "AMD ",
        "Intel ",
    ] {
        if let Some(rest) = name.strip_prefix(junk) {
            name = rest.to_owned();
            break;
        }
    }
    format!("{} {name}", vendor_name(make, || title(make)))
        .trim()
        .to_owned()
}

fn joined(card: &Value, keys: &[&str]) -> String {
    keys.iter()
        .map(|key| text_or_empty(card.get(key)))
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// A Ryzen AI Max (Strix Halo, gfx1151, Radeon 8060S / 8050S / 8040S).
fn is_strix_halo_card(card: &Value) -> bool {
    if !card.is_object() {
        return false;
    }
    let named = joined(card, &["name", "arch", "gfx"]);
    named.contains("gfx1151")
        || named.contains("strix halo")
        || ["8060s", "8050s", "8040s"]
            .iter()
            .any(|chip| named.contains(chip))
}

/// The warning for UD-Q4_K_XL on a Strix Halo, or null.
pub fn strix_q4_stall_note(args: &Args) -> Answer {
    let figures = &FIGURES.gpu;
    if args.text_or_empty("model").to_lowercase() != figures.strix_q4_model.to_lowercase() {
        return Ok(Value::Null);
    }
    Ok(if args.list("cards")?.iter().any(is_strix_halo_card) {
        Value::String(figures.strix_q4_note.clone())
    } else {
        Value::Null
    })
}

/// One line when a card of another make than the engine's is bigger than the best card the engine can use (Intel Arc cards beside another
/// make: always said), else None.
fn other_vendor_note(cards: &[Value], vendor_of: Option<&str>) -> Result<Option<String>, String> {
    let Some(engine) = vendor_of.filter(|engine| !engine.is_empty()) else {
        return Ok(None);
    };
    let (mine, others) = for_vendor(&usable_cards(cards)?.0, Some(engine));
    let others: Vec<Value> = others
        .into_iter()
        .filter(|card| vendor(card).is_some() && !shares_memory(card))
        .collect();
    if others.is_empty() {
        return Ok(None);
    }
    let engine_name = vendor_name(engine, || engine.to_owned());
    let intel: Vec<&Value> = others
        .iter()
        .filter(|card| vendor(card).as_deref() == Some("intel"))
        .collect();
    if !intel.is_empty() {
        let total = sum(intel
            .iter()
            .map(|card| card_gb(card, "vram_gb"))
            .collect::<Result<Vec<_>, _>>()?);
        let cards = if intel.len() > 1 {
            format!(
                "{} Intel Arc cards ({} GB together)",
                intel.len(),
                fixed(total, 0)
            )
        } else {
            format!(
                "an {} ({} GB)",
                short_name(intel[0], "intel"),
                fixed(total, 0)
            )
        };
        return Ok(Some(format!(
            "This computer also has {cards}. Strata uses the {engine_name} card; to use the Intel card{} instead, add --backend intel (it is \
             remembered; --backend auto goes back).",
            if intel.len() > 1 { "s" } else { "" }
        )));
    }
    if engine == "intel" {
        let mut names: Vec<String> = others
            .iter()
            .map(|card| short_name(card, &vendor(card).unwrap_or_default()))
            .collect();
        names.sort();
        names.dedup();
        return Ok(Some(format!(
            "This computer also has {}. Strata uses the Intel cards; --backend auto goes back to the PC's own choice (NVIDIA first).",
            names.join(", ")
        )));
    }
    let mut best = &others[0];
    let mut best_gb = card_gb(best, "vram_gb")?;
    for card in &others[1..] {
        let gb = card_gb(card, "vram_gb")?;
        if gb > best_gb {
            (best, best_gb) = (card, gb);
        }
    }
    let mut mine_best: Option<f64> = None;
    for card in &mine {
        let gb = card_gb(card, "vram_gb")?;
        mine_best = Some(mine_best.map_or(gb, |seen| max(seen, gb)));
    }
    if best_gb <= mine_best.unwrap_or(0.0) {
        return Ok(None);
    }
    let other = vendor(best).unwrap_or_default();
    Ok(Some(format!(
        "This computer also has an {} ({} GB). The {} build of Strata can use it — it fits bigger models.",
        short_name(best, &other),
        fixed(best_gb, 0),
        vendor_name(&other, || title(&other))
    )))
}

pub fn other_vendor_note_of(args: &Args) -> Answer {
    let engine = args
        .get("vendor")
        .filter(|value| truthy(Some(value)))
        .map(text);
    other_vendor_note(args.list("cards")?, engine.as_deref()).map(optional)
}

/// RAM + VRAM a model asks for (native-fit.ts memoryNeeded).
fn memory_needed(variant: &Value) -> Result<f64, String> {
    let is_number = |key: &str| matches!(variant.get(key), Some(Value::Number(_) | Value::Bool(_)));
    if is_number("memory_gb") {
        return float_of(variant.get("memory_gb"), "memory_gb");
    }
    if truthy(variant.get("mem_total")) && is_number("ram_needed_gb") {
        return float_of(variant.get("ram_needed_gb"), "ram_needed_gb");
    }
    let experts = variant
        .get("experts_gb")
        .filter(|value| truthy(Some(value)))
        .or(variant.get("ram_needed_gb"));
    Ok(round1(
        or_zero(experts, "experts_gb")? + FIGURES.gpu.dense_extra_gb,
    ))
}

pub fn memory_needed_of(args: &Args) -> Answer {
    Ok(json!(memory_needed(
        args.get("variant").unwrap_or(&Value::Null)
    )?))
}

/// Where the weights go: native-fit.ts `fitOn` for a given memory need.
struct Fit {
    vram_use_gb: f64,
    ram_use_gb: f64,
    spill_gb: f64,
    spare_ram_gb: f64,
    known: bool,
}

fn fit(memory_gb: Option<&Value>, ram_gb: Option<&Value>, vram_gb: f64) -> Result<Fit, String> {
    let figures = &FIGURES.gpu;
    if !truthy(ram_gb) || number(ram_gb, "ram_gb")? <= 0.0 {
        return Ok(Fit {
            vram_use_gb: 0.0,
            ram_use_gb: 0.0,
            spill_gb: 0.0,
            spare_ram_gb: 0.0,
            known: false,
        });
    }
    let experts = max(
        0.0,
        number(memory_gb, "memory_gb")? - figures.dense_extra_gb,
    );
    let on_gpu = max(0.0, min(experts, vram_gb - figures.dense_gb));
    let ram_room = max(0.0, float_of(ram_gb, "ram_gb")? - figures.system_room_gb);
    let spill = max(0.0, experts - on_gpu - ram_room);
    let in_ram = max(0.0, experts - on_gpu - spill);
    Ok(Fit {
        vram_use_gb: round1(if vram_gb > 0.0 {
            min(vram_gb, figures.dense_gb + on_gpu)
        } else {
            0.0
        }),
        ram_use_gb: round1(
            in_ram
                + if vram_gb <= 0.0 {
                    figures.dense_extra_gb
                } else {
                    0.0
                },
        ),
        spill_gb: round1(spill),
        spare_ram_gb: round1(max(0.0, ram_room - in_ram)),
        known: true,
    })
}

pub fn fit_of(args: &Args) -> Answer {
    let found = fit(
        args.get("memory_gb"),
        args.get("ram_gb"),
        args.float_or_zero("vram_gb")?,
    )?;
    Ok(json!({
        "vram_use_gb": found.vram_use_gb,
        "ram_use_gb": found.ram_use_gb,
        "spill_gb": found.spill_gb,
        "spare_ram_gb": found.spare_ram_gb,
        "known": found.known,
    }))
}

fn verdict(found: &Fit) -> &'static str {
    if !found.known {
        "unknown"
    } else if found.spill_gb >= 1.0 {
        "spills"
    } else if found.spare_ram_gb >= FIGURES.gpu.fits_spare_ram_gb || found.ram_use_gb <= 0.0 {
        "fits"
    } else {
        "tight"
    }
}

/// An integrated chip or a unified-memory chip (Apple, Strix Halo): its memory is the system RAM.
fn shares_memory(card: &Value) -> bool {
    ["integrated", "uma", "unified_memory", "unified_gb"]
        .iter()
        .any(|key| truthy(card.get(key)))
        || card.get("vendor").map_or_else(|| "None".to_owned(), text) == "apple"
}

pub fn shares_memory_of(args: &Args) -> Answer {
    Ok(json!(shares_memory(
        args.get("card").unwrap_or(&Value::Null)
    )))
}

/// Python's `<` between two values of a sort key (numbers by value, texts by code point; anything else does not order).
fn compare(a: &Value, b: &Value) -> Ordering {
    match (a, b) {
        (Value::Number(_) | Value::Bool(_), Value::Number(_) | Value::Bool(_)) => {
            let value = |v: &Value| float_of(Some(v), "index").unwrap_or(0.0);
            value(a).partial_cmp(&value(b)).unwrap_or(Ordering::Equal)
        }
        (Value::String(a), Value::String(b)) => a.cmp(b),
        _ => Ordering::Equal,
    }
}

/// The cards that count, largest memory first, then the card number; and the cards ignored, each with a plain reason in `why_ignored`.
fn usable_cards(cards: &[Value]) -> Result<(Vec<Value>, Vec<Value>), String> {
    let figures = &FIGURES.gpu;
    let unusable = |card: &Value| card.get("usable") == Some(&Value::Bool(false));
    let mut has_real = false;
    for card in cards.iter().filter(|card| !unusable(card)) {
        if !shares_memory(card) && card_gb(card, "vram_gb")? >= figures.min_card_gb {
            has_real = true;
            break;
        }
    }
    let (mut keep, mut ignored) = (Vec::new(), Vec::new());
    for card in cards {
        let vram = card_gb(card, "vram_gb")?;
        let why = if unusable(card) {
            Some(
                card.get("problem")
                    .filter(|problem| truthy(Some(problem)))
                    .cloned()
                    .unwrap_or_else(|| json!("Strata cannot use this card")),
            )
        } else if shares_memory(card) {
            has_real.then(|| {
                json!(
                    "it shares the system memory (an integrated graphics chip), so it adds nothing"
                )
            })
        } else if vram < figures.min_card_gb {
            Some(json!(format!(
                "only {} GB of graphics memory",
                fixed(vram, 0)
            )))
        } else {
            None
        };
        match why {
            Some(why) => ignored.push(with(card, "why_ignored", why)),
            None => keep.push(card.clone()),
        }
    }
    let mut keyed = Vec::with_capacity(keep.len());
    for card in keep {
        let size = card
            .get("vram_gb")
            .filter(|value| truthy(Some(value)))
            .or(card.get("unified_gb"));
        keyed.push((-round_even(or_zero(size, "vram_gb")?), card));
    }
    keyed.sort_by(|(a, first), (b, second)| {
        a.partial_cmp(b).unwrap_or(Ordering::Equal).then_with(|| {
            let index = |card: &Value| card.get("index").cloned().unwrap_or(json!(0));
            compare(&index(first), &index(second))
        })
    });
    Ok((keyed.into_iter().map(|(_, card)| card).collect(), ignored))
}

pub fn usable_cards_of(args: &Args) -> Answer {
    let (keep, ignored) = usable_cards(args.list("cards")?)?;
    Ok(json!([keep, ignored]))
}

fn card_name(card: &Value) -> String {
    let named = card.get("name");
    let mut name = if truthy(named) {
        named.map(text).unwrap_or_default()
    } else {
        format!(
            "card {}",
            card.get("index").map_or_else(|| "None".to_owned(), text)
        )
    };
    for junk in ["NVIDIA GeForce ", "NVIDIA ", "AMD Radeon ", "AMD "] {
        name = name.replace(junk, "");
    }
    if truthy(card.get("_dup")) {
        name += &format!(
            " (card {})",
            card.get("index").map_or_else(|| "None".to_owned(), text)
        );
    }
    name
}

/// The graphics memory a card adds beside the RAM: a discrete card's VRAM, a chip that shares the system memory only its carve-out.
fn own_memory_gb(card: &Value) -> Result<f64, String> {
    if truthy(card.get("uma")) || truthy(card.get("integrated")) {
        card_gb(card, "dedicated_gb")
    } else {
        card_gb(card, "vram_gb")
    }
}

pub fn own_memory_gb_of(args: &Args) -> Answer {
    Ok(json!(own_memory_gb(
        args.get("card").unwrap_or(&Value::Null)
    )?))
}

fn option(
    key: &str,
    cards: &[&Value],
    memory_gb: Option<&Value>,
    ram_gb: Option<&Value>,
) -> Result<Map<String, Value>, String> {
    let figures = &FIGURES.gpu;
    let count = cards.len();
    let total = sum(cards
        .iter()
        .map(|card| own_memory_gb(card))
        .collect::<Result<Vec<_>, _>>()?);
    let usable = total - figures.split_card_overhead_gb * (count as f64 - 1.0);
    let found = fit(memory_gb, ram_gb, if usable == 0.0 { 0.0 } else { usable })?;
    let shown = verdict(&found);
    let names = cards
        .iter()
        .map(|card| card_name(card))
        .collect::<Vec<_>>()
        .join(" + ");
    let label = if count == 1 {
        format!("{names} + RAM")
    } else {
        format!("{names} + RAM (layer split)")
    };
    let have = usable + max(0.0, or_zero(ram_gb, "ram_gb")? - figures.system_room_gb);
    let words = match shown {
        "unknown" => "memory of this computer unknown".to_owned(),
        "spills" => format!(
            "does not fit in memory: about {} GB is read from the SSD while answering (slower)",
            fixed(found.spill_gb, 0)
        ),
        "tight" => format!(
            "fits, but tight: needs {} GB of the {} GB available",
            fixed(number(memory_gb, "memory_gb")?, 0),
            fixed(have, 0)
        ),
        _ => format!(
            "fits: needs {} GB of the {} GB available",
            fixed(number(memory_gb, "memory_gb")?, 0),
            fixed(have, 0)
        ),
    };
    let mut notes = Vec::new();
    if count >= 2 {
        notes.push(format!(
            "prompts are read {}; the cards share the layers (docs/MULTI_GPU.md)",
            figures.split_prompt_gain
        ));
        let line = figures.split_prompt_vram_gb - 0.5;
        let mut small = None;
        for card in &cards[1..] {
            if card_gb(card, "vram_gb")? < line {
                small = Some(*card);
                break;
            }
        }
        if let Some(small) = small
            && card_gb(cards[0], "vram_gb")? >= line
        {
            notes.push(format!(
                "{} is small: it can make prompts slower than the first card alone",
                card_name(small)
            ));
        }
    }
    let mut out = Map::new();
    out.insert("key".into(), json!(key));
    out.insert(
        "cards".into(),
        json!(
            cards
                .iter()
                .map(|card| card.get("index").cloned().unwrap_or(Value::Null))
                .collect::<Vec<_>>()
        ),
    );
    out.insert("label".into(), json!(label));
    out.insert("verdict".into(), json!(shown));
    out.insert("summary".into(), json!(format!("{label}: {words}")));
    out.insert("words".into(), json!(words));
    out.insert("vram_gb".into(), json!(round1(total)));
    out.insert("spill_gb".into(), json!(found.spill_gb));
    out.insert("ram_use_gb".into(), json!(found.ram_use_gb));
    out.insert("spare_ram_gb".into(), json!(found.spare_ram_gb));
    out.insert("notes".into(), json!(notes));
    out.insert("recommended".into(), json!(false));
    Ok(out)
}

fn rank(shown: &Value) -> u8 {
    match shown.as_str() {
        Some("fits") => 0,
        Some("tight") => 1,
        Some("unknown") => 2,
        _ => 3,
    }
}

/// The choices for a model on this computer: the largest card alone, the two largest as a layer split (all of them past two), every other
/// card alone; exactly one recommended.
fn options(
    memory_gb: Option<&Value>,
    ram_gb: Option<&Value>,
    cards: &[Value],
    chosen: Option<String>,
) -> Result<Map<String, Value>, String> {
    let figures = &FIGURES.gpu;
    let engine = match chosen.filter(|chosen| !chosen.is_empty()) {
        Some(chosen) => Some(chosen),
        None => pick_vendor(cards, None)?,
    };
    let (mine, others) = for_vendor(cards, engine.as_deref());
    let (keep, mut ignored) = usable_cards(&mine)?;
    for card in &others {
        let make = vendor(card).unwrap_or_default();
        let engine = engine.clone().unwrap_or_default();
        ignored.push(with(
            card,
            "why_ignored",
            json!(format!(
                "it needs the {} build of Strata, and this engine drives {} cards",
                vendor_name(&make, || make.clone()),
                vendor_name(&engine, || engine.clone())
            )),
        ));
    }
    let mut out = Map::new();
    out.insert("options".into(), json!([]));
    out.insert("recommended".into(), Value::Null);
    out.insert("ignored".into(), json!(ignored));
    out.insert("cards".into(), json!(keep.len()));
    out.insert("vendor".into(), optional(engine.clone()));
    out.insert(
        "other_vendor_note".into(),
        optional(other_vendor_note(cards, engine.as_deref())?),
    );
    if keep.is_empty() {
        return Ok(out);
    }
    let names: Vec<String> = keep
        .iter()
        .map(|card| card.get("name").map_or_else(|| "None".to_owned(), text))
        .collect();
    let keep: Vec<Value> = keep
        .iter()
        .zip(&names)
        .map(|(card, name)| {
            with(
                card,
                "_dup",
                json!(names.iter().filter(|other| *other == name).count() > 1),
            )
        })
        .collect();
    let mut found = vec![option("single", &[&keep[0]], memory_gb, ram_gb)?];
    let mut share = Vec::new();
    for card in &keep {
        if card_gb(card, "vram_gb")? >= figures.split_min_vram_gb - 0.5 {
            share.push(card);
        }
    }
    if share.len() >= 2 {
        found.push(option("split", &share[..2], memory_gb, ram_gb)?);
        if share.len() > 2 {
            found.push(option("split-all", &share, memory_gb, ram_gb)?);
        }
    }
    for card in &keep[1..] {
        let key = format!(
            "single-{}",
            card.get("index").map_or_else(|| "None".to_owned(), text)
        );
        found.push(option(&key, &[card], memory_gb, ram_gb)?);
    }
    let spill = |option: &Map<String, Value>| option["spill_gb"].as_f64().unwrap_or(0.0);
    let mut best = 0;
    if found[0]["verdict"] != "fits" {
        for (at, candidate) in found.iter().enumerate().skip(1) {
            let cards = candidate["cards"].as_array().map_or(0, Vec::len);
            let better = (rank(&candidate["verdict"]), spill(candidate))
                .partial_cmp(&(rank(&found[best]["verdict"]), spill(&found[best])))
                == Some(Ordering::Less);
            if cards > 1 && better {
                best = at;
            }
        }
    }
    found[best].insert("recommended".into(), json!(true));
    let key = found[best]["key"].clone();
    out.insert("options".into(), json!(found));
    out.insert("recommended".into(), key);
    Ok(out)
}

fn options_args(args: &Args) -> Result<Map<String, Value>, String> {
    let chosen = args
        .get("vendor")
        .filter(|value| truthy(Some(value)))
        .map(text);
    options(
        args.get("memory_gb"),
        args.get("ram_gb"),
        args.list("cards")?,
        chosen,
    )
}

pub fn options_of(args: &Args) -> Answer {
    options_args(args).map(Value::Object)
}

/// The card numbers of the recommended option (empty: no usable card).
pub fn recommended_cards(args: &Args) -> Answer {
    let found = options_args(args)?;
    let chosen = found["options"]
        .as_array()
        .and_then(|options| options.iter().find(|option| option["recommended"] == true))
        .map_or_else(|| json!([]), |option| option["cards"].clone());
    Ok(chosen)
}

/// The placement and flags of a model that may not fit in memory: in memory, GPU + SSD (a DMA ring in RAM), GPU + RAM + SSD, or CPU +
/// SSD (a RAM cache), never refused.
pub fn ssd_streaming_plan(args: &Args) -> Answer {
    let figures = &FIGURES.gpu;
    let vram = args.float_or_zero("vram_gb")?;
    let ram = args.float_or_zero("ram_gb")?;
    let ram_value = json!(ram);
    let found = fit(
        args.get("memory_gb"),
        (ram > 0.0).then_some(&ram_value),
        vram,
    )?;
    if !found.known {
        return Ok(json!({
            "mode": "unknown", "runnable": true, "label": "memory unknown",
            "vram_use_gb": 0.0, "ram_use_gb": 0.0, "ssd_gb": 0.0, "bounce_ring_gb": 0.0,
            "flags": [],
        }));
    }
    if found.spill_gb <= 0.05 {
        return Ok(json!({
            "mode": "in_memory", "runnable": true,
            "label": if vram >= figures.min_card_gb { "GPU + RAM" } else { "CPU + RAM" },
            "vram_use_gb": found.vram_use_gb, "ram_use_gb": found.ram_use_gb,
            "ssd_gb": 0.0, "bounce_ring_gb": 0.0, "flags": [],
        }));
    }
    let memory_gb = args.number("memory_gb")?;
    let ram_room = max(0.0, ram - figures.system_room_gb);
    if vram >= figures.min_card_gb {
        if ram_room < 4.0 {
            let bounce = round1(min(2.0, max(1.0, ram * 0.2)));
            return Ok(json!({
                "mode": "gpu_ssd_only", "runnable": true,
                "label": format!("GPU + SSD (low RAM, ~{} GB DMA ring)", general(bounce, 6)),
                "vram_use_gb": found.vram_use_gb, "ram_use_gb": bounce,
                "ssd_gb": round1(max(0.0, memory_gb - found.vram_use_gb)),
                "bounce_ring_gb": bounce,
                "flags": ["--ssd-experts", "--ram-experts-gb", "0"],
            }));
        }
        let budget = max(1.0, ram_room).trunc() as i64;
        return Ok(json!({
            "mode": "gpu_ram_ssd", "runnable": true,
            "label": format!("GPU + {budget} GB RAM + SSD"),
            "vram_use_gb": found.vram_use_gb, "ram_use_gb": budget as f64,
            "ssd_gb": found.spill_gb, "bounce_ring_gb": figures.ssd_bounce_ring_gb,
            "flags": ["--resident-budget-gib", budget.to_string()],
        }));
    }
    let floor = figures.ssd_min_ram_lru_gb;
    let lru_gb = round1(max(floor, min(ram_room, max(floor, ram * 0.5))));
    Ok(json!({
        "mode": "cpu_ssd_only", "runnable": true,
        "label": format!("CPU + SSD (no GPU, {} GB RAM LRU)", general(lru_gb, 6)),
        "vram_use_gb": 0.0, "ram_use_gb": lru_gb,
        "ssd_gb": round1(max(0.0, memory_gb - lru_gb)),
        "bounce_ring_gb": 0.0,
        "flags": ["--cpu", "--ssd-experts", "--ram-experts-gb", general(lru_gb, 6)],
    }))
}

/// NVIDIA DGX Spark / GB10 (cc 12.1, 128 GB unified memory).
fn is_dgx_spark_card(card: &Value) -> bool {
    let named = joined(card, &["name", "arch", "cc"]);
    ["gb10", "dgx spark", "spark", "12.1", "sm_121"]
        .iter()
        .any(|mark| named.contains(mark))
}

/// Apple Silicon unified memory (the Metal backend).
fn is_mac_metal_card(card: &Value, backend: &str) -> bool {
    if backend.to_lowercase() == "metal" {
        return true;
    }
    let named = joined(card, &["name", "vendor"]);
    named.contains("apple") || named.contains("metal")
}

/// The KV cache precision of an Unsloth set by default (issue 6354): int8 on cards up to 16.5 GB, up to 24.5 GB from 64K, on unified
/// memory, and past 8K; the person's own choice always.
fn unsloth_kv_default(vram_gb: f64, ctx: i64, uma: bool, explicit: Option<&Value>) -> String {
    if truthy(explicit) {
        return explicit.map(text).unwrap_or_default();
    }
    let kv = if uma
        || (0.0 < vram_gb && vram_gb <= 16.5)
        || (0.0 < vram_gb && vram_gb <= 24.5 && ctx >= 65536)
        || ctx > 8192
    {
        "int8"
    } else {
        "fp16"
    };
    kv.to_owned()
}

pub fn unsloth_kv_default_of(args: &Args) -> Answer {
    Ok(json!(unsloth_kv_default(
        args.float_or_zero("vram_gb")?,
        args.int("ctx")?,
        args.truthy("uma"),
        args.get("explicit_kv")
    )))
}

/// The --kv-resident window of an Unsloth set by default (issue 6354): older KV pages stream to pinned RAM so the card keeps room for
/// experts; none on unified memory or with less than 16 GB of RAM.
fn unsloth_kv_resident_default(
    vram: f64,
    ram: f64,
    ctx: i64,
    uma: bool,
    explicit: Option<&Value>,
) -> Result<Option<i64>, String> {
    if let Some(explicit) = given(explicit) {
        let window = int(Some(explicit), "explicit_kv_resident")?;
        return Ok((window > 0).then_some(window));
    }
    if uma || vram <= 0.0 || ram < 16.0 {
        return Ok(None);
    }
    let above = |window: i64| (ctx > window).then_some(window);
    Ok(if vram <= 4.5 {
        above(4096)
    } else if vram <= 6.5 {
        above(8192)
    } else if vram <= 12.5 {
        above(16384)
    } else if vram <= 16.5 {
        if ctx >= 65536 {
            Some(32768)
        } else {
            above(16384)
        }
    } else if vram <= 24.5 {
        (ctx >= 65536).then_some(32768)
    } else {
        (ctx >= 131072).then_some(32768)
    })
}

pub fn unsloth_kv_resident_default_of(args: &Args) -> Answer {
    Ok(json!(unsloth_kv_resident_default(
        args.float_or_zero("vram_gb")?,
        args.float_or_zero("ram_gb")?,
        args.int("ctx")?,
        args.truthy("uma"),
        args.get("explicit_kv_resident")
    )?))
}

/// The adaptive expert cache's defaults by coverage (issue 4870, as the engine's generate.cpp has them); the person's own values always.
fn adaptive_cache_defaults(
    live_slots: i64,
    total_pairs: i64,
    every: Option<&Value>,
    swaps: Option<&Value>,
    decay: Option<&Value>,
) -> Result<Value, String> {
    let unsloth = &FIGURES.gpu.unsloth;
    let slots = live_slots.max(0);
    let total = total_pairs.max(1);
    let coverage = min(1.0, slots as f64 / total as f64);
    let (default_every, default_swaps, default_decay, mode) = if slots <= 0 || slots >= total {
        (
            0,
            0,
            0.7,
            if slots >= total {
                "all_resident"
            } else {
                "zero_slot"
            },
        )
    } else if unsloth.adapt_min_coverage <= coverage && coverage <= unsloth.adapt_max_coverage {
        (2, 192, 0.92, "mid_coverage_fast")
    } else if coverage < unsloth.adapt_min_coverage {
        (
            4,
            if coverage < 0.125 { 16 } else { 32 },
            0.7,
            "low_vram_dampened",
        )
    } else {
        (4, 96, 0.7, "high_coverage_standard")
    };
    Ok(json!({
        "adapt_every": match given(every) { Some(value) => int(Some(value), "adapt_every")?, None => default_every },
        "adapt_swaps": match given(swaps) { Some(value) => int(Some(value), "adapt_swaps")?, None => default_swaps },
        "adapt_decay": match given(decay) {
            Some(value) => float_of(Some(value), "adapt_decay")?,
            None => default_decay,
        },
        "coverage": round(coverage, 4),
        "mode": mode,
    }))
}

pub fn adaptive_cache_defaults_of(args: &Args) -> Answer {
    adaptive_cache_defaults(
        args.int("live_slots")?,
        args.int("total_pairs")?,
        args.get("adapt_every"),
        args.get("adapt_swaps"),
        args.get("adapt_decay"),
    )
}

/// A value given and not None.
fn given(value: Option<&Value>) -> Option<&Value> {
    value.filter(|value| !value.is_null())
}

fn discrete_tier_name(vram_gb: f64) -> String {
    for (bound, label) in [
        (4.5, "4gb"),
        (6.5, "6gb"),
        (8.5, "8gb"),
        (10.5, "10gb"),
        (12.5, "12gb"),
        (16.5, "16gb"),
        (24.5, "24gb"),
        (32.5, "32gb"),
    ] {
        if vram_gb <= bound {
            return format!("discrete_{label}");
        }
    }
    format!("discrete_{}gb", round_even(vram_gb) as i64)
}

/// The plan of a Qwen3.8 Unsloth set on any card and RAM: DGX Spark, a Mac, a Strix Halo, or a discrete card of 4 to 32 GB and more
/// (never refused: 0-slot and dense streaming on the smallest cards).
pub fn unsloth_tier_plan(args: &Args) -> Answer {
    let unsloth = &FIGURES.gpu.unsloth;
    let total_pairs = unsloth.total_expert_pairs;
    let model_value = args.get("model").unwrap_or(&Value::Null);
    let Some((model, spec)) = model_value
        .as_str()
        .and_then(|model| unsloth.quants.get(model).map(|spec| (model, spec)))
    else {
        return Err(format!("Unknown Unsloth quant: {}", repr(model_value)));
    };
    let vram = args.float_or_zero("vram_gb")?;
    let ram = args.float_or_zero("ram_gb")?;
    let ctx = args.int("ctx")?;
    let backend = args
        .get("backend")
        .filter(|value| truthy(Some(value)))
        .map_or_else(|| "cuda".to_owned(), text)
        .to_lowercase();
    let uma = args.truthy("uma");
    let card = json!({
        "name": args.get("gpu_name").cloned().unwrap_or(json!("")),
        "arch": args.get("arch").cloned().unwrap_or(json!("")),
        "vendor": optional(FIGURES.gpu.backend_vendor.get(&backend).cloned()),
        "uma": uma,
        "vram_gb": vram,
    });
    let kv_override = args.get("kv_override");
    let (arena_gb, avg_mib, max_mib, dense_gb) = (
        spec.arena_gb,
        spec.avg_expert_mib,
        spec.max_expert_mib,
        spec.dense_gb,
    );
    let kv_bytes = |kv: &str| unsloth.kv_bytes_per_token.get(kv).copied().unwrap_or(1056);
    let uniform = |slots: i64| total_pairs.min((slots as f64 * avg_mib / max_mib).trunc() as i64);
    let mut notes: Vec<String> = Vec::new();

    if is_dgx_spark_card(&card) {
        let kv = unsloth_kv_default(if vram != 0.0 { vram } else { ram }, ctx, true, kv_override);
        let pool_gb = max(max(vram, ram), 128.0);
        let fits_all = (arena_gb + dense_gb + 12.0) <= pool_gb;
        let slots = if fits_all {
            total_pairs
        } else {
            (max(0.0, (pool_gb - dense_gb - 16.0) * 1024.0 / avg_mib)).trunc() as i64
        }
        .min(total_pairs);
        let adapt = adaptive_cache_defaults(slots, total_pairs, None, None, None)?;
        let mut flags: Vec<String> = [
            "--mmap-experts",
            "--prefill",
            "auto:32768",
            "--mtp-q4",
            "all",
            "--mtp-hnorm",
            "stream",
            "--kv",
        ]
        .iter()
        .map(|flag| (*flag).to_owned())
        .collect();
        flags.push(kv.clone());
        let budget = if fits_all {
            0
        } else {
            let budget = 16.max((pool_gb - 20.0).trunc() as i64);
            flags.extend(["--resident-budget-gib".to_owned(), budget.to_string()]);
            budget
        };
        return Ok(json!({
            "tier": "dgx_spark", "model": model, "backend": "cuda", "uma": true, "runnable": true,
            "kv": kv, "kv_resident": null, "mtp": true,
            "expert_cache_mode": if fits_all { "spark_mmap_resident" } else { "spark_mmap_budget" },
            "estimated_slots": slots, "uniform_max_blob_slots": uniform(slots),
            "coverage": adapt["coverage"], "adaptive": adapt,
            "ram_tier": if fits_all { "uma_unified" } else { "uma_budget" }, "resident_budget_gib": budget,
            "flags": flags, "notes": notes,
        }));
    }

    if is_mac_metal_card(&card, &backend) {
        let unified = max(ram, vram);
        let kv = unsloth_kv_default(unified, ctx, true, kv_override);
        let leave = if unified >= 48.0 { 8.0 } else { 4.0 };
        let usable_gb = min(unified * 0.75, max(4.0, unified - leave));
        let kv_gb = (ctx * 13 * kv_bytes(&kv)) as f64 / 1e9;
        let resident = (arena_gb + dense_gb + kv_gb + 2.0) <= usable_gb;
        let mtp = resident || unified >= 96.0;
        let slots = if resident {
            total_pairs
        } else {
            1500.min((max(0.0, (usable_gb - dense_gb - kv_gb) * 1024.0 / avg_mib)).trunc() as i64)
        };
        let adapt = adaptive_cache_defaults(slots, total_pairs, None, None, None)?;
        let mut flags = vec!["--kv".to_owned(), kv.clone()];
        if !resident {
            flags.push("--mmap-experts".to_owned());
            notes.push(
                "STRATA_METAL_STREAM=1 (streams cold experts from SSD through unified memory)"
                    .to_owned(),
            );
        }
        if !mtp {
            flags.extend(["--mtp".to_owned(), "off".to_owned()]);
        }
        return Ok(json!({
            "tier": format!("mac_metal_{}gb", round_even(unified) as i64), "model": model, "backend": "metal", "uma": true, "runnable": true,
            "kv": kv, "kv_resident": null, "mtp": mtp,
            "expert_cache_mode": if resident { "metal_resident" } else { "metal_stream" }, "estimated_slots": slots,
            "uniform_max_blob_slots": uniform(slots),
            "coverage": adapt["coverage"], "adaptive": adapt,
            "ram_tier": if resident { "uma_unified" } else { "metal_ssd_stream" }, "resident_budget_gib": 0,
            "flags": flags, "notes": notes,
        }));
    }

    if uma && is_strix_halo_card(&card) {
        let total_ram = max(ram, vram);
        let kv = unsloth_kv_default(total_ram, ctx, true, kv_override);
        let pool_gb = total_ram * 0.78;
        let fits_pool = (6.0 + arena_gb + 4.0) <= pool_gb;
        let slots = if fits_pool {
            total_pairs
        } else {
            total_pairs
                .min((max(256.0, (pool_gb * 0.45 - dense_gb) * 1024.0 / avg_mib)).trunc() as i64)
        };
        let adapt = adaptive_cache_defaults(slots, total_pairs, None, None, None)?;
        let mut flags = vec![
            "--kv".to_owned(),
            kv.clone(),
            "--prefill".to_owned(),
            "auto:16384".to_owned(),
        ];
        let mut budget = 0;
        if !fits_pool {
            budget = 12.max((total_ram * 0.40).trunc() as i64);
            flags.extend([
                "--expert-cache".to_owned(),
                slots.to_string(),
                "--resident-budget-gib".to_owned(),
                budget.to_string(),
            ]);
        }
        if model.to_lowercase() == FIGURES.gpu.strix_q4_model.to_lowercase() {
            notes.push(FIGURES.gpu.strix_q4_note.clone());
        }
        return Ok(json!({
            "tier": format!("strix_halo_{}gb", round_even(total_ram) as i64), "model": model, "backend": "hip", "uma": true, "runnable": true,
            "kv": kv, "kv_resident": null, "mtp": true,
            "expert_cache_mode": if fits_pool { "full_uma" } else { "uma_bounded_cache" },
            "estimated_slots": slots, "uniform_max_blob_slots": uniform(slots),
            "coverage": adapt["coverage"], "adaptive": adapt,
            "ram_tier": if fits_pool { "uma_unified" } else { "uma_budget_ssd" }, "resident_budget_gib": budget,
            "flags": flags, "notes": notes,
        }));
    }

    let kv = unsloth_kv_default(vram, ctx, false, kv_override);
    let kv_resident =
        unsloth_kv_resident_default(vram, ram, ctx, false, args.get("kv_resident_override"))?;
    let vram_kv_tokens = kv_resident.map_or(ctx, |window| ctx.min(window));
    let kv_vram_mib = (vram_kv_tokens * 13 * kv_bytes(&kv)) as f64 / (1024.0 * 1024.0);
    let mtp = vram > 6.5;
    let mtp_mib = if mtp { 802.0 } else { 0.0 };
    let runtime_mib = if backend == "sycl" {
        0.0
    } else if vram <= 6.5 {
        256.0
    } else {
        384.0
    };
    let reserve_mib = if vram <= 4.5 {
        200.0
    } else if vram <= 8.5 {
        300.0
    } else {
        512.0
    };
    let dense_vram_mib = if vram <= 4.5 {
        dense_gb * 1024.0 - 420.0
    } else {
        dense_gb * 1024.0
    };
    let slack_mib =
        vram * 1024.0 - dense_vram_mib - mtp_mib - kv_vram_mib - runtime_mib - reserve_mib;
    let (estimated, uniform_slots, cache_mode) = if vram <= 4.5 || slack_mib < 160.0 {
        notes.push(
            "0-slot / dense-streaming mode: dense trunk + KV on GPU, routed experts stream from RAM/SSD (never refuses)".to_owned(),
        );
        (
            0,
            0,
            if vram <= 4.5 {
                "zero_slot"
            } else {
                "dense_streaming"
            },
        )
    } else {
        (
            total_pairs.min((slack_mib / avg_mib).trunc() as i64),
            total_pairs.min((slack_mib / max_mib).trunc() as i64),
            "heterogeneous_cache",
        )
    };
    let adapt = adaptive_cache_defaults(estimated, total_pairs, None, None, None)?;
    let mut flags = vec!["--kv".to_owned(), kv.clone()];
    if let Some(window) = kv_resident {
        flags.extend(["--kv-resident".to_owned(), window.to_string()]);
    }
    if !mtp {
        flags.extend(["--mtp".to_owned(), "off".to_owned()]);
    }
    if estimated == 0 {
        flags.extend([
            "--expert-cache".to_owned(),
            "0".to_owned(),
            "--no-prefill-borrow".to_owned(),
        ]);
    } else if adapt["mode"] == "mid_coverage_fast" {
        flags.extend([
            "--adapt-every".to_owned(),
            text(&adapt["adapt_every"]),
            "--adapt-swaps".to_owned(),
            text(&adapt["adapt_swaps"]),
            "--adapt-decay".to_owned(),
            general(adapt["adapt_decay"].as_f64().unwrap_or_default(), 6),
        ]);
    }
    let kv_ram_gb = if kv_resident.is_some() {
        (ctx * 13 * kv_bytes(&kv)) as f64 / 1e9
    } else {
        0.0
    };
    let vram_experts_gb = estimated as f64 * avg_mib / 1024.0;
    let cold_experts_gb = max(0.0, arena_gb - vram_experts_gb);
    let ram_avail_gb = max(0.0, ram - 12.0 - kv_ram_gb);
    let (ram_tier, budget) = if cold_experts_gb <= ram_avail_gb {
        ("all_ram", 0)
    } else if ram_avail_gb >= 8.0 {
        let budget = ram_avail_gb.trunc() as i64;
        flags.extend(["--resident-budget-gib".to_owned(), budget.to_string()]);
        ("resident_budget", budget)
    } else {
        flags.extend([
            "--ssd-experts".to_owned(),
            "--ram-experts-gb".to_owned(),
            "0".to_owned(),
        ]);
        ("ssd_streaming", 0)
    };
    Ok(json!({
        "tier": discrete_tier_name(vram), "model": model, "backend": backend, "uma": false, "runnable": true,
        "kv": kv, "kv_resident": kv_resident, "mtp": mtp,
        "expert_cache_mode": cache_mode, "estimated_slots": estimated, "uniform_max_blob_slots": uniform_slots,
        "coverage": adapt["coverage"], "adaptive": adapt,
        "ram_tier": ram_tier, "resident_budget_gib": budget,
        "flags": flags, "notes": notes,
    }))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use crate::Args;

    fn ask(question: fn(&Args) -> Result<Value, String>, args: Value) -> Result<Value, String> {
        question(&Args(&args))
    }

    fn plan(args: Value) -> Value {
        let mut all = json!({"model": "UD-Q4_K_XL", "vram_gb": 0, "ram_gb": 0, "ctx": 32768, "backend": "cuda", "uma": false,
                             "gpu_name": "", "arch": "", "kv_override": null, "kv_resident_override": null});
        for (key, value) in args.as_object().into_iter().flatten() {
            all[key] = value.clone();
        }
        ask(super::unsloth_tier_plan, all).unwrap()
    }

    #[test]
    fn the_largest_card_alone_unless_the_split_holds_more() {
        let cards = json!([
            {"index": 0, "name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "vram_gb": 24.0},
            {"index": 1, "name": "NVIDIA GeForce RTX 3090", "vendor": "nvidia", "vram_gb": 24.0}
        ]);
        let big = ask(
            super::options_of,
            json!({"memory_gb": 80.0, "ram_gb": 64.0, "cards": cards}),
        )
        .unwrap();
        assert_eq!(big["recommended"], "split");
        assert_eq!(
            big["options"][0]["words"],
            "does not fit in memory: about 6 GB is read from the SSD while answering (slower)"
        );
        let small = ask(
            super::options_of,
            json!({"memory_gb": 30, "ram_gb": 64, "cards": cards}),
        )
        .unwrap();
        assert_eq!(small["recommended"], "single");
    }

    #[test]
    fn memory_is_a_number_once_the_ram_is_known() {
        let unknown = ask(
            super::fit_of,
            json!({"memory_gb": "44", "ram_gb": null, "vram_gb": 12}),
        )
        .unwrap();
        assert_eq!(unknown["known"], false);
        let refused = ask(
            super::fit_of,
            json!({"memory_gb": "44", "ram_gb": 64, "vram_gb": 12}),
        );
        assert_eq!(refused.unwrap_err(), "memory_gb is not a number");
    }

    #[test]
    fn every_tier_has_a_plan() {
        let small = plan(json!({"vram_gb": 4, "ram_gb": 16}));
        assert_eq!(
            (small["tier"].as_str(), small["expert_cache_mode"].as_str()),
            (Some("discrete_4gb"), Some("zero_slot"))
        );
        assert_eq!(
            plan(json!({"ram_gb": 128, "gpu_name": "NVIDIA GB10"}))["tier"],
            "dgx_spark"
        );
        assert_eq!(
            plan(json!({"ram_gb": 128, "backend": "metal"}))["tier"],
            "mac_metal_128gb"
        );
        let strix = plan(
            json!({"vram_gb": 96, "ram_gb": 128, "backend": "hip", "uma": true, "gpu_name": "AMD Radeon 8060S"}),
        );
        assert_eq!(
            strix["flags"],
            json!(["--kv", "int8", "--prefill", "auto:16384"])
        );
        let unknown = ask(
            super::unsloth_tier_plan,
            json!({"model": "nope", "vram_gb": 16, "ram_gb": 64}),
        );
        assert_eq!(unknown.unwrap_err(), "Unknown Unsloth quant: 'nope'");
    }

    #[test]
    fn the_adaptive_cache_is_faster_at_mid_coverage() {
        let found = ask(
            super::adaptive_cache_defaults_of,
            json!({"live_slots": 5000, "total_pairs": 24576}),
        )
        .unwrap();
        assert_eq!(
            found,
            json!({"adapt_every": 2, "adapt_swaps": 192, "adapt_decay": 0.92, "coverage": 0.2035, "mode": "mid_coverage_fast"})
        );
    }
}
