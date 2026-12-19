use serde_json::{Value, json};
use strata_helper::python::{float_of, max, round, text, truthy};

use crate::figures::FIGURES;
use crate::{Args, or_zero};

type Answer = Result<Value, String>;

/// The size of the lookup table's file, in GB, of one catalog entry (download_gb, ram_gb, mem_total).
fn table_gb(family: Option<&Value>, model: Option<&Value>, entry: &Value) -> Result<f64, String> {
    let figures = &FIGURES.label;
    let family_text = family.map_or_else(|| "None".to_owned(), text);
    if truthy(entry.get("mem_total")) || family.and_then(Value::as_str) == Some("gyro") {
        return Ok(max(
            0.0,
            float_of(entry.get("download_gb"), "download_gb")?
                - float_of(entry.get("ram_gb"), "ram_gb")?,
        ));
    }
    if family.and_then(Value::as_str) == Some("unsloth")
        && model
            .and_then(Value::as_str)
            .is_some_and(|model| figures.big_unsloth.iter().any(|big| big == model))
    {
        return Ok(figures.big_table_bytes as f64 / 1e9);
    }
    Ok(figures.table_bytes.get(&family_text).copied().unwrap_or(0) as f64 / 1e9)
}

/// The model's files without the lookup table, in GB (one decimal): the size the label and the "Needs" column use.
pub fn files_gb(args: &Args) -> Answer {
    let (family, model) = (args.get("family"), args.get("model"));
    let pack = FIGURES.label.pack_gb.iter().find(|pack| {
        family.and_then(Value::as_str) == Some(pack.family.as_str())
            && model.and_then(Value::as_str) == Some(pack.model.as_str())
    });
    if let Some(pack) = pack {
        return Ok(json!(pack.gb));
    }
    let entry = args.get("d").unwrap_or(&Value::Null);
    Ok(json!(round(
        float_of(entry.get("download_gb"), "download_gb")? - table_gb(family, model, entry)?,
        1
    )))
}

/// The graphics memory that counts for one model: the largest card, a chip that shares the RAM only its own carve-out.
pub fn card_room_gb(args: &Args) -> Answer {
    let mut best = 0.0;
    for card in args.list("cards")? {
        let gb = if truthy(card.get("uma")) {
            or_zero(card.get("dedicated_gb"), "dedicated_gb")?
        } else {
            or_zero(card.get("vram_gb"), "vram_gb")?
        };
        best = max(best, gb);
    }
    Ok(json!(best))
}

/// "fits" when the files are no bigger than the RAM and the card's memory together, else "may run slower".
pub fn label(args: &Args) -> Answer {
    let figures = &FIGURES.label;
    let fits =
        args.float("size_gb")? <= args.float_or_zero("ram_gb")? + args.float_or_zero("vram_gb")?;
    Ok(json!(if fits { &figures.fits } else { &figures.slower }))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use crate::Args;

    fn ask(question: fn(&Args) -> Result<Value, String>, args: Value) -> Value {
        question(&Args(&args)).unwrap()
    }

    #[test]
    fn the_files_leave_out_the_lookup_table() {
        let pack = json!({"family": "nvfp4", "model": "NVFP4-QAD", "d": {"download_gb": 102.2, "ram_gb": 90}});
        assert_eq!(ask(super::files_gb, pack), json!(76.8));
        let big = json!({"family": "unsloth", "model": "Q8_0", "d": {"download_gb": 188.2, "ram_gb": 150}});
        assert_eq!(ask(super::files_gb, big), json!(133.8));
        let total = json!({"family": "gyro", "model": "x", "d": {"download_gb": 40, "ram_gb": 30}});
        assert_eq!(ask(super::files_gb, total), json!(30.0));
    }

    #[test]
    fn a_shared_memory_chip_counts_its_carve_out() {
        let cards =
            json!({"cards": [{"uma": true, "vram_gb": 96, "dedicated_gb": 16}, {"vram_gb": 12}]});
        assert_eq!(ask(super::card_room_gb, cards), json!(16.0));
    }

    #[test]
    fn the_files_fit_in_exactly_as_much_as_there_is() {
        assert_eq!(
            ask(
                super::label,
                json!({"size_gb": 63.0, "ram_gb": 31.0, "vram_gb": 32.0})
            ),
            "fits"
        );
        assert_eq!(
            ask(
                super::label,
                json!({"size_gb": 63.1, "ram_gb": 31.0, "vram_gb": 32.0})
            ),
            "may run slower"
        );
    }
}
