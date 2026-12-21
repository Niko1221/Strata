use serde_json::{Value, json};
use strata_helper::python::{fixed, float_of, int, round, truthy};

use crate::figures::{FIGURES, Family};
use crate::{Args, list, text_or_empty};

type Answer = Result<Value, String>;

const GIB: f64 = 1_073_741_824.0;

/// The family that `name` (any case) names.
fn family(name: &str) -> Option<&'static Family> {
    let name = name.to_lowercase();
    FIGURES
        .own_path
        .families
        .iter()
        .find(|family| family.name == name)
}

/// The formula's inputs for a family and a size, as the catalog row carries them to the app; null when they are not known.
fn inputs(name: &str, model: &str) -> Value {
    let figures = &FIGURES.own_path;
    let Some(size) =
        family(name).and_then(|family| family.sizes.iter().find(|size| size.model == model))
    else {
        return Value::Null;
    };
    let base = size.dense_gib.map_or(figures.base_gib, |dense| {
        figures.base_gib - figures.dense_gib + dense
    });
    let fixed_gb = base + size.hybrid_mib / 1024.0 + figures.state_bytes / GIB;
    json!({"bytes_per_token": figures.bytes_per_token, "fixed_gb": round(fixed_gb, 4)})
}

/// `inputs` with the arguments the Python function takes.
pub fn inputs_of(args: &Args) -> Answer {
    Ok(inputs(
        &text_or_empty(args.get("name")),
        &text_or_empty(args.get("model")),
    ))
}

/// The inputs from a config's model name ("qwen3.6-35b-a3b-ud-q4_k_xl"), null for any other model.
pub fn from_model_name(args: &Args) -> Answer {
    let name = text_or_empty(args.get("model_name")).to_lowercase();
    let found = FIGURES.own_path.families.iter().find_map(|family| {
        let size = name.strip_prefix(&family.name)?.strip_prefix('-')?;
        Some(
            family
                .sizes
                .iter()
                .find(|known| known.model.to_lowercase() == size)
                .map_or(Value::Null, |known| inputs(&family.name, &known.model)),
        )
    });
    Ok(found.unwrap_or(Value::Null))
}

/// Does the conversation at `ctx` fit a card of `vram_gb` with these inputs.
fn fits(fit: &Value, vram_gb: f64, ctx: i64) -> Result<bool, String> {
    let need = float_of(fit.get("fixed_gb"), "fixed_gb")?
        + ctx as f64 * float_of(fit.get("bytes_per_token"), "bytes_per_token")? / GIB;
    Ok(need <= vram_gb)
}

/// The largest of `choices` that fits the card; 0 when none does; None when it cannot be said.
fn largest_fit(
    fit: &Value,
    vram: Option<&Value>,
    choices: &[Value],
) -> Result<Option<i64>, String> {
    if !truthy(Some(fit)) || !truthy(vram) {
        return Ok(None);
    }
    let vram_gb = float_of(vram, "vram_gb")?;
    if vram_gb <= 0.0 {
        return Ok(None);
    }
    let mut best = 0;
    let mut found = false;
    for choice in choices {
        if fits(fit, vram_gb, int(Some(choice), "a context")?)? {
            let choice = int(Some(choice), "a context")?;
            best = if found { best.max(choice) } else { choice };
            found = true;
        }
    }
    Ok(Some(best))
}

/// The context to mark "(recommended)": the largest choice that fits the card, at most `default`; the smallest choice when none fits; `default` when it cannot be said.
pub fn recommended(args: &Args) -> Answer {
    let fit = args.get("fit").unwrap_or(&Value::Null);
    let choices = list(args.get("choices"), "choices")?;
    let default = args.get("default").cloned().unwrap_or(Value::Null);
    match largest_fit(fit, args.get("vram_gb"), choices)? {
        None => Ok(default),
        Some(0) => {
            let mut smallest = None;
            for choice in choices {
                let choice = int(Some(choice), "a context")?;
                smallest = Some(smallest.map_or(choice, |least: i64| least.min(choice)));
            }
            smallest
                .map(|least| json!(least))
                .ok_or_else(|| "no context to choose from".to_owned())
        }
        Some(best) => {
            let ceiling = int(Some(&default), "default")?;
            Ok(json!(if ceiling < best { ceiling } else { best }))
        }
    }
}

/// A context as the menu says it: "32K", or "1,000 tokens".
fn label(ctx: i64) -> String {
    if ctx.rem_euclid(1024) == 0 {
        format!("{}K", ctx.div_euclid(1024))
    } else {
        let digits = ctx.unsigned_abs().to_string();
        let mut grouped = String::new();
        for (at, digit) in digits.chars().enumerate() {
            if at > 0 && (digits.len() - at).is_multiple_of(3) {
                grouped.push(',');
            }
            grouped.push(digit);
        }
        format!("{}{grouped} tokens", if ctx < 0 { "-" } else { "" })
    }
}

/// The sentence said before the start when `ctx` does not fit the card, else null; nothing when no choice fits at all or it cannot be said.
pub fn warning(args: &Args) -> Answer {
    let fit = args.get("fit").unwrap_or(&Value::Null);
    let vram = args.get("vram_gb");
    let best = match largest_fit(fit, vram, list(args.get("choices"), "choices")?)? {
        None | Some(0) => return Ok(Value::Null),
        Some(best) => best,
    };
    let vram_gb = float_of(vram, "vram_gb")?;
    let ctx = args.int("ctx")?;
    if fits(fit, vram_gb, ctx)? {
        return Ok(Value::Null);
    }
    let cache = ctx as f64 * float_of(fit.get("bytes_per_token"), "bytes_per_token")? / GIB;
    Ok(json!(format!(
        "At {}, this model's conversation memory needs about {} GB of graphics memory. With the model itself that is more than this \
         card's {} GB, so it will probably not start. {} fits on this card: choose {} or less.",
        label(ctx),
        fixed(cache, 1),
        fixed(vram_gb, 0),
        label(best),
        label(best)
    )))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{fits, inputs, label};
    use crate::Args;

    fn q4() -> Value {
        inputs("qwen3.6-35b-a3b", "UD-Q4_K_XL")
    }

    #[test]
    fn the_inputs_of_the_sizes_and_nothing_for_other_models() {
        assert_eq!(q4(), json!({"bytes_per_token": 47104, "fixed_gb": 9.8418}));
        assert_eq!(
            inputs("qwen3.6-35b-a3b", "Q8_0"),
            inputs("qwen3.6-35b-a3b", "UD-Q6_K_XL")
        );
        assert_eq!(inputs("qwen3.6-35b-a3b", "UD-Q2_K"), Value::Null);
        assert_eq!(inputs("some-feed-model", "UD-Q4_K_XL"), Value::Null);
        let named =
            |name: Value| super::from_model_name(&Args(&json!({ "model_name": name }))).unwrap();
        assert_eq!(named(json!("qwen3.6-35b-a3b-ud-q4_k_xl")), q4());
        assert_eq!(
            named(json!("ornith-1.5-35b-a3b-q5_k_m")),
            inputs("ornith-1.5-35b-a3b", "Q5_K_M")
        );
        assert_eq!(named(json!("ornith-1.5-35b-a3b-ud-q4_k_xl")), Value::Null);
        assert_eq!(named(json!("qwen3.8-flash-next-iq3_s")), Value::Null);
        assert_eq!(named(Value::Null), Value::Null);
    }

    #[test]
    fn the_field_logs_it_was_derived_from() {
        let q6 = inputs("qwen3.6-35b-a3b", "UD-Q6_K_XL");
        assert!(fits(&q4(), 11.94, 32768).unwrap());
        assert!(!fits(&q4(), 11.94, 65536).unwrap());
        assert!(fits(&q4(), 15.93, 100_000).unwrap());
        assert!(!fits(&q4(), 15.93, 262_144).unwrap());
        assert!(fits(&q6, 12.0, 32768).unwrap());
        assert!(!fits(&q6, 12.0, 131_072).unwrap());
        assert!(!fits(&inputs("qwen3.6-35b-a3b", "Q8_0"), 10.0, 32768).unwrap());
    }

    #[test]
    fn a_context_too_big_for_the_card_is_said_with_one_that_fits() {
        let menu = json!([8192, 32768, 65536, 131072, 204800, 262144]);
        let warn = |ctx: i64| {
            super::warning(&Args(
                &json!({"fit": q4(), "vram_gb": 11.94, "ctx": ctx, "choices": menu}),
            ))
            .unwrap()
        };
        assert_eq!(warn(32768), Value::Null);
        assert_eq!(
            warn(131072),
            json!(
                "At 128K, this model's conversation memory needs about 5.8 GB of graphics memory. With the model itself that is more than \
                 this card's 12 GB, so it will probably not start. 32K fits on this card: choose 32K or less."
            )
        );
        let recommend = |gb: f64| {
            super::recommended(&Args(
                &json!({"fit": q4(), "vram_gb": gb, "choices": menu, "default": 131072}),
            ))
            .unwrap()
        };
        assert_eq!(recommend(11.94), json!(32768));
        assert_eq!(recommend(48.0), json!(131072));
        assert_eq!(recommend(4.0), json!(8192));
        assert_eq!(recommend(0.0), json!(131072));
    }

    #[test]
    fn contexts_are_named_as_the_menu_names_them() {
        assert_eq!(label(32768), "32K");
        assert_eq!(label(100_000), "100,000 tokens");
        assert_eq!(label(-1_000), "-1,000 tokens");
    }
}
