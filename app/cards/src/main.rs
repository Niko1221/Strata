use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::{collections::HashMap, fs, path::Path};
use strata_cards::card::{self, Style};

const USAGE: &str = "Usage:
  strata-cards render --result FILE --out DIR [--style standard|rank|both] [--seed NUMBER]
render draws a finished benchmark result into 2400x1260 PNG share cards (standard.png and/or rank.png) and prints one line of JSON with the saved file paths.";

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_default();
    if mode != "render" {
        bail!(USAGE);
    }
    let mut opts = HashMap::new();
    while let Some(name) = args.next() {
        let value = args.next().with_context(|| format!("{name} needs a value.\n{USAGE}"))?;
        opts.insert(name, value);
    }
    render(&opts)
}

/// What the app calls: a finished result in, PNG files out. Any problem is an error, so the exit code can be trusted.
fn render(opts: &HashMap<String, String>) -> Result<()> {
    const KNOWN: [&str; 4] = ["--result", "--out", "--style", "--seed"];
    if let Some(name) = opts.keys().find(|name| !KNOWN.contains(&name.as_str())) {
        bail!("render does not know {name}.\n{USAGE}");
    }
    let get = |name: &str| opts.get(name).map(String::as_str);
    let file = get("--result").context(USAGE)?;
    let out = Path::new(get("--out").context(USAGE)?);
    let styles: &[(&str, Style)] = match get("--style").unwrap_or("both") {
        "standard" => &[("standard.png", Style::Standard)],
        "rank" => &[("rank.png", Style::Rank)],
        "both" => &[("standard.png", Style::Standard), ("rank.png", Style::Rank)],
        other => bail!("--style is standard, rank or both, not {other}"),
    };
    let seed = get("--seed")
        .map(str::parse)
        .transpose()
        .context("--seed is a whole number")?
        .unwrap_or_else(rand::random);
    let text = fs::read_to_string(file).with_context(|| format!("cannot read {file}"))?;
    let result: Value = serde_json::from_str(&text).with_context(|| format!("{file} is not valid JSON"))?;
    check(&result)?;
    fs::create_dir_all(out).with_context(|| format!("cannot create {}", out.display()))?;
    let mut saved = vec![];
    for (name, style) in styles {
        let path = out.join(name);
        fs::write(&path, card::render(&result, *style, seed, 2)?)
            .with_context(|| format!("cannot write {}", path.display()))?;
        saved.push(path);
    }
    println!("{}", json!({ "files": saved }));
    Ok(())
}

fn speed(result: &Value, row: &str) -> Option<f64> {
    result["rows"][row]["tps"].as_f64().filter(|tps| *tps > 0.)
}

/// A card without any writing speed would be an empty card.
fn check(result: &Value) -> Result<()> {
    anyhow::ensure!(
        ["conv", "struct", "prose"].iter().any(|row| speed(result, row).is_some()),
        "the result has no writing speed: rows.conv, rows.struct or rows.prose needs a tps above 0"
    );
    anyhow::ensure!(
        result["model"].as_str().is_some_and(|name| !name.trim().is_empty()),
        "the result has no model name"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs.iter().map(|(name, value)| ((*name).to_owned(), (*value).to_owned())).collect()
    }

    #[test]
    fn a_saved_result_becomes_the_images_asked_for() {
        let dir = std::env::temp_dir().join(format!("strata-cards-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let out = dir.to_str().unwrap();
        render(&options(&[("--result", "samples/result.json"), ("--out", out), ("--style", "rank")])).unwrap();
        assert!(fs::read(dir.join("rank.png")).unwrap().starts_with(b"\x89PNG"));
        assert!(!dir.join("standard.png").exists());
        render(&options(&[("--result", "samples/result.json"), ("--out", out), ("--style", "standard"), ("--seed", "42")])).unwrap();
        assert!(fs::read(dir.join("standard.png")).unwrap().starts_with(b"\x89PNG"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn results_and_options_that_make_no_card_are_refused() {
        assert!(check(&json!({"model":"A","rows":{"prefill":{"tps":900}}})).is_err());
        assert!(check(&json!({"model":"A","rows":{"conv":{"tps":0}}})).is_err());
        assert!(check(&json!({"rows":{"conv":{"tps":10}}})).is_err());
        assert!(check(&json!({"model":"A","rows":{"prose":{"tps":10}}})).is_ok());
        for wrong in [("--style", "dark"), ("--seed", "x"), ("--stlye", "rank"), ("--result", "missing.json")] {
            let mut opts = options(&[("--result", "samples/result.json"), ("--out", "/nowhere")]);
            opts.insert(wrong.0.into(), wrong.1.into());
            assert!(render(&opts).is_err(), "{wrong:?}");
        }
    }
}
