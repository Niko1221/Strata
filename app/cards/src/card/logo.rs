//! The model maker's mark beside the model's name. The rules follow the app's ModelLogo.tsx, plus GLM and Muse Glimmer.
use super::*;
use regex::RegexSet;

macro_rules! marks {
    ($($pattern:literal => $file:literal),* $(,)?) => {
        const PATTERNS: &[&str] = &[$($pattern),*];
        const FILES: &[&str] = &[$(include_str!(concat!("../../assets/models/", $file, ".svg"))),*];
    };
}
marks! {
    r"(?i)^qwen" => "qwen-color",
    r"(?i)^(?:tencent[ /-])?(?:hy4(?:\.\d+)?|hunyuan)\b" => "hunyuan-color",
    r"(?i)^(?:inclusionai[ /-])?ling(?:\d|\b)" => "ling-color",
    r"(?i)^(?:inkling|thinking[ -]?machines)" => "thinkingmachines",
    r"(?i)^(?:nemochonk|mistral|ministral|devstral|magistral)" => "mistral-color",
    r"(?i)^(?:openai|gpt)\b" => "openai",
    r"(?i)^(?:anthropic|claude)\b" => "anthropic",
    r"(?i)^deepseek" => "deepseek-color",
    r"(?i)^gemini\b" => "gemini-color",
    r"(?i)^minimax" => "minimax-color",
    r"(?i)^(?:moonshot ?ai|kimi)\b" => "kimi-color",
    r"(?i)^(?:nvidia|nemotron)\b" => "nvidia-color",
    r"(?i)^(?:xai|grok)\b" => "xai",
    r"(?i)^(?:z\.?ai|glm)\b" => "zai",
    r"(?i)^(?:meta[ /-])?(?:muse[ -]?glimmer|glimmer)\b" => "muse-glimmer",
}

/// The mark for a model's id: its own name decides, then the organisation before the slash.
pub(super) fn mark(model: &str) -> Option<&'static str> {
    static SET: LazyLock<RegexSet> = LazyLock::new(|| RegexSet::new(PATTERNS).expect("the model patterns"));
    let name = model.rsplit('/').next().unwrap_or(model);
    [name, model].into_iter().find_map(|s| SET.matches(s.trim()).iter().next()).map(|i| FILES[i])
}

/// A tile of `size` pixels: the mark, or the name's first letter when the maker is unknown.
pub(super) fn tile(p: &Palette, model: &str, x: f32, y: f32, size: f32) -> String {
    let rx = size * 0.26;
    let Some(svg) = mark(model) else {
        let name = model.rsplit('/').next().unwrap_or(model);
        let initial: String = name.chars().find(|c| c.is_alphanumeric()).into_iter().flat_map(char::to_uppercase).collect();
        return format!(
            r##"<rect x="{x}" y="{y}" width="{size}" height="{size}" rx="{rx}" fill="{}"/>
            <text x="{}" y="{}" text-anchor="middle" font-size="{}" font-weight="700" fill="{}">{initial}</text>"##,
            p.line,
            x + size / 2.,
            y + size * 0.68,
            size * 0.52,
            p.ink
        );
    };
    let (open, rest) = svg[svg.find("<svg").unwrap_or(0)..].split_once('>').unwrap_or(("", ""));
    let attr = |name: &str| {
        let at = open.find(&format!(" {name}=\""))? + name.len() + 3;
        open[at..].split('"').next()
    };
    let mut keep = String::new();
    for name in ["viewBox", "fill", "fill-rule"] {
        if let Some(value) = attr(name) {
            let _ = write!(keep, r#" {name}="{value}""#);
        }
    }
    let inner = size * 0.68;
    let at = (size - inner) / 2.;
    // Always a light tile, as in the app: several marks are dark.
    let edge = p.line;
    format!(
        r##"<rect x="{x}" y="{y}" width="{size}" height="{size}" rx="{rx}" fill="{}" stroke="{edge}"/>
        <svg x="{}" y="{}" width="{inner}" height="{inner}" color="#221E1F"{keep}>{rest}"##,
        p.tile,
        x + at,
        y + at
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn makers_are_found_with_or_without_an_organisation() {
        let is = |model: &str, title: &str| mark(model).is_some_and(|svg| svg.contains(title));
        assert!(is("Qwen3.8-Flash-Next", "<title>Qwen"));
        assert!(is("unsloth/DeepSeek-V4.1-Flash-GGUF", "<title>DeepSeek"));
        assert!(is("openai/gpt-oss-20b", "<title>OpenAI"));
        assert!(is("deepseek-ai/custom", "<title>DeepSeek"));
        assert!(mark("Meta Muse-Glimmer 1.5 30B").is_some());
        assert!(is("Tencent Hy4.1-Flash", "<title>Hunyuan"));
        assert!(is("DeepSeek-V4.1-Flash-1214", "<title>DeepSeek"));
        assert!(is("Qwen4-35B-A3B", "<title>Qwen"));
        assert!(is("Mistral 5 NemoChonk Nano", "<title>Mistral"));
        assert!(is("Ling 3.2 Air", "<title>Ling"));
        assert!(mark("Inkling 2 Mini").is_some());
        assert!(mark("my-own-model").is_none() && mark("").is_none());
    }
    #[test]
    fn every_mark_can_be_drawn() {
        for svg in FILES {
            assert!(svg.contains("viewBox"));
        }
        for model in ["qwen", "hy4", "ling", "inkling", "mistral", "gpt", "claude", "deepseek", "gemini", "minimax", "kimi",
            "nvidia", "grok", "glm", "muse glimmer", "other"] {
            let tree = tree(&tile(&COLORS, model, 0., 0., 50.)).unwrap();
            assert!(tree.root().children().len() >= 2, "{model}");
        }
    }
}
