//! Offline Strata benchmark share-card renderer (`result.json` -> 2400×1260 PNG).
pub mod card;

/// Small JSON helpers.
pub mod state {
    use serde_json::Value as V;
    pub fn text(v: &V) -> &str {
        v.as_str().unwrap_or_default()
    }
}

/// Thousands separators.
pub mod fit {
    pub fn grouped(n: f64) -> String {
        let digits = (n.round() as u64).to_string();
        let mut s = String::new();
        for (i, d) in digits.chars().enumerate() {
            if i > 0 && (digits.len() - i).is_multiple_of(3) {
                s.push(',');
            }
            s.push(d);
        }
        s
    }
}
