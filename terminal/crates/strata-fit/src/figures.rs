use std::collections::HashMap;
use std::sync::LazyLock;

use serde::Deserialize;

/// The figures of the fit rules: `terminal/data/fit.json`, which the Python code reads too.
pub static FIGURES: LazyLock<Figures> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../data/fit.json"))
        .expect("data/fit.json holds the fit figures")
});

#[derive(Deserialize)]
pub struct Figures {
    pub gpu: Gpu,
    pub label: Label,
}

/// Which graphics cards a model uses.
#[derive(Deserialize)]
pub struct Gpu {
    pub dense_gb: f64,
    pub system_room_gb: f64,
    pub dense_extra_gb: f64,
    pub split_card_overhead_gb: f64,
    pub split_min_vram_gb: f64,
    pub split_prompt_vram_gb: f64,
    pub min_card_gb: f64,
    pub fits_spare_ram_gb: f64,
    pub ssd_bounce_ring_gb: f64,
    pub ssd_min_ram_lru_gb: f64,
    pub split_prompt_gain: String,
    pub backend_vendor: HashMap<String, String>,
    pub vendor_name: HashMap<String, String>,
    pub strix_q4_model: String,
    pub strix_q4_note: String,
    pub unsloth: Unsloth,
}

/// The Qwen3.8-Flash-Next Unsloth sets.
#[derive(Deserialize)]
pub struct Unsloth {
    pub total_expert_pairs: i64,
    pub kv_bytes_per_token: HashMap<String, i64>,
    pub adapt_min_coverage: f64,
    pub adapt_max_coverage: f64,
    pub quants: HashMap<String, Quant>,
}

/// One Unsloth set's sizes.
#[derive(Deserialize)]
pub struct Quant {
    pub arena_gb: f64,
    pub dense_gb: f64,
    pub avg_expert_mib: f64,
    pub max_expert_mib: f64,
}

/// The fit label of a model.
#[derive(Deserialize)]
pub struct Label {
    pub fits: String,
    pub slower: String,
    pub table_bytes: HashMap<String, i64>,
    pub big_unsloth: Vec<String>,
    pub big_table_bytes: i64,
    pub pack_gb: Vec<Pack>,
}

/// A set whose download is not the files that run, and the size of what runs.
#[derive(Deserialize)]
pub struct Pack {
    pub family: String,
    pub model: String,
    pub gb: f64,
}

#[cfg(test)]
mod tests {
    use super::FIGURES;

    #[test]
    fn the_shared_figures_are_read() {
        assert_eq!(FIGURES.gpu.dense_gb, 5.0);
        assert_eq!(FIGURES.gpu.unsloth.quants.len(), 14);
        assert_eq!(FIGURES.label.slower, "may run slower");
    }
}
