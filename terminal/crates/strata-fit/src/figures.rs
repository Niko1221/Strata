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
    pub vram: Vram,
    pub own_path: OwnPath,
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

/// Whether a start fits one card, and what is moved off it when it does not.
#[derive(Deserialize)]
pub struct Vram {
    pub chunk_steps: Vec<i64>,
    pub reserve_floor_mib: i64,
    pub auto_chunk: i64,
    pub min_slots: f64,
    pub slot_mib: f64,
    pub margin_mib: f64,
    pub head_mib: f64,
    pub session_fixed_mib: f64,
    pub attention_layers: i64,
    pub kv_bytes: HashMap<String, i64>,
    pub kv_measured_factor: f64,
    pub prompt_base_mib: f64,
    pub prompt_per_token_mib: f64,
    pub gap_mib: HashMap<String, f64>,
    pub gap_other_mib: f64,
    pub min_card_gb: f64,
    pub base_mib: Vec<Base>,
    pub base_generic_mib: f64,
    pub base_slotted_mib: Vec<SlottedBase>,
    pub slot_slotted_mib: f64,
    pub working_cache: WorkingCache,
    pub single_measured_vendors: Vec<String>,
    pub drafter_delta_mib: HashMap<String, f64>,
    pub knobs: HashMap<String, Vec<String>>,
    pub note_slow: String,
    pub slot_run_min: f64,
    pub kv_resident_min: i64,
    pub kv_resident_steps: Vec<i64>,
    pub stream_extra_bytes: i64,
    pub slots_max: i64,
    pub default_context: i64,
    pub default_reserve_mib: i64,
    pub stop_patterns: Vec<String>,
    pub engine_line: String,
    pub not_a_stop: String,
}

/// A model's base, found by a part of its name.
#[derive(Deserialize)]
pub struct Base {
    pub model: String,
    pub mib: f64,
}

/// A base measured on one vendor's cards.
#[derive(Deserialize)]
pub struct SlottedBase {
    pub vendor: String,
    pub model: String,
    pub mib: f64,
}

/// The expert cache an engine calls working with request slots.
#[derive(Deserialize)]
pub struct WorkingCache {
    pub vendors: Vec<String>,
    pub slots: f64,
    pub blob_mib: f64,
}

/// Which conversation context fits a card on the Qwen3.6 engine path.
#[derive(Deserialize)]
pub struct OwnPath {
    pub bytes_per_token: i64,
    pub state_bytes: f64,
    pub base_gib: f64,
    pub dense_gib: f64,
    pub families: Vec<Family>,
}

/// A family of that engine path and its sizes.
#[derive(Deserialize)]
pub struct Family {
    pub name: String,
    pub sizes: Vec<Size>,
}

/// One size: its hybrid minimum, and its dense weights when they differ from those in the base.
#[derive(Deserialize)]
pub struct Size {
    pub model: String,
    pub hybrid_mib: f64,
    pub dense_gib: Option<f64>,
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
