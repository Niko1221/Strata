mod app;
mod connect;
mod dashboard;
mod detail;
mod draw;
mod nav;
mod overview;
mod text;
mod view;

use serde_json::Value;

pub use app::{Options, Outcome, run};
pub use connect::ConnectInfo;

/// The plain Overview `strata status` prints: 80 columns by 24 rows, no colour.
pub fn status_text(snapshot: &Value) -> String {
    view::render_view(snapshot, &view::ViewState::status(text::now()))
}

/// One request transition on one line, as `strata logs` prints it.
pub fn activity_line(row: &Value, width: usize) -> String {
    view::activity_label(row, width)
}
