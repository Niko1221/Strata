use std::collections::BTreeMap;

use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use serde_json::Value;
use strata_client::telemetry::{card_link, complete_slots};
use strata_client::{Json, finite};

use crate::dashboard::{
    MonitorHistory, Palette, Series, age, current_batch, current_sample, device_role, gib, meter,
    rate_spark, spark, state_label, visual_panel,
};
use crate::draw::{self, Block, Title, panel};
use crate::nav;
use crate::overview::Glyphs;
use crate::text::{field, left, num, number, right, safe, safe_value};
use crate::view::{
    VIEWS, activity_continuity_notice, activity_label, activity_rows, device_stage_line,
    queue_wait, recent_detail_lines, request_detail_lines, request_rows, slot_detail_lines,
};

fn txt(text: impl Into<String>, style: Style) -> Line<'static> {
    Line::from(Span::styled(text.into(), style))
}

fn dim() -> Style {
    draw::dim()
}

/// A detail panel: when its lines do not fit, the last one says there are more.
fn detail_panel(
    mut lines: Block,
    title: &str,
    accent: Option<Color>,
    color: bool,
    width: usize,
    height: usize,
) -> Block {
    let capacity = 1.max(height.saturating_sub(2));
    if lines.len() > capacity {
        lines.truncate(capacity - 1);
        lines.push(txt("… more rows; use Up/Down or filter", dim()));
    }
    visual_panel(lines, title, accent, color, width, Some(height))
}

/// The window of `capacity` rows around `selected`: its start and its rows.
fn window<T: Clone>(rows: &[T], selected: usize, capacity: usize) -> (usize, Vec<T>) {
    let start = selected
        .saturating_sub(capacity / 2)
        .min(rows.len().saturating_sub(capacity));
    (
        start,
        rows.iter().skip(start).take(capacity).cloned().collect(),
    )
}

fn route(row: &Value) -> String {
    let replica = row
        .int("replica")
        .map_or_else(String::new, |r| format!("R{r}/"));
    let slot = row
        .int("slot")
        .map_or_else(|| "--".to_owned(), |s| format!("S{s}"));
    format!("{replica}{slot}")
}

struct Ctx<'a> {
    snapshot: &'a Value,
    history: &'a MonitorHistory,
    heights: (usize, usize, usize),
    live: bool,
    glyphs: Glyphs,
    color: bool,
    palette: Palette,
    width: usize,
}

impl Ctx<'_> {
    fn tint(&self, color: Option<Color>) -> Style {
        if self.color {
            draw::tint(color)
        } else {
            Style::new()
        }
    }

    fn pick(&self, value: Option<f64>) -> Option<f64> {
        if self.live { value } else { None }
    }

    fn series<'s>(&self, series: Option<&'s Series>) -> Option<&'s Series> {
        if self.live { series } else { None }
    }

    fn pair(
        &self,
        ratio: (usize, usize),
        left: (Block, &str, Option<Color>),
        right: (Block, &str, Option<Color>),
        height: usize,
    ) -> Block {
        draw::pair(
            self.width,
            ratio,
            |w| detail_panel(left.0, left.1, left.2, self.color, w, height),
            |w| detail_panel(right.0, right.1, right.2, self.color, w, height),
        )
    }
}

fn request_heading() -> Line<'static> {
    txt(
        "  ID           STATE      ROUTE   PROMPT       OUT   SLOT/s   WAIT   1ST",
        dim(),
    )
}

fn request_line(
    row: &Value,
    ctx: &Ctx<'_>,
    slots: Option<&Vec<Value>>,
    selected: bool,
) -> Line<'static> {
    let state = safe_value(row.key("state"), 10);
    let prompt = if state == "reading" {
        format!(
            "{}/{}",
            num(row.key("prompt_read"), "", 0),
            num(row.key("prompt_tokens"), "", 0)
        )
    } else {
        num(row.key("prompt_tokens"), "", 0)
    };
    let rate = slots
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .find(|slot| slot.key("slot") == row.key("slot") && slot.key("request_id") == row.key("id"))
        .and_then(|slot| slot.num("tok_s"));
    let wait = number(queue_wait(row, ctx.snapshot.num("sampled_at")), "s", 1);
    let first = num(row.key("first_engine_token_s"), "s", 2);
    let line = format!(
        "{} {} {} {} {} {} {}  {}  {}",
        if selected { "▸" } else { " " },
        field(row.key("id"), 12),
        left(&state, 10),
        left(&route(row), 7),
        left(&prompt, 11),
        right(&num(row.key("generated"), "", 0), 5),
        right(&number(ctx.pick(rate), "", 1), 6),
        right(&wait, 5),
        right(&first, 6)
    );
    let shade = match state.as_str() {
        "queued" | "reading" => ctx.palette.amber,
        "decoding" => ctx.palette.green,
        _ => ctx.palette.violet,
    };
    txt(line, ctx.tint(shade))
}

fn detail_lines(kind: &str, row: &Value, ctx: &Ctx<'_>, width: usize) -> Block {
    let lines = match kind {
        "device" => {
            let link = card_link(row, true, true);
            let limit = if ctx.live && !row.key("power_limit").is_null() {
                format!(" of {}", number(ctx.pick(row.num("power_limit")), "W", 0))
            } else {
                String::new()
            };
            let link_text = if link.is_empty() {
                String::new()
            } else {
                format!("  Link {link}")
            };
            let pick_value = |key: &str| {
                if ctx.live {
                    row.key(key).clone()
                } else {
                    Value::Null
                }
            };
            vec![
                format!(
                    "GPU {}  {}",
                    num(row.key("index"), "", 0),
                    safe_value(row.key("name"), 40)
                ),
                format!(
                    "Load {}  VRAM {}/{} GiB",
                    number(ctx.pick(row.num("util")), "%", 0),
                    gib(&pick_value("mem_used")),
                    gib(&pick_value("mem_total"))
                ),
                format!(
                    "Temp {}  Power {}{limit}{link_text}",
                    number(ctx.pick(row.num("temp")), "C", 0),
                    number(ctx.pick(row.num("power")), "W", 0)
                ),
                device_stage_line(ctx.snapshot.key("topology"), row.key("index"), width),
            ]
        }
        "slot" => {
            let mut row = row.clone();
            if !ctx.live {
                row["tok_s"] = Value::Null;
            }
            slot_detail_lines(&row, width)[1..].to_vec()
        }
        "recent" => recent_detail_lines(row, width)[1..].to_vec(),
        _ => request_detail_lines(row, ctx.snapshot.num("sampled_at"), width)[2..].to_vec(),
    };
    lines.into_iter().map(|l| txt(l, Style::new())).collect()
}

#[allow(clippy::too_many_lines)]
fn serving(ctx: &Ctx<'_>, selected: usize, detail: bool, pane: &str, filter: &str) -> Block {
    let snapshot = ctx.snapshot;
    let (work, rates) = (snapshot.key("work"), snapshot.key("rates"));
    let (topology, devices) = (snapshot.key("topology"), snapshot.list("devices"));
    let slots = complete_slots(work);
    let (top_h, mid_h, low_h) = ctx.heights;
    let p = ctx.palette;
    let top_left = vec![
        txt(
            format!(
                "{} ACTIVE    {}/{} SLOTS    {} ENGINE WAIT",
                num(work.key("active"), "", 0),
                num(work.key("occupied_slots"), "", 0),
                num(work.key("slots_effective"), "", 0),
                num(work.key("waiting"), "", 0)
            ),
            ctx.tint(p.green),
        ),
        txt(
            format!(
                "ALL OUTPUT {}  PROMPT {}",
                number(ctx.pick(rates.num("aggregate_output_tok_s")), " tok/s", 1),
                number(ctx.pick(rates.num("prefill_tok_s")), " tok/s", 1)
            ),
            ctx.tint(p.cyan),
        ),
        txt(
            format!(
                "{}  ·  {}",
                safe_value(snapshot.key("model").key("id"), 35),
                safe_value(topology.key("mode"), 25)
            ),
            dim(),
        ),
        txt(
            format!(
                "PANE {}  ·  Tab: devices / requests / groups",
                pane.to_uppercase()
            ),
            ctx.tint(p.amber),
        ),
    ];
    let mut top_right = vec![
        txt(
            format!(
                "{} ROWS/WINDOW processed     {} active",
                number(current_batch(work, "effective_rows_window"), "", 1),
                number(current_batch(work, "batch_active_rows_window"), "", 1)
            ),
            ctx.tint(p.violet),
        ),
        txt(
            format!(
                "{} PRE-ADMIT    {}/{} RESERVED/LIMIT",
                num(work.key("queued"), "", 0),
                num(work.key("admission_reserved"), "", 0),
                num(work.key("admission_limit"), "", 0)
            ),
            ctx.tint(p.amber),
        ),
        txt(
            format!(
                "Recent rows {}    pre-admit {}",
                rate_spark(ctx.series(Some(&ctx.history.batch_rows)), ctx.glyphs),
                rate_spark(ctx.series(Some(&ctx.history.pre_admit)), ctx.glyphs)
            ),
            dim(),
        ),
        txt(
            "Rows/window is an engine sample; queue is before admission.",
            dim(),
        ),
    ];
    let replica_batches = work.list("replica_batches");
    if !replica_batches.is_empty() {
        top_right = replica_batches
            .iter()
            .take(2)
            .map(|row| {
                txt(
                    format!(
                        "R{} ROWS/WIN  {} processed / {} active",
                        num(row.key("replica"), "", 0),
                        number(current_batch(row, "effective_rows_window"), "", 1),
                        number(current_batch(row, "batch_active_rows_window"), "", 1)
                    ),
                    ctx.tint(p.violet),
                )
            })
            .collect();
        top_right.push(txt(
            format!(
                "{} PRE-ADMIT   {}/{} RESERVED/LIMIT",
                num(work.key("queued"), "", 0),
                num(work.key("admission_reserved"), "", 0),
                num(work.key("admission_limit"), "", 0)
            ),
            ctx.tint(p.amber),
        ));
        top_right.push(txt("Replica sample windows are independent.", dim()));
    }
    let (requests, _) = request_rows(snapshot, filter, None);
    let (request_start, request_shown) = window(
        &requests,
        if pane == "requests" { selected } else { 0 },
        1.max(mid_h.saturating_sub(5)),
    );
    let mut flow = vec![request_heading()];
    for (i, row) in request_shown.iter().enumerate() {
        flow.push(request_line(
            row,
            ctx,
            slots,
            pane == "requests" && request_start + i == selected,
        ));
    }
    if requests.is_empty() {
        flow.push(txt(
            if work.key("requests").is_null() {
                "Request identities unavailable"
            } else if !filter.is_empty() {
                "No requests match the filter"
            } else {
                "No active requests"
            },
            dim(),
        ));
    }
    if requests.len() > request_shown.len() {
        flow.push(txt(
            format!(
                "Showing {}-{} of {}; use Requests for the full list",
                request_start + 1,
                request_start + request_shown.len(),
                requests.len()
            ),
            dim(),
        ));
    }
    let mut queue = vec![
        txt(
            format!(
                "PRE-ADMIT   {} {}/{}",
                meter(work.num("queued"), work.num("max_queue"), 20, ctx.glyphs),
                num(work.key("queued"), "", 0),
                num(work.key("max_queue"), "", 0)
            ),
            ctx.tint(p.amber),
        ),
        txt(
            format!(
                "Oldest wait {}   timeout {}",
                num(work.key("oldest_queue_s"), "s", 1),
                num(work.key("queue_timeout_s"), "s", 1)
            ),
            Style::new(),
        ),
        txt(
            format!(
                "Rejected {}   timed out {}   disconnect cancels {}",
                num(work.key("admission_rejected"), "", 0),
                num(work.key("queue_timeouts"), "", 0),
                num(work.key("client_disconnect_cancels"), "", 0)
            ),
            Style::new(),
        ),
        txt("", Style::new()),
        txt("ENGINE SLOT FLOW", dim()),
    ];
    for (state, label, shade) in [
        ("reading", "PREFILL", ctx.tint(p.amber)),
        ("decoding", "DECODE", ctx.tint(p.green)),
        ("idle", "IDLE", dim()),
    ] {
        let count = slots.map(|s| s.iter().filter(|r| r.text("state") == Some(state)).count());
        queue.push(txt(
            format!(
                "{} {}  {}",
                left(label, 8),
                right(
                    &count.map_or_else(|| "--".to_owned(), |c| number(Some(c as f64), "", 0)),
                    3
                ),
                meter(
                    count.map(|c| c as f64),
                    Some(slots.map_or(0, Vec::len) as f64),
                    20,
                    ctx.glyphs
                )
            ),
            shade,
        ));
    }
    queue.push(txt(
        "Groups are pipeline batch groups, not GPU assignments.",
        dim(),
    ));
    let slot_rows = work.list("slots");
    let (slot_start, slot_shown) = window(
        slot_rows,
        if pane == "groups" { selected } else { 0 },
        1.max(low_h.saturating_sub(5)),
    );
    let mut slot_lines = vec![txt(
        "  SLOT  GROUP  STATE       REQUEST      HELD / CONTEXT     SLOT/s",
        dim(),
    )];
    let context = snapshot.key("model").key("context");
    for (i, row) in slot_shown.iter().enumerate() {
        let shade = match row.text("state") {
            Some("decoding") if ctx.color => ctx.tint(p.green),
            Some("reading") if ctx.color => ctx.tint(p.amber),
            _ => dim(),
        };
        slot_lines.push(txt(
            format!(
                "{} S{} G{} {} {} {}/{} {}",
                if pane == "groups" && slot_start + i == selected {
                    "▸"
                } else {
                    " "
                },
                left(&num(row.key("slot"), "", 0), 4),
                left(&num(row.key("group"), "", 0), 5),
                left(&safe_value(row.key("state"), 10), 11),
                field(row.key("request_id"), 12),
                right(&num(row.key("held_tokens"), "", 0), 6),
                left(&num(context, "", 0), 7),
                right(&number(ctx.pick(row.num("tok_s")), "", 1), 6)
            ),
            shade,
        ));
    }
    if slot_rows.is_empty() {
        slot_lines.push(txt("Slot detail unavailable", dim()));
    }
    if slot_rows.len() > slot_shown.len() {
        slot_lines.push(txt(
            format!(
                "Slots {}-{} of {}",
                slot_start + 1,
                slot_start + slot_shown.len(),
                slot_rows.len()
            ),
            dim(),
        ));
    }
    let mut device_lines = Vec::new();
    let (device_start, device_shown) =
        window(devices, if pane == "devices" { selected } else { 0 }, 4);
    for (i, row) in device_shown.iter().enumerate() {
        let pick_value = |key: &str| {
            if ctx.live {
                row.key(key).clone()
            } else {
                Value::Null
            }
        };
        device_lines.push(txt(
            format!(
                "{} GPU {}  {}  {} {}  {}/{}G",
                if pane == "devices" && device_start + i == selected {
                    "▸"
                } else {
                    " "
                },
                num(row.key("index"), "", 0),
                field(row.key("name"), 18),
                left(&device_role(row.int("index"), topology), 4),
                right(&number(ctx.pick(row.num("util")), "%", 0), 4),
                gib(&pick_value("mem_used")),
                gib(&pick_value("mem_total"))
            ),
            ctx.tint(p.green),
        ));
        device_lines.push(txt(
            format!(
                "    {}  VRAM {}",
                meter(ctx.pick(row.num("util")), Some(100.0), 14, ctx.glyphs),
                meter(
                    ctx.pick(row.num("mem_used")),
                    ctx.pick(row.num("mem_total")),
                    13,
                    ctx.glyphs
                )
            ),
            ctx.tint(p.green),
        ));
    }
    if devices.is_empty() {
        device_lines.push(txt("Per-device readings unavailable", dim()));
    }
    if devices.len() > 4 {
        device_lines.push(txt(
            format!(
                "Cards {}-{} of {} · Hardware shows all",
                device_start + 1,
                device_start + device_shown.len(),
                devices.len()
            ),
            dim(),
        ));
    }
    if detail {
        let rows: Vec<&Value> = match pane {
            "devices" => devices.iter().collect(),
            "requests" => requests.clone(),
            _ => slot_rows.iter().collect(),
        };
        if selected < rows.len() {
            let kind = match pane {
                "devices" => "device",
                "requests" => "live",
                _ => "slot",
            };
            let lines = detail_lines(kind, rows[selected], ctx, ctx.width.saturating_sub(70));
            let skip = lines.len().saturating_sub(3);
            device_lines.extend(lines.into_iter().skip(skip));
        }
    }
    let mut out = ctx.pair(
        (1, 1),
        (top_left, "SERVING / REQUEST PRESSURE", p.cyan),
        (top_right, "BATCHING / ADMISSION", p.violet),
        top_h,
    );
    let flow_title = format!("REQUEST FLOW · {} visible", requests.len());
    out.extend(ctx.pair(
        (4, 3),
        (flow, &flow_title, p.cyan),
        (queue, "QUEUE / SLOT PHASES", p.amber),
        mid_h,
    ));
    out.extend(ctx.pair(
        (4, 3),
        (slot_lines, "ENGINE SLOTS / CONTEXT", p.violet),
        (device_lines, "GPU FLEET / FOCUS", p.green),
        low_h,
    ));
    out
}

fn requests_page(ctx: &Ctx<'_>, selected: usize, detail: bool, filter: &str) -> Block {
    let snapshot = ctx.snapshot;
    let (work, rates) = (snapshot.key("work"), snapshot.key("rates"));
    let slots = complete_slots(work);
    let (active, recent) = request_rows(snapshot, filter, None);
    let rows: Vec<(&str, &Value)> = active
        .iter()
        .map(|r| ("live", *r))
        .chain(recent.iter().map(|r| ("recent", *r)))
        .collect();
    let (top_h, mid_h, low_h) = ctx.heights;
    let p = ctx.palette;
    let top_left = vec![
        txt(
            format!(
                "{} LIVE    {} RECENT    {} PRE-ADMIT    {} ENGINE WAIT",
                active.len(),
                recent.len(),
                num(work.key("queued"), "", 0),
                num(work.key("waiting"), "", 0)
            ),
            ctx.tint(p.green),
        ),
        txt(
            format!(
                "{} ALL OUTPUT   {} ANSWER",
                number(ctx.pick(rates.num("aggregate_output_tok_s")), " tok/s", 1),
                number(ctx.pick(rates.num("answer_tok_s")), " tok/s", 1)
            ),
            ctx.tint(p.cyan),
        ),
        txt("IDs and counts only · no prompt or tool text", dim()),
    ];
    let top_right = vec![
        txt(
            format!(
                "Occupied {}/{} slots    Context {} / slot",
                num(work.key("occupied_slots"), "", 0),
                num(work.key("slots_effective"), "", 0),
                num(snapshot.key("model").key("context"), "", 0)
            ),
            ctx.tint(p.violet),
        ),
        txt(
            format!(
                "Oldest queue {}   Last first engine {}",
                num(work.key("oldest_queue_s"), "s", 1),
                recent.first().map_or_else(
                    || "--".to_owned(),
                    |r| num(r.key("first_engine_token_s"), "s", 2)
                )
            ),
            Style::new(),
        ),
        txt("Up/Down selects · Enter opens detail · / filters", dim()),
    ];
    let (live_start, live_shown) = window(
        &active,
        if selected < active.len() { selected } else { 0 },
        1.max(mid_h.saturating_sub(5)),
    );
    let mut live_lines = vec![request_heading()];
    for (i, row) in live_shown.iter().enumerate() {
        live_lines.push(request_line(row, ctx, slots, live_start + i == selected));
    }
    if active.is_empty() {
        live_lines.push(txt(
            if filter.is_empty() {
                "No live request summaries"
            } else {
                "No live requests match the filter"
            },
            dim(),
        ));
    }
    if active.len() > live_shown.len() {
        live_lines.push(txt(
            format!(
                "Showing {}-{} of {}",
                live_start + 1,
                live_start + live_shown.len(),
                active.len()
            ),
            dim(),
        ));
    }
    let mut recent_lines = vec![txt(
        "  ID           FINISH      IN   CACHE   OUT   TIME   FIRST",
        dim(),
    )];
    let (recent_start, recent_shown) = window(
        &recent,
        selected.saturating_sub(active.len()),
        1.max(low_h.saturating_sub(4)),
    );
    for (i, row) in recent_shown.iter().enumerate() {
        recent_lines.push(txt(
            format!(
                "{} {} {} {} {} {} {} {}",
                if selected == active.len() + recent_start + i {
                    "▸"
                } else {
                    " "
                },
                field(row.key("id"), 12),
                left(&safe_value(row.key("finish"), 10), 11),
                right(&num(row.key("prompt_tokens"), "", 0), 6),
                right(&num(row.key("reused"), "", 0), 5),
                right(&num(row.key("output_tokens"), "", 0), 5),
                right(&num(row.key("duration_s"), "s", 1), 6),
                right(&num(row.key("first_engine_token_s"), "s", 2), 5)
            ),
            dim(),
        ));
    }
    if recent.is_empty() {
        recent_lines.push(txt("No completed request summaries retained", dim()));
    }
    if recent.len() > recent_shown.len() {
        recent_lines.push(txt(
            format!(
                "Showing {}-{} of {}",
                recent_start + 1,
                recent_start + recent_shown.len(),
                recent.len()
            ),
            dim(),
        ));
    }
    let mut detail_block = Vec::new();
    if rows.is_empty() {
        detail_block.push(txt(
            "Select a request to inspect its redacted telemetry",
            dim(),
        ));
    } else {
        let (kind, row) = rows[selected.min(rows.len() - 1)];
        detail_block.push(txt(
            format!(
                "{}  ·  {}",
                safe_value(row.key("id"), 28),
                kind.to_uppercase()
            ),
            ctx.tint(p.green),
        ));
        if detail {
            detail_block.extend(detail_lines(kind, row, ctx, ctx.width / 2));
        } else if kind == "live" {
            detail_block.push(txt(
                format!(
                    "{}  ·  {}  ·  {} prompt tokens",
                    safe_value(row.key("state"), 12),
                    route(row),
                    num(row.key("prompt_tokens"), "", 0)
                ),
                Style::new(),
            ));
            detail_block.push(txt(
                format!(
                    "{} output  ·  wait {}",
                    num(row.key("generated"), "", 0),
                    number(queue_wait(row, snapshot.num("sampled_at")), "s", 1)
                ),
                Style::new(),
            ));
        } else {
            detail_block.push(txt(
                format!(
                    "{}  ·  {} output tokens",
                    safe_value(row.key("finish"), 12),
                    num(row.key("output_tokens"), "", 0)
                ),
                Style::new(),
            ));
            detail_block.push(txt(
                format!("Duration {}", num(row.key("duration_s"), "s", 2)),
                Style::new(),
            ));
        }
    }
    detail_block.push(txt("Read only. Request text is never collected.", dim()));
    if !detail {
        detail_block.push(txt("Enter expands the selected row", dim()));
    }
    let mut out = ctx.pair(
        (1, 1),
        (top_left, "REQUESTS / CONCURRENCY", p.cyan),
        (top_right, "LATENCY / CONTEXT", p.amber),
        top_h,
    );
    out.extend(detail_panel(
        live_lines,
        &format!("IN FLIGHT · {}", active.len()),
        p.green,
        ctx.color,
        ctx.width,
        mid_h,
    ));
    let recent_title = format!("RECENTLY FINISHED · {}", recent.len());
    out.extend(ctx.pair(
        (1, 1),
        (recent_lines, &recent_title, p.violet),
        (detail_block, "SELECTED REQUEST", p.cyan),
        low_h,
    ));
    out
}

#[allow(clippy::too_many_lines)]
fn engine(ctx: &Ctx<'_>) -> Block {
    let snapshot = ctx.snapshot;
    let (model, work) = (snapshot.key("model"), snapshot.key("work"));
    let (rates, topology) = (snapshot.key("rates"), snapshot.key("topology"));
    let slots = complete_slots(work);
    let (top_h, mid_h, low_h) = ctx.heights;
    let p = ctx.palette;
    let top_left = vec![
        txt(
            format!(
                "{}    {} SELECTED GPUS",
                safe_value(topology.key("mode"), 30),
                number(Some(topology.list("selected_devices").len() as f64), "", 0)
            ),
            ctx.tint(p.cyan),
        ),
        txt(
            format!(
                "{}/{} SLOTS   {} BATCH GROUPS   {} CONTEXT",
                num(work.key("occupied_slots"), "", 0),
                num(work.key("slots_effective"), "", 0),
                num(work.key("groups"), "", 0),
                num(model.key("context"), "", 0)
            ),
            ctx.tint(p.violet),
        ),
        txt(
            "Layer mapping is from the engine start log when available.",
            dim(),
        ),
    ];
    let top_right = vec![
        txt(
            format!(
                "ANSWER {}   PROMPT {}",
                number(ctx.pick(rates.num("answer_tok_s")), " tok/s", 1),
                number(ctx.pick(rates.num("prefill_tok_s")), " tok/s", 1)
            ),
            ctx.tint(p.cyan),
        ),
        txt(
            format!(
                "ROWS/WIN {} processed / {} active",
                number(current_batch(work, "effective_rows_window"), "", 1),
                number(current_batch(work, "batch_active_rows_window"), "", 1)
            ),
            ctx.tint(p.amber),
        ),
        txt("Host in-flight span is not GPU kernel utilization.", dim()),
    ];
    let mut stages = Vec::new();
    let samples: BTreeMap<String, &Value> = work
        .list("replica_stage_samples")
        .iter()
        .map(|row| (row.key("replica").to_string(), row))
        .collect();
    let plans = topology.list("replica_stages");
    if !plans.is_empty() {
        for entry in plans {
            let sample = samples.get(&entry.key("replica").to_string()).copied();
            let fresh = sample.is_some_and(|s| current_sample(s, "stage_sample_age_s")) && ctx.live;
            let measured: Vec<&Value> = if fresh {
                sample
                    .map(|s| s.list("stage_in_flight").iter().collect())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            stages.push(txt(
                format!(
                    "R{}  stage host span · {} window",
                    num(entry.key("replica"), "", 0),
                    number(
                        if fresh {
                            sample.and_then(|s| s.num("stage_sample_span_s"))
                        } else {
                            None
                        },
                        "s",
                        1
                    )
                ),
                ctx.tint(p.violet),
            ));
            for stage in entry.list("stages") {
                let value = measured
                    .iter()
                    .find(|m| m.key("stage") == stage.key("stage"))
                    .and_then(|m| m.num("percent"));
                stages.push(txt(
                    format!(
                        "  S{} GPU {} L{}-{} {} {}",
                        left(&num(stage.key("stage"), "", 0), 2),
                        left(&num(stage.key("device_index"), "", 0), 2),
                        num(stage.key("layer_start"), "", 0),
                        left(&num(stage.key("layer_end"), "", 0), 7),
                        meter(value, Some(100.0), 16, ctx.glyphs),
                        number(value, "%", 0)
                    ),
                    ctx.tint(p.violet),
                ));
            }
        }
    } else if !topology.list("stages").is_empty() {
        let fresh = current_sample(work, "stage_sample_age_s") && ctx.live;
        let measured: Vec<&Value> = if fresh {
            work.list("stage_in_flight").iter().collect()
        } else {
            Vec::new()
        };
        for stage in topology.list("stages") {
            let value = measured
                .iter()
                .find(|m| m.key("stage") == stage.key("stage"))
                .and_then(|m| m.num("percent"));
            stages.push(txt(
                format!(
                    "S{} GPU {} LAYERS {}-{} {} {}",
                    left(&num(stage.key("stage"), "", 0), 2),
                    left(&num(stage.key("device_index"), "", 0), 2),
                    right(&num(stage.key("layer_start"), "", 0), 3),
                    left(&num(stage.key("layer_end"), "", 0), 4),
                    meter(value, Some(100.0), 18, ctx.glyphs),
                    right(&number(value, "%", 0), 4)
                ),
                ctx.tint(p.violet),
            ));
        }
    } else {
        stages.push(txt("Stage/layer mapping unavailable", dim()));
    }
    stages.push(txt(
        "Host poll delay is included; this is not kernel occupancy.",
        dim(),
    ));
    let mut batch = vec![
        txt(
            format!(
                "Engine rows/window  {} processed  {} active",
                number(current_batch(work, "effective_rows_window"), "", 1),
                number(current_batch(work, "batch_active_rows_window"), "", 1)
            ),
            ctx.tint(p.amber),
        ),
        txt(
            format!(
                "Trend {}",
                rate_spark(ctx.series(Some(&ctx.history.batch_rows)), ctx.glyphs)
            ),
            dim(),
        ),
        txt(
            format!(
                "Sample {} windows / {}  age {}",
                num(work.key("batch_sample_windows"), "", 0),
                num(work.key("batch_sample_span_s"), "s", 1),
                num(work.key("batch_sample_age_s"), "s", 1)
            ),
            Style::new(),
        ),
        txt("", Style::new()),
    ];
    for row in work.list("replica_batches").iter().take(6) {
        let current = current_sample(row, "batch_sample_age_s") && ctx.live;
        batch.push(txt(
            format!(
                "R{}  {} processed / {} active    age {}",
                num(row.key("replica"), "", 0),
                number(
                    if current {
                        row.num("effective_rows_window")
                    } else {
                        None
                    },
                    "",
                    1
                ),
                number(
                    if current {
                        row.num("batch_active_rows_window")
                    } else {
                        None
                    },
                    "",
                    1
                ),
                num(row.key("batch_sample_age_s"), "s", 1)
            ),
            ctx.tint(p.amber),
        ));
    }
    batch.push(txt("", Style::new()));
    batch.push(txt(
        format!(
            "{} engine waiting  ·  {} before admission",
            num(work.key("waiting"), "", 0),
            num(work.key("queued"), "", 0)
        ),
        Style::new(),
    ));
    batch.push(txt(
        "Rows/window counts engine batch work, not requests.",
        dim(),
    ));
    let context = model.num("context");
    let mut contexts = vec![txt(
        "SLOT   STATE      HELD / CAPACITY                  REQUEST",
        dim(),
    )];
    match slots {
        None => contexts.push(txt("Complete slot map unavailable", dim())),
        Some(slots) => {
            for row in slots.iter().take(1.max(low_h.saturating_sub(5))) {
                let held = match (ctx.live, row.text("state")) {
                    (true, Some("idle")) => Some(0.0),
                    (true, _) => row.num("held_tokens"),
                    _ => None,
                };
                let shade = match row.text("state") {
                    Some("decoding") if ctx.color => ctx.tint(p.green),
                    Some("reading") if ctx.color => ctx.tint(p.amber),
                    _ => dim(),
                };
                contexts.push(txt(
                    format!(
                        "S{} {} {} {}/{} {}",
                        left(&num(row.key("slot"), "", 0), 4),
                        left(&safe_value(row.key("state"), 10), 10),
                        meter(held, context, 14, ctx.glyphs),
                        right(&number(held, "", 0), 6),
                        left(&number(context, "", 0), 7),
                        field(row.key("request_id"), 12)
                    ),
                    shade,
                ));
            }
        }
    }
    let note = vec![
        txt("MEASUREMENT SOURCES", ctx.tint(p.cyan)),
        txt("Layer ranges    engine start log", Style::new()),
        txt("Stage in-flight host scheduling sample", Style::new()),
        txt("GPU load        device sensor; see Hardware", Style::new()),
        txt(
            "Batch rows      engine window; may be unavailable",
            Style::new(),
        ),
        txt("Context         held tokens in active slot", Style::new()),
        txt("", Style::new()),
        txt("Pipeline groups are concurrency partitions.", dim()),
        txt("They do not identify GPU assignments.", dim()),
    ];
    let mut out = ctx.pair(
        (1, 1),
        (top_left, "ENGINE / TOPOLOGY", p.cyan),
        (top_right, "ENGINE / PERFORMANCE", p.amber),
        top_h,
    );
    out.extend(ctx.pair(
        (1, 1),
        (stages, "STAGES / HOST SPAN", p.violet),
        (batch, "BATCH WINDOW", p.amber),
        mid_h,
    ));
    out.extend(ctx.pair(
        (4, 3),
        (contexts, "SLOT CONTEXTS", p.green),
        (note, "READING THE NUMBERS", p.cyan),
        low_h,
    ));
    out
}

fn device_lines(row: &Value, selected: bool, ctx: &Ctx<'_>) -> Block {
    let index = row.int("index");
    let p = ctx.palette;
    let pick_value = |key: &str| {
        if ctx.live {
            row.key(key).clone()
        } else {
            Value::Null
        }
    };
    vec![
        txt(
            format!(
                "{} GPU {}  {}  {} {}   {}   {}",
                if selected { "▸" } else { " " },
                left(&num(row.key("index"), "", 0), 2),
                field(row.key("name"), 20),
                left(&device_role(index, ctx.snapshot.key("topology")), 4),
                right(&number(ctx.pick(row.num("util")), "%", 0), 4),
                right(&number(ctx.pick(row.num("temp")), "C", 0), 4),
                right(&number(ctx.pick(row.num("power")), "W", 0), 5)
            ),
            ctx.tint(p.green),
        ),
        txt(
            format!(
                "  LOAD {}   VRAM {}  {}/{}G",
                meter(ctx.pick(row.num("util")), Some(100.0), 14, ctx.glyphs),
                meter(
                    finite(&pick_value("mem_used")),
                    finite(&pick_value("mem_total")),
                    12,
                    ctx.glyphs
                ),
                gib(&pick_value("mem_used")),
                gib(&pick_value("mem_total"))
            ),
            ctx.tint(p.green),
        ),
        txt(
            format!(
                "  RECENT {}  VRAM {}",
                spark(
                    ctx.series(index.and_then(|i| ctx.history.device_util.get(&i))),
                    ctx.glyphs,
                    17
                ),
                spark(
                    ctx.series(index.and_then(|i| ctx.history.device_vram.get(&i))),
                    ctx.glyphs,
                    15
                )
            ),
            dim(),
        ),
    ]
}

fn hardware_page(ctx: &Ctx<'_>, selected: usize, detail: bool) -> Block {
    let snapshot = ctx.snapshot;
    let (devices, topology) = (snapshot.list("devices"), snapshot.key("topology"));
    let ram = snapshot.key("ram");
    let (top_h, mid_h, low_h) = ctx.heights;
    let p = ctx.palette;
    let count = devices.len();
    let watts: Vec<Option<f64>> = devices.iter().map(|r| r.num("power")).collect();
    let total_watts = if !watts.is_empty() && watts.iter().all(Option::is_some) {
        Some(watts.iter().flatten().sum::<f64>())
    } else {
        None
    };
    let top_left = vec![
        txt(
            format!(
                "{count} GPU DEVICES     {} TOTAL BOARD POWER",
                number(ctx.pick(total_watts), " W", 0)
            ),
            ctx.tint(p.green),
        ),
        txt(
            format!(
                "{}   selected {}",
                safe_value(topology.key("mode"), 34),
                number(Some(topology.list("selected_devices").len() as f64), "", 0)
            ),
            dim(),
        ),
        txt("Per-card values come from device sensors.", dim()),
    ];
    let used = if ctx.live {
        ram.key("used").clone()
    } else {
        Value::Null
    };
    let total = if ctx.live {
        ram.key("total").clone()
    } else {
        Value::Null
    };
    let first = devices.first().and_then(|d| d.int("index"));
    let top_right = vec![
        txt(
            format!(
                "HOST RAM {}/{} GiB  {}",
                gib(&used),
                gib(&total),
                meter(finite(&used), finite(&total), 20, ctx.glyphs)
            ),
            ctx.tint(p.violet),
        ),
        txt(
            format!(
                "GPU load history  {}",
                rate_spark(
                    if ctx.live {
                        first.and_then(|i| ctx.history.device_util.get(&i))
                    } else {
                        None
                    },
                    ctx.glyphs
                )
            ),
            dim(),
        ),
        txt("↑↓ select GPU  ·  Enter placement details", dim()),
    ];
    let page = (selected / 4 * 4).min(count.saturating_sub(4));
    let shown: Vec<&Value> = devices.iter().skip(page).take(4).collect();
    let mut columns: [Block; 2] = [Vec::new(), Vec::new()];
    for (offset, row) in shown.iter().enumerate() {
        let column = &mut columns[offset / 2];
        column.extend(device_lines(row, page + offset == selected, ctx));
        column.push(txt("", Style::new()));
    }
    if devices.is_empty() {
        columns[0].push(txt("Per-device sensor readings unavailable", dim()));
    }
    for column in &mut columns {
        column.push(txt(
            if count > 0 {
                format!("Showing GPU {}-{} of {count}", page + 1, page + shown.len())
            } else {
                "No selected cards reported".to_owned()
            },
            dim(),
        ));
    }
    let mut trends = vec![txt("GPU     UTILIZATION TREND           VRAM TREND", dim())];
    for row in devices.iter().take(1.max(low_h.saturating_sub(5))) {
        let index = row.int("index");
        trends.push(txt(
            format!(
                "GPU {} {} {}",
                left(&num(row.key("index"), "", 0), 3),
                left(
                    &spark(
                        ctx.series(index.and_then(|i| ctx.history.device_util.get(&i))),
                        ctx.glyphs,
                        22
                    ),
                    23
                ),
                spark(
                    ctx.series(index.and_then(|i| ctx.history.device_vram.get(&i))),
                    ctx.glyphs,
                    18
                )
            ),
            ctx.tint(p.green),
        ));
    }
    if devices.is_empty() {
        trends.push(txt("History unavailable", dim()));
    }
    trends.push(txt("Gaps in the sparkline mark missing samples.", dim()));
    let mut focus = Vec::new();
    if devices.is_empty() {
        focus.push(txt("Select a GPU when sensors become available", dim()));
    } else {
        let row = &devices[selected.min(count - 1)];
        let lines = detail_lines("device", row, ctx, ctx.width / 2);
        let keep = if detail { lines.len() } else { 3 };
        focus.extend(lines.into_iter().take(keep));
    }
    focus.push(txt("", Style::new()));
    focus.push(txt(
        format!("HOST RAM   {}/{} GiB", gib(&used), gib(&total)),
        Style::new(),
    ));
    focus.push(txt(
        meter(finite(&used), finite(&total), 24, ctx.glyphs),
        ctx.tint(p.violet),
    ));
    focus.push(txt(
        "Placement follows the resolved engine log when reported.",
        dim(),
    ));
    if !detail {
        focus.push(txt(
            "Enter expands selection; Tab changes Serving pane.",
            dim(),
        ));
    }
    let [column_a, column_b] = columns;
    let mut out = ctx.pair(
        (1, 1),
        (top_left, "HARDWARE / GPU FLEET", p.green),
        (top_right, "HOST MEMORY / NAVIGATION", p.violet),
        top_h,
    );
    out.extend(ctx.pair(
        (1, 1),
        (column_a, "GPU CARDS / A", p.green),
        (column_b, "GPU CARDS / B", p.green),
        mid_h,
    ));
    out.extend(ctx.pair(
        (1, 1),
        (trends, "SENSOR HISTORY", p.cyan),
        (focus, "SELECTED DEVICE", p.violet),
        low_h,
    ));
    out
}

fn logs_page(ctx: &Ctx<'_>, filter: &str) -> Block {
    let snapshot = ctx.snapshot;
    let activity = snapshot.key("activity");
    let events = activity_rows(snapshot, filter);
    let (top_h, mid_h, low_h) = ctx.heights;
    let p = ctx.palette;
    let top_left = vec![
        txt(
            format!(
                "{} VISIBLE EVENTS    LAST SEQ {}",
                events.len(),
                num(activity.key("last_seq"), "", 0)
            ),
            ctx.tint(p.cyan),
        ),
        txt(
            "Recent request activity · redacted IDs and lifecycle",
            dim(),
        ),
        txt(
            "This is a recent telemetry ring, not durable server logs.",
            dim(),
        ),
    ];
    let notice = activity_continuity_notice(snapshot);
    let top_right = vec![
        txt(
            format!(
                "CONTINUITY  {}",
                notice
                    .clone()
                    .unwrap_or_else(|| "No gap reported".to_owned())
            ),
            if notice.is_some() {
                ctx.tint(p.amber)
            } else {
                Style::new()
            },
        ),
        txt(
            format!("Server source {}", safe_value(snapshot.key("source"), 34)),
            Style::new(),
        ),
        txt("/ filters by request ID, event, or outcome", dim()),
    ];
    let mut timeline = vec![txt(
        "SEQ     TIME      REQUEST ID        EVENT / OUTCOME",
        dim(),
    )];
    if !activity.is_true("available") {
        timeline.push(txt("Request activity unavailable on this server", dim()));
    } else if events.is_empty() {
        timeline.push(txt(
            if filter.is_empty() {
                "No transitions retained"
            } else {
                "No events match the filter"
            },
            dim(),
        ));
    } else {
        let room = 1.max(mid_h.saturating_sub(4));
        for row in &events[events.len().saturating_sub(room)..] {
            let event = safe_value(row.key("event"), 16);
            let shade = match event.as_str() {
                "cancelled" | "error" | "rejected" => p.red,
                "finished" | "first_token" => p.green,
                "queued" | "reading" => p.amber,
                _ => p.cyan,
            };
            timeline.push(txt(activity_label(row, 95), ctx.tint(shade)));
        }
        if events.len() as i64 > mid_h as i64 - 4 {
            timeline.push(txt(
                format!(
                    "Newest {} of {} events shown",
                    mid_h as i64 - 4,
                    events.len()
                ),
                dim(),
            ));
        }
    }
    let mut by_request: Vec<(String, Vec<String>)> = Vec::new();
    for row in &events {
        let ident = safe_value(row.key("request_id"), 12);
        let event = safe_value(row.key("event"), 12);
        match by_request.iter_mut().find(|(id, _)| *id == ident) {
            Some((_, states)) => states.push(event),
            None => by_request.push((ident, vec![event])),
        }
    }
    let mut flow = vec![txt("REQUEST ID      OBSERVED LIFECYCLE", dim())];
    let room = 1.max(low_h.saturating_sub(5));
    for (ident, states) in &by_request[by_request.len().saturating_sub(room)..] {
        let tail = &states[states.len().saturating_sub(5)..];
        flow.push(txt(
            format!("{} {}", left(ident, 14), tail.join(" → ")),
            ctx.tint(p.cyan),
        ));
    }
    if by_request.is_empty() {
        flow.push(txt("No request lifecycle available", dim()));
    }
    flow.push(txt(
        "Only events retained in the current ring appear here.",
        dim(),
    ));
    let limits = vec![
        txt("PRIVACY / RETENTION", ctx.tint(p.violet)),
        txt(
            "Request IDs are bounded telemetry identifiers.",
            Style::new(),
        ),
        txt(
            "Prompt bodies, output text and tool content are absent.",
            Style::new(),
        ),
        txt("The ring may roll over between polls.", Style::new()),
        txt("A sequence gap means events were missed.", Style::new()),
        txt("", Style::new()),
        txt(
            format!("Newest sequence {}", num(activity.key("last_seq"), "", 0)),
            Style::new(),
        ),
        txt(
            format!("Visible after filter {}", events.len()),
            Style::new(),
        ),
        txt("Use strata logs for a one-shot redacted snapshot.", dim()),
    ];
    let mut out = ctx.pair(
        (1, 1),
        (top_left, "LOGS / REQUEST ACTIVITY", p.cyan),
        (top_right, "CONTINUITY / SOURCE", p.amber),
        top_h,
    );
    out.extend(detail_panel(
        timeline,
        "RECENT EVENT TIMELINE",
        p.green,
        ctx.color,
        ctx.width,
        mid_h,
    ));
    out.extend(ctx.pair(
        (1, 1),
        (flow, "REQUEST LIFECYCLES", p.cyan),
        (limits, "WHAT THIS VIEW CONTAINS", p.violet),
        low_h,
    ));
    out
}

/// What a detail page draws besides the snapshot.
pub struct Look<'a> {
    pub view: usize,
    pub width: usize,
    pub height: usize,
    pub connection: &'a str,
    pub state: &'a str,
    pub frozen: bool,
    pub filter: &'a str,
    pub glyphs: Glyphs,
    pub color: bool,
    pub light: bool,
    pub selected: usize,
    pub detail: bool,
    pub pane: &'a str,
    pub connect: bool,
    pub now: f64,
}

/// The five wide pages (Serving to Logs) in the visual Overview's panel language.
pub fn render_detail(snapshot: &Value, history: &MonitorHistory, look: &Look<'_>) -> Block {
    let palette = Palette::new(look.color, look.light);
    let (state, live) = state_label(snapshot, look.state, look.frozen, look.now);
    let active = if state == "LIVE" {
        palette.green
    } else if state.contains("STALE") {
        palette.amber
    } else {
        palette.red
    };
    let view = VIEWS[look.view.clamp(1, 5)];
    let heading = Line::from(vec![
        Span::styled(
            format!("STRATA  /  {}", view.to_uppercase()),
            draw::bold(palette.cyan),
        ),
        Span::raw("   "),
        Span::styled(
            state.clone(),
            if look.color {
                draw::bold(active)
            } else {
                draw::bold(None)
            },
        ),
        Span::raw(format!(
            "   {}",
            safe(look.connection, look.width.saturating_sub(48))
        )),
    ]);
    let header = panel(
        vec![heading],
        None,
        Title::Left,
        look.width,
        crate::dashboard::corners(look.glyphs),
        if look.color {
            draw::tint(active)
        } else {
            Style::new()
        },
        None,
    );
    let hints = format!(
        "Tab pane  ↑↓ select  Enter detail  / filter  age {}",
        number(age(snapshot, look.now), "s", 1)
    );
    let mut footer = nav::styled(
        look.view.clamp(1, 5),
        24.max(look.width.saturating_sub(hints.chars().count() + 5)),
        look.connect,
        if look.color {
            draw::tint(palette.cyan)
        } else {
            Style::new()
        },
    );
    footer.spans.push(Span::raw("   "));
    footer.spans.push(Span::styled(hints, dim()));
    let top_h = if look.height >= 40 { 6 } else { 5 };
    let room = look.height.saturating_sub(4 + top_h);
    let mid_h = room / 2
        + if matches!(view, "serving" | "requests" | "logs") {
            3
        } else {
            1
        };
    let low_h = room.saturating_sub(mid_h);
    let ctx = Ctx {
        snapshot,
        history,
        heights: (top_h, mid_h, low_h),
        live,
        glyphs: look.glyphs,
        color: look.color,
        palette,
        width: look.width,
    };
    let body = match view {
        "serving" => serving(&ctx, look.selected, look.detail, look.pane, look.filter),
        "requests" => requests_page(&ctx, look.selected, look.detail, look.filter),
        "engine" => engine(&ctx),
        "hardware" => hardware_page(&ctx, look.selected, look.detail),
        _ => logs_page(&ctx, look.filter),
    };
    let mut out = header;
    out.extend(body);
    out.push(footer);
    draw::cropped(out, look.width)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn every_page_fits_a_wide_window() {
        let snapshot = json!({
            "sampled_at": 1000.0, "instance": {"id": "i1"}, "model": {"id": "m", "loaded": true, "context": 4096},
            "work": {"slots_effective": 1, "slots": [{"slot": 0, "group": 0, "state": "decoding", "request_id": "r1", "held_tokens": 10}],
                     "requests": [{"id": "r1", "state": "decoding", "slot": 0}]},
            "devices": [{"index": 0, "name": "RTX", "util": 50, "mem_used": 1, "mem_total": 2}],
            "topology": {}, "activity": {"available": true, "last_seq": 1,
                "events": [{"seq": 1, "at": 1000, "request_id": "0123456789ab", "event": "queued"}]},
        });
        let mut history = MonitorHistory::default();
        history.add(&snapshot, None);
        for (view, name) in VIEWS.iter().enumerate().skip(1) {
            let look = Look {
                view,
                width: 130,
                height: 38,
                connection: "http://127.0.0.1:1",
                state: "connected",
                frozen: false,
                filter: "",
                glyphs: Glyphs::Unicode,
                color: true,
                light: false,
                selected: 0,
                detail: true,
                pane: "requests",
                connect: true,
                now: 1001.0,
            };
            let block = render_detail(&snapshot, &history, &look);
            let text = draw::text_of(&block);
            assert!(
                block.iter().all(|l| draw::width(l) <= 130),
                "{view}\n{text}"
            );
            assert!(text.contains(&format!("STRATA  /  {}", name.to_uppercase())));
        }
    }
}
