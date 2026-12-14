use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use crate::text::{display_width, safe};

/// Lines of styled text, top to bottom.
pub type Block = Vec<Line<'static>>;

/// The corners and edges of a panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Corners {
    top_left: &'static str,
    top_right: &'static str,
    bottom_left: &'static str,
    bottom_right: &'static str,
}

/// Rounded corners.
pub const ROUNDED: Corners = Corners {
    top_left: "╭",
    top_right: "╮",
    bottom_left: "╰",
    bottom_right: "╯",
};

/// Square corners (the classic Windows console has no rounded ones).
pub const SQUARE: Corners = Corners {
    top_left: "┌",
    top_right: "┐",
    bottom_left: "└",
    bottom_right: "┘",
};

/// Where a panel's title sits in its top edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Title {
    Left,
    Center,
}

/// A colour from `#rrggbb`.
pub const fn rgb(hex: u32) -> Color {
    Color::Rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

/// Dimmed text.
pub fn dim() -> Style {
    Style::new().add_modifier(Modifier::DIM)
}

/// Bold text in `color` (no colour: just bold).
pub fn bold(color: Option<Color>) -> Style {
    let style = Style::new().add_modifier(Modifier::BOLD);
    match color {
        Some(color) => style.fg(color),
        None => style,
    }
}

/// Text in `color`, or plain text without colour.
pub fn tint(color: Option<Color>) -> Style {
    match color {
        Some(color) => Style::new().fg(color),
        None => Style::new(),
    }
}

/// The columns a line takes.
pub fn width(line: &Line<'_>) -> usize {
    line.spans.iter().map(|s| display_width(&s.content)).sum()
}

/// A line cut to `columns`, styles kept.
pub fn crop(line: Line<'static>, columns: usize) -> Line<'static> {
    let mut left = columns;
    let mut spans = Vec::new();
    for span in line.spans {
        if left == 0 {
            break;
        }
        let text = safe(&span.content, left);
        left -= display_width(&text);
        spans.push(Span::styled(text, span.style));
    }
    Line::from(spans).style(line.style)
}

/// A line cut or padded with spaces to exactly `columns`.
pub fn fit(line: Line<'static>, columns: usize) -> Line<'static> {
    let mut cropped = crop(line, columns);
    let used = width(&cropped);
    if used < columns {
        cropped.spans.push(Span::raw(" ".repeat(columns - used)));
    }
    cropped
}

/// A box of `width` columns around `body` with one column of padding inside, and `title` in its top edge.
pub fn panel(
    body: Block,
    title: Option<Line<'static>>,
    align: Title,
    width: usize,
    corners: Corners,
    border: Style,
    height: Option<usize>,
) -> Block {
    let width = width.max(4);
    let inner = width - 4;
    let mut out = Vec::new();
    let mut top = vec![Span::styled(corners.top_left, border)];
    match title {
        Some(title) if width > 4 => {
            let mut text = vec![Span::raw(" ")];
            text.extend(title.spans);
            text.push(Span::raw(" "));
            let label = crop(Line::from(text), width - 4);
            let excess = (width - 4).saturating_sub(crate::draw::width(&label));
            let (before, after) = match align {
                Title::Left => (0, excess),
                Title::Center => (excess / 2, excess - excess / 2),
            };
            top.push(Span::styled("─".repeat(1 + before), border));
            top.extend(label.spans);
            top.push(Span::styled("─".repeat(after + 1), border));
        }
        _ => top.push(Span::styled("─".repeat(width - 2), border)),
    }
    top.push(Span::styled(corners.top_right, border));
    out.push(Line::from(top));
    let rows = height.map_or(body.len(), |h| h.saturating_sub(2));
    let blank = Line::default();
    for i in 0..rows {
        let content = body.get(i).cloned().unwrap_or_else(|| blank.clone());
        let mut spans = vec![Span::styled("│", border), Span::raw(" ")];
        spans.extend(fit(content, inner).spans);
        spans.push(Span::raw(" "));
        spans.push(Span::styled("│", border));
        out.push(Line::from(spans));
    }
    out.push(Line::from(vec![
        Span::styled(corners.bottom_left, border),
        Span::styled("─".repeat(width - 2), border),
        Span::styled(corners.bottom_right, border),
    ]));
    out
}

/// `lines` centred in a block `width` columns wide and `height` rows high.
pub fn centered(lines: Block, width: usize, height: usize) -> Block {
    let top = height.saturating_sub(lines.len()) / 2;
    let mut out: Block = vec![Line::default(); top];
    for line in lines {
        let pad = width.saturating_sub(self::width(&line)) / 2;
        let mut spans = vec![Span::raw(" ".repeat(pad))];
        spans.extend(line.spans);
        out.push(Line::from(spans));
    }
    out
}

/// Blocks side by side, each `widths[i]` columns wide, `gap` spaces apart; a shorter block gets blank lines.
pub fn beside(blocks: Vec<Block>, widths: &[usize], gap: usize) -> Block {
    let rows = blocks.iter().map(Vec::len).max().unwrap_or(0);
    (0..rows)
        .map(|row| {
            let mut spans = Vec::new();
            for (i, block) in blocks.iter().enumerate() {
                if i > 0 {
                    spans.push(Span::raw(" ".repeat(gap)));
                }
                let line = block.get(row).cloned().unwrap_or_default();
                spans.extend(fit(line, widths[i]).spans);
            }
            Line::from(spans)
        })
        .collect()
}

/// Two columns sharing `total` columns in `ratio`, one apart: their content widths, as a ratio grid of `total` columns gives them.
pub fn split(total: usize, ratio: (usize, usize)) -> (usize, usize) {
    let sum = (ratio.0 + ratio.1).max(1);
    let first = (ratio.0 * total).div_ceil(sum).min(total);
    (first.saturating_sub(1), total - first)
}

/// Two blocks in a ratio grid of `total` columns.
pub fn pair(
    total: usize,
    ratio: (usize, usize),
    left: impl FnOnce(usize) -> Block,
    right: impl FnOnce(usize) -> Block,
) -> Block {
    let (a, b) = split(total, ratio);
    beside(vec![left(a), right(b)], &[a, b], 1)
}

/// Every line cut to `columns`.
pub fn cropped(block: Block, columns: usize) -> Block {
    block.into_iter().map(|line| crop(line, columns)).collect()
}

/// The plain text of a block, one line each, trailing spaces dropped.
#[cfg(test)]
pub fn text_of(block: &Block) -> String {
    block
        .iter()
        .map(|line| {
            line.spans
                .iter()
                .map(|s| s.content.as_ref())
                .collect::<String>()
                .trim_end()
                .to_owned()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(text: &str) -> Line<'static> {
        Line::from(text.to_owned())
    }

    #[test]
    fn a_panel_frames_and_pads_its_body() {
        let block = panel(
            vec![plain("hello world")],
            Some(plain("TITLE")),
            Title::Center,
            16,
            ROUNDED,
            Style::new(),
            None,
        );
        assert_eq!(
            text_of(&block),
            "╭─── TITLE ────╮\n│ hello world  │\n╰──────────────╯"
        );
        let left = panel(
            vec![],
            Some(plain("T")),
            Title::Left,
            10,
            SQUARE,
            Style::new(),
            Some(4),
        );
        assert_eq!(
            text_of(&left),
            "┌─ T ────┐\n│        │\n│        │\n└────────┘"
        );
    }

    #[test]
    fn blocks_sit_side_by_side() {
        let joined = beside(
            vec![vec![plain("ab"), plain("c")], vec![plain("xyz")]],
            &[3, 3],
            1,
        );
        assert_eq!(text_of(&joined), "ab  xyz\nc");
        assert_eq!(split(100, (3, 4)), (42, 57));
        assert_eq!(split(10, (1, 1)), (4, 5));
    }

    #[test]
    fn lines_are_cut_by_columns() {
        let line = Line::from(vec![Span::raw("ab"), Span::raw("漢字")]);
        assert_eq!(text_of(&vec![crop(line, 4)]), "ab漢");
    }
}
