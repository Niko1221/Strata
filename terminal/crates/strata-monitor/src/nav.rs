use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

/// The view names, full and short.
const NAMES: [&str; 7] = [
    "Overview", "Serving", "Requests", "Engine", "Hardware", "Logs", "Connect",
];
const SHORT: [&str; 7] = ["Over", "Serve", "Reqs", "Engine", "GPU", "Logs", "Conn"];

/// Six views, or seven with Connect (when `strata launch` opened the monitor).
pub fn count(connect: bool) -> usize {
    if connect { 7 } else { 6 }
}

/// The number keys that switch views.
pub fn keys(connect: bool) -> &'static str {
    if connect { "1-7" } else { "1-6" }
}

/// The tabs that fit one line.
struct Tabs {
    pieces: Vec<(String, bool)>,
    sep: &'static str,
    left: bool,
    right: bool,
}

impl Tabs {
    fn width(&self) -> usize {
        usize::from(self.left) * 2
            + usize::from(self.right) * 2
            + self
                .pieces
                .iter()
                .map(|(t, _)| t.chars().count())
                .sum::<usize>()
            + self.sep.len() * self.pieces.len().saturating_sub(1)
    }
}

fn items(labels: &[&str], current: usize, n: usize) -> Vec<String> {
    (0..n)
        .map(|i| {
            if i == current {
                format!("[{} {}]", i + 1, labels[i])
            } else {
                format!("{} {}", i + 1, labels[i])
            }
        })
        .collect()
}

/// The tabs for a line `width` columns wide: all names, else short names, else only the tabs around the selected one.
fn layout(current: usize, width: usize, connect: bool) -> Tabs {
    let n = count(connect);
    let current = current.min(n - 1);
    for (labels, sep) in [(&NAMES[..], "  "), (&SHORT[..], " ")] {
        let tabs = Tabs {
            pieces: items(labels, current, n)
                .into_iter()
                .enumerate()
                .map(|(i, t)| (t, i == current))
                .collect(),
            sep,
            left: false,
            right: false,
        };
        if tabs.width() <= width {
            return tabs;
        }
    }
    let all = items(&SHORT, current, n);
    let window = |lo: usize, hi: usize| Tabs {
        pieces: (lo..=hi).map(|i| (all[i].clone(), i == current)).collect(),
        sep: " ",
        left: lo > 0,
        right: hi < n - 1,
    };
    let (mut lo, mut hi) = (current, current);
    loop {
        let mut grew = false;
        for (next, upper) in [(hi + 1, true), (lo.wrapping_sub(1), false)] {
            if next >= n {
                continue;
            }
            let (new_lo, new_hi) = if upper { (lo, next) } else { (next, hi) };
            if window(new_lo, new_hi).width() <= width {
                lo = new_lo;
                hi = new_hi;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    window(lo, hi)
}

/// The tab line as plain text, at most `width` columns.
pub fn plain(current: usize, width: usize, connect: bool) -> String {
    let tabs = layout(current, width, connect);
    let texts: Vec<&str> = tabs.pieces.iter().map(|(t, _)| t.as_str()).collect();
    let line = format!(
        "{}{}{}",
        if tabs.left { "< " } else { "" },
        texts.join(tabs.sep),
        if tabs.right { " >" } else { "" }
    );
    line.chars().take(width.max(1)).collect()
}

/// The same line styled: the selected tab bold (and in `accent` when there is colour), hidden tabs dimmed.
pub fn styled(current: usize, width: usize, connect: bool, accent: Style) -> Line<'static> {
    let tabs = layout(current, width, connect);
    let dim = Style::new().add_modifier(Modifier::DIM);
    let mut spans = Vec::new();
    if tabs.left {
        spans.push(Span::styled("< ", dim));
    }
    for (i, (text, selected)) in tabs.pieces.into_iter().enumerate() {
        if i > 0 {
            spans.push(Span::raw(tabs.sep));
        }
        let style = if selected {
            accent.add_modifier(Modifier::BOLD)
        } else {
            Style::new()
        };
        spans.push(Span::styled(text, style));
    }
    if tabs.right {
        spans.push(Span::styled(" >", dim));
    }
    Line::from(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tab_line_shrinks_but_keeps_the_selection() {
        assert_eq!(
            plain(0, 100, false),
            "[1 Overview]  2 Serving  3 Requests  4 Engine  5 Hardware  6 Logs"
        );
        assert_eq!(
            plain(4, 60, false),
            "1 Over 2 Serve 3 Reqs 4 Engine [5 GPU] 6 Logs"
        );
        let narrow = plain(5, 30, true);
        assert!(narrow.contains("[6 Logs]"), "{narrow}");
        assert!(narrow.starts_with("< "), "{narrow}");
        assert!(narrow.chars().count() <= 30);
        assert_eq!(keys(true), "1-7");
    }
}
