use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use serde_json::Value;
use strata_client::Json;
use strata_connect::{
    Check, HARNESSES, Harness, Rendered, WriteOptions, mask, reason, render, run_checks, target,
    write_file,
};

use crate::draw::{self, Block, rgb};
use crate::nav;
use crate::text::wrap;

/// The index of the Connect view: the seventh.
pub const CONNECT: usize = 6;

/// Seconds each check may take.
const CHECK_SECONDS: f64 = 240.0;

/// The launch the Connect view sets apps up for.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ConnectInfo {
    /// Its address.
    pub url: String,
    /// Every address it answers on.
    pub urls: Vec<String>,
    /// Its API key, or "".
    pub key: String,
    /// The model name it serves, when launch knows it.
    pub model: Option<String>,
    /// The context it was started with.
    pub context: Option<u64>,
}

/// The Connect view's colours: dark, light (readable on white), or none set (the terminal's own).
#[derive(Debug, Clone, Copy)]
struct Palette {
    accent: Color,
    mute: Color,
    warn: Color,
    bad: Color,
    selection: Color,
}

const DARK: Palette = Palette {
    accent: rgb(0x34d399),
    mute: rgb(0x8e979f),
    warn: rgb(0xf5c56b),
    bad: rgb(0xf28b82),
    selection: rgb(0x1f2a27),
};

const LIGHT: Palette = Palette {
    accent: rgb(0x0a6b4a),
    mute: rgb(0x5b5f66),
    warn: rgb(0x8a5a00),
    bad: rgb(0xb01a2e),
    selection: rgb(0xcfeadf),
};

/// What drawing the view needs from the monitor.
pub struct Look<'a> {
    pub width: usize,
    pub height: usize,
    /// The monitor's theme: terminal, dark or light.
    pub theme: &'a str,
    pub color: bool,
    pub unicode: bool,
    /// The connection state: connected, stale, connecting, disconnected, auth_required.
    pub state: &'a str,
}

/// The styles of one look.
struct Styles {
    accent: Style,
    heading: Style,
    mute: Style,
    warn: Style,
    bad: Style,
    selected: Style,
}

impl Styles {
    fn of(look: &Look<'_>) -> Self {
        let palette = (look.color && look.theme != "terminal")
            .then(|| if look.theme == "light" { LIGHT } else { DARK });
        match palette {
            Some(p) => Self {
                accent: Style::new().fg(p.accent),
                heading: Style::new().fg(p.accent).add_modifier(Modifier::BOLD),
                mute: Style::new().fg(p.mute),
                warn: Style::new().fg(p.warn),
                bad: Style::new().fg(p.bad),
                selected: Style::new()
                    .fg(p.accent)
                    .bg(p.selection)
                    .add_modifier(Modifier::BOLD),
            },
            None => Self {
                accent: Style::new(),
                heading: Style::new().add_modifier(Modifier::BOLD),
                mute: draw::dim(),
                warn: Style::new().add_modifier(Modifier::BOLD),
                bad: Style::new().add_modifier(Modifier::BOLD),
                selected: Style::new().add_modifier(Modifier::BOLD | Modifier::REVERSED),
            },
        }
    }
}

/// One line, cut with an ellipsis instead of wrapping onto the next row.
fn fit(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        return text.to_owned();
    }
    let kept: String = text.chars().take(width.saturating_sub(1).max(1)).collect();
    format!("{kept}…")
}

/// `text` padded with spaces to `width` characters.
fn pad(text: &str, width: usize) -> String {
    format!("{text:<width$}")
}

/// A check that finished: the app and its results.
type Finished = (&'static str, Vec<Check>);

/// What a key in the Connect view asks of the monitor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Asked {
    /// Nothing more than redrawing.
    Nothing,
    /// Go back to this view.
    View(usize),
    /// Put this text on the clipboard.
    Copy(String),
}

/// The Connect view: the address, the key and the setup of each app, with `c` copy, `w` write it after a backup, `k` show the key
/// and `h` check that the app's settings reach a server that answers a prompt and a tool call.
pub struct ConnectView {
    info: ConnectInfo,
    home: PathBuf,
    index: usize,
    show_key: bool,
    /// Each app's check: None while it runs.
    checks: HashMap<&'static str, Option<Vec<Check>>>,
    notice: String,
    /// The write question's choice while it is open.
    pub asking: Option<usize>,
    /// The view to go back to.
    pub back: usize,
    done: Sender<Finished>,
    finished: Receiver<Finished>,
}

impl ConnectView {
    pub fn new(info: ConnectInfo, home: PathBuf) -> Self {
        let (done, finished) = mpsc::channel();
        Self {
            info,
            home,
            index: 0,
            show_key: false,
            checks: HashMap::new(),
            notice: String::new(),
            asking: None,
            back: 0,
            done,
            finished,
        }
    }

    fn harness(&self) -> &'static Harness {
        &HARNESSES[self.index % HARNESSES.len()]
    }

    /// The model the configs name: launch's, else the one the server reports, else `strata`.
    fn model(&self, snapshot: &Value) -> String {
        self.info
            .model
            .clone()
            .filter(|m| !m.is_empty())
            .or_else(|| {
                snapshot
                    .key("model")
                    .text("id")
                    .filter(|m| !m.is_empty())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "strata".to_owned())
    }

    fn rendered(&self, snapshot: &Value) -> Rendered {
        let model = self.model(snapshot);
        let served = snapshot.key("model");
        let vision = served.text("id") == Some(model.as_str()) && served.is_true("vision");
        render(
            self.harness(),
            &target(
                &self.info.url,
                &self.info.key,
                &model,
                self.info.context,
                vision,
            ),
        )
    }

    /// Opening the view (from `back`) or leaving it clears the last message.
    pub fn opened(&mut self, back: usize) {
        self.back = back;
        self.notice.clear();
    }

    pub fn left(&mut self) {
        self.notice.clear();
    }

    /// Takes in the checks that finished.
    pub fn poll(&mut self) {
        while let Ok((id, results)) = self.finished.try_recv() {
            let words = if results.iter().all(|c| c.ok) {
                "both worked."
            } else {
                "something did not work; see the lines below the setup."
            };
            self.notice = format!("Checked: {words}");
            self.checks.insert(id, Some(results));
        }
    }

    /// One key; the write question answers its own keys while it is open.
    pub fn key(&mut self, key: KeyEvent, snapshot: &Value) -> Asked {
        if let Some(choice) = self.asking {
            match key.code {
                KeyCode::Up | KeyCode::Down | KeyCode::Tab | KeyCode::BackTab => {
                    self.asking = Some(1 - choice)
                }
                KeyCode::Enter => {
                    self.asking = None;
                    if choice == 0 {
                        self.write(snapshot);
                    }
                }
                KeyCode::Esc => self.asking = None,
                _ => {}
            }
            return Asked::Nothing;
        }
        match key.code {
            KeyCode::Esc => return Asked::View(self.back),
            KeyCode::Down | KeyCode::Char('j') => {
                self.index = (self.index + 1) % HARNESSES.len();
                self.notice.clear();
            }
            KeyCode::Up => {
                self.index = (self.index + HARNESSES.len() - 1) % HARNESSES.len();
                self.notice.clear();
            }
            KeyCode::Char('k') => self.show_key = !self.show_key,
            KeyCode::Char('c') => {
                let out = self.rendered(snapshot);
                let mut text: Vec<String> = out
                    .files
                    .iter()
                    .map(|f| format!("# {}\n{}", f.path, f.text))
                    .collect();
                if !out.env.is_empty() {
                    text.push(
                        out.env
                            .iter()
                            .map(|(k, v)| format!("{k}={v}"))
                            .collect::<Vec<_>>()
                            .join("\n"),
                    );
                }
                self.notice = "Copied (if your terminal allows it).".to_owned();
                return Asked::Copy(text.join("\n\n"));
            }
            KeyCode::Char('w') => {
                if self.rendered(snapshot).files.is_empty() {
                    self.notice = "! Nothing to write for this app.".to_owned();
                } else {
                    self.asking = Some(0);
                }
            }
            KeyCode::Char('h') => self.check(snapshot),
            _ => {}
        }
        Asked::Nothing
    }

    /// The copy could not reach the terminal.
    pub fn copy_failed(&mut self) {
        self.notice = format!(
            "! Your terminal does not allow copying; use: strata connect {}",
            self.harness().id
        );
    }

    fn write(&mut self, snapshot: &Value) {
        let options = WriteOptions {
            backup: true,
            if_unchanged: false,
            dry_run: false,
        };
        let lines: Vec<String> = self
            .rendered(snapshot)
            .files
            .iter()
            .map(|f| match write_file(f, &self.home, options) {
                Ok(w) => format!(
                    "{} {}{}",
                    w.action,
                    w.path.display(),
                    w.backup
                        .map(|b| format!(" (backup {})", b.display()))
                        .unwrap_or_default()
                ),
                Err(error) => format!("could not write {}: {}", f.path, reason(&error)),
            })
            .collect();
        self.notice = lines.join("; ");
    }

    fn check(&mut self, snapshot: &Value) {
        let id = self.harness().id;
        self.checks.insert(id, None);
        self.notice =
            "Checking: one prompt and one tool call. This can take a minute on a big model."
                .to_owned();
        let (url, key, model) = (
            self.info.url.clone(),
            self.info.key.clone(),
            self.model(snapshot),
        );
        let done = self.done.clone();
        thread::spawn(move || {
            let _ = done.send((id, run_checks(id, &url, &key, &model, CHECK_SECONDS)));
        });
    }

    /// The words for THIS server and an app, and their style: Not checked, Checking, Passed (n/n) or Failed (n/n).
    fn server_state(&self, id: &str, styles: &Styles) -> (String, Style) {
        match self.checks.get(id) {
            Some(None) => ("Checking...".to_owned(), styles.warn),
            Some(Some(results)) if !results.is_empty() => {
                let ok = results.iter().filter(|c| c.ok).count();
                if ok == results.len() {
                    (format!("Passed ({ok}/{})", results.len()), styles.accent)
                } else {
                    (format!("Failed ({ok}/{})", results.len()), styles.bad)
                }
            }
            _ => ("Not checked".to_owned(), Style::new()),
        }
    }

    /// The view's lines for a content area of `look.width` by `look.height`.
    pub fn render(&self, look: &Look<'_>, snapshot: &Value) -> Block {
        let (width, height) = (look.width, look.height.max(8));
        let compact = height < 24 || width < 70;
        let styles = Styles::of(look);
        let (cursor, rule, masked, tick) = if look.unicode {
            ("›", "─", "•", "✓")
        } else {
            (">", "-", "*", "ok")
        };
        let url = &self.info.url;
        let mut lines: Block = Vec::new();
        let state = match look.state {
            "stale" => "[STALE]",
            "connecting" => "[CONNECTING]",
            "disconnected" => "[DISCONNECTED]",
            "auth_required" => "[AUTH REQUIRED]",
            _ => "[LIVE]",
        };
        let head = format!("STRATA  Connect   {url}");
        let (head_len, state_len) = (head.chars().count(), state.chars().count());
        lines.push(if head_len + state_len + 2 <= width {
            Line::from(Span::styled(
                format!(
                    "{head}{}{state}",
                    " ".repeat(2.max(width - head_len - state_len))
                ),
                styles.heading,
            ))
        } else {
            Line::from(Span::styled(fit(&head, width), styles.heading))
        });
        lines.push(nav::styled(CONNECT, width, true, styles.accent));
        lines.push(Line::from(Span::styled(
            rule.repeat(width.min(100)),
            styles.mute,
        )));
        let key = &self.info.key;
        let shown = if self.show_key {
            key.clone()
        } else if key.is_empty() {
            "off".to_owned()
        } else {
            format!(
                "{}{}",
                key.chars().take(10).collect::<String>(),
                masked.repeat(4)
            )
        };
        let hint = if self.show_key {
            "(k hide)"
        } else {
            "(k show)"
        };
        if compact {
            lines.push(Line::from(Span::styled(
                fit(
                    &format!(
                        "Connect an app  {url}/v1  key {shown} ({})",
                        &hint[1..hint.len() - 1]
                    ),
                    width,
                ),
                styles.heading,
            )));
        } else {
            let model = self
                .info
                .model
                .clone()
                .filter(|m| !m.is_empty())
                .unwrap_or_else(|| "strata".to_owned());
            let mut line = format!("     URL {url}/v1    model {model}    key {shown}  ");
            if line.chars().count() > width.saturating_sub(9) {
                line = format!("     URL {url}/v1    key {shown}  ");
            }
            lines.push(Line::from(vec![
                Span::styled("Connect an app", styles.heading),
                Span::raw(fit(&line, width.saturating_sub(9))),
                Span::styled(hint, styles.mute),
            ]));
            lines.push(Line::from(Span::styled(
                fit(
                    &format!("     Claude Code and other Anthropic apps use {url} (no /v1)"),
                    width,
                ),
                styles.mute,
            )));
        }
        for other in self.info.urls.iter().filter(|u| *u != url) {
            let label = if compact {
                "Also "
            } else {
                "     also reachable at "
            };
            lines.push(Line::from(Span::styled(
                fit(&format!("{label}{other}/v1"), width),
                styles.mute,
            )));
        }
        let (show_speaks, show_tested) = (width >= 80, width >= 57);
        let mut header = format!("   {}", pad("App", 17));
        if show_speaks {
            header.push_str(&pad("Works with", 18));
        }
        if show_tested {
            header.push_str(&pad("Vendor tested", 24));
        }
        header.push_str("This server");
        if !compact {
            lines.push(Line::default());
        }
        lines.push(Line::from(Span::styled(
            header,
            Style::new().add_modifier(Modifier::BOLD),
        )));
        for (i, h) in HARNESSES.iter().enumerate() {
            let selected = i == self.index % HARNESSES.len();
            let (words, style) = self.server_state(h.id, &styles);
            let mut row = format!("  {}{}", if selected { cursor } else { " " }, " ");
            row.push_str(&pad(&h.title.chars().take(16).collect::<String>(), 17));
            if show_speaks {
                row.push_str(&pad(h.speaks, 18));
            }
            if show_tested {
                row.push_str(&pad(
                    &h.vendor_tested().chars().take(23).collect::<String>(),
                    24,
                ));
            }
            row.push_str(&words);
            let row = pad(&fit(&row, width.saturating_sub(1)), width.saturating_sub(1));
            lines.push(Line::from(Span::styled(
                row,
                if selected { styles.selected } else { style },
            )));
        }
        if !compact {
            let note = if width >= 100 {
                "Vendor tested = the app version its maker tested this setup with. This server = whether YOUR server answered the app's \
                 prompt and tool call (press h)."
            } else {
                "Vendor tested: a past test of the app version. This server: press h to check yours."
            };
            lines.push(Line::from(Span::styled(fit(note, width), styles.mute)));
        }
        let h = self.harness();
        let out = self.rendered(snapshot);
        let mut room = height as i64 - lines.len() as i64 - 4;
        if room < 5 {
            return lines;
        }
        lines.push(Line::default());
        let paths = if out.files.is_empty() && h.built_in {
            "built into the Strata app".to_owned()
        } else {
            out.files
                .iter()
                .map(|f| f.path.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        lines.push(Line::from(vec![
            Span::styled(format!("{} setup", h.title), styles.heading),
            Span::styled(
                fit(
                    &format!("   {paths}"),
                    width.saturating_sub(h.title.chars().count() + 6),
                ),
                styles.mute,
            ),
        ]));
        room -= 2;
        let mut limit_lines: Vec<String> = Vec::new();
        for limit in &out.limits {
            let wrapped = wrap(limit, 30.max(width.saturating_sub(6)));
            for (n, piece) in wrapped.iter().enumerate() {
                limit_lines.push(format!("{}{piece}", if n == 0 { "  - " } else { "    " }));
            }
        }
        let shown_text = |text: &str| {
            if self.show_key {
                text.to_owned()
            } else {
                mask(text, key)
            }
        };
        let mut code: Vec<String> = Vec::new();
        if let Some(file) = out.files.first() {
            code.extend(shown_text(&file.text).lines().map(|l| format!("  {l}")));
        }
        code.extend(
            out.env
                .iter()
                .map(|(k, v)| format!("  {k}={}", shown_text(v))),
        );
        let results: Vec<(bool, String)> = match self.checks.get(h.id) {
            Some(Some(checks)) => checks
                .iter()
                .map(|c| {
                    (
                        c.ok,
                        format!(
                            "  {} {}: {}",
                            if c.ok { tick } else { "x" },
                            c.name,
                            c.detail
                        ),
                    )
                })
                .collect(),
            _ => Vec::new(),
        };
        let room_for_code = room - (limit_lines.len().min(6) as i64) - results.len() as i64 - 1;
        let want_code = code.len().min(3.max(room_for_code).max(0) as usize);
        for line in &code[..want_code] {
            lines.push(Line::from(fit(line, width)));
        }
        let more = code.len() > want_code;
        if more {
            lines.push(Line::from(Span::styled(
                format!("  ... {} more lines (c copies all)", code.len() - want_code),
                styles.mute,
            )));
        }
        let left =
            (room - want_code as i64 - i64::from(more) - results.len() as i64).max(0) as usize;
        if !limit_lines.is_empty() {
            lines.push(Line::from(Span::styled("Good to know", styles.heading)));
            for line in limit_lines.iter().take(2.max(left)) {
                let style = if line.trim_start().starts_with("- WARNING") {
                    styles.warn
                } else {
                    styles.mute
                };
                lines.push(Line::from(Span::styled(fit(line, width), style)));
            }
        }
        for (ok, line) in results {
            lines.push(Line::from(Span::styled(
                fit(&line, width),
                if ok { styles.accent } else { styles.bad },
            )));
        }
        lines
    }

    /// The message rows: the last notice, else the view's keys.
    pub fn message(&self, look: &Look<'_>) -> Vec<Line<'static>> {
        let styles = Styles::of(look);
        let idle = format!(
            "{}{} views  q quit",
            if look.width >= 100 {
                "c copy  w write it for me (keeps a backup)  h check it  k key  Esc back  "
            } else {
                "c copy  w write  h check  Esc back  "
            },
            nav::keys(true)
        );
        let text = if self.notice.is_empty() {
            idle
        } else {
            self.notice.clone()
        };
        let style = if text.starts_with('!') {
            styles.warn
        } else {
            styles.mute
        };
        let rows = if text.chars().count() > look.width {
            wrap(&text, look.width)
        } else {
            vec![text]
        };
        rows.into_iter()
            .take(2)
            .map(|row| Line::from(Span::styled(row, style)))
            .collect()
    }

    /// The write question: its title, its words and its two choices.
    pub fn question(&self, snapshot: &Value) -> (String, String, [&'static str; 2]) {
        let paths: Vec<String> = self
            .rendered(snapshot)
            .files
            .iter()
            .map(|f| format!("  {}", f.path))
            .collect();
        (
            format!("Write {}'s settings?", self.harness().title),
            format!(
                "A file that exists is copied to a backup first.\n{}",
                paths.join("\n")
            ),
            ["Write it", "Not now"],
        )
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use ratatui::crossterm::event::KeyModifiers;
    use serde_json::json;

    use super::*;

    fn info() -> ConnectInfo {
        ConnectInfo {
            url: "http://127.0.0.1:8080".to_owned(),
            urls: vec![
                "http://127.0.0.1:8080".to_owned(),
                "http://192.168.1.5:8080".to_owned(),
            ],
            key: "sk-strata-abcdefghijklmnop".to_owned(),
            model: Some("qwen3.8-flash-next-iq3_xxs".to_owned()),
            context: Some(32768),
        }
    }

    fn look(width: usize, height: usize) -> Look<'static> {
        Look {
            width,
            height,
            theme: "terminal",
            color: false,
            unicode: true,
            state: "connected",
        }
    }

    fn text(view: &ConnectView, width: usize, height: usize) -> String {
        draw::text_of(&view.render(&look(width, height), &json!({})))
    }

    fn press(view: &mut ConnectView, code: KeyCode) -> Asked {
        view.key(KeyEvent::new(code, KeyModifiers::NONE), &json!({}))
    }

    #[test]
    fn the_view_lists_every_app_and_masks_the_key() {
        let mut view = ConnectView::new(info(), PathBuf::from("/nowhere"));
        let t = text(&view, 118, 38);
        for words in [
            "STRATA  Connect   http://127.0.0.1:8080",
            "[LIVE]",
            "[7 Connect]",
            "Connect an app",
            "URL http://127.0.0.1:8080/v1",
            "also reachable at http://192.168.1.5:8080/v1",
            "key sk-strata-••••",
            "Vendor tested",
            "This server",
            "Not checked",
            "opencode 2.2.3",
            "OpenCode setup",
            "~/.config/opencode/opencode.json",
            "› OpenCode",
        ] {
            assert!(t.contains(words), "{words}\n{t}");
        }
        for name in [
            "OpenCode",
            "Codex CLI",
            "Claude Code",
            "Cline",
            "oh-my-pi",
            "pi (pi.dev)",
            "Hermes Agent",
            "OpenClaw",
            "DeepSeek Harness",
        ] {
            assert!(t.contains(name), "{name}");
        }
        assert!(!t.contains("abcdefghijklmnop"));
        press(&mut view, KeyCode::Char('k'));
        assert!(text(&view, 118, 38).contains("abcdefghijklmnop"));
        let narrow = text(&view, 60, 20);
        assert!(narrow.lines().all(|l| l.chars().count() <= 60), "{narrow}");
        assert!(
            narrow.contains("Connect an app  http://127.0.0.1:8080/v1")
                && !narrow.contains("Works with")
        );
    }

    #[test]
    fn choosing_an_app_shows_its_setup_and_its_limits() {
        let mut view = ConnectView::new(info(), PathBuf::from("/nowhere"));
        for _ in 0..6 {
            press(&mut view, KeyCode::Down);
        }
        let t = text(&view, 118, 40);
        assert!(
            t.contains("Hermes Agent setup") && t.contains("provider: lmstudio"),
            "{t}"
        );
        assert!(
            t.contains("WARNING: Hermes is built for 64K or more"),
            "{t}"
        );
        press(&mut view, KeyCode::Char('j'));
        assert!(text(&view, 118, 40).contains("Node 24.16"));
        press(&mut view, KeyCode::Down);
        assert!(text(&view, 118, 40).contains("built into the Strata app"));
        press(&mut view, KeyCode::Down);
        assert!(text(&view, 118, 40).contains("OpenCode setup"));
        press(&mut view, KeyCode::Up);
        assert!(text(&view, 118, 40).contains("DeepSeek Harness setup"));
        assert_eq!(press(&mut view, KeyCode::Char('w')), Asked::Nothing);
        assert_eq!(view.asking, None);
        assert!(
            draw::text_of(&view.message(&look(118, 40)))
                .contains("! Nothing to write for this app.")
        );
    }

    #[test]
    fn opencode_sends_pictures_only_for_the_model_the_server_reads_them_with() {
        let view = ConnectView::new(
            ConnectInfo {
                model: None,
                ..info()
            },
            PathBuf::from("/nowhere"),
        );
        let input = |snapshot: Value| {
            let config: Value =
                serde_json::from_str(&view.rendered(&snapshot).files[0].text).unwrap();
            let models = config["providers"]["strata"]["models"]
                .as_object()
                .unwrap()
                .clone();
            models.values().next().unwrap()["capabilities"]["input"].clone()
        };
        assert_eq!(input(json!({})), json!(["text"]));
        assert_eq!(
            input(json!({"model": {"id": "vision-model", "vision": true}})),
            json!(["text", "image"])
        );
        assert_eq!(
            input(json!({"model": {"id": "new-model"}})),
            json!(["text"])
        );
        let chosen = ConnectView::new(
            ConnectInfo {
                model: Some("selected".to_owned()),
                ..info()
            },
            PathBuf::from("/nowhere"),
        );
        let config: Value = serde_json::from_str(
            &chosen
                .rendered(&json!({"model": {"id": "other", "vision": true}}))
                .files[0]
                .text,
        )
        .unwrap();
        assert_eq!(
            config["providers"]["strata"]["models"]["selected"]["capabilities"]["input"],
            json!(["text"])
        );
    }

    #[test]
    fn write_asks_then_writes_with_a_backup_or_does_nothing() {
        let home = tempfile::tempdir().unwrap();
        let target = home.path().join(".config/opencode/opencode.json");
        let mut view = ConnectView::new(info(), home.path().to_path_buf());
        press(&mut view, KeyCode::Char('w'));
        assert_eq!(view.asking, Some(0));
        let (title, words, _) = view.question(&json!({}));
        assert_eq!(title, "Write OpenCode's settings?");
        assert!(
            words.contains("copied to a backup first")
                && words.contains("~/.config/opencode/opencode.json")
        );
        press(&mut view, KeyCode::Down);
        press(&mut view, KeyCode::Enter);
        assert!(!target.exists());
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        fs::write(&target, r#"{"theme": "dark"}"#).unwrap();
        press(&mut view, KeyCode::Char('w'));
        press(&mut view, KeyCode::Enter);
        let data: Value = serde_json::from_str(&fs::read_to_string(&target).unwrap()).unwrap();
        assert!(data["theme"] == "dark" && data["providers"]["strata"].is_object());
        let message = draw::text_of(&view.message(&look(200, 40)));
        assert!(
            message.starts_with("merged ") && message.contains("(backup "),
            "{message}"
        );
        let backups = fs::read_dir(target.parent().unwrap())
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .contains(".strata-bak-")
            })
            .count();
        assert_eq!(backups, 1);
        press(&mut view, KeyCode::Char('w'));
        press(&mut view, KeyCode::Esc);
        assert_eq!(view.asking, None);
    }

    #[test]
    fn a_check_shows_checking_then_each_step_and_the_row() {
        let mut view = ConnectView::new(info(), PathBuf::from("/nowhere"));
        view.checks.insert("opencode", None);
        assert!(text(&view, 118, 40).contains("Checking..."));
        let _ = view.done.send((
            "opencode",
            vec![
                Check {
                    name: "prompt",
                    ok: true,
                    detail: "It answered: 'pong'.".to_owned(),
                    seconds: 1.0,
                },
                Check {
                    name: "tool call",
                    ok: false,
                    detail: "The model answered in words and did not call the tool.".to_owned(),
                    seconds: 2.0,
                },
            ],
        ));
        view.poll();
        let t = text(&view, 118, 40);
        assert!(
            t.contains("Failed (1/2)")
                && t.contains("✓ prompt: It answered: 'pong'.")
                && t.contains("x tool call:"),
            "{t}"
        );
        assert!(draw::text_of(&view.message(&look(118, 40))).contains("something did not work"));
    }

    #[test]
    fn keys_go_back_copy_and_say_so() {
        let mut view = ConnectView::new(info(), PathBuf::from("/nowhere"));
        view.opened(3);
        assert_eq!(press(&mut view, KeyCode::Esc), Asked::View(3));
        let Asked::Copy(copied) = press(&mut view, KeyCode::Char('c')) else {
            panic!("no copy")
        };
        assert!(
            copied.starts_with("# ~/.config/opencode/opencode.json\n{")
                && copied.contains("abcdefghijklmnop")
        );
        assert!(draw::text_of(&view.message(&look(118, 40))).contains("Copied"));
        view.copy_failed();
        assert!(
            draw::text_of(&view.message(&look(118, 40))).contains("use: strata connect opencode")
        );
        view.left();
        let idle = draw::text_of(&view.message(&look(118, 40)));
        assert!(
            idle.starts_with("c copy  w write it for me (keeps a backup)")
                && idle.ends_with("1-7 views  q quit"),
            "{idle}"
        );
    }
}
