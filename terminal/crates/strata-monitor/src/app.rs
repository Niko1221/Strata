use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::crossterm::execute;
use ratatui::crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block as Frame, Clear, Paragraph};
use serde_json::{Value, json};
use strata_client::{ActivityContinuity, ClientError, Endpoint, Json};

use crate::connect::{self, Asked, CONNECT, ConnectInfo, ConnectView};
use crate::dashboard::{self, MonitorHistory};
use crate::detail;
use crate::draw::{self, Block, rgb};
use crate::nav;
use crate::overview::{self, Glyphs};
use crate::text::{now, safe, wrap};
use crate::view::{self, ViewState, request_rows};

/// How the person left the monitor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// q: nothing was started here, so nothing stops.
    Detached,
    /// q, then "keep serving" (the monitor `strata launch` opened).
    Keep,
    /// q, then "stop serving".
    Stop,
    /// u: update the engine (`strata launch` runs it), then open the monitor again on this view.
    Update(usize),
}

/// Everything the interactive monitor is started with.
#[derive(Debug, Clone)]
pub struct Options {
    pub endpoint: Endpoint,
    pub interval: f64,
    pub requests: usize,
    pub theme: String,
    pub color: String,
    pub glyphs: String,
    /// `strata launch` opened the monitor: u updates the engine.
    pub launch: bool,
    /// The launch the seventh view, Connect, sets apps up for.
    pub connect: Option<ConnectInfo>,
    pub ask_quit: bool,
    pub view: usize,
    pub lan_url: Option<String>,
    pub note_file: Option<PathBuf>,
    pub last_run: Option<String>,
    pub notice: Option<String>,
}

const HELP_SECONDS: f64 = 15.0;
const LAST_RUN_SECONDS: f64 = 90.0;
const TIP: &str = "For the full look, use Windows Terminal (built into Windows 11)";

/// The classic Windows console (not Windows Terminal, VS Code, ConEmu, or an ssh session into it).
fn legacy_console() -> bool {
    let forced = env::var("STRATA_GLYPHS")
        .unwrap_or_default()
        .trim()
        .to_lowercase();
    if matches!(forced.as_str(), "ascii" | "legacy" | "solid") {
        return true;
    }
    if forced == "unicode" || !cfg!(windows) {
        return false;
    }
    let set = |name: &str| env::var_os(name).is_some_and(|v| !v.is_empty());
    let term = env::var("TERM").unwrap_or_default();
    !(set("WT_SESSION")
        || set("TERM_PROGRAM")
        || set("ConEmuANSI")
        || set("ANSICON")
        || ["xterm", "screen", "tmux", "vt"]
            .iter()
            .any(|p| term.starts_with(p)))
}

/// The glyph set: the one asked for, else Unicode, ASCII for a dumb terminal, solid blocks in the classic Windows console.
fn choose_glyphs(requested: &str) -> Glyphs {
    match requested {
        "unicode" => return Glyphs::Unicode,
        "ascii" => return Glyphs::Ascii,
        "braille" => return Glyphs::Braille,
        _ => {}
    }
    if env::var("TERM").is_ok_and(|t| t == "dumb") {
        return Glyphs::Ascii;
    }
    if legacy_console() {
        let forced = env::var("STRATA_GLYPHS")
            .unwrap_or_default()
            .trim()
            .to_lowercase();
        return if matches!(forced.as_str(), "ascii" | "legacy") {
            Glyphs::Ascii
        } else {
            Glyphs::Solid
        };
    }
    Glyphs::Unicode
}

/// The common output rate over all requests between two samples of the same instance.
pub fn with_aggregate_rate(previous: Option<&Value>, mut current: Value) -> Value {
    let old_id = previous
        .map(|p| p.key("instance").key("id").clone())
        .unwrap_or(Value::Null);
    let new_id = current.key("instance").key("id").clone();
    let old = previous.and_then(|p| p.key("rates").num("output_tokens_server_counter"));
    let new = current.key("rates").num("output_tokens_server_counter");
    let (old_at, new_at) = (
        previous.and_then(|p| p.num("sampled_at")),
        current.num("sampled_at"),
    );
    if !current.key("rates").is_object() {
        current["rates"] = json!({});
    }
    current["rates"]["aggregate_output_tok_s"] = Value::Null;
    current["rates"]["aggregate_window_s"] = Value::Null;
    let same = old_id.as_str().is_some_and(|id| !id.is_empty()) && old_id == new_id;
    if let (true, Some(old), Some(new), Some(old_at), Some(new_at)) =
        (same, old, new, old_at, new_at)
    {
        let dt = new_at - old_at;
        if old >= 0.0 && dt > 0.0 && dt <= 30.0 && new >= old {
            current["rates"]["aggregate_output_tok_s"] =
                json!(((new - old) / dt * 10.0).round_ties_even() / 10.0);
            current["rates"]["aggregate_window_s"] = json!((dt * 100.0).round_ties_even() / 100.0);
        }
    }
    current
}

fn fresh_rate_sample(snapshot: &Value) -> bool {
    snapshot
        .num("sampled_at")
        .is_some_and(|t| (now() - t).abs() <= 5.0)
}

/// The server instance, by its ID or its boot time.
fn instance_key(snapshot: &Value) -> Option<(String, String)> {
    let instance = snapshot.key("instance");
    if let Some(id) = instance.text("id").filter(|id| !id.is_empty()) {
        return Some(("id".to_owned(), id.to_owned()));
    }
    instance
        .num("boot_time")
        .map(|_| ("boot".to_owned(), instance.key("boot_time").to_string()))
}

/// One poll's answer: the snapshot and the Overview's numbers, or why there is none.
type Poll = Result<(Value, Option<overview::Model>), ClientError>;

/// Asks the server in the background; one answer per request.
fn poller(endpoint: Endpoint) -> (Sender<()>, Receiver<Poll>) {
    let (ask, asked) = mpsc::channel::<()>();
    let (answer, answers) = mpsc::channel::<Poll>();
    thread::spawn(move || {
        for () in asked {
            let result = endpoint.snapshot().map(|snapshot| {
                let model = endpoint
                    .get("/metrics")
                    .ok()
                    .and_then(|m| overview::build(&Value::Object(m)));
                (snapshot, model)
            });
            if answer.send(result).is_err() {
                break;
            }
        }
    });
    (ask, answers)
}

/// The theme's colours: background, text, muted text, and the text views' accent.
#[derive(Debug, Clone, Copy)]
struct Theme {
    background: Option<Color>,
    text: Option<Color>,
    muted: Option<Color>,
    accent: Option<Color>,
}

/// The quit question of the monitor `strata launch` opened.
const CHOICES: [&str; 3] = [
    "Keep serving in the background",
    "Stop serving and free the memory",
    "Stay in the monitor",
];

/// The monitor's state between frames.
struct Monitor {
    options: Options,
    latest: Value,
    rate_previous: Option<Value>,
    displayed: Value,
    has_snapshot: bool,
    displayed_has_snapshot: bool,
    state: String,
    metrics: Option<overview::Model>,
    view: usize,
    pane: &'static str,
    selected: usize,
    selected_identity: Option<(String, String)>,
    detail: bool,
    selection_notice: Option<String>,
    frozen: bool,
    filter: String,
    filtering: Option<String>,
    polling: bool,
    error: Option<String>,
    help_until: f64,
    last_run_until: f64,
    failures: u32,
    next_poll_at: f64,
    theme: String,
    color: bool,
    glyphs: Glyphs,
    classic: bool,
    history: MonitorHistory,
    continuity: ActivityContinuity,
    displayed_continuity: Value,
    note: Option<String>,
    asking: Option<usize>,
    outcome: Option<Outcome>,
    started: Instant,
    connect: Option<ConnectView>,
    /// Text the terminal should put on the clipboard.
    clipboard: Option<String>,
}

impl Monitor {
    fn new(options: Options) -> Self {
        let color = env::var_os("NO_COLOR").is_none() && options.color != "never";
        let theme = if options.theme == "auto" {
            "terminal".to_owned()
        } else {
            options.theme.clone()
        };
        let classic = legacy_console();
        let glyphs = choose_glyphs(&options.glyphs);
        let connect = options
            .connect
            .clone()
            .map(|info| ConnectView::new(info, strata_client::connections::home()));
        let view = options.view.min(nav::count(connect.is_some()) - 1);
        let started = Instant::now();
        let mut monitor = Self {
            latest: json!({"source": "pending"}),
            rate_previous: None,
            displayed: json!({"source": "pending"}),
            has_snapshot: false,
            displayed_has_snapshot: false,
            state: "connecting".to_owned(),
            metrics: None,
            view,
            pane: "devices",
            selected: 0,
            selected_identity: None,
            detail: false,
            selection_notice: options.notice.clone(),
            frozen: false,
            filter: String::new(),
            filtering: None,
            polling: false,
            error: None,
            help_until: 0.0,
            last_run_until: 0.0,
            failures: 0,
            next_poll_at: 0.0,
            theme,
            color,
            glyphs,
            classic,
            history: MonitorHistory::default(),
            continuity: ActivityContinuity::default(),
            displayed_continuity: ActivityContinuity::default().status(),
            note: None,
            asking: None,
            outcome: None,
            started,
            connect,
            clipboard: None,
            options,
        };
        if monitor
            .options
            .last_run
            .as_ref()
            .is_some_and(|t| !t.is_empty())
        {
            monitor.last_run_until = monitor.clock() + LAST_RUN_SECONDS;
            monitor.help_until = monitor.last_run_until;
        }
        monitor.read_note();
        monitor
    }

    /// Seconds since the monitor started (monotonic).
    fn clock(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    fn read_note(&mut self) {
        self.note = self
            .options
            .note_file
            .as_ref()
            .and_then(|path| fs::read_to_string(path).ok())
            .map(|text| safe(text.trim(), 200))
            .filter(|text| !text.is_empty());
    }

    fn connect(&self) -> bool {
        self.connect.is_some()
    }

    fn view_count(&self) -> usize {
        nav::count(self.connect())
    }

    fn theme_colors(&self) -> Theme {
        let accent = if self.theme == "light" {
            rgb(0x0c8a60)
        } else {
            rgb(0x34d399)
        };
        let muted = if self.theme == "light" {
            rgb(0x6f6f6f)
        } else {
            rgb(0x8e979f)
        };
        if !self.color {
            return Theme {
                background: None,
                text: None,
                muted: None,
                accent: None,
            };
        }
        match self.theme.as_str() {
            "dark" => Theme {
                background: Some(rgb(0x161a1d)),
                text: Some(rgb(0xeef1f3)),
                muted: Some(rgb(0x8e979f)),
                accent: Some(accent),
            },
            "light" => Theme {
                background: Some(rgb(0xffffff)),
                text: Some(rgb(0x221e1f)),
                muted: Some(rgb(0x6f6f6f)),
                accent: Some(accent),
            },
            _ => Theme {
                background: None,
                text: None,
                muted: Some(muted),
                accent: Some(accent),
            },
        }
    }

    fn text_glyphs(&self) -> Glyphs {
        if self.glyphs == Glyphs::Solid {
            Glyphs::Ascii
        } else {
            self.glyphs
        }
    }

    fn connection(&self) -> String {
        self.options.endpoint.base_url()
    }

    fn margin(&self) -> usize {
        if self.classic { 3 } else { 2 }
    }

    /// Asks for a snapshot when one is due (or `force`) and none is on its way.
    fn schedule(&mut self, ask: &Sender<()>, force: bool) {
        if !self.polling && (force || self.clock() >= self.next_poll_at) && ask.send(()).is_ok() {
            self.polling = true;
        }
    }

    fn got(&mut self, poll: Poll) {
        self.polling = false;
        self.read_note();
        match poll {
            Ok((snapshot, metrics)) => {
                let fresh = with_aggregate_rate(self.rate_previous.as_ref(), snapshot);
                self.latest = fresh.clone();
                self.metrics = metrics;
                self.rate_previous = fresh_rate_sample(&fresh).then(|| fresh.clone());
                self.continuity.add(&fresh);
                if !self.frozen {
                    self.show(fresh.clone());
                }
                self.has_snapshot = true;
                self.state = "connected".to_owned();
                self.error = None;
                self.failures = 0;
                self.next_poll_at = 0.0;
            }
            Err(error) => {
                self.rate_previous = None;
                if !self.frozen {
                    self.history.gap();
                }
                self.failures += 1;
                self.state = match error.exit_code {
                    4 => "auth_required",
                    5 => "incompatible",
                    _ if self.has_snapshot && self.failures < 3 => "stale",
                    _ => "disconnected",
                }
                .to_owned();
                let jitter =
                    0.8 + 0.4 * f64::from(self.started.elapsed().subsec_nanos() % 1000) / 1000.0;
                self.next_poll_at = if matches!(error.exit_code, 4 | 5) {
                    f64::INFINITY
                } else {
                    self.clock() + (2f64.powi(self.failures.min(5) as i32) * jitter).min(30.0)
                };
                self.error = Some(error.message);
            }
        }
    }

    fn show(&mut self, fresh: Value) {
        self.displayed_continuity = self.continuity.status();
        let prior = instance_key(&self.displayed);
        let current = instance_key(&fresh);
        self.history.add(&fresh, current.clone());
        self.displayed = fresh;
        let was_displayed = self.displayed_has_snapshot;
        self.displayed_has_snapshot = true;
        if was_displayed && prior != current && (prior.is_some() || current.is_some()) {
            self.selected = 0;
            self.selected_identity = None;
            self.detail = false;
            self.selection_notice = Some("Server instance changed; selection cleared".to_owned());
        } else {
            self.restore_selection();
        }
    }

    fn selectable(&self) -> Vec<(&'static str, Value)> {
        let (live, recent) =
            request_rows(&self.displayed, &self.filter, Some(self.options.requests));
        let devices = || {
            self.displayed
                .list("devices")
                .iter()
                .map(|r| ("device", r.clone()))
                .collect()
        };
        match self.view {
            1 => match self.pane {
                "requests" => live.into_iter().map(|r| ("live", r.clone())).collect(),
                "groups" => self
                    .displayed
                    .key("work")
                    .list("slots")
                    .iter()
                    .map(|r| ("slot", r.clone()))
                    .collect(),
                _ => devices(),
            },
            2 => live
                .into_iter()
                .map(|r| ("live", r.clone()))
                .chain(recent.into_iter().map(|r| ("recent", r.clone())))
                .collect(),
            4 => devices(),
            _ => Vec::new(),
        }
    }

    fn identity(kind: &str, row: &Value) -> Option<(String, String)> {
        match kind {
            "device" | "slot" => {
                let key = if kind == "device" { "index" } else { "slot" };
                row.int(key)
                    .filter(|v| *v >= 0)
                    .map(|v| (kind.to_owned(), v.to_string()))
            }
            _ => row
                .text("id")
                .filter(|id| !id.is_empty())
                .map(|id| (kind.to_owned(), id.to_owned())),
        }
    }

    fn remember(&mut self) {
        let rows = self.selectable();
        self.selected_identity = rows
            .get(self.selected)
            .and_then(|(kind, row)| Self::identity(kind, row));
        self.selection_notice = None;
    }

    fn restore_selection(&mut self) {
        let rows = self.selectable();
        let Some(wanted) = self.selected_identity.clone() else {
            self.detail = false;
            self.selected = self.selected.min(rows.len().saturating_sub(1));
            return;
        };
        let mut matches: Vec<usize> = rows
            .iter()
            .enumerate()
            .filter(|(_, (k, r))| Self::identity(k, r).as_ref() == Some(&wanted))
            .map(|(i, _)| i)
            .collect();
        if matches.is_empty() && self.view == 2 && matches!(wanted.0.as_str(), "live" | "recent") {
            matches = rows
                .iter()
                .enumerate()
                .filter(|(_, (_, r))| r.text("id") == Some(wanted.1.as_str()))
                .map(|(i, _)| i)
                .collect();
        }
        if matches.len() == 1 {
            self.selected = matches[0];
            self.selected_identity = Self::identity(rows[self.selected].0, &rows[self.selected].1);
            self.selection_notice = None;
        } else {
            self.selected_identity = None;
            self.detail = false;
            self.selection_notice = Some("No longer retained; select another row".to_owned());
            self.selected = self.selected.min(rows.len().saturating_sub(1));
        }
    }

    fn move_row(&mut self, amount: i64) {
        let rows = self.selectable().len();
        if rows > 0 {
            self.selected = (self.selected as i64 + amount).clamp(0, rows as i64 - 1) as usize;
            self.remember();
        }
    }

    fn set_view(&mut self, index: usize) {
        if index == CONNECT {
            let Some(view) = self.connect.as_mut() else {
                return;
            };
            if self.view != CONNECT {
                view.opened(self.view);
            }
        } else if let Some(view) = self.connect.as_mut().filter(|_| self.view == CONNECT) {
            view.left();
        }
        self.view = index;
        self.selected = 0;
        self.selected_identity = None;
        self.detail = false;
        self.selection_notice = None;
        self.help_until = 0.0;
    }

    fn cycle_pane(&mut self, step: i64) {
        if self.view != 1 {
            return;
        }
        let panes = ["devices", "requests", "groups"];
        let at = panes.iter().position(|p| *p == self.pane).unwrap_or(0) as i64;
        self.pane = panes[(at + step).rem_euclid(3) as usize];
        self.selected = 0;
        self.selected_identity = None;
        self.detail = false;
        self.selection_notice = None;
    }

    fn help_open(&self) -> bool {
        self.clock() < self.help_until
    }

    fn last_run_showing(&self) -> bool {
        self.options
            .last_run
            .as_ref()
            .is_some_and(|t| !t.is_empty())
            && self.clock() < self.last_run_until
    }

    fn help_lines(&self, width: usize) -> Vec<String> {
        let room = 20.max(width.saturating_sub(2));
        if self.last_run_showing() {
            return wrap(self.options.last_run.as_deref().unwrap_or(""), room);
        }
        let line = format!(
            "{}/Left/Right views  Tab pane  Up/Down/PgUp/PgDn/Home/End rows  Enter detail  Space freeze  r refresh  t theme  q detach",
            nav::keys(self.connect())
        );
        let mut lines: Vec<String> = Vec::new();
        for item in line.split("  ") {
            match lines.last_mut() {
                Some(last) if last.chars().count() + 2 + item.chars().count() <= room => {
                    last.push_str("  ");
                    last.push_str(item);
                }
                _ => lines.push(item.to_owned()),
            }
        }
        lines
    }

    fn open_browser(&mut self) {
        let url = self.connection();
        let program: (&str, Vec<&str>) = if cfg!(windows) {
            ("explorer", vec![url.as_str()])
        } else if cfg!(target_os = "macos") {
            ("open", vec![url.as_str()])
        } else {
            ("xdg-open", vec![url.as_str()])
        };
        let opened = Command::new(program.0)
            .args(program.1)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok();
        self.error = Some(if opened {
            format!("Opened {url} in your browser")
        } else {
            format!("Open {url} in a browser (none could be started here)")
        });
    }

    /// Handles one key; true when a new snapshot should be asked for now.
    fn key(&mut self, key: KeyEvent) -> bool {
        if let Some(choice) = self.asking {
            match key.code {
                KeyCode::Up | KeyCode::BackTab => self.asking = Some((choice + 2) % 3),
                KeyCode::Down | KeyCode::Tab => self.asking = Some((choice + 1) % 3),
                KeyCode::Char('k') => self.answer(0),
                KeyCode::Char('s') => self.answer(1),
                KeyCode::Esc | KeyCode::Char('c') => self.asking = None,
                KeyCode::Enter => self.answer(choice),
                _ => {}
            }
            return false;
        }
        if let Some(text) = self.filtering.as_mut() {
            match key.code {
                KeyCode::Enter => {
                    self.filter = safe(text, 80);
                    self.filtering = None;
                    self.selected = 0;
                    self.selected_identity = None;
                    self.detail = false;
                    self.selection_notice = None;
                }
                KeyCode::Esc => self.clear_filter(),
                KeyCode::Backspace => {
                    text.pop();
                }
                KeyCode::Char(c)
                    if !key.modifiers.contains(KeyModifiers::CONTROL)
                        && text.chars().count() < 80 =>
                {
                    text.push(c);
                    *text = safe(text, 80);
                }
                _ => {}
            }
            return false;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        if let Some(view) = self.connect.as_mut().filter(|_| self.view == CONNECT) {
            let own = view.asking.is_some()
                || matches!(
                    key.code,
                    KeyCode::Esc
                        | KeyCode::Up
                        | KeyCode::Down
                        | KeyCode::Char('j' | 'k' | 'w' | 'h')
                )
                || key.code == KeyCode::Char('c') && !ctrl;
            if own {
                match view.key(key, &self.latest) {
                    Asked::View(index) => self.set_view(index),
                    Asked::Copy(text) => self.clipboard = Some(text),
                    Asked::Nothing => {}
                }
                return false;
            }
            if matches!(
                key.code,
                KeyCode::Char('/')
                    | KeyCode::Tab
                    | KeyCode::BackTab
                    | KeyCode::PageUp
                    | KeyCode::PageDown
                    | KeyCode::Home
                    | KeyCode::End
                    | KeyCode::Enter
            ) {
                return false;
            }
        }
        match key.code {
            KeyCode::Char('c') if ctrl => self.quit(),
            KeyCode::Char('q') => self.quit(),
            KeyCode::Char(c @ '1'..='7') => self.set_view(c as usize - '1' as usize),
            KeyCode::Char(' ') => {
                self.frozen = !self.frozen;
                if !self.frozen {
                    self.show(self.latest.clone());
                }
            }
            KeyCode::Char('r') => return true,
            KeyCode::Tab => self.cycle_pane(1),
            KeyCode::BackTab => self.cycle_pane(-1),
            KeyCode::Char('t') => {
                let themes = ["terminal", "dark", "light"];
                let at = themes.iter().position(|t| *t == self.theme).unwrap_or(0);
                self.theme = themes[(at + 1) % 3].to_owned();
            }
            KeyCode::Char('/') => self.filtering = Some(self.filter.clone()),
            KeyCode::Esc => self.clear_filter(),
            KeyCode::Down => self.move_row(1),
            KeyCode::Up => self.move_row(-1),
            KeyCode::PageDown => self.move_row(1.max(self.page())),
            KeyCode::PageUp => self.move_row(-(1.max(self.page()))),
            KeyCode::Home => self.move_row(-(self.selected as i64)),
            KeyCode::End => self.move_row(self.selectable().len() as i64),
            KeyCode::Left => self.set_view((self.view + self.view_count() - 1) % self.view_count()),
            KeyCode::Right => self.set_view((self.view + 1) % self.view_count()),
            KeyCode::Enter => {
                if self.selectable().get(self.selected).is_some() {
                    self.detail = !self.detail;
                    self.remember();
                }
            }
            KeyCode::Char('?') | KeyCode::F(1) => {
                if self.last_run_showing() {
                    self.last_run_until = 0.0;
                    self.help_until = 0.0;
                } else {
                    self.help_until = if self.help_open() {
                        0.0
                    } else {
                        self.clock() + HELP_SECONDS
                    };
                }
            }
            KeyCode::Char('b') => self.open_browser(),
            KeyCode::Char('u') if self.options.launch => {
                self.outcome = Some(Outcome::Update(self.view))
            }
            _ => {}
        }
        false
    }

    fn page(&self) -> i64 {
        ratatui::crossterm::terminal::size().map_or(12, |(_, h)| i64::from(h) - 12)
    }

    fn clear_filter(&mut self) {
        self.help_until = 0.0;
        self.filter.clear();
        self.filtering = None;
        self.selected = 0;
        self.selected_identity = None;
        self.detail = false;
        self.selection_notice = None;
    }

    fn quit(&mut self) {
        if self.options.ask_quit {
            self.asking = Some(0);
        } else {
            self.outcome = Some(Outcome::Detached);
        }
    }

    fn answer(&mut self, choice: usize) {
        self.asking = None;
        match choice {
            0 => self.outcome = Some(Outcome::Keep),
            1 => self.outcome = Some(Outcome::Stop),
            _ => {}
        }
    }

    /// The snapshot as the views draw it: at most `requests` rows, with this monitor's activity continuity.
    fn shown_snapshot(&self) -> Value {
        let mut snapshot = self.displayed.clone();
        let limit = self.options.requests;
        if let Some(recent) = snapshot.get_mut("recent").and_then(Value::as_array_mut) {
            recent.truncate(limit);
        }
        if let Some(requests) = snapshot
            .get_mut("work")
            .and_then(|w| w.get_mut("requests"))
            .and_then(Value::as_array_mut)
        {
            requests.truncate(limit);
        }
        if snapshot.is_object() {
            snapshot["activity_continuity"] = self.displayed_continuity.clone();
        }
        snapshot
    }

    /// The content lines and the message lines for a terminal of `width` by `height`.
    fn paint(&self, width: usize, height: usize) -> (Block, Vec<Line<'static>>) {
        if let Some(view) = self.connect.as_ref().filter(|_| self.view == CONNECT) {
            let look = connect::Look {
                width: 30.max(width.saturating_sub(self.margin())),
                height: 8.max(height.saturating_sub(2)),
                theme: &self.theme,
                color: self.color,
                unicode: matches!(self.text_glyphs(), Glyphs::Unicode | Glyphs::Braille),
                state: &self.state,
            };
            return (view.render(&look, &self.latest), view.message(&look));
        }
        let help = if self.help_open() {
            self.help_lines(width)
        } else {
            Vec::new()
        };
        let extra = help.len().saturating_sub(1);
        let content_width = 30.max(width.saturating_sub(self.margin()));
        let content_height = 8.max(height.saturating_sub(2 + extra));
        let snapshot = self.shown_snapshot();
        let connection = self.connection();
        let theme = self.theme_colors();
        let light = self.theme == "light";
        let live_states = ["connected", "stale"];
        let overview_model = self.metrics.as_ref().filter(|_| {
            self.view == 0
                && width >= 78
                && height >= 23
                && live_states.contains(&self.state.as_str())
        });
        let content = if let Some(model) = overview_model {
            let look = overview::Look {
                width: 30.max(content_width.min(if self.margin() > 2 { 100 } else { 1000 })),
                height: content_height,
                connection: &connection,
                state: &self.state,
                frozen: self.frozen,
                glyphs: self.glyphs,
                color: self.color,
                light,
                connect: self.connect(),
                now: now(),
                bullet: if self.classic { "•" } else { "●" },
            };
            overview::render(model, &look)
        } else if self.view == 0 && width >= 78 && height >= 23 {
            let look = dashboard::Look {
                width: content_width,
                height: content_height,
                connection: &connection,
                state: &self.state,
                frozen: self.frozen,
                filter: &self.filter,
                glyphs: self.text_glyphs(),
                color: self.color,
                light,
                connect: self.connect(),
                now: now(),
            };
            dashboard::render_dashboard(&snapshot, &self.history, &look)
        } else if self.view != 0
            && width >= 128
            && height >= 36
            && ![
                "connecting",
                "disconnected",
                "auth_required",
                "incompatible",
            ]
            .contains(&self.state.as_str())
        {
            let look = detail::Look {
                view: self.view,
                width: content_width,
                height: content_height,
                connection: &connection,
                state: &self.state,
                frozen: self.frozen,
                filter: &self.filter,
                glyphs: self.text_glyphs(),
                color: self.color,
                light,
                selected: self.selected,
                detail: self.detail,
                pane: self.pane,
                connect: self.connect(),
                now: now(),
            };
            detail::render_detail(&snapshot, &self.history, &look)
        } else {
            let state = ViewState {
                view: self.view,
                width: content_width,
                height: content_height,
                selected: self.selected,
                frozen: self.frozen,
                filter: &self.filter,
                unicode: matches!(self.text_glyphs(), Glyphs::Unicode | Glyphs::Braille),
                connection: &connection,
                pane: self.pane,
                detail: self.detail,
                state: Some(&self.state),
                connect: self.connect(),
                now: now(),
            };
            let text = view::render_view(&snapshot, &state);
            text.lines()
                .map(|line| colored(line, theme, self.color))
                .collect()
        };
        (content, self.message(width, help, theme))
    }

    fn message(&self, width: usize, help: Vec<String>, theme: Theme) -> Vec<Line<'static>> {
        let mute = draw::tint(theme.muted);
        if !help.is_empty() {
            return help
                .into_iter()
                .map(|l| Line::from(Span::styled(l, mute)))
                .collect();
        }
        if let Some(text) = &self.filtering {
            return vec![Line::from(vec![
                Span::styled(
                    "Filter by request id, state, live or done, then Enter: ",
                    mute,
                ),
                Span::styled(format!("{text}▏"), draw::bold(theme.accent)),
            ])];
        }
        let mut idle = if width < 60 {
            "Read only  |  q keeps server on".to_owned()
        } else {
            "Read only  |  q detaches without stopping Strata".to_owned()
        };
        if self.classic {
            idle = format!(
                "{}{TIP}",
                if width >= 100 {
                    "Read only  |  q detaches  |  "
                } else {
                    ""
                }
            );
        }
        if let Some(note) = self
            .note
            .as_ref()
            .filter(|_| ["connected", "stale"].contains(&self.state.as_str()) && !self.frozen)
        {
            idle = if width < 100 {
                note.clone()
            } else {
                format!("{note}  |  q detaches without stopping Strata")
            };
        }
        let quiet = self.error.is_none()
            && self.selection_notice.is_none()
            && self.state == "connected"
            && !self.frozen;
        if quiet && (self.options.ask_quit || self.options.lan_url.is_some()) {
            idle = if width < 78 {
                "q asks: keep serving or stop  |  7 connect".to_owned()
            } else {
                "Read only  |  q asks: keep serving or stop  |  7 connect an app".to_owned()
            };
            if let (Some(note), true) = (&self.note, self.options.ask_quit) {
                idle = format!(
                    "{note}{}",
                    if width >= 110 {
                        "  |  q asks: keep serving or stop"
                    } else {
                        ""
                    }
                );
            } else if let Some(lan) = &self.options.lan_url {
                idle = format!("LAN {lan}");
                if self.connect() {
                    idle.push_str("  |  7 Connect");
                }
                if self.options.ask_quit && width >= 78 {
                    idle.push_str("  |  q asks: keep serving or stop");
                }
                if idle.chars().count() > width {
                    idle = format!(
                        "{}…",
                        idle.chars()
                            .take(width.saturating_sub(1).max(1))
                            .collect::<String>()
                    );
                }
            }
        }
        let text = self
            .error
            .clone()
            .or_else(|| self.selection_notice.clone())
            .unwrap_or_else(|| match self.state.as_str() {
                "connecting" => "Connecting to Strata".to_owned(),
                _ if self.frozen => "Frozen display; collection continues".to_owned(),
                _ => idle,
            });
        vec![Line::from(Span::styled(text, mute))]
    }
}

/// One line of a text view with the monitor's colours: headings, muted hints, and the state and tab markers.
fn colored(line: &str, theme: Theme, color: bool) -> Line<'static> {
    if !color {
        return Line::from(line.to_owned());
    }
    let accent = draw::bold(theme.accent);
    let stripped = line.trim();
    let heading = [
        "STRATA",
        "REQUEST FLOW",
        "GPU SENSORS",
        "Hardware",
        "Recent requests",
        "Slots / groups",
        "Occupied slots by group",
    ]
    .iter()
    .any(|p| stripped.starts_with(p));
    let muted = ["---", "Sample age", "1-6 views", "1-7 views", "Read only"]
        .iter()
        .any(|p| stripped.starts_with(p));
    let base = if heading {
        accent
    } else if muted {
        draw::tint(theme.muted)
    } else {
        Style::new()
    };
    let chars: Vec<char> = line.chars().collect();
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut plain = String::new();
    let mut i = 0;
    while i < chars.len() {
        let rest: String = chars[i..].iter().collect();
        let marked = if chars[i] == '[' {
            rest.find(']').and_then(|end| {
                let inside = &rest[1..end];
                let style = if inside == "LIVE"
                    || inside.chars().next().is_some_and(|c| c.is_ascii_digit())
                        && inside.chars().nth(1) == Some(' ')
                {
                    Some(accent)
                } else if inside == "STALE"
                    || inside == "CONNECTING"
                    || inside == "FROZEN"
                    || inside.starts_with("FROZEN/")
                {
                    Some(draw::bold(Some(Color::Yellow)))
                } else if ["AUTH REQUIRED", "INCOMPATIBLE", "DISCONNECTED"].contains(&inside) {
                    Some(draw::bold(Some(Color::Red)))
                } else {
                    None
                };
                style.map(|s| (rest[..=end].to_owned(), s))
            })
        } else if rest.starts_with("GPU ") && rest[4..].starts_with(|c: char| c.is_ascii_digit()) {
            let digits: String = rest[4..].chars().take_while(char::is_ascii_digit).collect();
            Some((format!("GPU {digits}"), accent))
        } else {
            None
        };
        match marked {
            Some((text, style)) => {
                spans.push(Span::styled(std::mem::take(&mut plain), base));
                i += text.chars().count();
                spans.push(Span::styled(text, style));
            }
            None => {
                plain.push(chars[i]);
                i += 1;
            }
        }
    }
    spans.push(Span::styled(plain, base));
    Line::from(spans)
}

/// Whether the terminal shows 24-bit colour; otherwise colours go to the nearest of the 256.
fn truecolor() -> bool {
    let colorterm = env::var("COLORTERM").unwrap_or_default().to_lowercase();
    cfg!(windows)
        || colorterm.contains("truecolor")
        || colorterm.contains("24bit")
        || env::var_os("WT_SESSION").is_some()
}

/// The nearest xterm 256-colour of an RGB colour.
fn indexed(color: Color) -> Color {
    let Color::Rgb(r, g, b) = color else {
        return color;
    };
    let level = |v: u8| if v < 48 { 0 } else if v < 115 { 1 } else { (u16::from(v) - 35) / 40 } as u8;
    let (ri, gi, bi) = (level(r), level(g), level(b));
    let cube = |i: u8| if i == 0 { 0 } else { 55 + 40 * i };
    let distance = |a: (u8, u8, u8)| {
        let d = |x: u8, y: u8| (i32::from(x) - i32::from(y)).pow(2);
        d(a.0, r) + d(a.1, g) + d(a.2, b)
    };
    let gray_level = ((u16::from(r) + u16::from(g) + u16::from(b)) / 3).saturating_sub(3) / 10;
    let gray_level = gray_level.min(23) as u8;
    let gray = 8 + 10 * gray_level;
    if distance((gray, gray, gray)) < distance((cube(ri), cube(gi), cube(bi))) {
        Color::Indexed(232 + gray_level)
    } else {
        Color::Indexed(16 + 36 * ri + 6 * gi + bi)
    }
}

fn downgrade(style: Style) -> Style {
    Style {
        fg: style.fg.map(indexed),
        bg: style.bg.map(indexed),
        ..style
    }
}

/// Runs the interactive monitor until the person leaves it.
pub fn run(options: Options) -> io::Result<Outcome> {
    let interval = options.interval;
    let mut monitor = Monitor::new(options);
    let (ask, answers) = poller(monitor.options.endpoint.clone());
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let mut terminal = Terminal::new(CrosstermBackend::new(stdout))?;
    let result = (|| -> io::Result<Outcome> {
        terminal.clear()?;
        monitor.schedule(&ask, true);
        let mut next_tick = monitor.clock();
        loop {
            if let Some(view) = monitor.connect.as_mut() {
                view.poll();
            }
            if let Some(text) = monitor.clipboard.take() {
                use base64::Engine;
                let code = base64::engine::general_purpose::STANDARD.encode(text);
                let copied = write!(terminal.backend_mut(), "\x1b]52;c;{code}\x07")
                    .and_then(|()| terminal.backend_mut().flush());
                if copied.is_err() {
                    if let Some(view) = monitor.connect.as_mut() {
                        view.copy_failed();
                    }
                }
            }
            draw_frame(&mut terminal, &monitor)?;
            if let Some(outcome) = monitor.outcome {
                return Ok(outcome);
            }
            if event::poll(Duration::from_millis(100))? {
                match event::read()? {
                    Event::Key(key) if key.kind != KeyEventKind::Release && monitor.key(key) => {
                        monitor.schedule(&ask, true);
                    }
                    _ => {}
                }
            }
            while let Ok(poll) = answers.try_recv() {
                monitor.got(poll);
            }
            if monitor.clock() >= next_tick {
                next_tick = monitor.clock() + interval;
                monitor.schedule(&ask, false);
            }
        }
    })();
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    result
}

fn draw_frame(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    monitor: &Monitor,
) -> io::Result<()> {
    let deep = truecolor();
    terminal.draw(|frame| {
        let area = frame.area();
        let (width, height) = (usize::from(area.width), usize::from(area.height));
        let (content, message) = monitor.paint(width, height);
        let theme = monitor.theme_colors();
        let mut base = Style::new();
        if let Some(bg) = theme.background {
            base = base.bg(bg);
        }
        if let Some(fg) = theme.text {
            base = base.fg(fg);
        }
        let fix = |line: Line<'static>| {
            if deep {
                line
            } else {
                Line::from(
                    line.spans
                        .into_iter()
                        .map(|s| Span::styled(s.content, downgrade(s.style)))
                        .collect::<Vec<_>>(),
                )
            }
        };
        let base = if deep { base } else { downgrade(base) };
        frame.render_widget(Frame::new().style(base), area);
        let message_rows = message.len().max(1).min(height);
        let content_rows = height.saturating_sub(message_rows);
        let inner = Rect::new(
            area.x + 1,
            area.y,
            area.width.saturating_sub(2),
            content_rows as u16,
        );
        frame.render_widget(
            Paragraph::new(content.into_iter().map(fix).collect::<Vec<_>>()).style(base),
            inner,
        );
        let bottom = Rect::new(
            area.x + 1,
            area.y + content_rows as u16,
            area.width.saturating_sub(2),
            message_rows as u16,
        );
        frame.render_widget(
            Paragraph::new(message.into_iter().map(fix).collect::<Vec<_>>()).style(base),
            bottom,
        );
        let writing = monitor
            .connect
            .as_ref()
            .filter(|view| monitor.view == CONNECT && view.asking.is_some())
            .map(|view| (view.question(&monitor.latest), view.asking.unwrap_or(0)));
        let asked = match (monitor.asking, &writing) {
            (Some(choice), _) => Some((
                Question {
                    title: "Leave the monitor?",
                    words: "Keeping it serving lets your apps go on using the model. Stopping unloads the model and frees the graphics memory.",
                    choices: &CHOICES,
                    keys: "Up/Down choose  Enter confirm  Esc stay",
                },
                choice,
            )),
            (None, Some(((title, words, choices), choice))) => Some((
                Question {
                    title,
                    words,
                    choices,
                    keys: "Up/Down choose  Enter confirm  Esc cancel",
                },
                *choice,
            )),
            (None, None) => None,
        };
        if let Some((question, choice)) = asked {
            let box_width = 64.min(width.saturating_sub(4)) as u16;
            let lines = dialog(&question, choice, usize::from(box_width), monitor.theme_colors());
            let box_height = (lines.len() as u16).min(area.height);
            let rect = Rect::new(
                area.x + (area.width.saturating_sub(box_width)) / 2,
                area.y + (area.height.saturating_sub(box_height)) / 2,
                box_width,
                box_height,
            );
            frame.render_widget(Clear, rect);
            frame.render_widget(
                Paragraph::new(lines.into_iter().map(fix).collect::<Vec<_>>()).style(base),
                rect,
            );
        }
    })?;
    Ok(())
}

/// A question in a framed box: its title, its words (a line that starts with a space is kept as it is), its choices and its keys.
struct Question<'a> {
    title: &'a str,
    words: &'a str,
    choices: &'a [&'a str],
    keys: &'a str,
}

/// A question as a framed box, `choice` selected.
fn dialog(question: &Question<'_>, choice: usize, width: usize, theme: Theme) -> Block {
    let mut body = vec![
        Line::from(Span::styled(
            question.title.to_owned(),
            draw::bold(theme.accent),
        )),
        Line::default(),
    ];
    for paragraph in question.words.lines() {
        if paragraph.starts_with(' ') {
            body.push(Line::from(paragraph.to_owned()));
        } else {
            body.extend(
                wrap(paragraph, width.saturating_sub(4))
                    .into_iter()
                    .map(Line::from),
            );
        }
    }
    body.push(Line::default());
    for (i, label) in question.choices.iter().enumerate() {
        let style = if i == choice {
            draw::bold(theme.accent).add_modifier(Modifier::REVERSED)
        } else {
            Style::new()
        };
        body.push(Line::from(Span::styled(
            format!("{} {label}", if i == choice { ">" } else { " " }),
            style,
        )));
    }
    body.push(Line::default());
    body.push(Line::from(Span::styled(
        question.keys.to_owned(),
        draw::dim(),
    )));
    draw::panel(
        body,
        None,
        draw::Title::Left,
        width,
        draw::ROUNDED,
        draw::tint(theme.accent),
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn monitor(launch: bool) -> Monitor {
        Monitor::new(Options {
            endpoint: Endpoint::new("http://127.0.0.1:1", None, 3.0, "").unwrap(),
            interval: 1.0,
            requests: 12,
            theme: "auto".into(),
            color: "never".into(),
            glyphs: "unicode".into(),
            launch,
            connect: launch.then(|| ConnectInfo {
                url: "http://127.0.0.1:8080".to_owned(),
                urls: vec!["http://127.0.0.1:8080".to_owned()],
                key: "sk-strata-abcdefghijklmnop".to_owned(),
                model: Some("m".to_owned()),
                context: Some(32768),
            }),
            ask_quit: launch,
            view: 0,
            lan_url: None,
            note_file: None,
            last_run: None,
            notice: None,
        })
    }

    fn press(monitor: &mut Monitor, code: KeyCode) {
        monitor.key(KeyEvent::new(code, KeyModifiers::NONE));
    }

    #[test]
    fn the_aggregate_rate_needs_the_same_instance() {
        let before = json!({"instance": {"id": "a"}, "sampled_at": 100.0, "rates": {"output_tokens_server_counter": 1000}});
        let after = json!({"instance": {"id": "a"}, "sampled_at": 102.0, "rates": {"output_tokens_server_counter": 1100}});
        let rated = with_aggregate_rate(Some(&before), after.clone());
        assert_eq!(rated["rates"]["aggregate_output_tok_s"], 50.0);
        assert_eq!(rated["rates"]["aggregate_window_s"], 2.0);
        let other = json!({"instance": {"id": "b"}, "sampled_at": 102.0, "rates": {"output_tokens_server_counter": 1100}});
        assert_eq!(
            with_aggregate_rate(Some(&before), other)["rates"]["aggregate_output_tok_s"],
            Value::Null
        );
        assert_eq!(
            with_aggregate_rate(None, after)["rates"]["aggregate_output_tok_s"],
            Value::Null
        );
    }

    #[test]
    fn keys_move_views_and_leave() {
        let mut plain = monitor(false);
        press(&mut plain, KeyCode::Char('3'));
        assert_eq!(plain.view, 2);
        press(&mut plain, KeyCode::Left);
        assert_eq!(plain.view, 1);
        press(&mut plain, KeyCode::Char('7'));
        assert_eq!((plain.view, plain.outcome), (1, None));
        press(&mut plain, KeyCode::Char('q'));
        assert_eq!(plain.outcome, Some(Outcome::Detached));
        let mut launch = monitor(true);
        press(&mut launch, KeyCode::Char('5'));
        press(&mut launch, KeyCode::Char('7'));
        assert_eq!((launch.view, launch.outcome), (CONNECT, None));
        let (content, message) = launch.paint(120, 40);
        assert!(
            draw::text_of(&content).contains("[7 Connect]")
                && draw::text_of(&content).contains("OpenCode setup")
        );
        assert!(draw::text_of(&message).contains("c copy"));
        press(&mut launch, KeyCode::Char('/'));
        assert!(launch.filtering.is_none());
        press(&mut launch, KeyCode::Char('w'));
        press(&mut launch, KeyCode::Esc);
        assert_eq!(launch.view, CONNECT);
        press(&mut launch, KeyCode::Char('c'));
        assert!(
            launch
                .clipboard
                .take()
                .is_some_and(|t| t.contains("opencode.json"))
        );
        press(&mut launch, KeyCode::Esc);
        assert_eq!(launch.view, 4);
        press(&mut launch, KeyCode::Left);
        press(&mut launch, KeyCode::Char('1'));
        press(&mut launch, KeyCode::Left);
        assert_eq!(launch.view, CONNECT);
        press(&mut launch, KeyCode::Right);
        assert_eq!(launch.view, 0);
        let mut launch = monitor(true);
        press(&mut launch, KeyCode::Char('q'));
        assert_eq!(launch.asking, Some(0));
        press(&mut launch, KeyCode::Down);
        press(&mut launch, KeyCode::Enter);
        assert_eq!(launch.outcome, Some(Outcome::Stop));
        let mut launch = monitor(true);
        press(&mut launch, KeyCode::Char('3'));
        press(&mut launch, KeyCode::Char('u'));
        assert_eq!(launch.outcome, Some(Outcome::Update(2)));
    }

    #[test]
    fn a_failed_poll_backs_off_and_names_the_state() {
        let mut m = monitor(false);
        m.got(Err(ClientError::new(
            "telemetry authentication or permission failed",
            4,
        )));
        assert_eq!(m.state, "auth_required");
        assert!(m.next_poll_at.is_infinite());
        let mut m = monitor(false);
        m.got(Err(ClientError::new(
            "cannot reach Strata server: ConnectionRefusedError",
            3,
        )));
        assert_eq!(m.state, "disconnected");
        let (content, message) = m.paint(80, 24);
        assert!(draw::text_of(&content).contains("CONNECTION LOST"));
        assert!(draw::text_of(&message).contains("cannot reach Strata server"));
    }

    #[test]
    fn the_filter_takes_typed_text() {
        let mut m = monitor(false);
        press(&mut m, KeyCode::Char('/'));
        for c in "r1".chars() {
            press(&mut m, KeyCode::Char(c));
        }
        press(&mut m, KeyCode::Enter);
        assert_eq!(m.filter, "r1");
        press(&mut m, KeyCode::Esc);
        assert_eq!(m.filter, "");
    }

    #[test]
    fn colours_go_to_the_nearest_of_256() {
        assert_eq!(indexed(Color::Rgb(0, 0, 0)), Color::Indexed(16));
        assert_eq!(indexed(Color::Rgb(255, 255, 255)), Color::Indexed(231));
        assert_eq!(indexed(Color::Red), Color::Red);
        assert_eq!(wrap("one two three", 7), vec!["one two", "three"]);
    }
}
