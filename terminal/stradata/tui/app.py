"""`stradata ui`: the in-terminal app.

    ┌ STRADATA · model · state · endpoint ───────────────────────────────────────────┬ status ──────────────┐
    │ Models | Settings | Chat | Logs | System | Themes                              │ state, uptime        │
    │                                                                                │ decode / prompt speed│
    │ (the tab)                                                                      │ tokens, requests     │
    │                                                                                │ cards, RAM, CPU      │
    │                                                                                │ streamed text        │
    │                                                                                │ events               │
    └────────────────────────────────────────────────────────────────────────────────┴──────────────────────┘

Every slow step (scanning the folder, reading the cards, loading, downloads, the poll of the running server) runs in a
worker thread; the screen only draws.  Closing the app leaves the server running unless the setting says otherwise.
"""
from __future__ import annotations

import base64
import mimetypes
import threading
import time
from pathlib import Path

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (Button, DataTable, Footer, Input, Label, OptionList, RichLog, Select, Static, Switch, TabbedContent,
                             TabPane)
from textual.widgets.option_list import Option

from stradata import TITLE, __version__
from stradata import client as C
from stradata import discovery as D
from stradata import engine as E
from stradata import fetch as F
from stradata import hardware as H
from stradata import paths
from stradata import planner as P
from stradata import session as SE
from stradata import settings as ST
from stradata import supervisor as SV
from stradata import themes as TH
from stradata.tui.panel import PanelData, fmt_dur, panel_from, render

GIB = 1 << 30
ROLE_WORDS = {"model": "model", "ple": "PLE table", "mmproj": "picture reader (mmproj)", "vision": "picture reader", "mtp": "draft layer", "loop": "Loop"}


class StradataApp(App):
    TITLE = TITLE
    CSS = """
    Screen { layout: vertical; }
    #topbar { height: 1; background: $primary 30%; color: $text; padding: 0 1; }
    #body { height: 1fr; }
    #main { width: 1fr; }
    #side { width: 46; border-left: tall $primary 40%; background: $surface; padding: 0 1; }
    #status { height: auto; }
    #tokens-title, #events-title { color: $accent; text-style: bold; margin-top: 1; }
    #tokens { height: 9; border: round $primary 30%; padding: 0 1; overflow-y: hidden; color: $text 85%; }
    #events { height: 1fr; min-height: 5; border: round $primary 30%; }
    #models { height: 12; }
    #model-detail { height: 1fr; padding: 0 1; }
    .buttons { height: 3; }
    .buttons Button { margin-right: 1; min-width: 12; }
    #settings-form { height: 1fr; }
    .srow { height: auto; margin-bottom: 0; }
    .slabel { width: 30; padding-top: 1; }
    .swidget { width: 30; }
    .shelp { width: 1fr; color: $text-muted; padding: 1 0 0 1; }
    .ssection { color: $accent; text-style: bold; margin-top: 1; }
    #settings-msg { height: auto; color: $warning; padding: 0 1; }
    #chat-log { height: 1fr; border: round $primary 30%; }
    #chat-bar { height: 3; }
    #chat-input { width: 1fr; }
    #chat-image { width: 34; }
    #log-view { height: 1fr; }
    #system-info { height: 1fr; padding: 0 1; }
    #theme-list { width: 36; height: 1fr; }
    #theme-editor { width: 1fr; padding: 0 1; }
    .trow { height: 3; }
    .tlabel { width: 14; padding-top: 1; }
    """
    BINDINGS = [
        Binding("q", "quit_app", "Quit"),
        Binding("l", "load", "Load"),
        Binding("u", "unload", "Unload"),
        Binding("r", "rescan", "Rescan"),
        Binding("d", "download", "Download files"),
        Binding("i", "install_engine", "Install engine"),
        Binding("t", "next_theme", "Theme"),
        Binding("ctrl+s", "save_settings", "Save settings", show=False),
        Binding("f1", "show_tab('tab-models')", "Models", show=False),
        Binding("f2", "show_tab('tab-settings')", "Settings", show=False),
        Binding("f3", "show_tab('tab-chat')", "Chat", show=False),
        Binding("f4", "show_tab('tab-logs')", "Logs", show=False),
        Binding("f5", "show_tab('tab-system')", "System", show=False),
    ]

    def __init__(self):
        super().__init__()
        self.settings = ST.load()
        self.hw: H.Hardware | None = None
        self.eng = E.EngineInfo()
        self.scan: D.ScanResult | None = None
        self.selected: str | None = self.settings.state.get("last_model")
        self.plan: P.Plan | None = None
        self.server: dict | None = SV.running()
        self.progress: SE.Progress | None = None
        self.followers: list = []
        self.panel = PanelData()
        self.busy_job: str | None = None
        self.settings_scope: str = ""
        self.chat_history: list = []
        self._tick_lock = threading.Lock()
        self._last_phase = None
        self._tail = ""
        self._was_ready = False

    # ------------------------------------------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        yield Static(id="topbar")
        with Horizontal(id="body"):
            with TabbedContent(id="main", initial="tab-models"):
                with TabPane("Models", id="tab-models"):
                    yield DataTable(id="models", cursor_type="row", zebra_stripes=True)
                    with Horizontal(classes="buttons"):
                        yield Button("Load (l)", id="btn-load", variant="success")
                        yield Button("Unload (u)", id="btn-unload", variant="error")
                        yield Button("Download files (d)", id="btn-fetch")
                        yield Button("Rescan (r)", id="btn-rescan")
                        yield Button("Install engine (i)", id="btn-engine")
                    yield VerticalScroll(Static(id="model-detail"))
                with TabPane("Settings", id="tab-settings"):
                    with Horizontal(classes="buttons"):
                        yield Select([("All models (defaults)", "")], value="", allow_blank=False, id="scope", classes="swidget")
                        yield Button("Save (ctrl+s)", id="btn-save", variant="primary")
                        yield Button("Save & reload model", id="btn-apply", variant="success")
                        yield Button("Reset this scope", id="btn-reset")
                    yield Static(id="settings-msg")
                    yield VerticalScroll(id="settings-form")
                with TabPane("Chat", id="tab-chat"):
                    yield VerticalScroll(Static(id="chat-text"), id="chat-log")
                    with Horizontal(id="chat-bar"):
                        yield Input(placeholder="Message the loaded model, Enter to send", id="chat-input")
                        yield Input(placeholder="picture file (optional)", id="chat-image")
                        yield Select([("effort: default", ""), ("off", "off"), ("low", "low"), ("high", "high"), ("xhigh", "xhigh")],
                                     value="", allow_blank=False, id="chat-effort")
                        yield Button("Clear", id="btn-chat-clear")
                with TabPane("Logs", id="tab-logs"):
                    yield RichLog(id="log-view", wrap=False, markup=False, highlight=False, max_lines=4000)
                with TabPane("System", id="tab-system"):
                    with Horizontal(classes="buttons"):
                        yield Button("Refresh", id="btn-system")
                        yield Button("Install / update engine", id="btn-engine2")
                    yield VerticalScroll(Static(id="system-info"))
                with TabPane("Themes", id="tab-themes"):
                    with Horizontal():
                        yield OptionList(id="theme-list")
                        with VerticalScroll(id="theme-editor"):
                            yield Label("Make your own theme: start from the selected one, change the colours (#rrggbb), save.")
                            for key in ("name",) + TH.COLOR_KEYS:
                                with Horizontal(classes="trow"):
                                    yield Label(key, classes="tlabel")
                                    yield Input(id=f"theme-{key}")
                            with Horizontal(classes="trow"):
                                yield Label("dark", classes="tlabel")
                                yield Switch(value=True, id="theme-dark")
                            with Horizontal(classes="buttons"):
                                yield Button("Preview", id="btn-theme-preview")
                                yield Button("Save theme", id="btn-theme-save", variant="primary")
                                yield Button("Delete theme", id="btn-theme-delete", variant="error")
            with Vertical(id="side"):
                yield Static(id="status")
                yield Label("Streaming", id="tokens-title")
                yield Static(id="tokens")
                yield Label("Events", id="events-title")
                yield RichLog(id="events", wrap=True, markup=False, max_lines=300, min_width=30)
        yield Footer()

    # ------------------------------------------------------------------------------------------------ start
    def on_mount(self) -> None:
        self._install_themes()
        self._apply_theme(self.settings.get("theme"))
        table = self.query_one("#models", DataTable)
        table.add_columns(" ", "Model", "Format", "Size", "Vision", "Draft", "Status")
        for problem in self.settings.problems:
            self.event(problem)
        self.event(f"{TITLE} {__version__}. Models folder: {paths.shown(self.settings.models_dir())}")
        self._build_settings_form()
        self._fill_theme_list()
        self._load_theme_editor(self.theme)
        if self.server:
            self.event(f"attached to the running server ({self.server.get('model_name')}, pid {self.server.get('pid')})")
            self._follow(self.server)
            self.panel.server_started = float(self.server.get("started_at") or time.time())
        self.run_worker(self._startup, thread=True, group="startup")
        self.set_interval(max(0.2, int(self.settings.get("refresh_ms") or 500) / 1000.0), self._tick)
        self.set_interval(1.0, self._draw_topbar)

    def _startup(self) -> None:
        hw = H.detect()
        eng = E.find(hw.backend if hw.backend in ("hip", "cuda") else None)
        self.call_from_thread(self._set_hardware, hw, eng)
        self._scan_now()
        if self.settings.get("autoload_last") and not SV.running() and self.selected:
            self.call_from_thread(self.action_load)

    def _set_hardware(self, hw: H.Hardware, eng: E.EngineInfo) -> None:
        self.hw, self.eng = hw, eng
        for note in hw.notes:
            self.event(note)
        cards = ", ".join(f"{g.short} {g.vram_total_gib:.0f} GiB" for g in hw.usable_gpus()) or "no graphics card found"
        why = (eng.problem or "").split(": ")[-1].split(". ")[0] if (eng.problem and not eng.found) else ""
        self.event(f"{len(hw.usable_gpus())} card(s): {cards}. Engine: {eng.label}" + (f" ({why}; press i to install it)" if why else ""))
        self._draw_system()
        self._draw_detail()

    # ------------------------------------------------------------------------------------------------ models
    def _roots(self):
        roots = [self.settings.models_dir()]
        extra = []
        if self.settings.get("scan_strata_models"):
            sm = paths.strata_models_dir()
            roots.append(sm)
            extra.append(sm / D.QWEN4)
        return roots, extra

    def _scan_now(self) -> None:
        roots, extra = self._roots()
        try:
            paths.ensure(self.settings.models_dir())
        except OSError:
            pass
        result = D.scan(roots, extra_companion_dirs=extra)
        self.call_from_thread(self._set_scan, result)

    def _set_scan(self, result: D.ScanResult) -> None:
        self.scan = result
        for p in result.problems:
            self.event(p)
        table = self.query_one("#models", DataTable)
        table.clear()
        for m in result.models:
            serving = self.server and self.server.get("model_id") == m.id
            status = "SERVING" if serving else ("ready" if m.can_start() else ("missing files" if m.supported else "not supported"))
            style = "bold green" if serving else ("green" if m.can_start() else ("yellow" if m.supported else "dim"))
            table.add_row(Text("●" if serving else " ", style="green"), Text(m.name, style="bold" if m.can_start() else ""),
                          f"{m.format}{' ' + m.tier if m.tier else ''}", f"{m.model_bytes / 1e9:.1f} GB",
                          Text("👁 yes" if m.has_vision_files else "-", style="cyan" if m.has_vision_files else "dim"),
                          "yes" if m.mtp is not None else "-", Text(status, style=style), key=m.id)
        if not result.models:
            self.event(f"No models in {paths.shown(self.settings.models_dir())}: put each model in its own folder there and press r.")
        ids = [m.id for m in result.models]
        if self.selected not in ids:
            self.selected = ids[0] if ids else None
        if self.selected in ids:
            table.move_cursor(row=ids.index(self.selected))
        self._refresh_scope_select()
        self._draw_detail()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "models" and event.row_key is not None:
            self.selected = str(event.row_key.value)
            self._draw_detail()
            self._refresh_scope_select()

    def model(self) -> D.ModelSet | None:
        return self.scan.by_id(self.selected) if (self.scan and self.selected) else None

    def _make_plan(self, ms: D.ModelSet) -> P.Plan | None:
        if self.hw is None:
            return None
        return P.plan(ms, self.hw, self.eng, self.settings.effective(ms.id))

    def _draw_detail(self) -> None:
        box = self.query_one("#model-detail", Static)
        ms = self.model()
        if ms is None:
            box.update(Text(f"No model selected.\n\nPut each model in its own folder under {paths.shown(self.settings.models_dir())}, for example:\n"
                            "  Qwen4-35B-A3B-Ultra-abliterated/Qwen4-35B-A3B-Ultra-abliterated.strata\n"
                            "  Qwen4-35B-A3B-Ultra-abliterated/Qwen4-35B-A3B-PLE-Q8_0.gguf\n"
                            "then press r to rescan. The models folder is a setting (Settings, Folders)."))
            return
        parts = []
        head = Text(ms.name, style="bold")
        head.append(f"   {ms.title}   {ms.folder}", style="dim")
        parts.append(head)
        files = Table.grid(padding=(0, 2))
        for f in ms.files:
            facts = f.quant or (f.facts.get("projector") if f.facts else "") or ""
            files.add_row(Text(ROLE_WORDS.get(f.role, f.role), style="cyan"), f.name, f"{f.size / 1e9:.2f} GB", str(facts or ""))
        tok = "tokenizer.json found" if "tokenizer.json" in ms.tokenizer else "no tokenizer.json"
        files.add_row(Text("tokenizer", style="cyan"), tok, "", ", ".join(n for n in ms.tokenizer if n != "tokenizer.json"))
        parts.append(files)
        facts = ms.main.facts or {}
        meta = [f"{k}: {v}" for k, v in facts.items() if v not in (None, [], {}, "") and k not in ("manifest", "sampling", "note")]
        if meta:
            parts.append(Text("  ".join(meta), style="dim"))
        for x in ms.missing:
            parts.append(Text(f"MISSING  {x}", style="bold red"))
        if ms.reason:
            parts.append(Text(ms.reason, style="yellow"))
        for x in ms.notes:
            parts.append(Text(f"note  {x}", style="yellow"))
        pl = self._make_plan(ms) if ms.supported else None
        self.plan = pl
        if pl is not None:
            parts.append(Text(""))
            parts.append(Text("PLAN  " + pl.headline(), style="bold green" if pl.ok else "bold red"))
            for cp in pl.card_plans:
                parts.append(self._card_bar(cp))
            if pl.ram:
                r = pl.ram
                parts.append(Text(f"RAM: experts {r['experts_pinned_gib']:.1f} + PLE table {r['ple_gib']:.1f} + system {r['system_gib']:.1f} "
                                  f"= {r['need_gib']:.1f} of {r['total_gib']:.1f} GiB", style="green" if r["fits"] else "yellow"))
            sv = pl.sampling_view
            if sv:
                parts.append(Text(f"Sampling ({sv.get('source')}): thinking {self._kv(sv.get('thinking'))} | no thinking {self._kv(sv.get('instruct'))}", style="dim"))
            for e in pl.errors:
                parts.append(Text(f"cannot start: {e}", style="red"))
            for w in pl.warnings:
                parts.append(Text(f"warning: {w}", style="yellow"))
            for n in pl.notes:
                parts.append(Text(f"• {n}", style="dim"))
            parts.append(Text("engine: " + " ".join(pl.args), style="dim italic"))
        box.update(Group(*parts))

    @staticmethod
    def _kv(d) -> str:
        return ", ".join(f"{k} {v}" for k, v in (d or {}).items())

    @staticmethod
    def _card_bar(cp: P.CardPlan) -> Text:
        width = 40
        total = max(cp.free_gib, 0.1)
        t = Text(f"{cp.gpu.short:<16} ")
        colors = {"model trunk": "magenta", "experts": "green", "context": "cyan", "engine": "blue", "draft layer": "yellow", "pictures": "bright_cyan", "kept free": "grey50"}
        used = 0
        for label, gib in cp.bar():
            n = int(round(gib / total * width))
            n = min(n, width - used)
            if n > 0:
                t.append("█" * n, style=colors.get(label, "white"))
                used += n
        t.append("·" * (width - used), style="grey35")
        t.append(f" {cp.used_gib + cp.mtp_gib + cp.vision_gib + cp.reserve_gib:.1f}/{cp.free_gib:.1f} GiB  experts {cp.experts_frac:.0%}"
                 + (f"  {cp.gpu.link}" if cp.gpu.link else "") + ("  (screen)" if cp.gpu.display else ""))
        return t

    # ------------------------------------------------------------------------------------------------ actions
    def action_show_tab(self, tab: str) -> None:
        self.query_one("#main", TabbedContent).active = tab

    def action_rescan(self) -> None:
        self.event("scanning the models folder ...")
        self.run_worker(self._rescan_work, thread=True, group="scan", exclusive=True)

    def _rescan_work(self) -> None:
        hw = H.detect()
        eng = E.find(hw.backend if hw.backend in ("hip", "cuda") else None)
        self.call_from_thread(self._set_hardware, hw, eng)
        self._scan_now()

    def action_load(self) -> None:
        ms = self.model()
        if ms is None:
            self.notify("Select a model first.", severity="warning")
            return
        if self.busy_job:
            self.notify(f"Wait: {self.busy_job} is running.", severity="warning")
            return
        self.busy_job = "a load"
        self.run_worker(lambda: self._load_work(ms), thread=True, group="load")

    def _load_work(self, ms: D.ModelSet) -> None:
        try:
            if SV.running():
                self.call_from_thread(self.event, "stopping the model being served ...")
                SV.stop()
            hw = H.sample(H.detect())
            eng = E.find(hw.backend if hw.backend in ("hip", "cuda") else None)
            self.call_from_thread(self._set_hardware, hw, eng)
            prep = SE.prepare(ms, hw, eng, self.settings.effective(ms.id))
            state = SE.start(prep)
            self.settings.remember("last_model", ms.id)
            self.settings.save()
            self.call_from_thread(self._started, state, prep)
        except Exception as exc:                          # noqa: BLE001 - said in the app, never a crash
            self.call_from_thread(self._failed, f"{ms.id} cannot start: {exc}")
        finally:
            self.busy_job = None

    def _started(self, state: dict, prep: SE.Prepared) -> None:
        self.server = state
        self.panel = PanelData(state="loading", model=prep.model.name, server_started=state["started_at"], app_started=self.panel.app_started)
        self._was_ready = False
        self.progress = SE.Progress()
        self._follow(state)
        self.event(f"loading {prep.model.name}: {prep.plan.headline()}")
        self.event(f"run config {paths.shown(prep.config_path)}")
        self.query_one("#log-view", RichLog).clear()
        if self.scan:
            self._set_scan(self.scan)

    def _failed(self, text: str) -> None:
        self.panel.state = "failed"
        self.panel.error = text[:400]
        self.event(text)
        self.notify(text, severity="error", timeout=10)

    def _follow(self, state: dict) -> None:
        self.followers = [("server", SV.LogFollower(state["server_log"]))]
        self.followers += [(p.name, SV.LogFollower(p)) for p in SE.engine_logs(state)]
        if self.progress is None:
            self.progress = SE.Progress()

    def action_unload(self) -> None:
        if not SV.running():
            self.notify("Nothing is being served.")
            return
        self.event("stopping the server ...")
        self.run_worker(self._unload_work, thread=True, group="unload")

    def _unload_work(self) -> None:
        ok = SV.stop()
        self.call_from_thread(self._stopped, ok)

    def _stopped(self, ok: bool) -> None:
        self.server = None
        self.panel.state = "stopped"
        self.panel.server_started = None
        self.event("server stopped" if ok else "the server did not stop: see the Logs tab")
        if self.scan:
            self._set_scan(self.scan)

    def action_download(self) -> None:
        ms = self.model()
        if ms is None or not ms.downloadable:
            self.notify("This model has nothing to download.")
            return
        if self.busy_job:
            self.notify(f"Wait: {self.busy_job} is running.", severity="warning")
            return
        self.busy_job = "a download"
        self.run_worker(lambda: self._download_work(ms), thread=True, group="fetch")

    def _download_work(self, ms: D.ModelSet) -> None:
        try:
            for rel, role, size in ms.downloadable:
                last = [0.0]

                def prog(done, total, rel=rel):
                    if time.monotonic() - last[0] > 2:
                        last[0] = time.monotonic()
                        self.call_from_thread(self.event, f"{rel}: {done / 1e6:,.0f} of {(total or 0) / 1e6:,.0f} MB")
                F.fetch_companion(rel, ms.folder, progress=prog, emit=lambda line: self.call_from_thread(self.event, line))
                self.call_from_thread(self.event, f"{rel}: done")
        except Exception as exc:                          # noqa: BLE001
            self.call_from_thread(self._failed, f"download: {exc}")
        finally:
            self.busy_job = None
            self._scan_now()

    def action_install_engine(self) -> None:
        if self.busy_job:
            self.notify(f"Wait: {self.busy_job} is running.", severity="warning")
            return
        self.busy_job = "the engine install"
        self.event("installing the engine for this machine's cards from Strata's signed feed ...")
        self.run_worker(self._engine_work, thread=True, group="engine")

    def _engine_work(self) -> None:
        last = [-1]

        def prog(pct):
            if pct // 5 != last[0]:
                last[0] = pct // 5
                self.call_from_thread(self.event, f"engine download {pct}%")
        try:
            info = E.install(self.settings.get("feed") or None, emit=lambda line: self.call_from_thread(self.event, line), progress=prog)
            hw = self.hw or H.detect()
            self.call_from_thread(self._set_hardware, hw, info)
            self.call_from_thread(self.event, f"engine: {info.label}" if info.found else f"no engine: {info.problem}")
        except Exception as exc:                          # noqa: BLE001
            self.call_from_thread(self._failed, f"engine install: {exc}")
        finally:
            self.busy_job = None

    def action_quit_app(self) -> None:
        if self.settings.get("stop_server_on_exit") and SV.running():
            self.event("stopping the server before closing ...")
            SV.stop()
        self.exit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        actions = {"btn-load": self.action_load, "btn-unload": self.action_unload, "btn-fetch": self.action_download, "btn-rescan": self.action_rescan,
                   "btn-engine": self.action_install_engine, "btn-engine2": self.action_install_engine, "btn-save": self.action_save_settings,
                   "btn-apply": self._save_and_reload, "btn-reset": self._reset_scope, "btn-system": self.action_rescan,
                   "btn-chat-clear": self._chat_clear, "btn-theme-preview": self._theme_preview, "btn-theme-save": self._theme_save,
                   "btn-theme-delete": self._theme_delete}
        fn = actions.get(bid)
        if fn:
            fn()

    # ------------------------------------------------------------------------------------------------ the live poll
    def _tick(self) -> None:
        if not self._tick_lock.acquire(blocking=False):
            return
        self.run_worker(self._tick_work, thread=True, group="tick")

    def _tick_work(self) -> None:
        try:
            lines = []
            for name, f in self.followers:
                for line in f.read():
                    lines.append((name, line))
            state = SV.read_state()
            alive = bool(state) and SV.alive(state.get("pid"))
            metrics = status = health = None
            if alive:
                c = C.Client(state.get("port") or 8080, state.get("api_key") or "")
                health = c.health()
                if health:
                    status = c.status()
                    metrics = c.metrics()
            if self.hw is not None:
                H.sample(self.hw)
            self.call_from_thread(self._apply_tick, lines, state if alive else None, health, status, metrics)
        finally:
            self._tick_lock.release()

    def _apply_tick(self, lines, state, health, status, metrics) -> None:
        logv = self.query_one("#log-view", RichLog)
        for name, line in lines:
            if self.progress is not None:
                self.progress.feed(name, line)
            if line.strip():
                logv.write(Text(f"[{name}] {line}", style="red" if SE.ERROR.search(line) else ""))
            if name != "server" and line.startswith(("experts:", "PLE table:", "vision:", "MTP")):
                self.event(f"{name}: {line.strip()[:200]}")
            elif name == "server" and line.startswith(("[strata] ", "ready:")) and ("WARNING" in line or "replicas" in line or line.startswith("ready:")):
                self.event(line.strip()[:200])
        p = self.panel
        if state is None and self.server is not None:
            self.server = None
            if p.state in ("loading", "starting"):
                why = (self.progress.errors[-1] if self.progress and self.progress.errors else "see the Logs tab")
                self._failed(f"the server ended while loading: {why}")
            elif p.state not in ("failed",):
                p.state = "stopped"
                self.event("the server is no longer running")
            if self.scan:
                self._set_scan(self.scan)
        if state is not None:
            self.server = state
            p.model = state.get("model_name")
            p.server_started = float(state.get("started_at") or time.time())
            port = state.get("port") or 8080
            ips = H.lan_addresses() if (state.get("host") in ("0.0.0.0", "::", None, "")) else [state.get("host")]
            p.endpoint = f"http://{ips[0] if ips else '127.0.0.1'}:{port}/v1"
            if health:
                panel_from(metrics, status, health, p)
                p.error = None
                if not self._was_ready:
                    self._was_ready = True
                    self.event(f"READY: {p.endpoint}  (context {health.get('max_context')}, pictures {'on' if health.get('images') else 'off'})")
                    self.notify(f"{p.model} is ready at {p.endpoint}", timeout=8)
                phase = p.phase if p.state == "busy" else None
                if phase != self._last_phase:
                    if phase:
                        self.event(f"request: {phase}")
                    elif self._last_phase and p.last_decode:
                        self.event(f"request done: {p.last_tokens or 0} tokens, decode {p.last_decode:.1f} tok/s"
                                   + (f", prompt {p.last_prefill:.0f} tok/s" if p.last_prefill else ""))
                    self._last_phase = phase
                tail = (status or {}).get("tail")
                if tail:
                    self._tail = tail
            else:
                p.state = "loading"
                if self.progress is not None:
                    p.load_share, p.load_words, p.load_elapsed = self.progress.share, self.progress.words, time.time() - p.server_started
        elif p.state not in ("failed", "stopped"):
            p.state = "none"
        if self.hw is not None:
            plan_cards = set(self.plan.cards) if (self.plan and self.server) else set()
            p.gpus = [{"label": f"GPU{g.index}" + ("*" if g.index in plan_cards else ""), "used": g.vram_used, "total": g.vram_total,
                       "busy": g.busy_pct, "temp": g.temp_c, "power": g.power_w} for g in self.hw.gpus]
            p.ram_total, p.ram_used, p.cpu_pct = self.hw.memory.total, self.hw.memory.used, self.hw.cpu.usage_pct
        self.query_one("#status", Static).update(render(p, 44))
        if self.settings.get("show_token_stream"):
            self.query_one("#tokens", Static).update(Text(self._tail[-420:] if self._tail else "(the text being generated appears here)",
                                                          style="" if self._tail else "dim italic"))

    def _draw_topbar(self) -> None:
        p = self.panel
        bar = Text(f" {TITLE.upper()} ", style="bold reverse")
        if p.model:
            bar.append(f"  {p.model}", style="bold")
        words = {"none": "not loaded", "loading": f"loading {p.load_share:.0%}", "ready": "ready", "busy": p.phase or "working", "stopped": "stopped",
                 "failed": "failed", "starting": "starting"}.get(p.state, p.state)
        bar.append(f"  ·  {words}")
        if p.endpoint and p.state in ("ready", "busy", "loading"):
            bar.append(f"  ·  {p.endpoint}", style="underline")
        if p.server_started and p.state in ("ready", "busy"):
            bar.append(f"  ·  up {fmt_dur(time.time() - p.server_started)}")
        self.query_one("#topbar", Static).update(bar)

    def event(self, text: str) -> None:
        try:
            self.query_one("#events", RichLog).write(Text(time.strftime("%H:%M:%S ") + text))
        except Exception:                                 # noqa: BLE001 - before the screen exists
            pass

    # ------------------------------------------------------------------------------------------------ settings
    def _refresh_scope_select(self) -> None:
        sel = self.query_one("#scope", Select)
        opts = [("All models (defaults)", "")]
        if self.selected:
            opts.append((f"Only {self.selected[:40]}", self.selected))
        current = self.settings_scope if self.settings_scope in [v for _, v in opts] else ""
        sel.set_options(opts)
        sel.value = current

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "scope":
            self.settings_scope = event.value or ""
            self._fill_settings_values()

    def _build_settings_form(self) -> None:
        form = self.query_one("#settings-form", VerticalScroll)
        rows = []
        for section in ST.SECTIONS:
            rows.append(Label(section, classes="ssection"))
            for f in ST.FIELDS:
                if f.section != section:
                    continue
                if f.kind == "bool":
                    widget = Switch(value=bool(f.default), id=f"set-{f.key}")
                elif f.kind == "choice":
                    widget = Select([(str(c), c) for c in f.choices], prompt=str(f.default), id=f"set-{f.key}")
                elif f.key == "context":
                    widget = Select([(f"{c:,}" + ("  (default)" if c == f.default else ""), c) for c in ST.CONTEXT_CHOICES], prompt=f"{f.default:,}",
                                    id=f"set-{f.key}")
                elif f.key == "theme":
                    names = TH.theme_names(self.settings.custom_themes)
                    widget = Select([(n, n) for n in names], prompt=TH.DEFAULT_THEME, id=f"set-{f.key}")
                else:
                    ph = "auto" if f.kind.startswith("auto") or f.kind == "cards" else ("from the model" if f.kind.startswith("opt") else "")
                    widget = Input(placeholder=ph, password=f.kind == "secret", id=f"set-{f.key}")
                widget.add_class("swidget")
                rng = f.describe_range()
                rows.append(Horizontal(Label(f.label + ("" if f.restart else " ·"), classes="slabel"), widget,
                                       Static(f.help + (f"  [{rng}]" if rng and f.kind not in ("choice", "bool") else ""), classes="shelp"), classes="srow"))
        form.mount_all(rows)
        self.call_after_refresh(self._fill_settings_values)

    def _fill_settings_values(self) -> None:
        scope = self.settings_scope or None
        over = self.settings.overridden(scope)
        for f in ST.FIELDS:
            try:
                w = self.query_one(f"#set-{f.key}")
            except Exception:                             # noqa: BLE001
                continue
            value = self.settings.get(f.key, scope)
            w.disabled = bool(scope) and not f.per_model
            if isinstance(w, Switch):
                w.value = bool(value)
            elif isinstance(w, Select):
                try:
                    w.value = value
                except Exception:                         # noqa: BLE001 - a value not among the options (a context typed in the file)
                    pass
            elif isinstance(w, Input):
                if value in (None, ST.AUTO):
                    w.value = ""
                elif isinstance(value, list):
                    w.value = ",".join(map(str, value))
                else:
                    w.value = str(value)
            w.tooltip = "set for this model" if f.key in over else None
        where = f"for {scope} only (other settings are the same for every model)" if scope else "for every model"
        self.query_one("#settings-msg", Static).update(Text(f"Editing the settings {where}. Settings marked · apply at once; the others when the model is loaded again. "
                                                            f"File: {paths.shown(self.settings.path)}", style="dim"))

    def _collect_settings(self) -> list:
        scope = self.settings_scope or None
        errors = []
        for f in ST.FIELDS:
            if scope and not f.per_model:
                continue
            try:
                w = self.query_one(f"#set-{f.key}")
            except Exception:                             # noqa: BLE001
                continue
            if isinstance(w, Switch):
                raw = w.value
            elif isinstance(w, Select):
                raw = f.default if w.value is Select.BLANK else w.value
            else:
                raw = w.value
            try:
                if scope and self.settings.get(f.key) == ST.check(f.key, raw) and f.key not in self.settings.overridden(scope):
                    continue                              # unchanged from the global value: no override
                self.settings.set(f.key, raw, scope)
            except ST.SettingError as exc:
                errors.append(str(exc))
        return errors

    def action_save_settings(self) -> bool:
        errors = self._collect_settings()
        msg = self.query_one("#settings-msg", Static)
        if errors:
            msg.update(Text("Not saved: " + "; ".join(errors), style="bold red"))
            return False
        self.settings.save()
        self._apply_theme(self.settings.get("theme"))
        msg.update(Text(f"Saved to {paths.shown(self.settings.path)}.", style="green"))
        self.event("settings saved")
        self._draw_detail()
        if self.scan and str(self.scan.roots[0]) != str(self.settings.models_dir()):
            self.action_rescan()
        return True

    def _save_and_reload(self) -> None:
        if self.action_save_settings() and self.model() is not None:
            self.action_load()

    def _reset_scope(self) -> None:
        scope = self.settings_scope or None
        for f in ST.FIELDS:
            if scope and not f.per_model:
                continue
            self.settings.clear(f.key, scope)
        self.settings.save()
        self._fill_settings_values()
        self.event("settings reset " + (f"for {scope}" if scope else "to the defaults"))
        self._draw_detail()

    # ------------------------------------------------------------------------------------------------ chat
    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id not in ("chat-input", "chat-image"):
            return
        box = self.query_one("#chat-input", Input)
        text = box.value.strip()
        if not text:
            return
        st = SV.running()
        if not st:
            self.notify("Load a model first (Models tab, l).", severity="warning")
            return
        image = self.query_one("#chat-image", Input).value.strip()
        content: object = text
        if image:
            p = Path(image).expanduser()
            if not p.is_file():
                self.notify(f"{p} is not a file", severity="error")
                return
            mime = mimetypes.guess_type(p.name)[0] or "image/png"
            data = base64.b64encode(p.read_bytes()).decode("ascii")
            content = [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}]
            self._chat_add(f"[picture] {p.name}\n", "cyan")
        self.chat_history.append({"role": "user", "content": content})
        self._chat_add(f"you: {text}\n", "bold")
        box.value = ""
        self.query_one("#chat-image", Input).value = ""
        effort = self.query_one("#chat-effort", Select).value or ""
        self.run_worker(lambda: self._chat_work(st, effort), thread=True, group="chat")

    def _chat_work(self, st: dict, effort: str) -> None:
        c = C.Client(st.get("port") or 8080, st.get("api_key") or "")
        extra = {"reasoning_effort": effort} if effort else {}
        answer, thinking_shown = [], False
        buf, last = [], time.monotonic()

        def flush(force=False):
            nonlocal buf, last
            if buf and (force or time.monotonic() - last > 0.08):
                self.call_from_thread(self._chat_add, "".join(buf), "")
                buf, last = [], time.monotonic()
        self.call_from_thread(self._chat_add, "model: ", "bold green")
        for kind, value in c.chat_stream(self.chat_history, max_tokens=4096, extra=extra):
            if kind == "reasoning":
                if not thinking_shown:
                    thinking_shown = True
                    flush(True)
                    self.call_from_thread(self._chat_add, "(thinking) ", "italic dim")
                buf.append(value)
            elif kind == "content":
                if thinking_shown and not answer:
                    flush(True)
                    self.call_from_thread(self._chat_add, "\n(answer) ", "italic dim")
                answer.append(value)
                buf.append(value)
            elif kind == "usage":
                flush(True)
                self.call_from_thread(self._chat_add, f"\n[{value.get('completion_tokens')} tokens]\n\n", "dim")
            elif kind == "error":
                flush(True)
                self.call_from_thread(self._chat_add, f"\n[error] {value}\n\n", "bold red")
            flush()
        flush(True)
        if answer:
            self.chat_history.append({"role": "assistant", "content": "".join(answer)})

    def _chat_add(self, text: str, style: str = "") -> None:
        """Append to the transcript (kept as styled pieces, drawn as one text that wraps at word boundaries)."""
        pieces = getattr(self, "_chat_pieces", [])
        if pieces and pieces[-1][1] == style:
            pieces[-1] = (pieces[-1][0] + text, style)
        else:
            pieces.append((text, style))
        self._chat_pieces = pieces[-400:]
        out = Text()
        for piece, st in self._chat_pieces:
            out.append(piece, style=st or None)
        self.query_one("#chat-text", Static).update(out)
        self.query_one("#chat-log", VerticalScroll).scroll_end(animate=False)

    def _chat_clear(self) -> None:
        self.chat_history.clear()
        self._chat_pieces = []
        self.query_one("#chat-text", Static).update("")

    # ------------------------------------------------------------------------------------------------ system
    def _draw_system(self) -> None:
        hw, eng = self.hw, self.eng
        if hw is None:
            return
        t = Table.grid(padding=(0, 2))
        t.add_row(Text("System", style="bold cyan"), f"{hw.system_name}, kernel {hw.kernel}{', ' + hw.desktop if hw.desktop else ''}, host {hw.hostname}")
        t.add_row(Text("Processor", style="bold cyan"), f"{hw.cpu.name}: {hw.cpu.cores} cores, {hw.cpu.threads} threads"
                  + (", AVX2" if hw.cpu.avx2 else "") + (", AVX-512" if hw.cpu.avx512 else ""))
        lock = "unlimited" if hw.memory.memlock_limit is None else f"{hw.memory.memlock_limit / (1 << 20):.0f} MiB"
        t.add_row(Text("Memory", style="bold cyan"), f"{hw.memory.total_gib:.1f} GiB, {hw.memory.available / GIB:.1f} GiB free, swap {hw.memory.swap_total / GIB:.1f} GiB, "
                  f"lockable {lock}")
        for g in hw.gpus:
            t.add_row(Text(f"GPU{g.index}", style="bold cyan"),
                      f"{g.name} ({g.arch or '?'}, {g.compute_units or '?'} CUs), {g.vram_total_gib:.1f} GiB, {g.link or 'link ?'}"
                      + (f" ({g.link_gbs:.0f} GB/s)" if g.link_gbs else "") + (", drives a screen" if g.display else "")
                      + (f", PCI {g.pci}" if g.pci else "") + (f", power profile {g.perf_level}" if g.perf_level else ""))
        if not hw.gpus:
            t.add_row(Text("GPU", style="bold cyan"), "no graphics card found (AMD: the amdgpu driver; NVIDIA: nvidia-smi)")
        t.add_row(Text("Engine", style="bold cyan"), f"{eng.label}" + (f" at {eng.program}" if eng.program else "") + (f": {eng.problem}" if eng.problem else ""))
        if eng.features:
            t.add_row("", "features: " + " ".join(f"{k}={v}" for k, v in eng.features.items()))
        t.add_row(Text("Build", style="bold cyan"), f"this machine needs the {hw.backend} engine" + (f" for {', '.join(sorted({g.arch for g in hw.usable_gpus() if g.arch}))}" if hw.usable_gpus() else ""))
        t.add_row(Text("Endpoint", style="bold cyan"), ", ".join([f"http://127.0.0.1:{self.settings.get('port')}/v1"] +
                                                                [f"http://{ip}:{self.settings.get('port')}/v1" for ip in H.lan_addresses()]))
        t.add_row(Text("Files", style="bold cyan"), f"settings {paths.shown(self.settings.path)}; logs {paths.shown(paths.logs_dir())}; models {paths.shown(self.settings.models_dir())}")
        notes = Group(*(Text(f"• {n}", style="yellow") for n in hw.notes)) if hw.notes else Text("")
        self.query_one("#system-info", Static).update(Group(t, notes))

    # ------------------------------------------------------------------------------------------------ themes
    def _install_themes(self) -> None:
        for name, colours in TH.all_themes(self.settings.custom_themes).items():
            try:
                self.register_theme(TH.textual_theme(name, colours))
            except Exception:                             # noqa: BLE001
                continue

    def _apply_theme(self, name) -> None:
        try:
            self.theme = name if name in self.available_themes else TH.DEFAULT_THEME
        except Exception:                                 # noqa: BLE001
            self.theme = TH.DEFAULT_THEME

    def _fill_theme_list(self) -> None:
        ol = self.query_one("#theme-list", OptionList)
        ol.clear_options()
        names = [n for n in TH.theme_names(self.settings.custom_themes) if n in self.available_themes]
        ol.add_options([Option(("● " if n == self.theme else "  ") + n, id=n) for n in names])

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id != "theme-list":
            return
        name = event.option.id
        self._apply_theme(name)
        self.settings.set("theme", name)
        self.settings.save()
        self._fill_theme_list()
        self._load_theme_editor(name)
        self.event(f"theme: {name} (saved)")

    def _load_theme_editor(self, name: str) -> None:
        colours = TH.all_themes(self.settings.custom_themes).get(name)
        if colours is None:
            try:
                th = self.get_theme(name)
                colours = {k: getattr(th, k) for k in TH.COLOR_KEYS if isinstance(getattr(th, k, None), str)}
                colours["dark"] = th.dark
            except Exception:                             # noqa: BLE001
                colours = dict(TH.OWN_THEMES[TH.DEFAULT_THEME])
        self.query_one("#theme-name", Input).value = name if name in self.settings.custom_themes else f"my-{name}"[:40]
        for key in TH.COLOR_KEYS:
            value = colours.get(key) or ""
            self.query_one(f"#theme-{key}", Input).value = value if isinstance(value, str) and value.startswith("#") else ""
        self.query_one("#theme-dark", Switch).value = bool(colours.get("dark", True))

    def _theme_from_editor(self):
        name = self.query_one("#theme-name", Input).value.strip().lower()
        colours = {k: self.query_one(f"#theme-{k}", Input).value.strip() for k in TH.COLOR_KEYS}
        colours = {k: v for k, v in colours.items() if v}
        colours["dark"] = self.query_one("#theme-dark", Switch).value
        clean = TH.clean_theme(name, colours)
        return name, clean

    def _theme_preview(self) -> None:
        name, clean = self._theme_from_editor()
        if clean is None:
            self.notify("A theme needs a name (a-z, 0-9, -) and colours written #rrggbb (primary at least).", severity="error")
            return
        self.register_theme(TH.textual_theme("stradata-preview", clean))
        self.theme = "stradata-preview"

    def _theme_save(self) -> None:
        name, clean = self._theme_from_editor()
        if clean is None or name in TH.OWN_THEMES or name in TH.builtin_textual_names():
            self.notify("Use a new name (a-z, 0-9, -) and colours written #rrggbb.", severity="error")
            return
        self.settings.custom_themes[name] = clean
        self.register_theme(TH.textual_theme(name, clean))
        self.settings.set("theme", name)
        self.settings.save()
        self._apply_theme(name)
        self._fill_theme_list()
        self.event(f"theme '{name}' saved")

    def _theme_delete(self) -> None:
        name = self.query_one("#theme-name", Input).value.strip().lower()
        if name not in self.settings.custom_themes:
            self.notify("Only themes you saved can be deleted.", severity="warning")
            return
        del self.settings.custom_themes[name]
        if self.settings.get("theme") == name:
            self.settings.set("theme", TH.DEFAULT_THEME)
            self._apply_theme(TH.DEFAULT_THEME)
        self.settings.save()
        self._fill_theme_list()
        self.event(f"theme '{name}' deleted")

    def action_next_theme(self) -> None:
        names = [n for n in TH.theme_names(self.settings.custom_themes) if n in self.available_themes]
        if not names:
            return
        i = names.index(self.theme) if self.theme in names else -1
        name = names[(i + 1) % len(names)]
        self._apply_theme(name)
        self.settings.set("theme", name)
        self.settings.save()
        self._fill_theme_list()
        self.notify(f"Theme: {name}", timeout=2)


def run() -> int:
    StradataApp().run()
    st = SV.running()
    if st:
        print(f"{TITLE}: {st.get('model_name')} is still being served at http://127.0.0.1:{st.get('port')}/v1 (stradata stop ends it).")
    return 0
