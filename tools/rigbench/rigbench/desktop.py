"""RigBench as a desktop app: the same pages in a native window (WebKit on macOS, Edge WebView2 on Windows) with no
browser. The app's small server listens on 127.0.0.1 only, on a free port, and stops when the window closes."""
from __future__ import annotations

import sys
import threading
import urllib.request
from pathlib import Path

from . import config, connect, ui


class Bridge:
    """Called from the page as window.pywebview.api.<name>(...)."""

    def __init__(self, base_url: str):
        self.base = base_url

    def open_window(self, path: str, title: str = "RigBench") -> bool:
        import webview
        if not path.startswith("/"):
            return False
        webview.create_window(title, self.base.rstrip("/") + path, width=1180, height=900, min_size=(720, 520))
        return True

    def choose_file(self, start: str = "") -> str | None:
        import webview
        win = webview.windows[0]
        start = str(Path(start).expanduser().parent) if start else str(Path.home() / ".ssh")
        res = win.create_file_dialog(webview.OPEN_DIALOG, directory=start, allow_multiple=False)
        return res[0] if res else None


def selftest(config_path=None) -> int:
    """For the build pipeline: the bundled server starts and serves its pages; no window."""
    httpd, url = ui.make_server(config_path, 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    page = urllib.request.urlopen(url, timeout=10).read().decode()
    js = urllib.request.urlopen(url + "static/app.js", timeout=10).read().decode()
    httpd.shutdown()
    ok = ui.TOKEN in page and "renderServer" in js
    try:
        import webview  # noqa: F401
    except ImportError:
        print("pywebview is missing")
        ok = False
    print("selftest", "passed" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    if connect.askpass_main():  # ssh is asking the app for a password
        return 0
    argv = sys.argv[1:] if argv is None else argv
    cfg_path = None
    if "--config" in argv:
        cfg_path = Path(argv[argv.index("--config") + 1])
    if "--selftest" in argv:
        return selftest(cfg_path)
    try:
        import webview
    except ImportError:
        print("The desktop window needs pywebview:  python3 -m pip install pywebview keyring\n"
              "Without it, `python3 -m rigbench ui` opens the same pages in the browser.")
        return 2
    httpd, url = ui.make_server(cfg_path, 0)
    ui.DESKTOP["on"] = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    except Exception:  # noqa: BLE001 - older pywebview
        pass
    webview.create_window("RigBench", url, js_api=Bridge(url), width=1360, height=900, min_size=(900, 600),
                          background_color="#E9EDF1")
    storage = config.HOME / "webview"
    storage.mkdir(parents=True, exist_ok=True)
    webview.start(private_mode=False, storage_path=str(storage))
    httpd.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
