"""The app: a small web page served on 127.0.0.1 only, opened in the default browser (macOS and Windows alike)."""
from __future__ import annotations

import json
import secrets
import threading
import types
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from . import __version__, cli, config, report, runner

TOKEN = secrets.token_urlsafe(24)
TYPES = {".html": "text/html; charset=utf-8", ".json": "application/json", ".csv": "text/csv; charset=utf-8",
         ".md": "text/markdown; charset=utf-8", ".txt": "text/plain; charset=utf-8"}


class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.lines: list[str] = []
        self.stop = threading.Event()
        self.result = None
        self.kind = ""

    def busy(self):
        return bool(self.thread and self.thread.is_alive())

    def log(self, msg):
        with self.lock:
            self.lines.append(str(msg))
            del self.lines[:-2000]

    def start(self, kind, fn):
        if self.busy():
            return False
        self.lines, self.result, self.kind = [], None, kind
        self.stop.clear()

        def body():
            try:
                self.result = fn()
            except SystemExit as e:
                self.log(f"error: {e}")
            except Exception as e:  # noqa: BLE001
                self.log(f"error: {type(e).__name__}: {e}")
            self.log("— finished —")

        self.thread = threading.Thread(target=body, daemon=True)
        self.thread.start()
        return True


JOB = Job()

PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>RigBench</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
:root{color-scheme:light dark;--bg:#fff;--fg:#191919;--mut:#666;--line:#e4e4e4;--card:#f6f6f4;--acc:#257de0}
@media (prefers-color-scheme:dark){:root{--bg:#191919;--fg:#efefef;--mut:#9c9c9c;--line:#333;--card:#222;--acc:#338ced}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
header{padding:14px 24px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:baseline}
header h1{font-size:18px;margin:0}header span{color:var(--mut)}
main{display:grid;grid-template-columns:380px 1fr;gap:20px;padding:20px 24px}
section{background:var(--card);border-radius:8px;padding:14px 16px;margin-bottom:16px}
h2{font-size:14px;margin:0 0 10px}label{display:block;margin:6px 0 2px;color:var(--mut);font-size:12px}
select,input[type=text],input[type=number],textarea{width:100%;box-sizing:border-box;padding:6px 8px;
border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);font:inherit}
textarea{font:12px ui-monospace,Menlo,Consolas,monospace;height:380px}
.row{display:flex;gap:8px}.row>*{flex:1}.checks label{display:inline-block;margin-right:12px;color:var(--fg);font-size:13px}
button{padding:7px 14px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg);
cursor:pointer;font:inherit;margin:8px 6px 0 0}button.go{background:var(--acc);color:#fff;border-color:var(--acc)}
button:disabled{opacity:.5;cursor:default}
pre#log{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:8px;height:300px;overflow:auto;
font:12px ui-monospace,Menlo,Consolas,monospace;white-space:pre-wrap;margin:0}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid var(--line);padding:4px 8px;text-align:left}th{color:var(--mut);font-weight:600}
a{color:var(--acc)}.mut{color:var(--mut);font-size:12px}
</style></head><body>
<header><h1>RigBench</h1><span>LLM server benchmarks over SSH · VERSION</span></header>
<main><div>
<section><h2>Run</h2>
<label>Machine</label><select id="profile"></select>
<label>Server</label><select id="server"></select>
<label>Label</label><input type="text" id="label" placeholder="e.g. qwen q2_0 both GPUs">
<label>Tests</label><div class="checks" id="suites"></div>
<div class="checks"><label><input type="checkbox" id="quick"> quick (a few minutes)</label>
<label><input type="checkbox" id="start"> start server first</label>
<label><input type="checkbox" id="stop_after"> stop server after</label>
<label><input type="checkbox" id="allow_code_exec"> run model code here</label></div>
<div class="row"><div><label>Prompt lengths</label><input type="text" id="lengths" placeholder="512,2k,8k,16k,32k"></div>
<div><label>Parallel</label><input type="text" id="levels" placeholder="1,2,4,8"></div></div>
<div class="row"><div><label>Recall lengths</label><input type="text" id="needle_lengths" placeholder="4k,16k,32k"></div>
<div><label>Runs per length</label><input type="number" id="repeats" placeholder="3" min="1"></div></div>
<div class="row"><div><label>Thinking</label><select id="thinking"><option>default</option><option>on</option><option>off</option></select></div>
<div><label>Model id</label><input type="text" id="model" placeholder="first listed"></div></div>
<button class="go" id="run">Start run</button><button id="check">Test connection</button><button id="stop">Stop</button>
</section>
<section><h2>Settings file</h2><p class="mut" id="cfgpath"></p>
<textarea id="cfg" spellcheck="false"></textarea><button id="save">Save</button></section>
</div><div>
<section><h2>Progress</h2><pre id="log"></pre></section>
<section><h2>Results</h2><table><thead><tr><th></th><th>run</th><th>model</th><th>decode tok/s</th>
<th>peak total tok/s</th><th>capability</th><th>recall</th><th></th></tr></thead><tbody id="runs"></tbody></table>
<button id="compare">Compare selected</button></section>
</div></main>
<script>
const T="TOKEN";let cfg={};
const $=id=>document.getElementById(id);
async function api(path,body){const r=await fetch(path,{method:body?"POST":"GET",
 headers:{"X-Token":T,"Content-Type":"application/json"},body:body?JSON.stringify(body):undefined});
 const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
function fill(sel,items,keep){const v=sel.value;sel.innerHTML="";for(const i of items){const o=document.createElement("option");
 o.textContent=i;sel.appendChild(o)}if(keep&&items.includes(v))sel.value=v}
function servers(){const p=(cfg.profiles||{})[$("profile").value]||{};fill($("server"),Object.keys(p.servers||{}),true)}
async function load(){const s=await api("/api/state");cfg=s.config;$("cfgpath").textContent=s.config_path;
 if(!$("cfg").dataset.dirty)$("cfg").value=JSON.stringify(cfg,null,2);
 fill($("profile"),Object.keys(cfg.profiles||{}),true);servers();
 if(!$("suites").children.length)for(const n of s.suites){const l=document.createElement("label");
  l.innerHTML=`<input type="checkbox" value="${n}" ${s.default_suites.includes(n)?"checked":""}> ${n}`;$("suites").appendChild(l)}
 const tb=$("runs");tb.innerHTML="";for(const r of s.runs){const tr=document.createElement("tr");
  const c=(v)=>{const td=document.createElement("td");td.textContent=v??"–";return td};
  const cb=document.createElement("td");cb.innerHTML=`<input type="checkbox" value="${r.name}">`;tr.appendChild(cb);
  const a=document.createElement("td");a.innerHTML=`<a target="_blank" href="/runs/${encodeURIComponent(r.name)}/report.html"></a>`;
  a.firstChild.textContent=r.name;tr.appendChild(a);
  for(const v of [r.model,r.h.decode_short,r.h.peak_aggregate,r.h.capability,r.h.needle])tr.appendChild(c(v));
  const f=document.createElement("td");f.innerHTML=`<a target="_blank" href="/runs/${encodeURIComponent(r.name)}/README.md">md</a> · <a href="/runs/${encodeURIComponent(r.name)}/requests.csv">csv</a>`;
  tr.appendChild(f);tb.appendChild(tr)}}
async function poll(){try{const s=await api("/api/job");const l=$("log");const end=l.scrollTop+l.clientHeight>=l.scrollHeight-5;
 l.textContent=s.lines.join("\n");if(end)l.scrollTop=l.scrollHeight;$("run").disabled=$("check").disabled=s.busy;
 if(poll.was&&!s.busy)load();poll.was=s.busy}catch(e){}setTimeout(poll,1000)}
function opts(){const o={profile:$("profile").value,server:$("server").value,
 suites:[...$("suites").querySelectorAll("input:checked")].map(i=>i.value)};
 for(const k of["label","lengths","levels","needle_lengths","repeats","thinking","model"])o[k]=$(k).value;
 for(const k of["quick","start","stop_after","allow_code_exec"])o[k]=$(k).checked;return o}
$("profile").onchange=servers;$("cfg").oninput=()=>$("cfg").dataset.dirty=1;
$("run").onclick=()=>api("/api/run",opts()).catch(e=>alert(e.message));
$("check").onclick=()=>api("/api/check",opts()).catch(e=>alert(e.message));
$("stop").onclick=()=>api("/api/stop",{});
$("save").onclick=async()=>{try{await api("/api/config",{text:$("cfg").value});delete $("cfg").dataset.dirty;load()}catch(e){alert(e.message)}};
$("compare").onclick=async()=>{const names=[...$("runs").querySelectorAll("input:checked")].map(i=>i.value);
 if(names.length<2)return alert("Select two or more runs.");const r=await api("/api/compare",{names});window.open(r.url,"_blank")};
load();poll();
</script></body></html>"""


def make_handler(config_path, port):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def guard(self, api=True):
            # Only this computer, only this page: the Host check stops DNS rebinding, the token stops other sites.
            if self.headers.get("Host") not in allowed_hosts:
                self.send(403, {"error": "forbidden host"})
                return False
            if api and self.headers.get("X-Token") != TOKEN:
                self.send(403, {"error": "missing token"})
                return False
            return True

        def cfg(self):
            return config.load(config_path)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path == "/":
                if self.guard(api=False):
                    self.send(200, PAGE.replace("TOKEN", TOKEN).replace("VERSION", __version__), TYPES[".html"])
                return
            if path.startswith("/runs/"):
                if not self.guard(api=False):
                    return
                base = config.runs_dir(self.cfg()).resolve()
                f = (base / path[len("/runs/"):]).resolve()
                if base not in f.parents or not f.is_file() or f.suffix not in TYPES:
                    return self.send(404, {"error": "not found"})
                return self.send(200, f.read_bytes(), TYPES[f.suffix])
            if not self.guard():
                return
            if path == "/api/state":
                cfg = self.cfg()
                runs = []
                for d in sorted(config.runs_dir(cfg).iterdir(), reverse=True):
                    try:
                        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    runs.append({"name": d.name, "model": (run.get("model") or {}).get("id"),
                                 "h": report.headline(run)})
                return self.send(200, {"config": cfg, "config_path": str(config_path or config.CONFIG),
                                       "suites": runner.ALL_SUITES, "default_suites": runner.DEFAULT_SUITES,
                                       "runs": runs})
            if path == "/api/job":
                with JOB.lock:
                    return self.send(200, {"busy": JOB.busy(), "kind": JOB.kind, "lines": JOB.lines[-600:]})
            self.send(404, {"error": "not found"})

        def do_POST(self):
            if not self.guard():
                return
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self.send(400, {"error": "bad JSON"})
            if path == "/api/config":
                try:
                    new = json.loads(body.get("text", ""))
                    assert isinstance(new.get("profiles"), dict), "the file needs a 'profiles' object"
                except (ValueError, AssertionError) as e:
                    return self.send(400, {"error": f"not saved: {e}"})
                config.save(new, config_path)
                return self.send(200, {"ok": True})
            if path == "/api/stop":
                JOB.stop.set()
                JOB.log("stop requested; the current test finishes first")
                return self.send(200, {"ok": True})
            if path == "/api/compare":
                cfg = self.cfg()
                base = config.runs_dir(cfg)
                folders = [base / Path(x).name for x in body.get("names", [])]
                out = base / "compare.html"
                report.compare(folders, out)
                return self.send(200, {"url": "/runs/compare.html"})
            if path in ("/api/check", "/api/run"):
                cfg = self.cfg()
                prof, srv = body.get("profile") or None, body.get("server") or None
                if path == "/api/check":
                    ok = JOB.start("check", lambda: runner.check(cfg, prof, srv, log=JOB.log))
                else:
                    a = types.SimpleNamespace(
                        thinking=body.get("thinking") or "default", timeout=900, quick=bool(body.get("quick")),
                        allow_code_exec=bool(body.get("allow_code_exec")), cap_tokens=4096,
                        lengths=body.get("lengths") or None, repeats=int(body["repeats"]) if body.get("repeats") else None,
                        gen=None, levels=body.get("levels") or None, needle_lengths=body.get("needle_lengths") or None,
                        max_context=None)
                    try:
                        settings = cli.build_settings(a)
                    except ValueError as e:
                        return self.send(400, {"error": f"check the number lists: {e}"})
                    suites = [s for s in body.get("suites") or [] if s in runner.ALL_SUITES]
                    if not suites:
                        return self.send(400, {"error": "pick at least one test"})
                    ok = JOB.start("run", lambda: runner.run(
                        cfg, prof, srv, suites, settings, body.get("label") or "", bool(body.get("start")),
                        bool(body.get("stop_after")), body.get("model") or None, log=JOB.log, stop_flag=JOB.stop))
                return self.send(200 if ok else 409, {"ok": ok} if ok else {"error": "a job is already running"})
            self.send(404, {"error": "not found"})

    return H


def serve(config_path=None, port=8765, open_browser=True):
    if not Path(config_path or config.CONFIG).exists():
        config.save(config.EXAMPLE, config_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(config_path, port))
    url = f"http://127.0.0.1:{port}/"
    print(f"RigBench is open at {url}  (Ctrl+C to quit)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
