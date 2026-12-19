"""Traditional Chinese (zh-TW) catalog tooling for the desktop app (#6371).

Every src/locales/<family>-zh-TW.json (and zh-TW.json) follows its Simplified Chinese file, <family>-zh.json (and zh.json).
A zh-TW text starts as an OpenCC "s2twp" conversion of the zh text, with the Taiwan terms in TW_TERMS applied on top. After
that it is reviewed by hand, so a reviewed text is never converted again unless its zh text changes.

The locale generators (scripts/make-*-locales.py) call follow() with the new zh texts before they write <family>-zh.json,
so a generator run adds zh-TW for new strings and redoes it for changed ones. For the catalogs that are edited by hand
(zh.json, fixa, gtui, pic, tools), use the commands. From app/host:

    python scripts/zh_tw_sync.py sync              add zh-TW for every zh string that has none, drop strings zh no longer has
    python scripts/zh_tw_sync.py refresh ID...     convert these ids again (after editing their zh text by hand)
    python scripts/zh_tw_sync.py terms             apply TW_TERMS to every existing zh-TW text (after adding a term)
    python scripts/zh_tw_sync.py check             exit 1 if a zh-TW string is missing, empty, breaks a placeholder or still
                                                   has a term from TW_TERMS

Converting needs OpenCC for Python (pip install opencc). Different OpenCC versions can convert a few phrases differently,
which is why reviewed texts are kept rather than converted again on every run.
"""
import json
import re
import sys
from pathlib import Path

LOCALES = Path(__file__).resolve().parent.parent / "src" / "locales"

# Mainland terms that s2twp leaves, or converts into a form Taiwan readers don't use, as (pattern, replacement).
# Applied in order, after s2twp, to whole texts. Keep each pattern narrow enough that it never matches inside another word.
TW_TERMS = [
    (r"視訊記憶體", "顯示記憶體"),
    (r"(?<!模)型別", "類型"),
    (r"文本", "文字"),
    (r"運行", "執行"),
    (r"本地", "本機"),
    (r"調優", "調校"),
    (r"識別", "辨識"),
    (r"驅動(?!程式)", "驅動程式"),
    (r"托盤", "系統匣"),
    (r"全屏", "全螢幕"),
    (r"退出(?=全螢幕|專注)", "離開"),
    (r"退出", "結束"),
    (r"網站地址", "網址"),
    (r"(https?://|HTTPS) ?地址", r"\1 網址"),
    (r"地址", "位址"),
    (r"(?<!連接)埠", "連接埠"),
    (r"域名", "網域"),
    (r"主機名(?!稱)", "主機名稱"),
    (r"構建", "建置"),
    (r"配置", "設定"),
    (r"會話", "工作階段"),
    (r"客戶端", "用戶端"),
    (r"例項", "執行個體"),
    (r"釋出", "發布"),
    (r"流式", "串流"),
    (r"響應", "回應"),
    (r"重啟", "重新啟動"),
    (r"隧道", "通道"),
    (r"後設資料", "中繼資料"),
    (r"聯結器", "連接器"),
    (r"帖子", "貼文"),
    (r"自定義", "自訂"),
    (r"示例", "範例"),
    (r"獲取", "取得"),
    (r"只讀", "唯讀"),
    (r"打開", "開啟"),
    (r"搜索", "搜尋"),
    (r"視圖", "檢視"),
    (r"(?:標籤頁|選項卡)", "分頁"),
    (r"終端(?!機)", "終端機"),
    (r"回車", " Enter 鍵"),
    # "apply" (a setting, a value) is 套用; the noun "app" is 應用程式.
    (r"^應用$|(?<=會|即|以|或|法|數)應用|應用(?=你|此|該|於|到|這些|新的|更改|變更|設定|提示詞|並載入|前|字型)", "套用"),
    (r"應用(?!程式)", "應用程式"),
    # "via" is 透過; "pass" (a test, a check) stays 通過.
    (r"通過(?=更新|近似|簡短|網際網路|Cloudflare| Cloudflare)", "透過"),
    # Data an API or engine "returned" is 傳回; "go back" stays 返回.
    (r"(?<=未|務|擎|案)返回|返回(?=給)", "傳回"),
]
QUOTES = {"“": "「", "”": "」", "‘": "『", "’": "』"}
SLOT = re.compile(r"\{[A-Za-z0-9_.]+\}|</?[A-Za-z][A-Za-z0-9-]*[^>]*>")
_cc = None


def terms(text):
    for pattern, replacement in TW_TERMS:
        text = re.sub(pattern, replacement, text)
    return re.sub(r"(^|[\s(（「]) Enter 鍵", r"\1Enter 鍵", text)


def convert(zh_text):
    global _cc
    if _cc is None:
        try:
            import opencc
        except ImportError:
            raise SystemExit("zh_tw_sync: converting needs OpenCC for Python: pip install opencc")
        _cc = opencc.OpenCC("s2twp")
    text = _cc.convert(zh_text)
    for simplified_quote, taiwan_quote in QUOTES.items():
        text = text.replace(simplified_quote, taiwan_quote)
    return terms(text)


def paths(family):
    """family "sav" -> sav-zh.json, sav-zh-TW.json; family "" -> zh.json, zh-TW.json (the main catalog)."""
    stem = f"{family}-" if family else ""
    return LOCALES / f"{stem}zh.json", LOCALES / f"{stem}zh-TW.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def indent_of(path):
    """The zh-TW file uses the indent of its zh file: 1 space for generated catalogs, 2 for the main one."""
    if not path.exists():
        return 1
    second = path.read_text(encoding="utf-8").split("\n", 2)[1]
    return len(second) - len(second.lstrip(" ")) or 1


def write(family, data):
    zh_path, tw_path = paths(family)
    tw_path.write_text(json.dumps(data, ensure_ascii=False, indent=indent_of(zh_path)) + "\n", encoding="utf-8")


def follow(family, new_zh, refresh=()):
    """Bring <family>-zh-TW.json in line with new_zh, the zh texts about to be written (call it before writing them).
    A string keeps its zh-TW text when its zh text is unchanged; new or changed strings, and ids in refresh, are converted."""
    zh_path, tw_path = paths(family)
    old_zh, old_tw = load(zh_path), load(tw_path)
    out, converted = {}, 0
    for key, value in new_zh.items():
        if not isinstance(value, str):
            out[key] = value
        elif key in old_tw and old_zh.get(key) == value and key not in refresh:
            out[key] = old_tw[key]
        else:
            out[key] = convert(value)
            converted += 1
    write(family, out)
    return converted


def families():
    for path in sorted(LOCALES.glob("*zh.json")):
        if path.name == "zh.json":
            yield ""
        elif path.name.endswith("-zh.json"):
            yield path.name[: -len("-zh.json")]


def check():
    problems = []
    for family in families():
        zh_path, tw_path = paths(family)
        zh, tw = load(zh_path), load(tw_path)
        if not tw_path.exists():
            problems.append(f"{tw_path.name}: missing")
            continue
        for key, value in zh.items():
            if not isinstance(value, str):
                continue
            text = tw.get(key)
            if not isinstance(text, str) or (not text.strip() and value.strip()):
                problems.append(f"{tw_path.name} {key}: missing or empty")
            elif sorted(SLOT.findall(text)) != sorted(SLOT.findall(value)):
                problems.append(f"{tw_path.name} {key}: placeholders differ from zh")
            elif terms(text) != text:
                problems.append(f"{tw_path.name} {key}: still has a term from TW_TERMS: {text}")
        problems += [f"{tw_path.name} {key}: not in {zh_path.name}" for key in tw if key not in zh]
    return problems


def main(argv):
    command = argv[0] if argv else ""
    if command == "sync":
        for family in families():
            converted = follow(family, load(paths(family)[0]))
            if converted:
                print(f"{paths(family)[1].name}: {converted} converted")
    elif command == "refresh" and len(argv) > 1:
        ids = set(argv[1:])
        for family in families():
            zh = load(paths(family)[0])
            if ids & set(zh):
                print(f"{paths(family)[1].name}: {follow(family, zh, refresh=ids)} converted")
    elif command == "terms":
        for family in families():
            tw = load(paths(family)[1])
            fixed = {key: terms(value) if isinstance(value, str) else value for key, value in tw.items()}
            if fixed != tw:
                write(family, fixed)
                print(f"{paths(family)[1].name}: {sum(fixed[k] != tw[k] for k in tw)} changed")
    elif command == "check":
        problems = check()
        print("\n".join(problems) or "zh-TW catalogs are complete")
        return 1 if problems else 0
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
