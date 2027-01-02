"""The gtk / gstreamer linuxdeploy plugin scripts that tauri writes use bash process substitution `< <(...)`, which needs /dev/fd (no /proc in the Vast chroot).
Rewrite them in place: the -print0 find loop writes to a temp file, other `< <(CMD)` become here-strings. Idempotent."""
import re
import sys

for p in sys.argv[1:]:
    try:
        t = open(p, encoding="utf-8").read()
    except OSError:
        continue
    if "ld-find.lst" in t and "< <(" not in t:
        continue
    old = '''    while IFS= read -r -d '' file; do
        LIBRARIES+=( "--library=$file" )
    done < <(find "$directory" \\( -type l -o -type f \\) -name "$library" -print0)'''
    new = '''    find "$directory" \\( -type l -o -type f \\) -name "$library" -print0 > /tmp/ld-find.lst
    while IFS= read -r -d '' file; do
        LIBRARIES+=( "--library=$file" )
    done < /tmp/ld-find.lst'''
    t = t.replace(old, new)
    t = re.sub(r'< <\(([^()\n]*(?:\([^()\n]*\)[^()\n]*)*)\)', lambda m: '<<< "$(' + m.group(1) + ')"', t)
    open(p, "w", encoding="utf-8", newline="\n").write(t)
    print("patched", p)
