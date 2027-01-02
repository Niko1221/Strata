#!/usr/bin/env bash
# Build the Linux x86_64 Strata AppImage on a Linux build host (root, internet), from a release commit, in named, resumable stages.
#
#   build_appimage.sh --commit <40 hex> --tree-hash <64 hex> [options] [stage ...]
#
# With no stage the whole chain runs from the first stage that is not done yet. Stages (in order):
#   preflight     host OS, disk, tools, state dir (refuses a state dir that belongs to another commit)
#   jammy         Ubuntu 22.04 (glibc 2.35) chroot with debootstrap (mirror probe; --base-tarball skips it); /s -> bin/bash link
#   chroot-pkgs   chroot: base packages + the webkit / gtk / appindicator development packages tauri needs
#   rust          Rust installed from the HOST into the chroot tree (rustup-init refuses to run without /proc)
#   node          node 24 toolchain (npm) from nodejs.org by pinned sha256, and the base node binary the app bundles
#   inputs        non-public inputs verified: Harness stage (files / bytes / tree digest), AppImage runtime (sha256), base node
#   source        release source (git fetch of the commit, or --src-tgz) + GATE-SRC (whole-tree hash) before anything is written into it
#   terminal      Terminal linux-x86_64 archive: --terminal-archive FILE, or built here with tools/packaging/package_terminal.py
#   control       Control staged from that archive by the HOST (bundled CPython 3.12), versions read back and checked
#   prep          in the chroot: Control check, host npm build, Harness + node into the resources, Harness gate
#   build1        in the chroot: tauri build (downloads linuxdeploy; stops there: no /proc in the chroot)
#   ldwrap        linuxdeploy and its appimage plugin extracted on the host and wrapped; the cached downloads are never overwritten
#                 before their originals are saved in <state>/orig; /s link, patch_gtk.py in the chroot, appimagetool links
#   build2        in the chroot: tauri build again (AppDir is made; the pack step stops: it needs /proc)
#   pack          the AppDir packed on the HOST with the original plugin AppImage and the pinned runtime
#   finish        repack (resources put back byte for byte), repack --check, ELF test, Harness gate on the AppImage
#   selftest      the app's own headless --self-test on the finished AppImage
#   report        sha256, size, GATE-BIN line, versions, copy to <state>/out
#
# Options:
#   --commit C           full release commit (required)           --tree-hash T   whole-tree hash INT names (64 hex), or "skip" (not for a release)
#   --state DIR          state + logs + markers (default /root/appimage-build)       --inputs DIR  folder with the uploaded inputs (default <state>/upload)
#   --src-tgz FILE       `git archive` of the commit (embedded commit id is checked); default: git fetch of the commit from --git-url
#   --git-url URL        default https://github.com/Niko1221/Strata.git
#   --terminal-archive FILE   prebuilt strata-terminal-<ver>-linux-x86_64.tar.gz (default: build it in stage terminal)
#   --app-version V / --control-version V   expected versions (default: Cargo.toml and the staged Control decide; a given value must agree)
#   --jobs N             cargo jobs (default: cores)               --manifest FILE   (default: inputs.manifest.json next to this script)
#   --base-tarball FILE  a .tar.gz of a finished jammy base (stage jammy extracts it instead of debootstrap)
#   --mirror URL         ubuntu mirror, probed (dists/jammy/InRelease must be 200 + Codename: jammy) and then used alone (default: the fastest of the manifest's candidates; the host's apt files are never read)
#   --rust-toolchain T   default: the manifest
#   --from STAGE | --only STAGE | --force STAGE   run from / only / redo a stage (a stage that runs invalidates every later stage)
#   --list               print the stage names and which are done
#
# Every stage is idempotent and logs to <state>/log/<stage>.log; <state>/status gets one line per stage. Last line: BUILD-APPIMAGE-DONE or
# BUILD-APPIMAGE-FAIL <stage>. Run it detached on a rented box:  setsid -f bash build_appimage.sh ... < /dev/null > /dev/null 2>&1  and poll <state>/status.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAGES="preflight jammy chroot-pkgs rust node inputs source terminal control prep build1 ldwrap build2 pack finish selftest report"
COMMIT=; TREE=; STATE=/root/appimage-build; INPUTS=; SRC_TGZ=; GIT_URL=https://github.com/Niko1221/Strata.git; TERM_ARC=
AV_WANT=; CV_WANT=; JOBS=$(nproc 2>/dev/null || echo 8); MANIFEST=$HERE/inputs.manifest.json; BASE_TGZ=; MIRROR=; RUST_TC=
FROM=; ONLY=; FORCE=; LIST=0; WANT=
J=/opt/jammy

while [ $# -gt 0 ]; do
  case "$1" in
    --commit) COMMIT=$2; shift 2;; --tree-hash) TREE=$2; shift 2;; --state) STATE=$2; shift 2;; --inputs) INPUTS=$2; shift 2;;
    --src-tgz) SRC_TGZ=$2; shift 2;; --git-url) GIT_URL=$2; shift 2;; --terminal-archive) TERM_ARC=$2; shift 2;;
    --app-version) AV_WANT=$2; shift 2;; --control-version) CV_WANT=$2; shift 2;; --jobs) JOBS=$2; shift 2;;
    --manifest) MANIFEST=$2; shift 2;; --base-tarball) BASE_TGZ=$2; shift 2;; --mirror) MIRROR=$2; shift 2;; --rust-toolchain) RUST_TC=$2; shift 2;;
    --from) FROM=$2; shift 2;; --only) ONLY=$2; shift 2;; --force) FORCE="$FORCE $2"; shift 2;; --list) LIST=1; shift;;
    -h|--help) sed -n 2,52p "${BASH_SOURCE[0]}"; exit 0;;
    --*) echo "unknown option $1" >&2; exit 2;;
    *) WANT="$WANT $1"; shift;;
  esac
done
mkdir -p "$STATE/done" "$STATE/log"
INPUTS=${INPUTS:-$STATE/upload}
W=$J/work/appimg          # the build tree, as the HOST sees it (/work/appimg inside the chroot)
R=$W/appsrc
RS=app/desktop/src-tauri/resources

if [ "$LIST" = 1 ]; then for s in $STAGES; do if [ -f "$STATE/done/$s" ]; then echo "done  $s  $(cat "$STATE/done/$s")"; else echo "todo  $s"; fi; done; exit 0; fi

die() { echo "ABORT: $*" >&2; exit 2; }
mf() { python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1]));
for k in sys.argv[2].split("."): d=d[k]
print(d)' "$MANIFEST" "$1"; }
mirror_ok() { # URL: <URL>/dists/jammy/InRelease must answer 200 and be the jammy release file (no pipes: pipefail + grep -q would SIGPIPE the writer)
  local u=${1%/}/dists/jammy/InRelease code body nl=$'\n'
  body=$(curl -sS --max-time 60 -o - -w "${nl}%{http_code}" "$u" 2>/dev/null) || return 1
  code=${body##*"$nl"}
  [ "$code" = 200 ] && [[ "$body" == *"${nl}Codename: jammy${nl}"* ]]
}
sha() { sha256sum "$1" | cut -d' ' -f1; }
need_sha() { # file expected label
  local got; got=$(sha "$1"); [ "$got" = "$2" ] || die "$3: sha256 $got, expected $2"; echo "verified $3 sha256 $2"; }
fetch() { # url dest [tries]
  local i; for i in 1 2 3 4 5; do curl -fsSL --retry 3 --connect-timeout 20 -o "$2.part" "$1" && mv "$2.part" "$2" && return 0; echo "fetch retry $i: $1"; sleep 5; done; return 1; }
ch() { chroot "$J" /usr/bin/env DEBIAN_FRONTEND=noninteractive HOME=/root "$@"; }
vget() { grep "^$1=" "$STATE/versions.env" 2>/dev/null | tail -1 | cut -d= -f2-; }
vset() { touch "$STATE/versions.env"; grep -v "^$1=" "$STATE/versions.env" > "$STATE/versions.env.n" || true; echo "$1=$2" >> "$STATE/versions.env.n"; mv "$STATE/versions.env.n" "$STATE/versions.env"; }

[ -n "$COMMIT" ] && [ "${#COMMIT}" = 40 ] || die "--commit <40 hex> is required"
[ -n "$TREE" ] || die "--tree-hash <64 hex> is required (or 'skip' for a try-out)"
[ -f "$MANIFEST" ] || die "no manifest $MANIFEST"

# ---------------------------------------------------------------------------------------------------------------------------------
stage_preflight() {
  [ "$(id -u)" = 0 ] || die "run as root"
  [ "$(uname -m)" = x86_64 ] || die "x86_64 host needed"
  . /etc/os-release; echo "host: $PRETTY_NAME, kernel $(uname -r), $(nproc) cores, $(free -g | awk '/^Mem/{print $2}') GB RAM"
  case "$ID" in ubuntu|debian) ;; *) die "Ubuntu or Debian host needed (debootstrap), found $ID";; esac
  [ -e /proc/self/exe ] || die "the host itself has no /proc"
  mkdir -p /opt "$STATE"
  local free; free=$(df -BG --output=avail /opt | tail -1 | tr -dc 0-9); echo "free on /opt: ${free} GB"; [ "$free" -ge 40 ] || die "under 40 GB free on /opt"
  free=$(df -BG --output=avail "$STATE" | tail -1 | tr -dc 0-9); [ "$free" -ge 10 ] || die "under 10 GB free in $STATE"
  if [ -f "$STATE/args.env" ]; then
    . "$STATE/args.env"; [ "$A_COMMIT" = "$COMMIT" ] || die "state dir $STATE belongs to commit $A_COMMIT, not $COMMIT: use a new --state (and remove $J/work/appimg)"
  else
    [ ! -e "$W/appsrc" ] || die "$W/appsrc exists but $STATE has no record of it: refusing to build over an unknown tree"
    printf 'A_COMMIT=%s\n' "$COMMIT" > "$STATE/args.env"
  fi
  export DEBIAN_FRONTEND=noninteractive
  local missing=""; for t in debootstrap curl git python3 tar gzip xz unsquashfs mksquashfs file; do command -v $t > /dev/null || missing="$missing $t"; done
  if [ -n "$missing" ]; then
    echo "installing host tools:$missing"
    apt-get update -y > "$STATE/log/apt-host.log" 2>&1 || { tail -5 "$STATE/log/apt-host.log"; die "apt update"; }
    apt-get install -y debootstrap ca-certificates curl git python3 python3-venv squashfs-tools xz-utils file gzip tar desktop-file-utils >> "$STATE/log/apt-host.log" 2>&1 || { tail -5 "$STATE/log/apt-host.log"; die "apt install"; }
  fi
  python3 -I -c 'import json' || die "python3"
  echo "PREFLIGHT-OK"
}

stage_jammy() {
  if [ ! -x $J/bin/bash ]; then
    rm -rf "$J"; mkdir -p "$J"
    if [ -n "$BASE_TGZ" ]; then
      echo "extracting base tarball $BASE_TGZ"; tar -C "$J" -xzf "$BASE_TGZ" || die "base tarball"
    else
      local best="" bt=999999 m s e
      # A mirror counts only if <m>/dists/jammy/InRelease answers HTTP 200 and names jammy (Codename: jammy). Any other answer (a 200 page of some
      # unrelated site, a redirect, a 404) is not a mirror. The host's own apt files are NOT consulted. --mirror is probed the same way and then used alone.
      if [ -n "$MIRROR" ]; then
        MIRROR=${MIRROR%/}
        mirror_ok "$MIRROR" || die "--mirror $MIRROR: $MIRROR/dists/jammy/InRelease is not a jammy release file (HTTP 200 + Codename: jammy needed)"
        best=$MIRROR
      else
        local cands; cands=$(mf apt.mirror_candidates | tr -d "[]',")
        for m in $cands; do
          m=${m%/}; s=$(date +%s%N)
          if mirror_ok "$m"; then e=$(( ($(date +%s%N) - s) / 1000000 )); echo "mirror $m: jammy InRelease in ${e} ms"; [ "$e" -lt "$bt" ] && { bt=$e; best=$m; }
          else echo "mirror $m: no usable jammy InRelease, skipped"; fi
        done
      fi
      [ -n "$best" ] || die "no usable ubuntu mirror"
      echo "mirror: $best"; echo "$best" > "$STATE/mirror"
      debootstrap --variant=minbase jammy "$J" "$best" || { rm -rf "$J"; die "debootstrap failed (removed $J, rerun the stage)"; }
    fi
  fi
  local m; m=$(cat "$STATE/mirror" 2>/dev/null || echo http://archive.ubuntu.com/ubuntu)
  printf '%s\n' "deb $m jammy main universe" "deb $m jammy-updates main universe" 'deb http://security.ubuntu.com/ubuntu jammy-security main universe' > $J/etc/apt/sources.list
  cp /etc/resolv.conf $J/etc/resolv.conf
  # the linuxdeploy wrappers start with "#!/s": a short path, because tauri overwrites bytes 8-10 of the file
  ln -sfn bin/bash $J/s
  mkdir -p $W/in
  ch /s -c 'echo "chroot ok: $(. /etc/os-release; echo $PRETTY_NAME) glibc $(ldd --version | head -1 | awk "{print \$NF}")"; echo shebang-ok'
}

stage_chroot_pkgs() {
  cp /etc/resolv.conf $J/etc/resolv.conf
  local try
  for try in 1 2; do
    ch /bin/bash -c 'apt-get update -y >/dev/null && apt-get install -y --no-install-recommends build-essential git python3 python3-pip python3-venv patchelf wget curl ca-certificates gnupg gpg-agent pkg-config libzstd-dev zlib1g-dev libnuma-dev unzip xz-utils file rsync libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev libsoup-3.0-dev libssl-dev libxdo-dev xdg-utils squashfs-tools desktop-file-utils libfuse2 binutils jq cpio fcitx5-frontend-gtk3' > "$STATE/log/apt-chroot.$try.log" 2>&1 && { echo "chroot packages installed"; return 0; }
    tail -5 "$STATE/log/apt-chroot.$try.log"; sleep 10
  done
  die "chroot packages"
}

stage_rust() {
  local tc=${RUST_TC:-$(mf rust.toolchain)}
  export RUSTUP_HOME=$J/opt/rust/rustup CARGO_HOME=$J/opt/rust/cargo
  mkdir -p $J/opt/rust "$STATE/cache"
  if ! ls -d $RUSTUP_HOME/toolchains/*/bin/cargo > /dev/null 2>&1; then
    fetch "$(mf rust.rustup_init_url)" "$STATE/cache/rustup-init" || die "rustup-init download"
    fetch "$(mf rust.rustup_init_url).sha256" "$STATE/cache/rustup-init.sha256" || die "rustup-init.sha256 download"
    [ "$(sha "$STATE/cache/rustup-init")" = "$(cut -d' ' -f1 "$STATE/cache/rustup-init.sha256")" ] || die "rustup-init sha256"
    chmod +x "$STATE/cache/rustup-init"
    "$STATE/cache/rustup-init" -y --profile minimal --default-toolchain "$tc" --no-modify-path || die "rustup-init"
  fi
  local b; b=$(ls -d $RUSTUP_HOME/toolchains/*/bin | head -1)
  LD_LIBRARY_PATH=$(dirname "$b")/lib "$b/rustc" --version | tee "$STATE/rustc.version"
  LD_LIBRARY_PATH=$(dirname "$b")/lib "$b/cargo" --version
}

stage_node() {
  mkdir -p "$STATE/cache" "$J/opt/nodefull"
  local a="$STATE/cache/$(basename "$(mf node.url)")"
  [ -f "$a" ] || fetch "$(mf node.url)" "$a" || die "node download"
  need_sha "$a" "$(mf node.archive_sha256)" "node $(mf node.version) archive"
  if [ ! -x $J/opt/nodefull/bin/node ]; then tar -xzf "$a" -C $J/opt/nodefull --strip-components=1; fi
  need_sha $J/opt/nodefull/bin/node "$(mf node.binary_sha256)" "node binary (the one the app bundles)"
  rm -rf "$STATE/in/node"; mkdir -p "$STATE/in/node"; cp $J/opt/nodefull/bin/node "$STATE/in/node/node"
  ch /opt/nodefull/bin/node --version
}

stage_inputs() {
  mkdir -p "$STATE/in" $W/in
  # Harness stage
  local hf="$INPUTS/$(mf harness.file)"
  if [ ! -f "$hf" ]; then local u; u=$(mf harness.url); [ -n "$u" ] && { mkdir -p "$INPUTS"; fetch "$u" "$hf" || die "harness download"; }; fi
  [ -f "$hf" ] || die "no Harness stage archive $hf (upload it; see README: pack_inputs.sh)"
  need_sha "$hf" "$(mf harness.archive_sha256)" "harness-stage archive"
  [ "$(stat -c %s "$hf")" = "$(mf harness.archive_bytes)" ] || die "harness archive size"
  rm -rf "$STATE/in/harness" $W/in/staged; mkdir -p "$STATE/in/harness"
  tar -xzf "$hf" -C "$STATE/in/harness" || die "harness unpack"
  [ -d "$STATE/in/harness/staged" ] || die "the Harness archive has no staged/ folder"
  python3 -I "$HERE/tree_digest.py" "$STATE/in/harness/staged" --expect-files "$(mf harness.files)" --expect-bytes "$(mf harness.bytes)" --expect-tree "$(mf harness.tree)" || die "Harness stage differs from the manifest"
  echo "GATE-INPUT harness files=$(mf harness.files) bytes=$(mf harness.bytes) tree=$(mf harness.tree)"
  mv "$STATE/in/harness/staged" $W/in/staged
  # AppImage runtime
  local rf="$INPUTS/$(mf runtime.file)"
  if [ ! -f "$rf" ]; then local u; u=$(mf runtime.url); [ -n "$u" ] && { mkdir -p "$INPUTS"; fetch "$u" "$rf" || die "runtime download"; }; fi
  [ -f "$rf" ] || die "no AppImage runtime $rf (upload it)"
  need_sha "$rf" "$(mf runtime.sha256)" "AppImage runtime"
  cp "$rf" $W/in/runtime-x86_64; chmod +x $W/in/runtime-x86_64
  # base node (made by stage node, verified there)
  [ -f "$STATE/in/node/node" ] || die "stage node has not run"
  need_sha "$STATE/in/node/node" "$(mf node.binary_sha256)" "base node"
  rm -rf $W/in/node; cp -a "$STATE/in/node" $W/in/node
  echo "INPUTS-OK"
}

stage_source() {
  rm -rf "$R"; mkdir -p "$R"
  if [ -n "$SRC_TGZ" ]; then
    local e; e=$( (gzip -dc "$SRC_TGZ" || true) | git get-tar-commit-id); [ "$e" = "$COMMIT" ] || die "embedded commit '$e' is not $COMMIT"
    tar xzmf "$SRC_TGZ" -C "$R"
  else
    local g="$STATE/gitsrc"; rm -rf "$g"; mkdir -p "$g"
    git -C "$g" init -q && git -C "$g" fetch -q --depth 1 "$GIT_URL" "$COMMIT" || die "git fetch $GIT_URL $COMMIT"
    [ "$(git -C "$g" rev-parse FETCH_HEAD)" = "$COMMIT" ] || die "fetched commit is not $COMMIT"
    git -C "$g" archive --format=tar FETCH_HEAD | tar xm -C "$R"
    rm -rf "$g"
  fi
  if [ "$TREE" = skip ]; then echo "GATE-SRC-SKIPPED (try-out build: not a release)"; else
    python3 -I "$HERE/gate_src.py" "$R" --expect "$TREE" --frozen "$COMMIT" || die "GATE-SRC"
  fi
  printf '%s\n' "${COMMIT:0:9}" > $R/BUILD_ID
  find $R -exec touch -h {} +
  local cv; cv=$(grep -m1 '^version' $R/app/desktop/src-tauri/Cargo.toml | sed 's/.*"\(.*\)".*/\1/')
  [ -n "$AV_WANT" ] && [ "$AV_WANT" != "$cv" ] && die "Cargo.toml says app $cv, --app-version says $AV_WANT"
  vset AV "$cv"; echo "app version (Cargo.toml): $cv"
  cp "$HERE/chroot_build.sh" $W/chroot_build.sh
}

stage_terminal() {
  mkdir -p "$STATE/term"
  if [ -n "$TERM_ARC" ]; then
    [ -f "$TERM_ARC" ] || die "no $TERM_ARC"; rm -f "$STATE"/term/strata-terminal-*; cp "$TERM_ARC" "$STATE/term/"; echo "Terminal archive: prebuilt $(basename "$TERM_ARC")"
  else
    rm -rf "$STATE/term" "$STATE/ctl-home"; mkdir -p "$STATE/term" "$STATE/ctl-home" "$STATE/cache"
    ( cd $R && PYTHONDONTWRITEBYTECODE=1 STRATA_COMMIT=$COMMIT HOME="$STATE/ctl-home" nice -n 5 python3 tools/packaging/package_terminal.py --out "$STATE/term" --target linux-x86_64 --commit "$COMMIT" --cache "$STATE/cache" ) > "$STATE/log/package_terminal.log" 2>&1 || { tail -20 "$STATE/log/package_terminal.log"; die "package_terminal"; }
    tail -4 "$STATE/log/package_terminal.log" | cut -c1-200
    echo "Terminal archive: built here"
  fi
  local a; a=$(ls "$STATE"/term/strata-terminal-*-linux-x86_64.tar.gz | head -1); [ -f "$a" ] || die "no Terminal archive"
  echo "GATE-BIN terminal $(sha "$a") $(stat -c %s "$a") $(basename "$a")"
}

stage_control() {
  local a; a=$(ls "$STATE"/term/strata-terminal-*-linux-x86_64.tar.gz | head -1)
  rm -rf "$STATE/termx"; mkdir -p "$STATE/termx"; tar -xzf "$a" -C "$STATE/termx"
  local py; py=$(ls "$STATE"/termx/*/python/bin/python3 2>/dev/null | head -1); [ -x "$py" ] || { echo "no bundled python in the Terminal archive, using the host python3"; py=python3; }
  echo "python for stage-control: $py ($($py --version 2>&1))"
  rm -rf "$STATE/ctl-home"; mkdir -p "$STATE/ctl-home"
  ( cd $R && PYTHONDONTWRITEBYTECODE=1 STRATA_COMMIT=$COMMIT HOME="$STATE/ctl-home" "$py" app/desktop/scripts/stage-control.py --archive "$a" ) > "$STATE/log/stage-control.log" 2>&1 || { tail -20 "$STATE/log/stage-control.log"; die "stage-control"; }
  local sv sc; sv=$(cat $R/$RS/control/VERSION); sc=$(cat $R/$RS/control/COMMIT)
  echo "staged control: VERSION=$sv COMMIT=$sc"
  [ "$sc" = "$COMMIT" ] || die "staged Control carries commit $sc"
  [ -n "$CV_WANT" ] && [ "$CV_WANT" != "$sv" ] && die "staged Control is $sv, --control-version says $CV_WANT"
  vset CV "$sv"
  find $R -exec touch -h {} +
}

inner() { # <sub>  (chroot_build.sh prep|tauri)
  ch /usr/bin/env COMMIT="$COMMIT" AV="$(vget AV)" CV="$(vget CV)" JOBS="$JOBS" /bin/bash /work/appimg/chroot_build.sh "$1"
}

stage_prep() { inner prep || die "prep"; }

tauri_run() { # label
  inner tauri 2>&1 | tee "$STATE/log/tauri-$1.out"
  local B=$W/target/release/bundle/appimage
  if ls $B/Strata_*_amd64.AppImage > /dev/null 2>&1; then echo "TAURI: an AppImage was produced in the chroot ($B)"; fi
  [ -d $B/Strata.AppDir ] && echo "AppDir present: $B/Strata.AppDir" || echo "no AppDir yet (expected after build1)"
}

stage_build1() {
  # tauri downloads linuxdeploy into /root/.cache/tauri and fails when it starts it (no /proc): the downloads are what this stage is for
  tauri_run 1
  ls -l $J/root/.cache/tauri/ || true
  ls $J/root/.cache/tauri/linuxdeploy-*-x86_64.AppImage > /dev/null 2>&1 || die "tauri did not cache linuxdeploy: see $STATE/log/tauri-1.out"
  ls $J/root/.cache/tauri/linuxdeploy-plugin-appimage.AppImage > /dev/null 2>&1 || die "tauri did not cache the appimage plugin"
}

stage_ldwrap() {
  local C=$J/root/.cache/tauri O="$STATE/orig" f i name main plug
  mkdir -p "$O"
  main=$(basename "$(ls $C/linuxdeploy-*-x86_64.AppImage | grep -v plugin | head -1)")
  plug=linuxdeploy-plugin-appimage.AppImage
  i=0
  for name in "$main" "$plug"; do
    i=$((i+1)); f=$C/$name
    [ -f "$f" ] || die "$f is missing (stage build1)"
    if [ "$(head -c 2 "$f")" = '#!' ]; then
      # already a wrapper: the original must have been saved by an earlier run
      [ -f "$O/$name" ] || die "$f is a wrapper and $O/$name does not exist: remove $f and run stage build1 again so tauri downloads it"
      echo "$name: already wrapped, original kept in $O"
    else
      [ "$(head -c 4 "$f" | od -An -tx1 | tr -d ' ')" = 7f454c46 ] || die "$f is neither a wrapper nor an ELF/AppImage"
      [ -f "$O/$name" ] || cp -p "$f" "$O/$name"      # the cached download is copied before anything touches it
    fi
    chmod +x "$O/$name"
    rm -rf "$STATE/ldx/$i"; mkdir -p "$STATE/ldx/$i"
    cp "$O/$name" "$STATE/ldx/$i/x.AppImage"
    ( cd "$STATE/ldx/$i" && ./x.AppImage --appimage-extract > /dev/null ) || die "extract $name"
    rm -rf $J/opt/ld$i; mv "$STATE/ldx/$i/squashfs-root" $J/opt/ld$i
    [ -x $J/opt/ld$i/AppRun ] || die "no AppRun in $name"
  done
  # wrappers replace the cached files (tauri runs those paths); originals live in $O, never next to them (linuxdeploy scans its own folder for plugins)
  sed "s#@LINUXDEPLOY@#/root/.cache/tauri/$main#" "$HERE/ldwrap-main.sh.tmpl" > "$C/$main"
  cp "$HERE/ldwrap-plugin.sh.tmpl" "$C/$plug"
  chmod +x "$C/$main" "$C/$plug"
  rm -f "$C"/*.orig
  cp "$HERE/patch_gtk.py" $J/root/patch_gtk.py
  ln -sfn bin/bash $J/s
  local t; for t in appimagetool mksquashfs desktop-file-validate zsyncmake; do
    [ -e $J/opt/ld2/appimagetool-prefix/usr/bin/$t ] || die "ld2 has no $t"
    ln -sf /opt/ld2/appimagetool-prefix/usr/bin/$t $J/usr/local/bin/$t
  done
  ch /s -c 'python3 --version; ls /opt/ld1/AppRun /opt/ld2/AppRun; head -c 4 /root/.cache/tauri/linuxdeploy-plugin-appimage.AppImage | od -c | head -1'
  ls -l $C
  echo "LDWRAP-DONE"
}

stage_build2() {
  tauri_run 2
  local B=$W/target/release/bundle/appimage
  [ -d $B/Strata.AppDir ] || { tail -25 "$STATE/log/tauri-2.out"; die "no Strata.AppDir after build 2"; }
  ls $B/Strata.AppDir/usr/lib/*/control/VERSION > /dev/null 2>&1 || die "the AppDir carries no Control"
  # Bundle GTK3 fcitx5 input method module and regenerate immodules.cache (#12787) so CJK/Japanese
  # preedit renders inline in WebKitGTK instead of falling back to XIM.
  ch /bin/bash -euc '
    APPDIR=/work/appimg/target/release/bundle/appimage/Strata.AppDir
    IMDIR="$APPDIR/usr/lib/gtk-3.0/3.0.0/immodules"
    IMCACHE="$APPDIR/usr/lib/gtk-3.0/3.0.0/immodules.cache"
    SRC=/usr/lib/x86_64-linux-gnu/gtk-3.0/3.0.0/immodules/im-fcitx5.so
    [ -f "$SRC" ] || { echo "missing $SRC (install fcitx5-frontend-gtk3)" >&2; exit 1; }
    mkdir -p "$IMDIR" "$APPDIR/usr/lib"
    cp -L "$SRC" "$IMDIR/im-fcitx5.so"
    for lib in $(ldd "$SRC" | awk "/=> \// {print \$3}"); do
      base=$(basename "$lib")
      case "$base" in
        # System Mesa may need a newer Wayland client than the build chroot provides.
        libwayland-client.so.*) continue ;;
        libc.so.*|libm.so.*|libdl.so.*|libpthread.so.*|librt.so.*|libresolv.so.*|ld-linux*.so.*|libstdc++.so.*|libgcc_s.so.*) continue ;;
      esac
      [ -e "$APPDIR/usr/lib/$base" ] || cp -L "$lib" "$APPDIR/usr/lib/$base"
    done
    QBIN=$(command -v gtk-query-immodules-3.0 || find /usr/lib -name gtk-query-immodules-3.0 -type f 2>/dev/null | head -1)
    [ -x "$QBIN" ] || { echo "gtk-query-immodules-3.0 not found" >&2; exit 1; }
    LD_LIBRARY_PATH="$APPDIR/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$QBIN" "$IMDIR"/*.so \
      | sed -E "s|^\"/.*/([^/]+\.so)\"$|\"\1\"|" > "$IMCACHE"
    grep -q "\"im-fcitx5.so\"" "$IMCACHE" || { echo "im-fcitx5.so missing from regenerated immodules.cache" >&2; exit 1; }
    echo "bundled fcitx5 GTK3 immodule and regenerated immodules.cache"
  '
}

stage_pack() {
  local B=$W/target/release/bundle/appimage AV; AV=$(vget AV)
  umask 022
  # the AppDir was made from files that may carry mode 0600 (a Terminal archive built under umask 077): another user could not read the AppImage
  chmod -R a+rX $R $B/Strata.AppDir
  mkdir -p $W/out
  if ls $B/Strata_*_amd64.AppImage > /dev/null 2>&1; then
    echo "an AppImage already came out of the build (host with /proc): packing step not needed"
  else
    local plug="$STATE/orig/linuxdeploy-plugin-appimage.AppImage"; [ -f "$plug" ] || die "no saved plugin original $plug"
    ( cd $B && APPIMAGE_EXTRACT_AND_RUN=1 ARCH=x86_64 NO_STRIP=1 LDAI_RUNTIME_FILE=$W/in/runtime-x86_64 OUTPUT="Strata_${AV}_amd64.AppImage" LINUXDEPLOY_OUTPUT_VERSION="$AV" timeout 1200 "$plug" --appdir Strata.AppDir ) > "$STATE/log/plugin-host.log" 2>&1
    echo "plugin rc=$?"; tail -3 "$STATE/log/plugin-host.log" | cut -c1-200
  fi
  local A; A=$(ls $B/Strata_*_amd64.AppImage 2>/dev/null | head -1); [ -f "$A" ] || { tail -20 "$STATE/log/plugin-host.log"; die "no AppImage packed"; }
  cp "$A" $W/out/Strata-base.AppImage
  ls -l $W/out/
}

stage_finish() {
  local AV; AV=$(vget AV)
  local F=$W/out/Strata-$AV-linux-x86_64.AppImage
  umask 022; chmod -R a+rX $R
  export APPIMAGE_EXTRACT_AND_RUN=1
  cd $R
  python3 tools/packaging/check_harness_bundle.py --platform linux $W/out/Strata-base.AppImage || die "the packed AppImage does not carry the pinned Harness"
  echo "== repack $(date +%T)"
  bash app/desktop/scripts/repack-appimage.sh $W/out/Strata-base.AppImage "$F" --resources $R/$RS > "$STATE/log/repack.log" 2>&1 || { tail -20 "$STATE/log/repack.log"; die "repack"; }
  tail -3 "$STATE/log/repack.log" | cut -c1-200
  echo "== repack --check"
  bash app/desktop/scripts/repack-appimage.sh "$F" "$F" --resources $R/$RS --check > "$STATE/log/check.log" 2>&1 || { tail -30 "$STATE/log/check.log"; die "repack --check"; }
  tail -4 "$STATE/log/check.log" | cut -c1-200
  echo "== ELF test"
  python3 terminal/tools/test_appimage_elf.py > "$STATE/log/elftest.log" 2>&1 || { tail -30 "$STATE/log/elftest.log"; die "ELF test"; }
  tail -3 "$STATE/log/elftest.log" | cut -c1-200
  echo "== Harness gate on the AppImage"
  python3 tools/packaging/check_harness_bundle.py --platform linux "$F" || die "Harness gate on the finished AppImage"
  echo "FINISH-OK $F"
}

stage_selftest() {
  local AV F O="$STATE/selftest"; AV=$(vget AV); F=$W/out/Strata-$AV-linux-x86_64.AppImage
  [ -f "$F" ] || die "no $F"
  rm -rf "$O"; mkdir -p "$O/home"
  ( export APPIMAGE_EXTRACT_AND_RUN=1 HOME="$O/home" STRATA_NO_DIALOG=1; unset DISPLAY WAYLAND_DISPLAY
    timeout 300 "$F" --appimage-extract-and-run --self-test="$O/report.json" > "$O/run.out" 2>&1; echo $? > "$O/rc" )
  echo "self-test exit code: $(cat "$O/rc")"
  tail -12 "$O/run.out" | cut -c1-200
  [ -f "$O/report.json" ] && cut -c1-2500 "$O/report.json"
  [ "$(cat "$O/rc")" = 0 ] && grep -q '"ok": *true' "$O/report.json" || die "the AppImage's own --self-test failed (see $O)"
  echo "SELFTEST-OK"
}

stage_report() {
  local AV CV F; AV=$(vget AV); CV=$(vget CV); F=$W/out/Strata-$AV-linux-x86_64.AppImage
  mkdir -p "$STATE/out"; cp "$F" "$STATE/out/"; cp "$STATE/versions.env" "$STATE/rustc.version" "$STATE/out/" 2>/dev/null || true
  {
    echo "commit $COMMIT   app $AV   control $CV   rustc $(cat "$STATE/rustc.version" 2>/dev/null)"
    echo "GATE-BIN appimage $(sha "$F") $(stat -c %s "$F") $(basename "$F")"
  } | tee "$STATE/out/REPORT.txt"
  # payload digests, for a comparison with another build of the same commit
  rm -rf "$STATE/rx"; mkdir -p "$STATE/rx"
  ( cd "$STATE/rx" && APPIMAGE_EXTRACT_AND_RUN=1 "$F" --appimage-extract > /dev/null 2>&1 )
  local P; P=$(dirname "$(find "$STATE/rx/squashfs-root/usr/lib" -maxdepth 2 -type d -name control | head -1)")/
  for d in control harness node host; do [ -d "$P$d" ] && echo "PAYLOAD $d $(python3 -I "$HERE/tree_digest.py" "$P$d")"; done | tee -a "$STATE/out/REPORT.txt"
  ( cd "$STATE/rx/squashfs-root" && find . | sort ) > "$STATE/out/filelist.txt"
  echo "entries: $(wc -l < "$STATE/out/filelist.txt")" | tee -a "$STATE/out/REPORT.txt"
  rm -rf "$STATE/rx"
}

# ---------------------------------------------------------------------------------------------------------------------------------
run_stage() {
  local s=$1 fn force=0
  fn=stage_${s//-/_}
  case " $FORCE " in *" $s "*) force=1;; esac
  if [ -f "$STATE/done/$s" ] && [ $force = 0 ]; then echo "SKIP $s (done $(cat "$STATE/done/$s"))"; return 0; fi
  # redoing a stage invalidates everything after it
  local seen=0 t; for t in $STAGES; do [ "$seen" = 1 ] && rm -f "$STATE/done/$t"; [ "$t" = "$s" ] && seen=1; done
  echo "=== $(date +%T) STAGE $s"
  ( set -eo pipefail; $fn ) 2>&1 | tee -a "$STATE/log/$s.log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" = 0 ]; then date +%FT%T > "$STATE/done/$s"; echo "$(date +%T) $s OK" >> "$STATE/status"; echo "STAGE-OK $s"
  else echo "$(date +%T) $s FAIL rc=$rc" >> "$STATE/status"; echo "BUILD-APPIMAGE-FAIL $s" | tee -a "$STATE/status"; exit "$rc"; fi
}

list="$STAGES"
if [ -n "$ONLY" ]; then list=$ONLY
elif [ -n "$WANT" ]; then list=$WANT
elif [ -n "$FROM" ]; then case " $STAGES " in *" $FROM "*) list=$(echo " $STAGES " | sed "s/.* $FROM /$FROM /");; *) die "unknown stage $FROM";; esac
fi
for s in $list; do case " $STAGES " in *" $s "*) ;; *) die "unknown stage $s";; esac; done
echo "build_appimage: commit $COMMIT state $STATE stages: $list" | tee -a "$STATE/status"
for s in $list; do run_stage "$s"; done
echo "BUILD-APPIMAGE-DONE $(date +%T)" | tee -a "$STATE/status"
