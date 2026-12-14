"""tools/image/animate.py - the fork's animator: N frames from strata-image (the viggle4_q8/quality/chatr_bf16
profile) packed into an APNG and a GIF.

There is no video model in the fork; these are frame animations:
  vary    - N stills, seed + i (a slideshow of one prompt; the frames are not motion-coherent)
  blend   - two stills (seed, seed + 1000) cross-faded over N frames (a smooth morph)
  zoompan - one still, a growing centre crop (a Ken Burns push-in)

    python animate.py --prompt "..." --frames 8 --fps 4 -o out.apng
    python animate.py --prompt "..." --frames 16 --fps 8 --motion blend --size 768x1152 --profile viggle4

Each frame is a full strata-image run (about 11 s per 512x512 frame on the viggle4 profile = Viggle Q8+TE8); the tool prints the
per-frame time.  Needs Pillow for the APNG/GIF packing (terminal/requirements.txt has it).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                       # terminal/
sys.path.insert(0, str(HERE))
import sakura  # noqa: E402

EXE = ROOT.parent / "engine-image" / "strata-image.exe"
COND_CACHE = ""
CUDA = r"F:/CUDA/cuda-13.3/bin"


def parse_size(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def image_env() -> dict:
    env = dict(os.environ)
    dirs = [CUDA, str(EXE.parent)]
    env["PATH"] = os.pathsep.join(dirs + ([env["PATH"]] if env.get("PATH") else []))
    return env


def write_prompt_file(folder: Path, prompt: str) -> str:
    """The prompt as a UTF-8 file: argv through a Windows console is CP1251 and the tokenizer reads UTF-8."""
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "prompt.txt"
    p.write_text(prompt, encoding="utf-8", newline="")
    return str(p)


def series(profile: str, prompt: str, w: int, h: int, seed: int, n: int, outdir: Path) -> float:
    """IMG-FRAMES: one strata-image run with --frames n (one open/encode, seeds seed..seed+n-1)."""
    sec = sakura.section(sakura.MODELS_DIR, EXE, profile=profile)
    cmd = [str(EXE), "--te", sec["te"], "--dit", sec["dit"], "--vae", sec["vae"],
           "--prompt-file", write_prompt_file(outdir, prompt), "--negative", str(sec.get("negative") or ""),
           "--width", str(w), "--height", str(h), "--seed", str(seed), "--frames", str(n),
           "--steps", str(sec.get("steps") or 8), "--plan", sec["plan"], "--te-mode", sec["te_mode"],
           "--dit-mode", sec["dit_mode"], "-o", str(outdir)]
    if sec.get("sigmas"):
        cmd += ["--sigmas", str(sec["sigmas"])]
    if sec.get("cfg_scale") and float(sec["cfg_scale"]) != 1.0:
        cmd += ["--cfg-scale", str(sec["cfg_scale"])]
    if COND_CACHE:
        cmd += ["--cond-cache", COND_CACHE]
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    r = subprocess.run(cmd, env=image_env(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise SystemExit("frames run failed (rc=%d): " % r.returncode + chr(10).join(r.stderr.strip().splitlines()[-6:]))
    return time.monotonic() - t0


def frame(profile: str, prompt: str, w: int, h: int, seed: int, out: Path) -> float:
    sec = sakura.section(sakura.MODELS_DIR, EXE, profile=profile)
    cmd = [str(EXE), "--te", sec["te"], "--dit", sec["dit"], "--vae", sec["vae"],
           "--prompt-file", write_prompt_file(out.parent, prompt), "--negative", str(sec.get("negative") or ""),
           "--width", str(w), "--height", str(h), "--seed", str(seed),
           "--steps", str(sec.get("steps") or 8), "--plan", sec["plan"], "--te-mode", sec["te_mode"],
           "--dit-mode", sec["dit_mode"], "-o", str(out)]
    if sec.get("sigmas"):
        cmd += ["--sigmas", str(sec["sigmas"])]
    if sec.get("cfg_scale") and float(sec["cfg_scale"]) != 1.0:
        cmd += ["--cfg-scale", str(sec["cfg_scale"])]
    if COND_CACHE:
        cmd += ["--cond-cache", COND_CACHE]
    t0 = time.monotonic()
    r = subprocess.run(cmd, env=image_env(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0 or not out.is_file():
        raise SystemExit(f"frame failed (rc={r.returncode}): " + "\n".join(r.stderr.strip().splitlines()[-6:]))
    return time.monotonic() - t0


def zoom_crop(img, t: float):
    """a centre crop shrinking by 1..1/zoom over t in [0, 1], resized back to the frame size"""
    from PIL import Image
    w, h = img.size
    z = 1.0 + 0.35 * t
    cw, ch = int(w / z), int(h / z)
    box = ((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)
    return img.crop(box).resize((w, h), Image.LANCZOS)


def build(args) -> int:
    global COND_CACHE
    COND_CACHE = args.cond_cache
    from PIL import Image, ImageChops
    if not EXE.is_file():
        raise SystemExit(f"no strata-image at {EXE}")
    w, h = parse_size(args.size)
    work = Path(args.work) if args.work else Path(tempfile.mkdtemp(prefix="anim-"))
    work.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()
    frames = []
    times = []
    if args.motion == "vary":
        d = work / "frames"
        times.append(series(args.profile, args.prompt, w, h, args.seed, args.frames, d))
        for i in range(args.frames):
            frames.append(Image.open(d / f"frame_{i:03d}.png").convert("RGBA"))
        print(f"frames {args.frames}: {times[-1]:.1f} s total (--frames series)", flush=True)
    elif args.motion == "blend":
        p0, p1 = work / "fA.png", work / "fB.png"
        times.append(frame(args.profile, args.prompt, w, h, args.seed, p0))
        times.append(frame(args.profile, args.prompt, w, h, args.seed + 1000, p1))
        a, b = Image.open(p0).convert("RGBA"), Image.open(p1).convert("RGBA")
        for i in range(args.frames):
            t = i / max(1, args.frames - 1)
            frames.append(Image.blend(a, b, t))
            print(f"blend {i + 1}/{args.frames}", flush=True)
    elif args.motion == "zoompan":
        p = work / "f0.png"
        times.append(frame(args.profile, args.prompt, w, h, args.seed, p))
        src = Image.open(p).convert("RGBA")
        for i in range(args.frames):
            frames.append(zoom_crop(src, i / max(1, args.frames - 1)))
            print(f"zoom {i + 1}/{args.frames}", flush=True)
    else:
        raise SystemExit(f"unknown motion {args.motion!r}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ms = max(10, int(round(1000 / args.fps)))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=ms, loop=args.loop,
                   disposal=2, format="PNG")
    gif = Path(args.gif) if args.gif else out.with_suffix(".gif")
    pal = [f.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=256) for f in frames]
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=ms, loop=args.loop, disposal=2)
    if not args.keep_frames:
        for p in work.glob("*.png"):
            p.unlink()
    print(f"done: {len(frames)} frames, {args.fps} fps; APNG {out} ({out.stat().st_size // 1024} KiB), "
          f"GIF {gif} ({gif.stat().st_size // 1024} KiB); gen {sum(times):.1f} s, total {time.monotonic() - t_all:.1f} s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="animate frames from strata-image into APNG/GIF")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--size", default="512x512", help="WIDTHxHEIGHT (multiples of 16)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--motion", choices=["vary", "blend", "zoompan"], default="blend")
    ap.add_argument("--profile", choices=sorted(sakura.PROFILES), default="viggle4")
    ap.add_argument("--cond-cache", default="", help="directory of the TE condition cache: a repeated prompt skips the text encoder")
    ap.add_argument("-o", "--out", default="animation.apng")
    ap.add_argument("--gif", help="GIF path (default: same name as -o with .gif)")
    ap.add_argument("--loop", type=int, default=0)
    ap.add_argument("--keep-frames", action="store_true")
    ap.add_argument("--work", help="folder for the frames (default: a temp dir)")
    a = ap.parse_args()
    if not 2 <= a.frames <= 512:
        ap.error("--frames 2..512")
    if not 1 <= a.fps <= 30:
        ap.error("--fps 1..30")
    return build(a)


if __name__ == "__main__":
    raise SystemExit(main())
