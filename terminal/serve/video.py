"""serve/video.py - native temporal-pair frame sampling for Qwen4 / Qwen3-VL video inputs.

Decodes a video (data: URL, http(s) URL, or local file path) via ffmpeg/ffprobe into evenly sampled
2-frame temporal pairs (frame0, frame1, midpoint_timestamp_s) matching the vision tower's 2-tap
temporal Conv3D patch embedding (`ENCV`).
"""
from __future__ import annotations

import base64
import contextlib
import dataclasses
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from http.client import HTTPException
from pathlib import Path


DEFAULT_VIDEO_FPS = float(os.environ.get("STRATA_VIDEO_FPS", "2.0"))
DEFAULT_VIDEO_MAX_FRAMES = int(os.environ.get("STRATA_VIDEO_MAX_FRAMES", "32"))
VIDEO_URL_MAX = int(os.environ.get("STRATA_VIDEO_MAX_MB", "256")) << 20


@dataclasses.dataclass
class VideoPair:
    frame0: bytes
    frame1: bytes
    timestamp_s: float


def _network_path(path: str) -> bool:
    return path.startswith(("\\\\", "//"))


def _download_video(url: str, dest: Path) -> None:
    too_big = f"the video URL's file is over {VIDEO_URL_MAX >> 20} MiB"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "strata"}), timeout=120) as r:
            size = r.headers.get("Content-Length") or ""
            if size.isdigit() and int(size) > VIDEO_URL_MAX:
                raise ValueError(too_big)
            total = 0
            with open(dest, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > VIDEO_URL_MAX:
                        raise ValueError(too_big)
                    f.write(chunk)
    except (OSError, HTTPException) as e:
        raise ValueError(f"the video URL could not be read: {e}") from None


def _materialize_video(source: str, tmpdir: Path, *, offline: bool = False) -> Path:
    if not isinstance(source, str) or not source:
        raise ValueError("a video must be a data: URL, an http(s) URL or a local file path")
    if source.startswith("data:"):
        try:
            header, b64 = source.split(",", 1)
            raw = base64.b64decode(b64)
        except (IndexError, ValueError) as e:
            raise ValueError(f"the video's data: URL could not be read ({e})") from None
        if len(raw) > VIDEO_URL_MAX:
            raise ValueError(f"the video data: URL is over {VIDEO_URL_MAX >> 20} MiB")
        ext = ".mp4"
        m = re.search(r"video/([a-zA-Z0-9.+-]+)", header)
        if m:
            sub = m.group(1).lower()
            if sub in ("webm", "ogg", "mp4", "quicktime", "x-matroska", "avi"):
                ext = ".mov" if sub == "quicktime" else ".mkv" if sub == "x-matroska" else f".{sub}"
        dest = tmpdir / f"input{ext}"
        dest.write_bytes(raw)
        return dest
    if source.startswith(("http://", "https://")):
        if offline:
            raise ValueError("offline mode cannot download a video URL; send a data: video or local path instead")
        dest = tmpdir / "input.mp4"
        _download_video(source, dest)
        return dest
    path = source[7:] if source.startswith("file://") else source
    host = re.split(r"[/\\]", path, maxsplit=1)[0] if source.startswith("file://") else ""
    if _network_path(path) or (host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE)):
        raise ValueError("a video file must be on this computer: network paths are not read")
    if source.startswith("file://") and re.match(r"/[A-Za-z]:[/\\]", path):
        path = path[1:]                                 # file:///C:/x.mp4 (RFC 8089 on Windows) -> C:/x.mp4
    if path and os.path.isfile(path):
        return Path(path)
    raise ValueError("a video must be a data: URL, an http(s) URL or a local file path")


def _probe_duration(path: Path) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        out = subprocess.check_output(
            [ffprobe, "-v", "error", "-protocol_whitelist", "file", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            stderr=subprocess.DEVNULL, text=True, timeout=30,
        ).strip()
        val = float(out)
        return val if val > 0 else None
    except Exception:
        return None


def _probe_size(path: Path) -> tuple[int, int] | None:
    """The width and height of the first video stream, None when ffprobe cannot tell."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        out = subprocess.check_output(
            [ffprobe, "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "json", str(path)],
            stderr=subprocess.DEVNULL, text=True, timeout=30,
        )
        st = (json.loads(out).get("streams") or [{}])[0]
        w, h = int(st["width"]), int(st["height"])
        return (w, h) if w > 0 and h > 0 else None
    except Exception:
        return None


def pair_tokens_at_least(width: int, height: int, max_tokens: int, align: int = 32) -> int:
    """The fewest tokens the picture reader can make of one pair of width x height frames: its smart_resize
    (tools/vision/own/image_resize.cpp) with the reader's --max-tokens, and without the minimum, which only
    makes a picture larger.  align 32 is Qwen3-VL's patch 16 x merge 2; a smaller patch gives more tokens."""
    if width <= 0 or height <= 0 or max_tokens <= 0:
        return 1
    eps = 1e-3                                          # the reader rounds in float32: a value on a boundary counts low
    w_bar = max(align, math.floor(width / align + 0.5 - eps) * align)
    h_bar = max(align, math.floor(height / align + 0.5 - eps) * align)
    max_px = max_tokens * align * align
    if w_bar * h_bar > max_px:
        beta = math.sqrt(width * height / max_px)
        w_bar = max(align, math.floor(width / beta / align - eps) * align)
        h_bar = max(align, math.floor(height / beta / align - eps) * align)
    return max(1, (w_bar // align) * (h_bar // align))


@dataclasses.dataclass
class OpenedVideo:
    """A video on disk, probed but not decoded: what is known of it before its frames cost anything."""
    path: Path
    duration: float | None
    size: tuple[int, int] | None
    eff_fps: float
    cap_frames: int

    def pairs_at_least(self) -> int:
        """The fewest temporal pairs sampling will give (one frame of margin on the fps filter's rounding)."""
        if not self.duration:
            return 1
        frames = min(self.cap_frames, max(2, math.floor(self.duration * self.eff_fps) - 1))
        return (frames + 1) // 2

    def tokens_at_least(self, max_tokens: int, marker_tokens: int = 0) -> int:
        """The fewest prompt tokens this video becomes: its pairs, each with its image tokens and marker_tokens
        (the timestamp and the start / end markers)."""
        per_pair = pair_tokens_at_least(*self.size, max_tokens) if self.size else 1
        return self.pairs_at_least() * (per_pair + marker_tokens)


@contextlib.contextmanager
def opened_video(source: str, *, fps: float | None = None, max_frames: int | None = None, offline: bool = False):
    """The video copied or found on disk and probed (duration, frame size), not yet decoded: its token count can be
    checked before decoding.  The copy is removed when the block ends."""
    if not shutil.which("ffmpeg"):
        raise ValueError("native video support requires ffmpeg on PATH")
    target_fps = float(fps) if (fps is not None and fps > 0) else DEFAULT_VIDEO_FPS
    cap_frames = max(2, int(max_frames) if (max_frames is not None and max_frames > 0) else DEFAULT_VIDEO_MAX_FRAMES)
    if cap_frames % 2 == 1:
        cap_frames += 1
    with tempfile.TemporaryDirectory(prefix="strata-video-") as td:
        video_path = _materialize_video(source, Path(td), offline=offline)
        duration = _probe_duration(video_path)
        # Choose an effective fps that keeps decoded frame count <= cap_frames across the whole clip.
        eff_fps = target_fps
        if duration is not None and duration > 0:
            est = duration * target_fps
            if est > cap_frames:
                eff_fps = max(0.05, cap_frames / duration)
            elif est < 2.0:
                eff_fps = max(target_fps, 2.0 / max(duration, 0.1))
        yield OpenedVideo(video_path, duration, _probe_size(video_path), eff_fps, cap_frames)


def sample_opened(v: OpenedVideo) -> list[VideoPair]:
    """Decode an opened video into temporal pairs [(frame0_bytes, frame1_bytes, timestamp_s), ...]."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("native video support requires ffmpeg on PATH")
    with tempfile.TemporaryDirectory(prefix="strata-frames-") as td:
        frames_dir = Path(td)
        pattern = str(frames_dir / "f_%05d.jpg")
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            # the input is always a local file (the client's path, or the copy of a download or a data: URL): a playlist
            # inside it (HLS, ffconcat) cannot make ffmpeg open a URL, offline mode included
            "-protocol_whitelist", "file",
            "-i", str(v.path),
            "-vf", f"fps={v.eff_fps:.6f}",
            "-q:v", "2",
            "-frames:v", str(v.cap_frames + 4),
            pattern,
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=180)
        except subprocess.CalledProcessError as e:
            err = (e.stderr or "").strip().splitlines()
            msg = err[-1] if err else f"ffmpeg exited with status {e.returncode}"
            raise ValueError(f"the video could not be decoded ({msg})") from None
        except subprocess.TimeoutExpired:
            raise ValueError("decoding the video timed out") from None

        files = sorted(frames_dir.glob("f_*.jpg"))
        if not files:
            raise ValueError("the video contained no readable frames")

        # The fps filter's output frame k is the input frame nearest to k / eff_fps: that is its time in the video.
        idxs = list(range(len(files)))
        # Uniformly subsample if ffmpeg produced more than cap_frames (e.g. missing container duration).
        if len(files) > v.cap_frames:
            n = len(files)
            idxs = [round(i * (n - 1) / (v.cap_frames - 1)) for i in range(v.cap_frames)]
            files = [files[i] for i in idxs]
        return pairs_of([p.read_bytes() for p in files], [k / v.eff_fps for k in idxs])


def sample_video_pairs(source: str, *, fps: float | None = None, max_frames: int | None = None,
                       offline: bool = False) -> list[VideoPair]:
    """Decode a video (data: URL, http(s) URL or local path) into temporal pairs."""
    with opened_video(source, fps=fps, max_frames=max_frames, offline=offline) as v:
        return sample_opened(v)


def pairs_of(frames: list[bytes], times: list[float]) -> list[VideoPair]:
    """Frames and their times in seconds -> temporal pairs.  As Qwen3-VL's processor does (transformers
    Qwen3VLProcessor._calculate_timestamps): an odd count repeats the last frame, and a pair's time is the mean of
    its two frames' times."""
    frames, times = list(frames), list(times)
    if len(frames) % 2 == 1:
        frames.append(frames[-1])
        times.append(times[-1])
    return [VideoPair(frame0=frames[i], frame1=frames[i + 1], timestamp_s=0.5 * (times[i] + times[i + 1]))
            for i in range(0, len(frames), 2)]
