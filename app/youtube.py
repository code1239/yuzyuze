"""YouTube and local-video helpers: info, range download, trimming, probing, first frame."""

import re
import subprocess
from pathlib import Path

import imageio_ffmpeg
import yt_dlp
from yt_dlp.utils import download_range_func

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
COOKIE_HINT = "Chrome'u kapatıp tekrar dene ya da ayarlardan Firefox'u seç."


class VideoError(RuntimeError):
    """User-facing error (Turkish message)."""


def _base_opts(cookie_browser: str | None) -> dict:
    opts: dict = {"quiet": True, "no_warnings": True, "noplaylist": True}
    if cookie_browser:
        opts["cookiesfrombrowser"] = (cookie_browser,)
    return opts


def _with_cookie_retry(run, cookie_browser: str | None):
    """Try without cookies first; on YouTube bot-check, retry with the browser's cookies."""
    try:
        return run(None)
    except yt_dlp.utils.DownloadError as e:
        msg = str(e)
        if "Sign in to confirm" not in msg and "429" not in msg:
            raise VideoError(f"YouTube hatası: {msg}") from e
        if not cookie_browser:
            raise VideoError("YouTube bot doğrulaması istedi. Ayarlarda bir tarayıcı seçip tekrar dene.") from e
        try:
            return run(cookie_browser)
        except yt_dlp.utils.DownloadError as e2:
            raise VideoError(f"Çerezle de olmadı: {e2}. {COOKIE_HINT}") from e2


def pick_qualities(formats: list[dict]) -> list[dict]:
    """One entry per video height, preferring mp4 / avc1 with the highest bitrate."""
    best: dict[int, tuple[tuple, dict]] = {}
    for f in formats:
        h = f.get("height")
        vcodec = f.get("vcodec")
        if not h or not vcodec or vcodec == "none":
            continue
        score = (f.get("ext") == "mp4", str(vcodec).startswith("avc1"), f.get("tbr") or 0)
        if h not in best or score > best[h][0]:
            best[h] = (score, f)
    out = []
    for h in sorted(best, reverse=True):
        f = best[h][1]
        out.append({
            "height": h,
            "fps": f.get("fps"),
            "vcodec": f.get("vcodec"),
            "tbr_kbps": round(f.get("tbr") or 0),
        })
    return out


def get_info(url: str, cookie_browser: str | None = None) -> dict:
    def run(browser):
        with yt_dlp.YoutubeDL(_base_opts(browser) | {"skip_download": True}) as ydl:
            return ydl.extract_info(url, download=False)

    info = _with_cookie_retry(run, cookie_browser)
    return {
        "title": info.get("title"),
        "duration": float(info.get("duration") or 0),
        "fps": info.get("fps"),
        "width": info.get("width"),
        "height": info.get("height"),
        "qualities": pick_qualities(info.get("formats") or []),
    }


def download_range(url: str, start: float, end: float, height: int, out_dir: Path,
                   cookie_browser: str | None = None, progress=None) -> Path:
    """Download only [start, end] seconds at the given height. Returns the mp4 path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "source.mp4"

    def run(browser):
        opts = _base_opts(browser) | {
            "format": f"bv*[height={height}][ext=mp4]+ba[ext=m4a]/bv*[height={height}]+ba/b[height<={height}]",
            "merge_output_format": "mp4",
            "download_ranges": download_range_func(None, [(start, end)]),
            "force_keyframes_at_cuts": True,
            "ffmpeg_location": FFMPEG,
            "outtmpl": str(out_dir / "source.%(ext)s"),
            "overwrites": True,
        }
        if progress:
            opts["progress_hooks"] = [progress]
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])

    _with_cookie_retry(run, cookie_browser)
    if not target.exists():
        raise VideoError("İndirme tamamlanamadı, dosya oluşmadı.")
    return target


_DUR = re.compile(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)")
_RES = re.compile(r"(\d{3,5})x(\d{3,5})")
_FPS = re.compile(r"(\d+(?:\.\d+)?) fps")
_TBR = re.compile(r"(\d+(?:\.\d+)?) tbr")


def parse_probe(text: str) -> dict:
    """Parse `ffmpeg -i` stderr into duration / fps / frames / size."""
    m = _DUR.search(text)
    video_lines = [l for l in text.splitlines() if "Video:" in l]
    if not m or not video_lines:
        raise VideoError("Video bilgisi okunamadı.")
    duration = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
    line = video_lines[0]
    res = _RES.search(line)
    fps_m = _FPS.search(line) or _TBR.search(line)
    if not res or not fps_m:
        raise VideoError("Çözünürlük veya fps okunamadı.")
    fps = float(fps_m[1])
    return {
        "duration": duration,
        "fps": fps,
        "frames": round(duration * fps),
        "width": int(res[1]),
        "height": int(res[2]),
    }


def _run_ffmpeg(args: list[str]) -> None:
    r = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise VideoError(f"ffmpeg hatası: {r.stderr.strip()[-300:]}")


def probe(path: Path) -> dict:
    r = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return parse_probe(r.stderr)


def trim(src: Path, start: float, duration: float, out: Path) -> Path:
    """Cut [start, start+duration] from a local file (re-encodes for frame accuracy)."""
    _run_ffmpeg(["-ss", f"{start:.3f}", "-i", str(src), "-t", f"{duration:.3f}",
                 "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-movflags", "+faststart", str(out)])
    return out


def trim_frames(src: Path, n_frames: int, fps: float, out: Path) -> Path:
    """Keep exactly the first n_frames (and matching audio length)."""
    _run_ffmpeg(["-i", str(src), "-frames:v", str(n_frames), "-t", f"{n_frames / fps:.4f}",
                 "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-movflags", "+faststart", str(out)])
    return out


def first_frame(src: Path, w: int, h: int, out_png: Path) -> Path:
    """First frame scaled and center-cropped to w x h (same crop as ComfyUI ImageScale 'center')."""
    _run_ffmpeg(["-i", str(src), "-frames:v", "1",
                 "-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}",
                 str(out_png)])
    return out_png
