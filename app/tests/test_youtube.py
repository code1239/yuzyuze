import subprocess
from pathlib import Path

import pytest

import youtube


PROBE_TEXT = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'x.mp4':
  Duration: 00:00:23.00, start: 0.000000, bitrate: 2033 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709, progressive), 1280x688 [SAR 1:1 DAR 80:43], 1898 kb/s, 25 fps, 25 tbr, 12800 tbn (default)
"""


def test_parse_probe_reads_size_fps_and_frames():
    p = youtube.parse_probe(PROBE_TEXT)
    assert p["duration"] == 23.0
    assert p["fps"] == 25
    assert p["frames"] == 575
    assert (p["width"], p["height"]) == (1280, 688)


def test_parse_probe_fractional_fps():
    text = PROBE_TEXT.replace("25 fps", "29.97 fps")
    assert youtube.parse_probe(text)["fps"] == pytest.approx(29.97)


def test_parse_probe_rejects_garbage():
    with pytest.raises(youtube.VideoError):
        youtube.parse_probe("nothing useful")


def test_pick_qualities_one_per_height_prefers_mp4_avc():
    formats = [
        {"height": 720, "ext": "webm", "vcodec": "vp9", "tbr": 2000, "fps": 25},
        {"height": 720, "ext": "mp4", "vcodec": "avc1.4d401f", "tbr": 1500, "fps": 25},
        {"height": 480, "ext": "mp4", "vcodec": "avc1", "tbr": 800, "fps": 25},
        {"height": 1080, "ext": "mp4", "vcodec": "none", "tbr": 3000},  # audio-only style entry
        {"height": None, "ext": "m4a", "vcodec": None},
    ]
    q = youtube.pick_qualities(formats)
    assert [x["height"] for x in q] == [720, 480]
    assert q[0]["vcodec"].startswith("avc1")


def test_real_clip_probe_and_first_frame(tmp_path: Path):
    """Uses bundled ffmpeg to make a tiny clip, then probes and extracts a frame."""
    src = tmp_path / "t.mp4"
    subprocess.run([youtube.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc=size=640x360:rate=25",
                    "-t", "2", "-pix_fmt", "yuv420p", str(src)], check=True)
    meta = youtube.probe(src)
    assert meta["fps"] == 25
    assert meta["frames"] == 50
    out = youtube.trim_frames(src, 45, 25, tmp_path / "c.mp4")
    assert youtube.probe(out)["frames"] == 45
    png = youtube.first_frame(out, 480, 272, tmp_path / "f.png")
    assert png.exists() and png.stat().st_size > 0
