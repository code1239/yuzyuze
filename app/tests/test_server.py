import subprocess

import pytest
from fastapi.testclient import TestClient

import youtube


@pytest.fixture(scope="module")
def client():
    import server
    return TestClient(server.app)


@pytest.fixture
def local_video(tmp_path):
    src = tmp_path / "in.mp4"
    subprocess.run([youtube.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc=size=640x360:rate=25",
                    "-t", "4", "-pix_fmt", "yuv420p", str(src)], check=True)
    return src


def test_estimate_endpoint(client):
    r = client.post("/api/estimate", json={"frames": 565, "src_w": 1280, "src_h": 688})
    assert r.status_code == 200
    cards = {c["id"]: c for c in r.json()["cards"]}
    assert set(cards) == {"368p", "480p", "576p", "720p", "1080p"}
    assert cards["1080p"]["disabled"] is True
    assert cards["480p"]["lengths"] == [85] * 7


def test_clip_from_upload_returns_plan_and_cards(client, local_video):
    with local_video.open("rb") as f:
        up = client.post("/api/upload-video", files={"file": ("in.mp4", f, "video/mp4")})
    assert up.status_code == 200
    sid = up.json()["source_id"]

    r = client.post("/api/clip", json={"source_id": sid, "start": 0.5, "end": 3.0})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["fps"] == 25
    # 2.5 s at 25 fps is ~62 frames: a single segment, plan total equals the returned frames
    assert 60 <= body["frames"] <= 63
    assert body["plan"] == [body["frames"]]
    assert len(body["cards"]) == 5
    assert body["first_frame_url"].endswith("first.png")


def test_clip_rejects_bad_range(client):
    r = client.post("/api/clip", json={"source_id": "x", "start": 5, "end": 2})
    assert r.status_code == 400


def test_reveal_rejects_outside_work(client):
    r = client.post("/api/reveal", json={"path": "/app/server.py"})
    assert r.status_code == 400
