"""FastAPI backend: info, clip download/trim, uploads, estimates, reveal in Explorer, serves the web build."""

import asyncio
import json
import shutil
import subprocess
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import comfy
import estimate
import runner
import segments
import youtube

APP = Path(__file__).parent
WORK = APP / "work"
WORK.mkdir(exist_ok=True)
SETTINGS = json.loads((APP / "settings.json").read_text(encoding="utf-8"))

app = FastAPI(title="Yüz Yüze")
app.mount("/work", StaticFiles(directory=WORK), name="work")


class ClipRequest(BaseModel):
    url: str | None = None
    source_id: str | None = None
    start: float
    end: float
    download_height: int = 480


class EstimateRequest(BaseModel):
    frames: int
    src_w: int
    src_h: int
    model: str = "fp8"


class RevealRequest(BaseModel):
    path: str


class MaskRequest(BaseModel):
    job: str
    pos: list[list[float]]          # normalized 0..1 in the first-frame image
    neg: list[list[float]] = []


class RunRequest(BaseModel):
    job: str
    photo_url: str
    prompt: str = "a person"
    pos: list[list[float]]
    neg: list[list[float]] = []
    quality: str = "480p"
    model: str = "fp8"
    seed: int | None = None
    upscale: str = "none"


def _job_dir(job: str) -> Path:
    d = (WORK / job).resolve()
    if WORK.resolve() not in d.parents or not (d / "meta.json").exists():
        raise HTTPException(404, "İş bulunamadı. Klibi yeniden hazırla.")
    return d


def _work_file(url: str) -> Path:
    p = (APP / url.lstrip("/")).resolve()
    if WORK.resolve() not in p.parents or not p.exists():
        raise HTTPException(400, "Dosya bulunamadı.")
    return p


@app.get("/api/info")
def info(url: str):
    try:
        return youtube.get_info(url, SETTINGS["cookie_browser"])
    except youtube.VideoError as e:
        raise HTTPException(400, str(e))


@app.post("/api/upload-video")
async def upload_video(file: UploadFile = File(...)):
    sid = uuid.uuid4().hex[:10]
    d = WORK / "uploads" / sid
    d.mkdir(parents=True)
    with (d / "source.mp4").open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"source_id": sid}


@app.post("/api/upload-photo")
async def upload_photo(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(400, "Fotoğraf jpg, png veya webp olmalı.")
    d = WORK / "photos"
    d.mkdir(exist_ok=True)
    name = f"{uuid.uuid4().hex[:10]}{suffix}"
    with (d / name).open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"url": f"/work/photos/{name}"}


@app.post("/api/clip")
def clip(req: ClipRequest):
    if req.end <= req.start:
        raise HTTPException(400, "Bitiş, başlangıçtan sonra olmalı.")
    job = uuid.uuid4().hex[:10]
    jdir = WORK / job
    jdir.mkdir()
    try:
        if req.url:
            src = youtube.download_range(req.url, req.start, req.end, req.download_height,
                                         jdir, SETTINGS["cookie_browser"])
        elif req.source_id:
            upload = WORK / "uploads" / req.source_id / "source.mp4"
            if not upload.exists():
                raise HTTPException(404, "Yüklenen video bulunamadı.")
            src = youtube.trim(upload, req.start, req.end - req.start, jdir / "source.mp4")
        else:
            raise HTTPException(400, "Link ya da yüklenmiş video gerekli.")

        meta = youtube.probe(src)
        p = segments.plan(meta["frames"])
        clip_path = youtube.trim_frames(src, p.total, meta["fps"], jdir / "clip.mp4")
        w, h = estimate.output_size("480p", meta["width"], meta["height"])
        youtube.first_frame(clip_path, w, h, jdir / "first.png")
    except youtube.VideoError as e:
        raise HTTPException(400, str(e))

    (jdir / "meta.json").write_text(json.dumps({
        "fps": meta["fps"], "frames": p.total, "src_w": meta["width"], "src_h": meta["height"],
        "plan": p.lengths, "first_w": w, "first_h": h,
    }), encoding="utf-8")

    return {
        "job": job,
        "clip_url": f"/work/{job}/clip.mp4",
        "first_frame_url": f"/work/{job}/first.png",
        "fps": meta["fps"],
        "src_w": meta["width"],
        "src_h": meta["height"],
        "frames": p.total,
        "shortfall": p.shortfall,
        "duration": round(p.total / meta["fps"], 2),
        "plan": p.lengths,
        "cards": estimate.estimate_all(p.total, meta["width"], meta["height"]),
    }


@app.post("/api/estimate")
def estimate_cards(req: EstimateRequest):
    return {"cards": estimate.estimate_all(req.frames, req.src_w, req.src_h, req.model)}


@app.post("/api/reveal")
def reveal(req: RevealRequest):
    target = (APP / req.path.lstrip("/")).resolve()
    if WORK.resolve() not in target.parents or not target.exists():
        raise HTTPException(400, "Bu dosya gösterilemez.")
    subprocess.Popen(["explorer", f"/select,{target}"])
    return {"ok": True}


@app.get("/api/comfy-status")
def comfy_status():
    a = runner.active()
    return {"up": comfy.is_up(), "busy": bool(a and a.status in ("queued", "running")),
            "active_run": a.id if a else None}


@app.post("/api/mask-preview")
def mask_preview(req: MaskRequest):
    jdir = _job_dir(req.job)
    if not req.pos:
        raise HTTPException(400, "En az bir yeşil nokta koy.")
    a = runner.active()
    if a and a.status in ("queued", "running"):
        raise HTTPException(409, "Üretim sürerken maske önizlenemez.")
    meta = json.loads((jdir / "meta.json").read_text(encoding="utf-8"))
    w, h = meta["first_w"], meta["first_h"]
    try:
        comfy.ensure_running()
        video = comfy.upload(jdir / "clip.mp4", f"app_{req.job}_clip.mp4")
        prompt = comfy.build_mask_prompt(
            comfy.load_template(), video=video,
            pos=[(x * w, y * h) for x, y in req.pos], neg=[(x * w, y * h) for x, y in req.neg], w=w, h=h)
        hist = comfy.run(prompt, timeout_s=600)
        src = comfy.output_file(hist, "mp_preview")
    except comfy.ComfyError as e:
        raise HTTPException(500, str(e))
    shutil.copy2(src, jdir / "mask.png")
    return {"url": f"/work/{req.job}/mask.png"}


@app.post("/api/run")
def run_start(req: RunRequest):
    jdir = _job_dir(req.job)
    if not req.pos:
        raise HTTPException(400, "En az bir yeşil nokta koy.")
    if req.quality == "1080p":
        raise HTTPException(400, "1080p üretim 12 GB için fazla. 720p seçip 'Sonucu büyüt'ü kullan.")
    if req.model not in comfy.MODELS:
        raise HTTPException(400, f"Bilinmeyen model: {req.model}")
    photo = _work_file(req.photo_url)
    try:
        s = runner.start(jdir, photo=photo, prompt=req.prompt, pos=req.pos, neg=req.neg,
                         quality=req.quality, model=req.model, seed=req.seed, upscale=req.upscale)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"run_id": s.id}


@app.post("/api/cancel/{run_id}")
def run_cancel(run_id: str):
    runner.cancel(run_id)
    return {"ok": True}


@app.get("/api/run/{run_id}")
def run_state(run_id: str):
    snap = runner.snapshot(run_id)
    if not snap:
        raise HTTPException(404, "Çalıştırma bulunamadı.")
    return snap


@app.get("/api/events/{run_id}")
async def run_events(run_id: str):
    if not runner.get(run_id):
        raise HTTPException(404, "Çalıştırma bulunamadı.")

    async def stream():
        while True:
            snap = runner.snapshot(run_id)
            yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
            if snap["status"] in ("done", "error", "cancelled"):
                break
            await asyncio.sleep(1)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


WEB_DIST = APP / "web" / "dist"
if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
