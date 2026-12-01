"""Background generation runs: one at a time, progress state for SSE, result handling, calibration."""

import json
import random
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import comfy
import estimate
import segments
import youtube

STAGE_BY_CLASS = {
    "UNETLoader": "Model yükleniyor", "UnetLoaderGGUF": "Model yükleniyor",
    "CLIPLoader": "Metin modeli yükleniyor", "CLIPTextEncode": "Prompt hazırlanıyor",
    "LoadVideo": "Video okunuyor", "DWPreprocessor": "Poz çıkarılıyor",
    "DownloadAndLoadSAM2Model": "Maske modeli yükleniyor", "Sam2Segmentation": "Kişi maskeleniyor",
    "WanAnimateToVideo": "Bölüm hazırlanıyor", "KSampler": "Üretiliyor",
    "VAEDecode": "Kareler çözülüyor", "CreateVideo": "Video birleştiriliyor", "SaveVideo": "Kaydediliyor",
}


@dataclass
class RunState:
    id: str
    job: str
    status: str = "queued"            # queued | running | done | error | cancelled
    stage: str = "Sırada"
    segment: int = 0
    segments: int = 0
    step: int = 0
    steps: int = estimate.STEPS
    percent: float = 0.0
    elapsed_s: float = 0.0
    remaining_s: float | None = None
    est_total_s: float = 0.0
    quality: str = ""
    error: str | None = None
    error_code: str | None = None
    result_url: str | None = None
    upscaled_url: str | None = None
    started: float = field(default_factory=time.time)


RUNS: dict[str, RunState] = {}
_LOCK = threading.Lock()
_ACTIVE: str | None = None


def active() -> RunState | None:
    return RUNS.get(_ACTIVE) if _ACTIVE else None


def get(run_id: str) -> RunState | None:
    return RUNS.get(run_id)


def snapshot(run_id: str) -> dict | None:
    s = RUNS.get(run_id)
    if not s:
        return None
    if s.status == "running":
        s.elapsed_s = round(time.time() - s.started, 1)
    return asdict(s)


def _scale_points(points: list[list[float]], w: int, h: int) -> list[tuple[float, float]]:
    return [(float(x) * w, float(y) * h) for x, y in points]


def start(job_dir: Path, *, photo: Path, prompt: str, pos: list, neg: list,
          quality: str, model: str, seed: int | None, upscale: str) -> RunState:
    global _ACTIVE
    with _LOCK:
        if active() and active().status in ("queued", "running"):
            raise RuntimeError("Zaten bir üretim çalışıyor.")
        meta = json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))
        rid = uuid.uuid4().hex[:8]
        s = RunState(id=rid, job=job_dir.name, quality=quality)
        RUNS[rid] = s
        _ACTIVE = rid
    args = dict(job_dir=job_dir, meta=meta, photo=photo, prompt=prompt, pos=pos, neg=neg,
                quality=quality, model=model, seed=seed if seed is not None else random.randint(1, 2**31),
                upscale=upscale)
    threading.Thread(target=_work, args=(s, args), daemon=True).start()
    return s


def cancel(run_id: str) -> None:
    s = RUNS.get(run_id)
    if s and s.status in ("queued", "running"):
        comfy.interrupt()


def _work(s: RunState, a: dict) -> None:
    meta, job_dir = a["meta"], a["job_dir"]
    try:
        s.status, s.stage, s.started = "running", "ComfyUI hazırlanıyor", time.time()
        comfy.ensure_running()

        w, h = estimate.output_size(a["quality"], meta["src_w"], meta["src_h"])
        lengths = segments.plan(meta["frames"]).lengths
        est = estimate.estimate(meta["frames"], w, h, a["model"])
        s.est_total_s, s.segments = est["total_s"], len(lengths)
        pre_share = (est["parts"]["load_s"] + est["parts"]["preprocess_s"]) / max(est["total_s"], 1)

        s.stage = "Dosyalar yükleniyor"
        video = comfy.upload(job_dir / "clip.mp4", f"app_{s.job}_clip.mp4")
        photo = comfy.upload(a["photo"], f"app_{s.job}_photo{a['photo'].suffix}")

        prompt = comfy.build_prompt(
            comfy.load_template(), video=video, photo=photo, prompt=a["prompt"],
            pos=_scale_points(a["pos"], w, h), neg=_scale_points(a["neg"], w, h),
            w=w, h=h, lengths=lengths, fps=meta["fps"], seed=a["seed"], model=a["model"],
            out_prefix=f"video/app_{s.job}_{s.id}")

        samples: list[dict] = []
        last_tick: dict[str, float] = {}

        def on_event(msg: dict) -> None:
            t, d = msg["type"], msg.get("data", {})
            now = time.time()
            s.elapsed_s = round(now - s.started, 1)
            if t == "executing" and d.get("node"):
                node = prompt.get(d["node"], {})
                s.stage = STAGE_BY_CLASS.get(node.get("class_type"), s.stage)
                seg = comfy.segment_of(d["node"])
                if seg:
                    if seg != s.segment:
                        s.step = 0
                    s.segment = seg
                    s.stage = f"{s.stage} · bölüm {seg}/{s.segments}"
            elif t == "progress" and prompt.get(d.get("node"), {}).get("class_type") == "KSampler":
                node_id = d["node"]
                seg = comfy.segment_of(node_id) or s.segment
                s.segment, s.step, s.steps = seg, d.get("value", 0), d.get("max", s.steps)
                s.stage = f"Üretiliyor · bölüm {seg}/{s.segments} · adım {s.step}/{s.steps}"
                if node_id in last_tick and s.step >= 2:
                    samples.append({"tokens": estimate.token(w, h, lengths[seg - 1]),
                                    "step_s": round(now - last_tick[node_id], 2)})
                last_tick[node_id] = now
            # progress estimate
            if s.segment and s.steps:
                seg_share = (1 - pre_share) / s.segments
                s.percent = min(0.99, pre_share + (s.segment - 1) * seg_share + (s.step / s.steps) * seg_share * 0.95)
            else:
                s.percent = min(pre_share, pre_share * s.elapsed_s / max(est["parts"]["load_s"] + est["parts"]["preprocess_s"], 1))
            if s.percent > 0.05:
                s.remaining_s = round(s.elapsed_s * (1 - s.percent) / s.percent)
            else:
                s.remaining_s = max(0, round(s.est_total_s - s.elapsed_s))

        history = comfy.run(prompt, on_event)
        src = comfy.output_file(history, comfy.N_SAVE)
        out = job_dir / f"result_{s.id}.mp4"
        shutil.copy2(src, out)
        s.result_url = f"/work/{s.job}/{out.name}"

        if a["upscale"] in ("720p", "1080p"):
            s.stage = f"{a['upscale']} büyütülüyor"
            target = 720 if a["upscale"] == "720p" else 1080
            up = job_dir / f"result_{s.id}_{a['upscale']}.mp4"
            youtube._run_ffmpeg(["-i", str(out), "-vf", f"scale=-2:{target}:flags=lanczos",
                                 "-c:v", "libx264", "-crf", "16", "-preset", "medium",
                                 "-pix_fmt", "yuv420p", "-c:a", "copy", str(up)])
            s.upscaled_url = f"/work/{s.job}/{up.name}"

        if samples:
            estimate.record(samples)
        s.status, s.stage, s.percent, s.remaining_s = "done", "Bitti", 1.0, 0
    except comfy.ComfyError as e:
        s.status = "cancelled" if e.code == "interrupted" else "error"
        s.error, s.error_code = str(e), e.code
        s.stage = "Durduruldu" if e.code == "interrupted" else "Hata"
    except Exception as e:  # noqa: BLE001 - surface anything to the UI
        s.status, s.error, s.error_code, s.stage = "error", f"{type(e).__name__}: {e}", "error", "Hata"
    finally:
        s.elapsed_s = round(time.time() - s.started, 1)
