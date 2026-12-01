"""Generation time estimates for Wan 2.2 Animate runs, self-calibrating from real runs."""

import json
from pathlib import Path

from segments import plan as seg_plan

STATS = Path(__file__).with_name("stats.json")

# Measured with bench.py on RTX 5070 12 GB, fp8 + SageAttention, 4 steps:
#   832x480x85 frames -> 118 s per segment (~25.8 s/step).
# The fixed part "a" is an assumption until stats.json has real samples (load_coeffs refits it).
DEFAULTS = {
    "a": 0.5,           # fixed seconds per sampling step (near zero with SageAttention)
    "b": 0.00074,       # seconds per token per sampling step (token = latent tokens)
    "vae_s": 30.0,      # per segment: conditioning encode + VAE decode (e2e run: ~30 s)
    "pre_per_frame": 0.25,  # DWPose + SAM2 preprocessing (e2e run: ~32 s for 125 frames)
    "load_s": 60.0,     # first model load
}
# Per-model speed relative to fp8 (bench.py, with SageAttention where measured)
MODEL_FACTOR = {"fp8": 1.0, "fp8_fast": 1.19, "gguf": 1.19, "gguf_q3": 1.19}
RISK_TOKENS = 60000     # above this the 12 GB card is at its VRAM limit
STEPS = 4

# (id, label, short side, long side, note, disabled)
QUALITIES = [
    ("368p", "368p · Hızlı", 368, 640, "", False),
    ("480p", "480p · Standart", 480, 832, "Bu PC'de denendi", False),
    ("576p", "576p · Yüksek", 576, 1024, "", False),
    ("720p", "720p · Çok yüksek", 720, 1280, "12 GB'ta sınırda, OOM riski", False),
    ("1080p", "1080p", 1080, 1920, "12 GB için fazla. 720p üret, sonra büyüt", True),
]


def output_size(quality_id: str, src_w: int, src_h: int) -> tuple[int, int]:
    for qid, _, short, long_, _, _ in QUALITIES:
        if qid == quality_id:
            return (long_, short) if src_w >= src_h else (short, long_)
    raise ValueError(f"bilinmeyen kalite: {quality_id}")


def token(w: int, h: int, length: int) -> int:
    return int((w / 16) * (h / 16) * ((length - 1) / 4 + 1))


def load_coeffs() -> dict:
    """Default coefficients, refit on recorded runs once there are at least 3 step samples."""
    c = dict(DEFAULTS)
    if not STATS.exists():
        return c
    try:
        samples = json.loads(STATS.read_text(encoding="utf-8")).get("steps", [])
    except (OSError, ValueError):
        return c
    if len(samples) < 3:
        return c
    xs = [s["tokens"] for s in samples]
    ys = [s["step_s"] for s in samples]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var == 0:
        return c
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var
    intercept = my - slope * mx
    if intercept < 0:
        # with SageAttention the fixed part is ~0: fit through the origin instead
        slope = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
        intercept = 0.0
    if slope > 0:
        c["a"], c["b"] = intercept, slope
    return c


def record(samples: list[dict]) -> None:
    """Append measured per-step samples ({tokens, step_s}) to stats.json."""
    data = {"steps": []}
    if STATS.exists():
        try:
            data = json.loads(STATS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    data.setdefault("steps", []).extend(samples)
    STATS.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def estimate(frames: int, w: int, h: int, model: str = "fp8",
             steps: int = STEPS, coeffs: dict | None = None) -> dict:
    """Estimated seconds for a whole clip (all segments) at w x h."""
    c = coeffs or load_coeffs()
    lengths = seg_plan(frames).lengths
    seg_times = []
    max_tok = 0
    for L in lengths:
        tok = token(w, h, L)
        max_tok = max(max_tok, tok)
        step_s = c["a"] + c["b"] * tok
        seg_times.append(steps * step_s + c["vae_s"])
    generation = sum(seg_times) * MODEL_FACTOR.get(model, 1.0)
    preprocess = c["pre_per_frame"] * frames
    total = c["load_s"] + preprocess + generation
    return {
        "total_s": round(total),
        "parts": {
            "load_s": round(c["load_s"]),
            "preprocess_s": round(preprocess),
            "generation_s": round(generation),
            "segments": len(lengths),
        },
        "max_tokens": max_tok,
        "risk": max_tok > RISK_TOKENS,
    }


def estimate_all(frames: int, src_w: int, src_h: int, model: str = "fp8") -> list[dict]:
    """One card per output quality. 1080p is listed but disabled."""
    cards = []
    p = seg_plan(frames)
    for qid, label, short, long_, note, disabled in QUALITIES:
        w, h = output_size(qid, src_w, src_h)
        est = estimate(frames, w, h, model)
        cards.append({
            "id": qid,
            "label": label,
            "note": note,
            "w": w,
            "h": h,
            "total_s": est["total_s"],
            "parts": est["parts"],
            "risk": est["risk"],
            "disabled": disabled,
            "frames": p.total,
            "lengths": p.lengths,
        })
    return cards
