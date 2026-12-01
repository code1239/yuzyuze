"""ComfyUI client: start server, upload files, build the replace-mode prompt, run it, track progress."""

import copy
import json
import subprocess
import time
import uuid
from pathlib import Path
from typing import Callable

import httpx
from websockets.sync.client import connect

APP = Path(__file__).parent
SETTINGS = json.loads((APP / "settings.json").read_text(encoding="utf-8"))
COMFY_URL = SETTINGS["comfy_url"].rstrip("/")
COMFY_ROOT = Path(SETTINGS["comfy_root"])
TEMPLATE_PATH = APP / "templates" / "wan_replace_api.json"

# Node ids in templates/wan_replace_api.json (exported from workflows/wan_animate_replace.json)
N_UNET, N_PHOTO, N_VIDEO, N_PROMPT = "20", "10", "145", "21"
N_POINTS, N_W, N_H, N_VIDEO_PARTS = "229", "159", "160", "23"
N_SCALE, N_SAM_LOAD, N_SAM, N_GROW, N_BLOCK, N_DRAW = "212", "108", "107", "274", "276", "275"
N_FINAL_VIDEO, N_SAVE = "290", "291"
BASE = "232:"                 # first segment (subgraph instance 232)
BASE_WAN, BASE_KS, BASE_DECODE, BASE_OUT = "232:62", "232:63", "232:58", "232:230"
EXT_PATTERN = "278:"          # an extension block used as the copy pattern
EXT_BLOCKS = ("242:", "278:", "284:", "285:", "286:", "287:")

MODELS = {
    "fp8": {"class_type": "UNETLoader",
            "inputs": {"unet_name": "Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors", "weight_dtype": "default"}},
    "fp8_fast": {"class_type": "UNETLoader",
                 "inputs": {"unet_name": "Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors", "weight_dtype": "fp8_e4m3fn_fast"}},
    "gguf": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "Wan2.2-Animate-14B-Q4_K_M.gguf"}},
    "gguf_q3": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "Wan2.2-Animate-14B-Q3_K_M.gguf"}},
}


FACE_MODEL = "mediapipe_face_fp32.safetensors"
N_FACE_KPS = "100"            # DWPreprocessor (face keypoints drawing) used by the original template


def add_face_crop(p: dict, padding: int = 48) -> None:
    """Replace the face keypoint drawing with real face crops (512x512) from the original frames.

    WanAnimateToVideo center-crops face_video to 512x512, so it expects a face-centred crop,
    like the official Wan Animate preprocessing. MediaPipe finds the face box per frame.
    """
    p["fc_load"] = {"class_type": "LoadMediaPipeFaceLandmarker", "inputs": {"model_name": FACE_MODEL}}
    p["fc_detect"] = {"class_type": "MediaPipeFaceLandmarker", "inputs": {
        "face_detection_model": ["fc_load", 0], "image": [N_VIDEO_PARTS, 0],
        "detector_variant": "both", "num_faces": 1, "min_confidence": 0.4,
        "missing_frame_fallback": "interpolate"}}
    p["fc_crop"] = {"class_type": "CropByBBoxes", "inputs": {
        "image": [N_VIDEO_PARTS, 0], "bboxes": ["fc_detect", 1],
        "output_width": 512, "output_height": 512, "padding": padding, "keep_aspect": "pad"}}
    for node in p.values():
        if node["class_type"] == "WanAnimateToVideo" and node["inputs"].get("face_video") == [N_FACE_KPS, 0]:
            node["inputs"]["face_video"] = ["fc_crop", 0]
    if not any(v == [N_FACE_KPS, 0] for n in p.values() for v in n["inputs"].values()):
        p.pop(N_FACE_KPS, None)


class ComfyError(RuntimeError):
    def __init__(self, message: str, code: str = "error"):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------- server

def is_up() -> bool:
    try:
        return httpx.get(f"{COMFY_URL}/system_stats", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


def ensure_running(timeout_s: int = 240) -> None:
    if is_up():
        return
    args = [str(COMFY_ROOT / "python_embeded" / "python.exe"), "-s", "ComfyUI\\main.py",
            "--windows-standalone-build", "--disable-auto-launch", *SETTINGS.get("comfy_args", [])]
    log = open(APP / "work" / "comfyui.log", "ab")
    subprocess.Popen(args, cwd=COMFY_ROOT, stdout=log, stderr=subprocess.STDOUT,
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if is_up():
            return
        time.sleep(2)
    raise ComfyError("ComfyUI başlatılamadı (zaman aşımı). work\\comfyui.log dosyasına bak.")


def upload(path: Path, name: str | None = None) -> str:
    """Upload an image or video into ComfyUI's input folder; returns the stored name."""
    name = name or path.name
    with path.open("rb") as f:
        r = httpx.post(f"{COMFY_URL}/upload/image", files={"image": (name, f)},
                       data={"overwrite": "true", "type": "input"}, timeout=300)
    r.raise_for_status()
    return r.json()["name"]


# ---------------------------------------------------------------- prompt building

def load_template() -> dict:
    return json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))


def _remap(value, old_prefix: str, new_prefix: str):
    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and value[0].startswith(old_prefix):
        return [new_prefix + value[0][len(old_prefix):], value[1]]
    return value


def _points_json(points: list[tuple[float, float]]) -> str:
    return json.dumps([{"x": round(x, 1), "y": round(y, 1)} for x, y in points])


def build_prompt(template: dict, *, video: str, photo: str, prompt: str,
                 pos: list[tuple[float, float]], neg: list[tuple[float, float]],
                 w: int, h: int, lengths: list[int], fps: float, seed: int,
                 model: str = "fp8", out_prefix: str = "video/wan_app",
                 face_mode: str = "crop") -> dict:
    """Fill the template for one run and build the extension chain for len(lengths) segments.

    Points are pixel coordinates in the w x h frame.
    """
    if not lengths:
        raise ValueError("lengths boş olamaz")
    if not pos:
        raise ValueError("en az bir yeşil nokta gerekli")

    t = copy.deepcopy(template)
    pattern = {k[len(EXT_PATTERN):]: v for k, v in t.items() if k.startswith(EXT_PATTERN)}
    p = {k: v for k, v in t.items() if not k.startswith(EXT_BLOCKS)}
    p.pop("232:15", None)  # intermediate preview video of the first segment

    # inputs
    p[N_VIDEO]["inputs"]["file"] = video
    p[N_PHOTO]["inputs"]["image"] = photo
    p[N_PROMPT]["inputs"]["text"] = prompt
    p[N_W]["inputs"]["value"] = w
    p[N_H]["inputs"]["value"] = h
    pts = p[N_POINTS]["inputs"]
    pts["coordinates"] = _points_json(pos)
    pts["neg_coordinates"] = _points_json(neg or [(0.0, 0.0)])
    pts["points_store"] = json.dumps({"positive": json.loads(pts["coordinates"]),
                                      "negative": json.loads(pts["neg_coordinates"])})
    pts["width"], pts["height"] = w, h
    p[N_UNET] = copy.deepcopy(MODELS[model])

    # first segment
    p[BASE_WAN]["inputs"]["length"] = lengths[0]
    p[BASE_KS]["inputs"]["seed"] = seed

    prev_wan, prev_accum, final_images = BASE_WAN, BASE_DECODE, [BASE_OUT, 0]
    for i, length in enumerate(lengths[1:], start=1):
        pre = f"x{i}:"
        block = {}
        for suffix, node in pattern.items():
            if node["class_type"] == "CreateVideo":
                continue
            n = copy.deepcopy(node)
            n["inputs"] = {k: _remap(v, EXT_PATTERN, pre) for k, v in n["inputs"].items()}
            block[pre + suffix] = n
        wan = next(k for k, n in block.items() if n["class_type"] == "WanAnimateToVideo")
        ks = next(k for k, n in block.items() if n["class_type"] == "KSampler")
        batch = next(k for k, n in block.items() if n["class_type"] == "BatchImagesNode")
        block[wan]["inputs"].update({
            "length": length, "height": h, "width": [N_W, 0],
            "video_frame_offset": [prev_wan, 5], "continue_motion": [prev_accum, 0],
        })
        block[ks]["inputs"]["seed"] = seed + i
        block[batch]["inputs"]["images.image0"] = [prev_accum, 0]
        p.update(block)
        prev_wan, prev_accum, final_images = wan, batch, [batch, 0]

    p[N_FINAL_VIDEO]["inputs"]["images"] = final_images
    p[N_FINAL_VIDEO]["inputs"]["fps"] = fps
    p[N_SAVE]["inputs"]["filename_prefix"] = out_prefix
    if face_mode == "crop":
        add_face_crop(p)
    return p


def build_mask_prompt(template: dict, *, video: str, pos, neg, w: int, h: int) -> dict:
    """Only the masking chain on the first frame; ends in a PreviewImage."""
    t = copy.deepcopy(template)
    keep = [N_VIDEO, N_VIDEO_PARTS, N_W, N_H, N_SCALE, N_POINTS, N_SAM_LOAD, N_SAM, N_GROW, N_BLOCK, N_DRAW]
    p = {k: t[k] for k in keep}
    p[N_VIDEO]["inputs"]["file"] = video
    p[N_W]["inputs"]["value"] = w
    p[N_H]["inputs"]["value"] = h
    p["mp_first"] = {"class_type": "ImageFromBatch",
                     "inputs": {"image": [N_VIDEO_PARTS, 0], "batch_index": 0, "length": 1}}
    p[N_SCALE]["inputs"]["image"] = ["mp_first", 0]
    pts = p[N_POINTS]["inputs"]
    pts["coordinates"] = _points_json(pos)
    pts["neg_coordinates"] = _points_json(neg or [(0.0, 0.0)])
    pts["points_store"] = json.dumps({"positive": json.loads(pts["coordinates"]),
                                      "negative": json.loads(pts["neg_coordinates"])})
    pts["width"], pts["height"] = w, h
    p["mp_preview"] = {"class_type": "PreviewImage", "inputs": {"images": [N_DRAW, 0]}}
    return p


def dangling_refs(prompt: dict) -> list[str]:
    """Links that point to a node id missing from the prompt (should be empty)."""
    bad = []
    for nid, node in prompt.items():
        for k, v in node["inputs"].items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] not in prompt:
                bad.append(f"{nid}.{k} -> {v[0]}")
    return bad


def segment_of(node_id: str) -> int | None:
    """1-based segment index for a sampler-chain node id, else None."""
    if node_id.startswith(BASE):
        return 1
    if node_id.startswith("x") and ":" in node_id:
        try:
            return int(node_id[1:node_id.index(":")]) + 1
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------- running

def run(prompt: dict, on_event: Callable[[dict], None] | None = None, timeout_s: int = 6 * 3600) -> dict:
    """Queue a prompt, stream progress events, return the history entry. Raises ComfyError."""
    client_id = uuid.uuid4().hex
    ws_url = COMFY_URL.replace("http", "ws", 1) + f"/ws?clientId={client_id}"
    with connect(ws_url, max_size=None, open_timeout=30) as ws:
        r = httpx.post(f"{COMFY_URL}/prompt", json={"prompt": prompt, "client_id": client_id}, timeout=60)
        if r.status_code != 200:
            raise ComfyError(f"ComfyUI isteği reddetti: {r.text[:500]}")
        pid = r.json()["prompt_id"]
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            raw = ws.recv(timeout=timeout_s)
            if isinstance(raw, bytes):
                continue  # binary latent previews
            msg = json.loads(raw)
            data = msg.get("data", {})
            if data.get("prompt_id") not in (None, pid):
                continue
            if on_event:
                on_event(msg)
            if msg["type"] == "execution_error":
                text = f'{data.get("exception_type")}: {data.get("exception_message")}'
                code = "oom" if "out of memory" in text.lower() or "OutOfMemory" in text else "error"
                raise ComfyError(text.strip(), code)
            if msg["type"] == "execution_interrupted":
                raise ComfyError("İşlem durduruldu.", "interrupted")
            if msg["type"] == "execution_success" or (msg["type"] == "executing" and data.get("node") is None):
                break
        else:
            raise ComfyError("Zaman aşımı.", "timeout")
    h = httpx.get(f"{COMFY_URL}/history/{pid}", timeout=30).json()
    return h.get(pid, {})


def interrupt() -> None:
    try:
        httpx.post(f"{COMFY_URL}/interrupt", timeout=10)
    except httpx.HTTPError:
        pass


def output_file(history: dict, node_id: str) -> Path:
    """Absolute path of the first file a node saved (videos and images)."""
    out = history.get("outputs", {}).get(node_id, {})
    items = out.get("images") or out.get("videos") or out.get("gifs") or []
    if not items:
        raise ComfyError("Çıktı dosyası bulunamadı.")
    it = items[0]
    base = COMFY_ROOT / "ComfyUI" / ("output" if it.get("type") == "output" else "temp")
    return base / it.get("subfolder", "") / it["filename"]
