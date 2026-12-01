"""Speed benchmark for Wan 2.2 Animate configurations on this PC.

Runs the same 832x480 / 85-frame / 4-step replace-mode job for each config (twice: the first run
includes model loading, the second is the steady-state time), samples peak VRAM with nvidia-smi,
and writes app/bench_results.json.

usage: python bench.py [config ...]     (default: all configs)
"""

import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

COMFY = "http://127.0.0.1:8188"
APP = Path(__file__).parent
COMFY_INPUT = Path(json.loads((APP / "settings.json").read_text(encoding="utf-8"))["comfy_root"]) / "ComfyUI" / "input"
OUT = APP / "bench_results.json"
W, H, LEN, STEPS = 832, 480, 85, 4

CONFIGS = {
    "fp8": {"loader": "UNETLoader", "unet": "Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors", "dtype": "default"},
    "fp8_fast": {"loader": "UNETLoader", "unet": "Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors", "dtype": "fp8_e4m3fn_fast"},
    "gguf_q4": {"loader": "UnetLoaderGGUF", "unet": "Wan2.2-Animate-14B-Q4_K_M.gguf"},
    "gguf_q3": {"loader": "UnetLoaderGGUF", "unet": "Wan2.2-Animate-14B-Q3_K_M.gguf"},
}


def ref_image() -> str:
    name = "_bench_ref.png"
    img = Image.new("RGB", (512, 512), (200, 220, 240))
    d = ImageDraw.Draw(img)
    d.ellipse((206, 60, 306, 160), fill=(240, 200, 170))
    d.rectangle((216, 160, 296, 340), fill=(200, 40, 40))
    img.save(COMFY_INPUT / name)
    return name


def prompt_for(cfg: dict, ref: str, seed: int) -> dict:
    loader = {"class_type": cfg["loader"], "inputs": {"unet_name": cfg["unet"]}}
    if cfg["loader"] == "UNETLoader":
        loader["inputs"]["weight_dtype"] = cfg["dtype"]
    return {
        "1": loader,
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors", "strength_model": 1.0}},
        "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": "WanAnimate_relight_lora_fp16.safetensors", "strength_model": 1.0}},
        "4": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": 8.0}},
        "5": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["5", 0], "text": "a person standing in a room"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["5", 0], "text": "blurry, low quality"}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "9": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "clip_vision_h.safetensors"}},
        "10": {"class_type": "LoadImage", "inputs": {"image": ref}},
        "11": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["9", 0], "image": ["10", 0], "crop": "none"}},
        "12": {"class_type": "ImageScale", "inputs": {"image": ["10", 0], "upscale_method": "lanczos", "width": W, "height": H, "crop": "center"}},
        "13": {"class_type": "RepeatImageBatch", "inputs": {"image": ["12", 0], "amount": LEN}},
        "14": {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": W, "height": H}},
        "15": {"class_type": "WanAnimateToVideo", "inputs": {
            "positive": ["6", 0], "negative": ["7", 0], "vae": ["8", 0], "width": W, "height": H, "length": LEN,
            "batch_size": 1, "continue_motion_max_frames": 5, "video_frame_offset": 0,
            "clip_vision_output": ["11", 0], "reference_image": ["10", 0], "face_video": ["13", 0],
            "pose_video": ["13", 0], "background_video": ["13", 0], "character_mask": ["14", 0]}},
        "16": {"class_type": "KSampler", "inputs": {
            "model": ["4", 0], "positive": ["15", 0], "negative": ["15", 1], "latent_image": ["15", 2],
            "seed": seed, "steps": STEPS, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "17": {"class_type": "TrimVideoLatent", "inputs": {"samples": ["16", 0], "trim_amount": ["15", 3]}},
        "18": {"class_type": "VAEDecode", "inputs": {"samples": ["17", 0], "vae": ["8", 0]}},
        "19": {"class_type": "PreviewImage", "inputs": {"images": ["18", 0]}},
    }


def available_unets() -> set[str]:
    with urllib.request.urlopen(f"{COMFY}/object_info/UNETLoader") as r:
        a = set(json.load(r)["UNETLoader"]["input"]["required"]["unet_name"][0])
    with urllib.request.urlopen(f"{COMFY}/object_info/UnetLoaderGGUF") as r:
        b = set(json.load(r)["UnetLoaderGGUF"]["input"]["required"]["unet_name"][0])
    return a | b


class VramSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.stop = False

    def run(self):
        while not self.stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.strip()
                self.peak = max(self.peak, int(out.splitlines()[0]))
            except Exception:
                pass
            time.sleep(1)


def run_once(prompt: dict) -> dict:
    req = urllib.request.Request(f"{COMFY}/prompt", data=json.dumps({"prompt": prompt}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": e.read().decode()[:500]}
    vram = VramSampler()
    vram.start()
    t0 = time.time()
    while True:
        time.sleep(2)
        with urllib.request.urlopen(f"{COMFY}/history/{pid}") as r:
            h = json.load(r)
        if pid in h:
            break
        if time.time() - t0 > 3600:
            vram.stop = True
            return {"ok": False, "error": "timeout"}
    vram.stop = True
    st = h[pid]["status"]
    msgs = {m[0]: m[1] for m in st.get("messages", [])}
    ok = st.get("status_str") == "success"
    res = {"ok": ok, "wall_s": round(time.time() - t0, 1), "vram_peak_mb": vram.peak}
    if "execution_start" in msgs and ("execution_success" in msgs or "execution_error" in msgs):
        end = msgs.get("execution_success") or msgs.get("execution_error")
        res["exec_s"] = round((end["timestamp"] - msgs["execution_start"]["timestamp"]) / 1000, 1)
    if not ok and "execution_error" in msgs:
        e = msgs["execution_error"]
        res["error"] = f'{e.get("exception_type")}: {str(e.get("exception_message"))[:300]}'
    return res


def main(names: list[str], tag: str = ""):
    have = available_unets()
    ref = ref_image()
    results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for base_name in names:
        cfg = CONFIGS[base_name]
        name = f"{base_name}+{tag}" if tag else base_name
        if cfg["unet"] not in have:
            print(f"[{name}] model yok, atlandı: {cfg['unet']}", flush=True)
            results[name] = {"skipped": "model missing"}
            continue
        print(f"[{name}] ilk çalıştırma (model yükleme dahil)...", flush=True)
        cold = run_once(prompt_for(cfg, ref, 1))
        print(f"[{name}] cold: {cold}", flush=True)
        warm = run_once(prompt_for(cfg, ref, 2)) if cold.get("ok") else None
        print(f"[{name}] warm: {warm}", flush=True)
        entry = {"cold": cold, "warm": warm}
        if warm and warm.get("ok"):
            entry["sec_per_step_est"] = round(((warm.get("exec_s") or warm["wall_s"]) - 15) / STEPS, 1)
        results[name] = entry
        OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("BITTI", json.dumps(results, indent=1), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    tag = ""
    if args and args[0].startswith("--tag="):
        tag = args.pop(0).split("=", 1)[1]
    main(args or list(CONFIGS), tag)
