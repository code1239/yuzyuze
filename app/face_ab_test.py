"""A/B test for the face input: keypoint drawing (template) vs real face crop.

1) saves a few face crops so the crop itself can be checked
2) renders the same clip twice with the same seed (kps vs crop)

usage: python face_ab_test.py <job_id> <photo_name_in_comfy_input>
"""

import json
import shutil
import sys
from pathlib import Path

import comfy
import estimate

job, photo = sys.argv[1], sys.argv[2]
jdir = Path(__file__).parent / "work" / job
meta = json.loads((jdir / "meta.json").read_text(encoding="utf-8"))
w, h = estimate.output_size("480p", meta["src_w"], meta["src_h"])
pos = [(0.513 * w, 0.7235 * h), (0.470 * w, 0.215 * h), (0.7475 * w, 0.559 * h)]
neg = [(0.1998 * w, 0.289 * h), (0.8605 * w, 0.186 * h)]
video = comfy.upload(jdir / "clip.mp4", f"app_{job}_clip.mp4")
tpl = comfy.load_template()

# 1) face crop preview (frames 0, 40, 80, 120)
p = {k: tpl[k] for k in (comfy.N_VIDEO, comfy.N_VIDEO_PARTS)}
p[comfy.N_VIDEO] = json.loads(json.dumps(p[comfy.N_VIDEO]))
p[comfy.N_VIDEO]["inputs"]["file"] = video
comfy.add_face_crop(p)
p.pop(comfy.N_FACE_KPS, None)
for i, idx in enumerate((0, 40, 80, 120)):
    p[f"pick{i}"] = {"class_type": "ImageFromBatch", "inputs": {"image": ["fc_crop", 0], "batch_index": idx, "length": 1}}
    p[f"prev{i}"] = {"class_type": "PreviewImage", "inputs": {"images": [f"pick{i}", 0]}}
hist = comfy.run(p, timeout_s=900)
for i in range(4):
    shutil.copy2(comfy.output_file(hist, f"prev{i}"), jdir / f"face_crop_{i}.png")
print("face crops saved", flush=True)

# 2) same seed, two face modes
for mode in ("kps", "crop"):
    prompt = comfy.build_prompt(tpl, video=video, photo=photo, prompt="a man talking on the phone",
                                pos=pos, neg=neg, w=w, h=h, lengths=meta["plan"], fps=meta["fps"],
                                seed=424242, model="fp8", out_prefix=f"video/ab_{job}_{mode}",
                                face_mode=mode)
    assert not comfy.dangling_refs(prompt), comfy.dangling_refs(prompt)
    hist = comfy.run(prompt)
    out = jdir / f"ab_{mode}.mp4"
    shutil.copy2(comfy.output_file(hist, comfy.N_SAVE), out)
    print(f"{mode}: {out}", flush=True)
print("DONE", flush=True)
