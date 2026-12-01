# Yüz Yüze

Put yourself into any video. Pick a clip from YouTube (or your own file), give one photo, and Yüz Yüze replaces the person in the clip with you, keeping the original background, motion, timing and frame rate.

It runs fully on a local Windows PC with a 12 GB GPU. A FastAPI backend drives ComfyUI and the Wan 2.2 Animate 14B model in "replace" mode, and a React interface takes you from link to finished video on one page.

**Live interface (UI only):** https://yuzyuze-seven.vercel.app. Downloading and generation need the local backend and GPU, see [Running locally](#running-locally).

## Features

- **Trim before download:** choose the range in an embedded YouTube player and only that part is downloaded (yt-dlp, with a browser-cookie fallback when YouTube asks for sign-in).
- **Download and output quality:** quality buttons list only the resolutions the video really has, with estimated size. Output cards (368p to 720p) each show an estimated render time.
- **Same fps and length as the source:** the frame rate is read from the clip and the output has the same duration, no slow motion and no 16 fps look.
- **Pick the person in the app:** click green (include) and red (exclude) points on the first frame and preview the SAM 2 mask before rendering.
- **Long clips:** the clip is split into overlapping 85-frame segments that are chained automatically (4n+1 lengths, 5-frame overlap), so a 23 s clip renders as one continuous video.
- **Live progress:** stage, segment, step, percentage and remaining time over Server-Sent Events, with out-of-memory detection and one-click retry suggestions.
- **Self-calibrating time estimate:** a token-based cost model fitted with least squares to real runs on this machine.
- **Better lip and face motion:** real 512×512 face crops (MediaPipe) instead of keypoint drawings as the face input, which improved mouth, eyes and brows in A/B tests.
- **Optional upscale** of the result to 720p or 1080p with ffmpeg.

## Performance

Measured on an RTX 5070 (12 GB) at 832×480, one 85-frame segment, 4 steps (lightx2v distill LoRA):

| Setup | Time per segment |
|---|---|
| GGUF Q4_K_M | 215 s |
| fp8 | 181 s |
| fp8 + fp8_fast matmul | 166 s |
| **fp8 + SageAttention 2 (default)** | **118 s** |

SageAttention made generation about 35% faster. A 5 s clip renders in about 5 minutes, a 23 s clip in about 19 minutes.

## Tech stack

- **Backend:** Python 3.13, FastAPI, uvicorn, yt-dlp, ffmpeg (imageio-ffmpeg), websockets, pytest
- **Frontend:** React, TypeScript, Vite
- **Generation:** ComfyUI, Wan 2.2 Animate 14B (fp8), lightx2v LoRA, SAM 2, DWPose, MediaPipe, SageAttention 2

## Project structure

```
app/
  server.py       FastAPI endpoints (clip, estimate, mask preview, run, SSE events)
  comfy.py        starts ComfyUI, uploads files, builds the API prompt and segment chain
  runner.py       one render at a time, progress tracking, calibration samples
  youtube.py      video info, range download, probe, trim, first frame
  segments.py     frame count -> segment lengths
  estimate.py     render time estimate and calibration
  bench.py        model and attention benchmarks
  templates/      ComfyUI workflow in API format
  tests/          pytest suite
  web/            React + TypeScript interface
workflows/        ComfyUI workflows for manual use
NASIL_KULLANILIR.md  setup and usage guide (Turkish)
```

## Running locally

Requirements: Windows, an NVIDIA GPU with 12 GB VRAM or more, Python 3.13, Node.js, ComfyUI portable with the Wan 2.2 Animate models and custom nodes (see [NASIL_KULLANILIR.md](NASIL_KULLANILIR.md)). Paths are set in `app/settings.json`.

```
app\BASLAT.bat
```

The script creates the virtual environment, builds the interface and opens http://127.0.0.1:7860. ComfyUI is started automatically.

Tests:

```
cd app
.venv\Scripts\python -m pytest
```

## Note

Built for personal use. Think about rights and consent before sharing a video in which someone's appearance has been replaced.
