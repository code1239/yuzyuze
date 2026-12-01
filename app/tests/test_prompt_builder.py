import json

import pytest

import comfy
from segments import plan


@pytest.fixture(scope="module")
def template():
    return comfy.load_template()


def build(template, lengths, model="fp8", w=832, h=480):
    return comfy.build_prompt(
        template, video="clip.mp4", photo="me.jpg", prompt="a man talking",
        pos=[(400, 150), (420, 380)], neg=[(60, 200)], w=w, h=h,
        lengths=lengths, fps=25, seed=100, model=model, out_prefix="video/test")


@pytest.mark.parametrize("n_ext", [0, 1, 6, 12])
def test_no_dangling_links(template, n_ext):
    lengths = [85] + [85] * n_ext
    p = build(template, lengths)
    assert comfy.dangling_refs(p) == []
    wans = [k for k, n in p.items() if n["class_type"] == "WanAnimateToVideo"]
    assert len(wans) == 1 + n_ext


def test_old_template_blocks_removed(template):
    p = build(template, [85, 45])
    assert not any(k.startswith(comfy.EXT_BLOCKS) for k in p)
    assert "232:15" not in p


def test_offset_and_motion_chain_is_ordered(template):
    p = build(template, [85, 85, 85, 33])
    assert p["x1:295"]["inputs"]["video_frame_offset"] == ["232:62", 5]
    assert p["x1:295"]["inputs"]["continue_motion"] == ["232:58", 0]
    assert p["x2:295"]["inputs"]["video_frame_offset"] == ["x1:295", 5]
    assert p["x2:295"]["inputs"]["continue_motion"] == ["x1:297", 0]
    assert p["x3:297"]["inputs"]["images.image0"] == ["x2:297", 0]
    assert p["x3:295"]["inputs"]["length"] == 33
    assert p["290"]["inputs"]["images"] == ["x3:297", 0]


def test_single_segment_uses_base_output(template):
    p = build(template, [61])
    assert p["232:62"]["inputs"]["length"] == 61
    assert p["290"]["inputs"]["images"] == ["232:230", 0]


def test_sizes_heights_and_fps(template):
    p = build(template, [85, 85], w=480, h=832)
    assert p["159"]["inputs"]["value"] == 480
    assert p["160"]["inputs"]["value"] == 832
    assert p["x1:295"]["inputs"]["height"] == 832   # template bug (height=width) must not come back
    assert p["290"]["inputs"]["fps"] == 25


def test_inputs_points_and_seeds(template):
    p = build(template, [85, 85])
    assert p["145"]["inputs"]["file"] == "clip.mp4"
    assert p["10"]["inputs"]["image"] == "me.jpg"
    assert p["21"]["inputs"]["text"] == "a man talking"
    assert json.loads(p["229"]["inputs"]["coordinates"]) == [{"x": 400, "y": 150}, {"x": 420, "y": 380}]
    assert p["232:63"]["inputs"]["seed"] == 100
    assert p["x1:298"]["inputs"]["seed"] == 101
    assert p["291"]["inputs"]["filename_prefix"] == "video/test"


@pytest.mark.parametrize("model,cls", [("fp8", "UNETLoader"), ("fp8_fast", "UNETLoader"),
                                       ("gguf", "UnetLoaderGGUF"), ("gguf_q3", "UnetLoaderGGUF")])
def test_model_swap(template, model, cls):
    p = build(template, [85], model=model)
    assert p["20"]["class_type"] == cls
    assert comfy.dangling_refs(p) == []


def test_lengths_from_segment_plan(template):
    lengths = plan(565).lengths
    p = build(template, lengths)
    assert comfy.dangling_refs(p) == []
    assert len([n for n in p.values() if n["class_type"] == "KSampler"]) == 7


def test_requires_positive_point(template):
    with pytest.raises(ValueError):
        comfy.build_prompt(template, video="v", photo="p", prompt="x", pos=[], neg=[],
                           w=832, h=480, lengths=[85], fps=25, seed=1)


def test_mask_prompt_is_self_contained(template):
    m = comfy.build_mask_prompt(template, video="clip.mp4", pos=[(400, 150)], neg=[], w=832, h=480)
    assert comfy.dangling_refs(m) == []
    assert m["212"]["inputs"]["image"] == ["mp_first", 0]
    assert "mp_preview" in m
    assert not any(n["class_type"] == "KSampler" for n in m.values())


def test_face_crop_is_default_and_wired(template):
    p = build(template, [85, 85, 85])
    assert p["fc_crop"]["class_type"] == "CropByBBoxes"
    assert p["fc_detect"]["inputs"]["image"] == ["23", 0]
    wans = [n for n in p.values() if n["class_type"] == "WanAnimateToVideo"]
    assert all(n["inputs"]["face_video"] == ["fc_crop", 0] for n in wans)
    assert "100" not in p                      # keypoint-drawing face node no longer needed
    assert p["101"]["class_type"] == "DWPreprocessor"   # body pose still used
    assert comfy.dangling_refs(p) == []


def test_face_kps_mode_keeps_template_input(template):
    p = comfy.build_prompt(template, video="v", photo="p", prompt="x", pos=[(1, 1)], neg=[],
                           w=832, h=480, lengths=[85], fps=25, seed=1, face_mode="kps")
    assert p["232:62"]["inputs"]["face_video"] == ["100", 0]
    assert "fc_crop" not in p


def test_segment_of():
    assert comfy.segment_of("232:63") == 1
    assert comfy.segment_of("x1:298") == 2
    assert comfy.segment_of("x12:295") == 13
    assert comfy.segment_of("107") is None
