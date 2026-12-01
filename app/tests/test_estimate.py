import estimate
import pytest


def test_segment_time_matches_real_run(tmp_path, monkeypatch):
    # e2e run (fp8 + SageAttention, 832x480): 85-frame segment ~31 s prep + 4 x ~25.8 s steps
    monkeypatch.setattr(estimate, "STATS", tmp_path / "none.json")
    c = estimate.load_coeffs()
    seg = 4 * (c["a"] + c["b"] * estimate.token(832, 480, 85)) + c["vae_s"]
    assert seg == pytest.approx(134, rel=0.1)


def test_5s_clip_matches_real_run(tmp_path, monkeypatch):
    # e2e: 125 frames, 2 segments (85 + 45), 480p -> 303 s measured
    monkeypatch.setattr(estimate, "STATS", tmp_path / "none.json")
    assert estimate.estimate(125, 832, 480)["total_s"] == pytest.approx(303, rel=0.1)


def test_23s_clip_at_480p_is_about_19_minutes(tmp_path, monkeypatch):
    monkeypatch.setattr(estimate, "STATS", tmp_path / "none.json")
    est = estimate.estimate(565, 832, 480)
    assert 1050 <= est["total_s"] <= 1200
    assert est["parts"]["segments"] == 7


def test_720p_is_flagged_as_risky():
    cards = {c["id"]: c for c in estimate.estimate_all(565, 1920, 1080)}
    assert cards["720p"]["risk"] is True
    assert cards["480p"]["risk"] is False


def test_1080p_card_is_disabled():
    cards = {c["id"]: c for c in estimate.estimate_all(565, 1920, 1080)}
    assert cards["1080p"]["disabled"] is True
    assert cards["480p"]["disabled"] is False


def test_portrait_swaps_dimensions():
    assert estimate.output_size("480p", 1080, 1920) == (480, 832)
    assert estimate.output_size("480p", 1920, 1080) == (832, 480)


def test_gguf_is_slower():
    fp8 = estimate.estimate(565, 832, 480, "fp8")["total_s"]
    gguf = estimate.estimate(565, 832, 480, "gguf")["total_s"]
    assert gguf > fp8


def test_calibration_refits_from_samples(tmp_path, monkeypatch):
    stats = tmp_path / "stats.json"
    monkeypatch.setattr(estimate, "STATS", stats)
    # synthetic samples with a=20, b=0.001
    samples = [{"tokens": t, "step_s": 20 + 0.001 * t} for t in (5000, 20000, 40000)]
    estimate.record(samples)
    c = estimate.load_coeffs()
    assert c["a"] == pytest.approx(20, rel=0.01)
    assert c["b"] == pytest.approx(0.001, rel=0.01)


def test_calibration_with_negative_intercept_fits_through_origin(tmp_path, monkeypatch):
    # real e2e samples (fp8 + SageAttention): step time is ~proportional to tokens
    monkeypatch.setattr(estimate, "STATS", tmp_path / "stats.json")
    estimate.record([{"tokens": 34320, "step_s": s} for s in (26.34, 25.66, 25.4)]
                    + [{"tokens": 18720, "step_s": s} for s in (13.39, 13.21, 13.55)])
    c = estimate.load_coeffs()
    assert c["a"] == 0.0
    assert c["a"] + c["b"] * 34320 == pytest.approx(25.8, rel=0.05)
    assert c["a"] + c["b"] * 18720 == pytest.approx(13.4, rel=0.1)


def test_no_calibration_below_three_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(estimate, "STATS", tmp_path / "stats.json")
    estimate.record([{"tokens": 1000, "step_s": 13}])
    assert estimate.load_coeffs()["a"] == estimate.DEFAULTS["a"]
