"""六类缺陷修复的行为测试（不替代原始契约测试，只做正确性覆盖）。"""

import math

import numpy as np
import pytest

from imaging import color_transfer_match as m


# --------------------------------------------------------------------------
# 传递函数与色彩空间往返
# --------------------------------------------------------------------------

def test_srgb_round_trip():
    x = np.linspace(0.0, 1.0, 257, dtype=np.float64)
    back = m.srgb_decode(m.srgb_encode(x))
    assert np.max(np.abs(x - back)) < 1e-12
    # 拐点连续性
    enc = m.srgb_encode(x)
    assert np.all(enc >= 0.0) and np.all(enc <= 1.0)


def test_log_round_trip_and_maps_endpoints():
    x = np.linspace(0.0, 1.0, 1024, dtype=np.float64)
    back = m.log_decode(m.log_encode(x))
    assert np.max(np.abs(x - back)) < 1e-12
    assert m.log_encode(np.array(0.0)) == pytest.approx(0.0, abs=1e-12)
    assert m.log_encode(np.array(1.0)) == pytest.approx(1.0, abs=1e-12)


def test_linear_lab_round_trip_neutral_axis():
    rgb = np.repeat(np.linspace(0.02, 0.98, 16)[:, None], 3, axis=1)
    lab = m.linear_to_lab(rgb)
    back = m.lab_to_linear(lab)
    assert np.max(np.abs(rgb - back)) < 1e-4
    # 中性灰在 Lab 中 a/b 接近 0
    assert np.max(np.abs(lab[:, 1:])) < 1e-4


# --------------------------------------------------------------------------
# CIEDE2000：Sharma 公开测试集中的若干样本
# --------------------------------------------------------------------------

@pytest.mark.parametrize("lab1,lab2,expect", [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0000, -82.7485), 2.0425),
    ((50.0, 3.1571, -77.2803), (50.0, 0.0000, -82.7485), 2.8615),
    ((50.0, 2.8361, -74.0200), (50.0, 0.0000, -82.7485), 3.4412),
    ((50.0, -50.0, 0.0), (50.0, 50.0, 0.0), 68.4322),
    ((50.0, 0.0, 50.0), (50.0, 0.0, -50.0), 57.6823),
    ((2.07, 0.0, -0.0), (0.70, -0.0, -0.0), 0.7937),
])
def test_ciede2000_sharma(lab1, lab2, expect):
    a = np.array(lab1, dtype=np.float32)[None, None, :]
    b = np.array(lab2, dtype=np.float32)[None, None, :]
    de = m._ciede2000(a, b)[0, 0]
    assert de == pytest.approx(expect, abs=2e-3)


def test_ciede2000_identity_and_symmetric():
    rng = np.random.default_rng(0)
    lab1 = rng.uniform([0, -100, -100], [100, 100, 100], (8, 8, 3)).astype(np.float32)
    lab2 = rng.uniform([0, -100, -100], [100, 100, 100], (8, 8, 3)).astype(np.float32)
    assert np.max(m._ciede2000(lab1, lab1)) == pytest.approx(0.0, abs=1e-6)
    d1 = m._ciede2000(lab1, lab2)
    d2 = m._ciede2000(lab2, lab1)
    assert np.max(np.abs(d1 - d2)) < 1e-5


# --------------------------------------------------------------------------
# 修复 1：按区域统计（天空不再污染肤色区域）
# --------------------------------------------------------------------------

def _two_band_image(top_rgb01, bottom_rgb01, h=64, w=32):
    img = np.zeros((h, w, 3), np.float32)
    img[: h // 2] = top_rgb01
    img[h // 2:] = bottom_rgb01
    return img


def test_stats_per_region_distinguishes_bands():
    sky = np.array([0.35, 0.55, 0.85])   # 冷蓝天空
    skin = np.array([0.78, 0.58, 0.48])  # 暖肤色
    rec = m.as_record(_two_band_image(sky, skin), transfer="srgb")
    labels = np.zeros((64, 32), np.int32)
    labels[32:] = 1
    stats = m.stats_per_region(rec["lab"], labels)
    assert stats["region_count"] == 2
    # 天空区域 b 明显小于肤色区域 b
    assert stats["means"][0, 2] < stats["means"][1, 2] - 10.0
    # 常量区域内部标准差为 0
    assert np.max(stats["stds"]) == pytest.approx(0.0, abs=1e-5)


def test_match_apply_moves_skin_region_to_reference():
    sky = np.array([0.35, 0.55, 0.85])
    skin = np.array([0.78, 0.58, 0.48])
    src = m.as_record(_two_band_image(sky, skin))
    ref_skin = np.full((64, 32, 3), np.array([0.70, 0.52, 0.42]), np.float32)
    ref = m.as_record(ref_skin)
    labels = np.zeros((64, 32), np.int32)
    labels[32:] = 1
    params = m.match(m.stats_per_region(src["lab"], labels),
                     m.stats_per_region(ref["lab"], labels))
    out = m.apply(src["lab"], params, labels, chroma=False)
    bottom = out[32:].reshape(-1, 3).mean(axis=0)
    ref_mean = ref["lab"].reshape(-1, 3).mean(axis=0)
    assert np.max(np.abs(bottom - ref_mean)) < 1.0


def test_identity_match_keeps_image():
    rec = m.as_record(np.random.default_rng(1).uniform(
        0.1, 0.9, (32, 32, 3)).astype(np.float32))
    stats = m.stats_per_region(rec["lab"], 2)
    out = m.apply(rec["lab"], m.match(stats, stats), stats["labels"],
                  chroma=False)
    assert np.max(np.abs(out - rec["lab"])) < 1e-4


# --------------------------------------------------------------------------
# 修复 2：色度限幅（保色相、限半径、限增量）
# --------------------------------------------------------------------------

def test_chroma_clamp_keeps_hue_angle_and_caps_radius():
    lab = np.zeros((1, 4, 3), np.float32)
    lab[..., 0] = 50.0
    lab[0, :, 1] = [20.0, -40.0, 90.0, 160.0]
    lab[0, :, 2] = [0.0, 30.0, 0.0, -120.0]
    out = m.chroma_clamp(lab, max_chroma=60.0, max_delta_chroma=None)
    c_out = np.hypot(out[..., 1], out[..., 2])
    assert np.max(c_out) <= 60.0 + 1e-5
    hue_in = np.arctan2(lab[..., 2], lab[..., 1])
    hue_out = np.arctan2(out[..., 2], out[..., 1])
    assert np.max(np.abs(hue_in - hue_out)) < 1e-6


def test_chroma_clamp_delta_caps_bleed():
    lab_in = np.zeros((1, 1, 3), np.float32)
    lab_in[0, 0] = (50.0, 20.0, 0.0)
    lab_out = lab_in.copy()
    lab_out[0, 0, 1] = 120.0  # 试图把色度从 20 推到 120
    out = m.chroma_clamp(lab_out, lab_in, max_chroma=None,
                         max_delta_chroma=15.0)
    assert np.hypot(out[0, 0, 1], out[0, 0, 2]) == pytest.approx(35.0, abs=1e-4)


# --------------------------------------------------------------------------
# 修复 3：统计前重采样
# --------------------------------------------------------------------------

def test_resample_before_stats_matches_reference_shape():
    src = np.zeros((100, 100, 3), np.float32)
    ref = np.zeros((40, 60, 3), np.float32)
    out = m.resample_before_stats(src, reference=ref)
    assert out.shape == (40, 60, 3)


def test_resample_area_average_suppresses_noise():
    rng = np.random.default_rng(2)
    base = np.full((128, 128, 3), 50.0, np.float32)
    noisy = base + rng.normal(0.0, 10.0, base.shape).astype(np.float32)
    small = m.resample_before_stats(noisy, shape=(16, 16))
    # 面积平均后方差应显著缩小
    assert small[..., 0].std() < noisy[..., 0].std() * 0.5
    assert abs(small[..., 0].mean() - 50.0) < abs(
        noisy[..., 0].mean() - 50.0) + 1.0


# --------------------------------------------------------------------------
# 修复 4：批次共享参数（连拍不漂移）
# --------------------------------------------------------------------------

def test_batch_shared_params_identical_for_all_frames():
    rng = np.random.default_rng(3)
    frames = [m.as_record(rng.uniform(0.05, 0.95, (48, 48, 3)).astype(np.float32))
              for _ in range(3)]
    ref = m.as_record(rng.uniform(0.1, 0.8, (48, 48, 3)).astype(np.float32))
    params = m.batch_shared_params(frames, ref, regions=2)
    assert params["shared"] is True and params["batch_size"] == 3
    # 同一参数集作用于批次内任意帧：参数只有一份（连拍不漂移）
    labels = params["source_stats"]["labels"]
    out_a = m.apply(frames[0]["lab"], params, labels)
    out_b = m.apply(frames[1]["lab"], params, labels)
    # 同一帧重复应用，结果逐位一致（确定性）
    assert np.array_equal(out_a, m.apply(frames[0]["lab"], params, labels))
    assert out_a.shape == out_b.shape == frames[0]["lab"].shape
    # 批次内任一帧单独跑共享管线，使用的仍是同一份池化参数
    again = m.batch_shared_params(frames, ref, regions=2)
    assert np.allclose(again["scale"], params["scale"])


def test_batch_results_use_one_param_set():
    rng = np.random.default_rng(4)
    frames = [rng.uniform(0.0, 1.0, (32, 32, 3)).astype(np.float32)
              for _ in range(2)]
    ref = rng.uniform(0.2, 0.7, (32, 32, 3)).astype(np.float32)
    results = m.run_batch(frames, ref, grid=2)
    assert len(results) == 2
    assert results[0]["shared_params"] is results[1]["shared_params"]
    assert all(r["report"]["passed"] for r in results)


# --------------------------------------------------------------------------
# 修复 5：原位深写回（10-bit log 不剪到 8-bit）
# --------------------------------------------------------------------------

def test_write_back_depth_preserves_10bit_log_highlights():
    linear = np.zeros((4, 2, 3), np.float32)
    linear[:] = (0.01, 0.5, 0.99)
    meta = {"bit_depth": 10, "transfer": "log"}
    out = m.write_back_depth(linear, meta)
    assert out["data"].dtype == np.uint16
    assert out["bit_depth"] == 10 and out["transfer"] == "log"
    assert int(out["data"].max()) > 255          # 没有被压进 8-bit
    assert int(out["data"].max()) <= 1023
    # log 在暗部斜率很大，量化误差在编码域衡量应小于一个量化级
    back_enc = out["data"].astype(np.float32) / 1023.0
    assert np.max(np.abs(back_enc - m.log_encode(linear))) <= 0.5 / 1023.0 + 1e-6
    back = m.log_decode(back_enc)
    assert np.max(np.abs(back - linear)) < 0.01


def test_write_back_8bit_srgb():
    linear = m.srgb_decode(np.linspace(0, 1, 12).reshape(2, 2, 3).astype(np.float32))
    out = m.write_back_depth(linear, {"bit_depth": 8, "transfer": "srgb"})
    assert out["data"].dtype == np.uint8
    assert out["data"].min() == 0 and out["data"].max() == 255


# --------------------------------------------------------------------------
# 修复 6：色差校验 + 回退 + 审计 + 确定性
# --------------------------------------------------------------------------

def test_delta_e_check_pass_and_fail():
    lab = np.zeros((8, 8, 3), np.float32)
    lab[..., 0] = 50.0
    ok = m.delta_e_check(lab, lab + 0.5, threshold=3.0)
    assert ok["passed"] and ok["max"] < 3.0
    bad = lab.copy()
    bad[..., 1] += 25.0
    rep = m.delta_e_check(lab, bad, threshold=3.0)
    assert not rep["passed"] and rep["exceed_ratio"] == pytest.approx(1.0)


def test_fallback_always_ends_passing():
    rng = np.random.default_rng(5)
    rec = m.as_record(rng.uniform(0.05, 0.9, (32, 32, 3)).astype(np.float32))
    ref = m.as_record(rng.uniform(0.05, 0.9, (32, 32, 3)).astype(np.float32))
    stats_s = m.stats_per_region(rec["lab"], 2)
    params = m.match(stats_s, m.stats_per_region(ref["lab"], 2))
    fb = m.fallback(rec["lab"], params, stats_s["labels"], threshold=0.5)
    assert fb["report"]["passed"]
    assert 0.0 <= fb["strength"] <= 1.0


def test_audit_flags_bad_plan():
    bad = {"source_bit_depth": 10, "output_bit_depth": 8,
           "transfer": "unknown", "transfer_conversion": False,
           "resampled_before_stats": False, "batch_size": 4,
           "shared_params": False, "per_region_stats": False,
           "chroma_clamp": False, "delta_e_validation": False}
    rep = m.audit(bad)
    assert not rep["ok"]
    # 六项修复要求全部被点名
    assert len(rep["issues"]) >= 6
    good = {"source_bit_depth": 10, "output_bit_depth": 10,
            "transfer": "log", "transfer_conversion": True,
            "resampled_before_stats": True, "batch_size": 4,
            "shared_params": True, "per_region_stats": True,
            "chroma_clamp": True, "delta_e_validation": True}
    assert m.audit(good)["ok"]


def test_determinism_repeated_run_bit_identical():
    rng = np.random.default_rng(6)
    src = (rng.uniform(0, 1, (40, 40, 3)) * 255).astype(np.uint8)
    ref = (rng.uniform(0, 1, (40, 40, 3)) * 255).astype(np.uint8)

    def pipeline():
        return m.run(src, ref, grid=2, use_fallback=False)["written"]["data"]

    rep = m.determinism(pipeline, repeats=3)
    assert rep["deterministic"] and rep["max_abs_diff"] == 0.0


# --------------------------------------------------------------------------
# 端到端：10-bit log 源 + 天空/肤色场景
# --------------------------------------------------------------------------

def test_end_to_end_10bit_log_sky_skin(tmp_path):
    h, w = 64, 32
    src01 = _two_band_image(np.array([0.35, 0.55, 0.85]),
                            np.array([0.78, 0.58, 0.48]), h, w)
    src_lin = m.srgb_decode(src01)
    src_enc = m.log_encode(src_lin)
    src_u16 = np.rint(src_enc * 1023).astype(np.uint16)

    ref01 = np.full((h, w, 3), np.array([0.70, 0.52, 0.42]), np.float32)

    result = m.run(src_u16, ref01, grid=2, transfer="log",
                   bit_depth=10)
    assert result["written"]["data"].dtype == np.uint16
    assert result["written"]["bit_depth"] == 10
    assert int(result["written"]["data"].max()) <= 1023
    assert result["report"]["passed"]
    assert result["audit"]["ok"]

    out_path = tmp_path / "out_10bit.png"
    saved = m.export(result["written"], out_path)
    assert saved["written"] and out_path.exists()
    reloaded = m.load(out_path, transfer="log")
    assert reloaded["bit_depth"] == 10
    assert reloaded["lab"].shape == (h, w, 3)
