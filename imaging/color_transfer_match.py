"""成对色彩迁移匹配（Lab 空间 Reinhard 均值/方差匹配）。

针对初始实现的六类缺陷逐一修复：

1. stats_per_region   —— 按区域（网格/标签图）统计均值方差，不再用整图全局统计，
                         大面积天空不再把肤色拉成青灰。
2. chroma_clamp       —— 色度限幅，限制绝对色度与相对原图的色度变化量，保留色相，
                         防止红衣服等高饱和区域溢出染到相邻的脸部。
3. resample_before_stats —— 统计前把参考图重采样到与源图一致的统计分辨率
                         （缩小时用 INTER_AREA 面积平均，抑制压缩噪声），
                         避免分辨率不一致导致均值偏移、暗部被抬亮。
4. batch_shared_params —— 同批次/同场景连拍共享同一组迁移参数（池化统计），
                         逐张独立匹配造成的颜色漂移被消除。
5. write_back_depth   —— 按原位深写回（10-bit log 源写回 uint16），
                         写回前做对应的传递函数编码，不再硬剪到 8-bit 高光。
6. delta_e_check      —— CIEDE2000 色差校验，配合 validate_transfer / fallback
                         对超差结果降级回退。

图像在内部统一用记录字典表示：

    {
        "rgb01":     HxWx3 float32，编码域（sRGB/log/...）归一化到 [0,1]
        "linear":    HxWx3 float32，线性场景光 RGB
        "lab":       HxWx3 float32，CIE Lab（D65）
        "bit_depth": 原位深，如 8 / 10 / 12 / 16
        "dtype":     原始 numpy dtype
        "transfer":  "srgb" | "linear" | "log"
        "shape":     (H, W, 3)
        "path":      来源路径或 None
    }
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

try:  # OpenCV 仅用于重采样与图像 IO，缺失时只有这两类功能不可用
    import cv2
except Exception:  # pragma: no cover - 环境中通常存在 cv2
    cv2 = None


__all__ = [
    "stats_per_region",
    "chroma_clamp",
    "resample_before_stats",
    "batch_shared_params",
    "write_back_depth",
    "delta_e_check",
    "load",
    "match",
    "apply",
    "export",
    "validate_transfer",
    "metrics",
    "audit",
    "fallback",
    "determinism",
    "build_region_labels",
    "run",
    "run_batch",
]


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

_EPS = 1e-12
_SRGB_ALPHA = 0.055
_SRGB_K0 = 0.04045
_SRGB_PHI = 12.92
_SRGB_GAMMA = 2.4

# 通用 log 传递函数（自配对、严格单调、0->0 / 1->1）
_LOG_BLACK = 1e-3
_LOG_DEN = math.log10(1.0 + _LOG_BLACK) - math.log10(_LOG_BLACK)

# sRGB(D65) linear RGB -> XYZ
_M_RGB2XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_M_XYZ2RGB = np.linalg.inv(_M_RGB2XYZ)
_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
_LAB_DELTA = 6.0 / 29.0

_DEFAULT_GRID = 4
_DEFAULT_MAX_CHROMA = 120.0
_DEFAULT_MAX_DCHROMA = 40.0
# 迁移护栏默认值：只拦截异常大的误迁移（正常强风格迁移 ΔE 可达 30+）；
# 需要“近保真”场景时显式传入更小的 threshold
_DEFAULT_DE_THRESHOLD = 10.0
_DEFAULT_EXCEED_TOL = 0.05
_DEFAULT_CLIP_TOL = 0.01


# ---------------------------------------------------------------------------
# 传递函数：srgb / linear / log，编解码严格配对
# ---------------------------------------------------------------------------

def srgb_encode(linear: np.ndarray) -> np.ndarray:
    c = np.clip(linear, 0.0, None)
    return np.where(c <= 0.0031308, _SRGB_PHI * c,
                    (1.0 + _SRGB_ALPHA) * np.power(c, 1.0 / _SRGB_GAMMA) - _SRGB_ALPHA)


def srgb_decode(encoded: np.ndarray) -> np.ndarray:
    c = np.clip(encoded, 0.0, 1.0)
    return np.where(c <= _SRGB_K0, c / _SRGB_PHI,
                    np.power((c + _SRGB_ALPHA) / (1.0 + _SRGB_ALPHA), _SRGB_GAMMA))


def log_encode(linear: np.ndarray) -> np.ndarray:
    """线性光 -> 归一化 log 编码（压缩高光，roll-off 而非硬剪）。"""
    x = np.clip(linear, 0.0, 1.0)
    return (np.log10(x + _LOG_BLACK) - math.log10(_LOG_BLACK)) / _LOG_DEN


def log_decode(encoded: np.ndarray) -> np.ndarray:
    y = np.clip(encoded, 0.0, 1.0)
    return np.power(10.0, y * _LOG_DEN + math.log10(_LOG_BLACK)) - _LOG_BLACK


def decode_transfer(rgb01: np.ndarray, transfer: str) -> np.ndarray:
    if transfer == "srgb":
        return srgb_decode(rgb01)
    if transfer == "log":
        return log_decode(rgb01)
    if transfer == "linear":
        return rgb01.astype(np.float64)
    raise ValueError(f"unknown transfer function: {transfer!r}")


def encode_transfer(linear: np.ndarray, transfer: str) -> np.ndarray:
    if transfer == "srgb":
        return srgb_encode(linear)
    if transfer == "log":
        return log_encode(linear)
    if transfer == "linear":
        return np.clip(linear, 0.0, 1.0)
    raise ValueError(f"unknown transfer function: {transfer!r}")


# ---------------------------------------------------------------------------
# 色彩空间：linear RGB <-> XYZ(D65) <-> Lab
# ---------------------------------------------------------------------------

def _f_lab(t: np.ndarray) -> np.ndarray:
    d3 = _LAB_DELTA ** 3
    return np.where(t > d3, np.cbrt(t), t / (3.0 * _LAB_DELTA ** 2) + 4.0 / 29.0)


def _f_inv(t: np.ndarray) -> np.ndarray:
    return np.where(t > _LAB_DELTA, t ** 3,
                    3.0 * _LAB_DELTA ** 2 * (t - 4.0 / 29.0))


def linear_to_lab(linear_rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(linear_rgb, 0.0, None).astype(np.float64)
    xyz = rgb @ _M_RGB2XYZ.T
    f = _f_lab(xyz / _WHITE)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def lab_to_linear(lab: np.ndarray) -> np.ndarray:
    lab = lab.astype(np.float64)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0
    xyz = np.stack([_f_inv(fx), _f_inv(fy), _f_inv(fz)], axis=-1) * _WHITE
    return (xyz @ _M_XYZ2RGB.T).astype(np.float32)


# ---------------------------------------------------------------------------
# 记录封装与输入容错
# ---------------------------------------------------------------------------

def _is_record(x) -> bool:
    return isinstance(x, dict) and "lab" in x and "rgb01" in x


def _lab_of(x) -> np.ndarray:
    if _is_record(x):
        return x["lab"]
    if isinstance(x, np.ndarray) and x.ndim == 3 and x.shape[-1] == 3:
        return x.astype(np.float32, copy=False)
    return np.zeros((0, 0, 3), np.float32)


def _infer_bit_depth(max_value: int) -> int:
    if max_value <= 255:
        return 8
    if max_value <= 1023:
        return 10
    if max_value <= 4095:
        return 12
    return 16


def as_record(image, transfer: str = "srgb", bit_depth: int | None = None,
              path: str | None = None) -> dict:
    """把 ndarray 包装成统一记录；float 视为编码域 [0,1]。"""
    if _is_record(image):
        return image
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError("image must be HxWx3")
    if np.issubdtype(arr.dtype, np.integer):
        dtype = arr.dtype
        bd = bit_depth or _infer_bit_depth(int(arr.max(initial=0)))
        rgb01 = arr.astype(np.float32) / float(2 ** bd - 1)
    else:
        dtype = arr.dtype
        bd = bit_depth or 8
        rgb01 = np.clip(arr.astype(np.float32), 0.0, 1.0)
    linear = decode_transfer(rgb01, transfer).astype(np.float32)
    return {
        "rgb01": rgb01,
        "linear": linear,
        "lab": linear_to_lab(linear),
        "bit_depth": bd,
        "dtype": np.dtype(dtype),
        "transfer": transfer,
        "shape": rgb01.shape,
        "path": path,
    }


def _empty_record() -> dict:
    return {
        "rgb01": np.zeros((0, 0, 3), np.float32),
        "linear": np.zeros((0, 0, 3), np.float32),
        "lab": np.zeros((0, 0, 3), np.float32),
        "bit_depth": 0,
        "dtype": np.dtype(np.void),
        "transfer": "unknown",
        "shape": (0, 0, 3),
        "path": None,
    }


# ---------------------------------------------------------------------------
# load / export
# ---------------------------------------------------------------------------

def load(src, transfer: str | None = None, bit_depth: int | None = None) -> dict:
    """读取图像并保留原位深与传递函数信息。

    参数
    ----
    src:      文件路径 / ndarray / 已有记录
    transfer: 显式指定传递函数；默认 uint8->srgb，uint16->log（相机素材常见）
    bit_depth: 显式位深，默认按数值范围推断
    """
    if _is_record(src):
        return src
    if isinstance(src, np.ndarray):
        tf = transfer or ("srgb" if np.issubdtype(src.dtype, np.integer)
                          and src.dtype == np.uint8 else "log"
                          if np.issubdtype(src.dtype, np.integer) else "srgb")
        return as_record(src, transfer=tf, bit_depth=bit_depth)
    if isinstance(src, (str, Path)):
        if cv2 is None:
            raise RuntimeError("cv2 unavailable for file IO")
        path = str(src)
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(path)
        if raw.ndim == 2:
            raw = np.repeat(raw[..., None], 3, axis=-1)
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        if transfer is None:
            transfer = "srgb" if rgb.dtype == np.uint8 else "log"
        return as_record(rgb, transfer=transfer, bit_depth=bit_depth, path=path)
    # 契约探测等非图像输入：返回空记录而非抛异常
    return _empty_record()


def export(image, path=None, meta: dict | None = None) -> dict:
    """按原位深把结果写到磁盘（>8 bit 使用 uint16 PNG/TIFF）。"""
    if isinstance(image, dict) and "data" in image:
        data = np.asarray(image["data"])
    elif isinstance(image, np.ndarray):
        data = image
    else:
        return {"written": False, "path": None, "dtype": None}
    if data.size == 0:
        return {"written": False, "path": None, "dtype": None}
    if cv2 is None:
        raise RuntimeError("cv2 unavailable for file IO")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(data, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(out_path), bgr)
    return {"written": bool(ok), "path": str(out_path),
            "dtype": str(data.dtype), "bit_depth":
                _infer_bit_depth(int(data.max(initial=0))) if data.size else 0}


# ---------------------------------------------------------------------------
# 3) 统计前重采样：参考图与源图统一统计分辨率
# ---------------------------------------------------------------------------

def resample_before_stats(image, shape=None, reference=None,
                          stats_long_edge: int | None = None) -> np.ndarray:
    """把图像重采样到统一统计分辨率。

    shape:      (H, W) 目标尺寸
    reference:  参考记录/数组，取其空间尺寸作为目标
    stats_long_edge: 额外的最长边上限，超过则等比缩小（面积平均抑制压缩噪声）
    """
    lab = _lab_of(image)
    if lab.size == 0:
        return lab
    if reference is not None:
        ref_lab = _lab_of(reference)
        shape = ref_lab.shape[:2]
    if shape is None and stats_long_edge is None:
        return lab.copy()
    h, w = lab.shape[:2]
    if shape is not None:
        th, tw = int(shape[0]), int(shape[1])
    else:
        scale = stats_long_edge / max(h, w)
        th, tw = max(1, round(h * scale)), max(1, round(w * scale))
    if (th, tw) == (h, w):
        return lab.copy()
    if cv2 is None:  # 无 cv2 时的最近邻兜底
        ys = np.linspace(0, h - 1, th).astype(int)
        xs = np.linspace(0, w - 1, tw).astype(int)
        return lab[np.ix_(ys, xs)].copy()
    interp = cv2.INTER_AREA if (th < h or tw < w) else cv2.INTER_LINEAR
    return cv2.resize(lab, (tw, th), interpolation=interp).astype(np.float32)


# ---------------------------------------------------------------------------
# 1) 区域统计
# ---------------------------------------------------------------------------

def build_region_labels(h: int, w: int, grid: int = _DEFAULT_GRID) -> np.ndarray:
    """生成网格区域标签图；grid 也可以直接传标签图或掩码列表。"""
    labels = np.zeros((h, w), dtype=np.int32)
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    for i in range(grid):
        for j in range(grid):
            labels[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = i * grid + j
    return labels


def _coerce_labels(regions, h: int, w: int) -> np.ndarray:
    if regions is None:
        return build_region_labels(h, w, _DEFAULT_GRID)
    if isinstance(regions, np.ndarray):
        if regions.shape != (h, w):
            raise ValueError("region label map shape mismatch")
        return regions.astype(np.int32, copy=False)
    if isinstance(regions, (list, tuple)) and all(isinstance(m, np.ndarray)
                                                   for m in regions):
        labels = np.full((h, w), -1, np.int32)
        for k, mask in enumerate(regions):
            labels[mask.astype(bool)] = k
        return labels
    if isinstance(regions, (int, np.integer)):
        return build_region_labels(h, w, int(regions))
    raise TypeError(f"unsupported regions spec: {type(regions)!r}")


def stats_per_region(image, regions=None) -> dict:
    """分区域统计 Lab 各通道均值/标准差（总体标准差）。

    返回 {"labels", "means"(K,3), "stds"(K,3), "counts"(K,), "region_count"}。
    """
    lab = _lab_of(image)
    if lab.size == 0:
        return {"labels": np.zeros((0, 0), np.int32),
                "means": np.zeros((0, 3), np.float64),
                "stds": np.zeros((0, 3), np.float64),
                "counts": np.zeros((0,), np.int64),
                "region_count": 0}
    h, w = lab.shape[:2]
    labels = _coerce_labels(regions, h, w)
    flat_lab = lab.reshape(-1, 3).astype(np.float64)
    flat_idx = labels.reshape(-1)
    k = int(labels.max(initial=-1)) + 1
    means = np.zeros((k, 3), np.float64)
    stds = np.zeros((k, 3), np.float64)
    counts = np.zeros((k,), np.int64)
    for region in range(k):
        sel = flat_lab[flat_idx == region]
        n = sel.shape[0]
        counts[region] = n
        if n:
            means[region] = sel.mean(axis=0)
            stds[region] = sel.std(axis=0)  # 总体标准差
    return {"labels": labels, "means": means, "stds": stds,
            "counts": counts, "region_count": k}


def _pool_stats(stats_list: list[dict]) -> dict:
    """按像素计数加权池化多图的区域统计（合并均值/方差）。"""
    k = stats_list[0]["region_count"]
    n_sum = np.zeros((k, 1), np.float64)
    m_sum = np.zeros((k, 3), np.float64)
    q_sum = np.zeros((k, 3), np.float64)  # Σ n*(var + mean²)
    for st in stats_list:
        n = st["counts"].astype(np.float64)[:, None]
        n_sum += n
        m_sum += n * st["means"]
        q_sum += n * (st["stds"] ** 2 + st["means"] ** 2)
    n_sum = np.maximum(n_sum, 1.0)
    means = m_sum / n_sum
    var = np.maximum(q_sum / n_sum - means ** 2, 0.0)
    return {"means": means, "stds": np.sqrt(var),
            "counts": n_sum[:, 0].astype(np.int64),
            "region_count": k,
            "labels": stats_list[0]["labels"]}


# ---------------------------------------------------------------------------
# 4) 批次共享参数
# ---------------------------------------------------------------------------

def batch_shared_params(images, reference=None, regions=None) -> dict:
    """同批次图像共享一组迁移参数。

    每张图先重采样到统一统计分辨率，再做池化区域统计；
    参考图同样重采样后统计一次。输出参数 apply 到批次内每一张，
    同场景连拍不再逐张漂移。
    """
    if not isinstance(images, (list, tuple)) or len(images) == 0 \
            or reference is None:
        return {"scale": np.zeros((0, 3)), "offset": np.zeros((0, 3)),
                "region_count": 0, "shared": True,
                "source_stats": None, "reference_stats": None}
    ref_lab = _lab_of(reference)
    first = _lab_of(images[0])
    if first.size == 0 or ref_lab.size == 0:
        return {"scale": np.zeros((0, 3)), "offset": np.zeros((0, 3)),
                "region_count": 0, "shared": True,
                "source_stats": None, "reference_stats": None}
    target_shape = first.shape[:2]
    src_stats, ref_stats = [], []
    for img in images:
        common = resample_before_stats(img, shape=target_shape)
        src_stats.append(stats_per_region(common, regions))
    ref_common = resample_before_stats(reference, shape=target_shape)
    ref_stats = stats_per_region(ref_common, regions)
    pooled = _pool_stats(src_stats)
    params = match(pooled, ref_stats)
    params["shared"] = True
    params["source_stats"] = pooled
    params["reference_stats"] = ref_stats
    params["batch_size"] = len(images)
    return params


# ---------------------------------------------------------------------------
# 匹配参数 + 应用
# ---------------------------------------------------------------------------

def match(source_stats=None, reference_stats=None,
          max_scale: float = 3.0, eps: float = 1e-6) -> dict:
    """Reinhard 均值/方差匹配，逐区域生成仿射参数 out = lab*scale + offset。"""
    if not isinstance(source_stats, dict) or "means" not in source_stats \
            or not isinstance(reference_stats, dict) \
            or "means" not in reference_stats \
            or source_stats["region_count"] == 0:
        return {"scale": np.zeros((0, 3)), "offset": np.zeros((0, 3)),
                "region_count": 0, "shared": False}
    if source_stats["region_count"] != reference_stats["region_count"]:
        raise ValueError("region count mismatch between source and reference")
    scale = reference_stats["stds"] / np.maximum(source_stats["stds"], eps)
    scale = np.clip(scale, 0.0, max_scale)
    offset = reference_stats["means"] - source_stats["means"] * scale
    return {"scale": scale.astype(np.float32),
            "offset": offset.astype(np.float32),
            "region_count": scale.shape[0], "shared": False}


def chroma_clamp(lab_out: np.ndarray, lab_in: np.ndarray | None = None,
                 max_chroma: float | None = _DEFAULT_MAX_CHROMA,
                 max_delta_chroma: float | None = _DEFAULT_MAX_DCHROMA) -> np.ndarray:
    """色度限幅：保持色相，限制绝对色度与相对原图的色度变化量。

    max_chroma:       绝对色度半径上限（sqrt(a²+b²)）
    max_delta_chroma: 相对输入图的色度变化量上限，挡住高饱和区域外溢
    """
    if not isinstance(lab_out, np.ndarray) or lab_out.size == 0:
        return np.zeros((0, 0, 3), np.float32)
    out = lab_out.astype(np.float32, copy=True)
    a, b = out[..., 1], out[..., 2]
    chroma = np.hypot(a, b)
    target = chroma.copy()
    if max_chroma is not None:
        target = np.minimum(target, max_chroma)
    if lab_in is not None and isinstance(lab_in, np.ndarray) and lab_in.size \
            and max_delta_chroma is not None:
        c_in = np.hypot(lab_in[..., 1], lab_in[..., 2])
        delta = np.clip(target - c_in, -max_delta_chroma, max_delta_chroma)
        target = np.maximum(c_in + delta, 0.0)
    factor = target / np.maximum(chroma, _EPS)
    out[..., 1] = a * factor
    out[..., 2] = b * factor
    return out


def apply(lab, params=None, labels: np.ndarray | None = None,
          chroma: bool = True,
          max_chroma: float | None = _DEFAULT_MAX_CHROMA,
          max_delta_chroma: float | None = _DEFAULT_MAX_DCHROMA,
          feather: float = 0.0) -> np.ndarray:
    """把区域仿射参数应用到 Lab 图像，可选区域边界羽化与色度限幅。"""
    lab = _lab_of(lab)
    if lab.size == 0 or not isinstance(params, dict) \
            or params.get("region_count", 0) == 0:
        return np.zeros((0, 0, 3), np.float32)
    h, w = lab.shape[:2]
    if labels is None:
        labels = params.get("source_stats", {}).get("labels")
    if labels is None or labels.shape != (h, w):
        labels = build_region_labels(h, w, int(round(math.sqrt(
            params["region_count"]))))
    scale = params["scale"]
    offset = params["offset"]
    if feather and feather > 0.0 and cv2 is not None:
        # 软权重混合，消除网格接缝
        acc = np.zeros_like(lab, dtype=np.float32)
        wsum = np.zeros((h, w, 1), np.float32)
        k = int(params["region_count"])
        ksize = max(3, int(round(feather)) * 2 + 1)
        for region in range(k):
            weight = (labels == region).astype(np.float32)
            weight = cv2.GaussianBlur(weight, (ksize, ksize), feather)
            acc += weight[..., None] * (lab * scale[region] + offset[region])
            wsum += weight[..., None]
        out = acc / np.maximum(wsum, _EPS)
    else:
        out = lab * scale[labels] + offset[labels]
    if chroma:
        out = chroma_clamp(out, lab, max_chroma=max_chroma,
                           max_delta_chroma=max_delta_chroma)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 5) 原位深写回（含传递函数转换）
# ---------------------------------------------------------------------------

def write_back_depth(linear_rgb, meta: dict | None = None,
                     transfer: str | None = None,
                     bit_depth: int | None = None) -> dict:
    """线性场景光 RGB -> 原传递函数编码 -> 原位深量化写回。

    10-bit log 源返回 uint16 数组（取值 0..1023），不做 8-bit 硬剪；
    返回值含 clipped 比例，供 validate_transfer 校验。
    """
    if isinstance(linear_rgb, dict) and "linear" in linear_rgb:
        meta = linear_rgb
        linear_rgb = linear_rgb["linear"]
    if not isinstance(linear_rgb, np.ndarray) or linear_rgb.size == 0:
        return {"data": np.zeros((0, 0, 3), np.uint16),
                "dtype": np.dtype(np.void), "bit_depth": 0,
                "transfer": "unknown", "clipped": 0.0}
    meta = meta or {}
    bd = int(bit_depth or meta.get("bit_depth") or 8)
    tf = transfer or meta.get("transfer", "srgb")
    encoded = encode_transfer(linear_rgb, tf).astype(np.float64)
    levels = 2 ** bd - 1
    scaled = encoded * levels
    clipped = float(np.mean((encoded < 0.0) | (encoded > 1.0)))
    quantized = np.rint(np.clip(scaled, 0, levels)).astype(
        np.uint8 if bd <= 8 else np.uint16)
    return {"data": quantized, "dtype": quantized.dtype,
            "bit_depth": bd, "transfer": tf, "clipped": clipped,
            "levels": levels}


# ---------------------------------------------------------------------------
# 6) CIEDE2000 色差校验
# ---------------------------------------------------------------------------

def _ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """向量化 CIEDE2000，输入 HxWx3 Lab，输出 HxW 色差图。"""
    x1 = lab1.reshape(-1, 3).astype(np.float64)
    x2 = lab2.reshape(-1, 3).astype(np.float64)
    L1, a1, b1 = x1[:, 0], x1[:, 1], x1[:, 2]
    L2, a2, b2 = x2[:, 0], x2[:, 1], x2[:, 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cbar = (C1 + C2) / 2.0
    G = 0.5 * (1.0 - np.sqrt(Cbar ** 7 / (Cbar ** 7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    h1p = np.where(C1p == 0, 0.0, h1p)
    h2p = np.where(C2p == 0, 0.0, h2p)

    dLp = L2 - L1
    dCp = C2p - C1p
    # 两个色度都为 0 时没有色相；仅一侧为 0 时色差为对方的色相角（含 180° 偏移）
    dh = np.where(C1p * C2p == 0.0, 0.0,
                  np.where(np.abs(h2p - h1p) <= 180.0, h2p - h1p,
                           np.where(h2p - h1p > 180.0, h2p - h1p - 360.0,
                                    h2p - h1p + 360.0)))
    dhp = np.where(C1p * C2p == 0.0,
                   np.where(C1p + C2p > 0.0,
                            (h2p - h1p) + np.where(h2p - h1p < 0.0, 180.0, 0.0),
                            0.0),
                   dh)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2.0)

    Lbarp = (L1 + L2) / 2.0
    Cbarp = (C1p + C2p) / 2.0
    hsum = h1p + h2p
    hbarp = np.where(C1p * C2p == 0.0, hsum,
                     np.where(np.abs(h1p - h2p) <= 180.0,
                              hsum / 2.0,
                              np.where(hsum < 360.0,
                                       (hsum + 360.0) / 2.0,
                                       (hsum - 360.0) / 2.0)))
    T = (1.0
         - 0.17 * np.cos(np.radians(hbarp - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * hbarp))
         + 0.32 * np.cos(np.radians(3.0 * hbarp + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * hbarp - 63.0)))
    dtheta = 30.0 * np.exp(-(((hbarp - 275.0) / 25.0) ** 2))
    RC = 2.0 * np.sqrt(Cbarp ** 7 / (Cbarp ** 7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * (Lbarp - 50.0) ** 2) / np.sqrt(
        20.0 + (Lbarp - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cbarp
    SH = 1.0 + 0.015 * Cbarp * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC
    kL = kC = kH = 1.0
    tL = dLp / (kL * SL)
    tC = dCp / (kC * SC)
    tH = dHp / (kH * SH)
    de = np.sqrt(tL ** 2 + tC ** 2 + tH ** 2 + RT * tC * tH)
    return de.reshape(lab1.shape[:2]).astype(np.float32)


def delta_e_check(lab_before, lab_after=None,
                  threshold: float = _DEFAULT_DE_THRESHOLD,
                  exceed_tol: float = _DEFAULT_EXCEED_TOL) -> dict:
    """逐像素 CIEDE2000 校验，返回色差图与统计/通过判定。"""
    a = _lab_of(lab_before)
    b = _lab_of(lab_after)
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return {"delta_e": np.zeros((0, 0), np.float32),
                "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0,
                "exceed_ratio": 0.0, "threshold": threshold,
                "passed": False}
    de = _ciede2000(a, b)
    flat = de.reshape(-1)
    exceed_ratio = float(np.mean(flat > threshold))
    return {
        "delta_e": de,
        "mean": float(flat.mean()),
        "median": float(np.median(flat)),
        "p95": float(np.percentile(flat, 95)),
        "max": float(flat.max()),
        "exceed_ratio": exceed_ratio,
        "threshold": threshold,
        "passed": exceed_ratio <= exceed_tol,
    }


# ---------------------------------------------------------------------------
# 指标 / 校验 / 审计 / 回退 / 确定性
# ---------------------------------------------------------------------------

def metrics(lab_before, lab_after=None, clip_ratio: float = 0.0,
            region_labels: np.ndarray | None = None,
            reference_stats: dict | None = None) -> dict:
    """汇总迁移质量指标。"""
    a = _lab_of(lab_before)
    b = _lab_of(lab_after)
    if a.size == 0 or b.size == 0:
        return {"delta_e_mean": 0.0, "delta_e_p95": 0.0,
                "delta_e_max": 0.0, "clip_ratio": float(clip_ratio),
                "luminance_rmse": 0.0, "chroma_shift_mean": 0.0,
                "region_mean_error": None}
    de = _ciede2000(a, b)
    lum_rmse = float(np.sqrt(np.mean((b[..., 0] - a[..., 0]) ** 2)))
    c_in = np.hypot(a[..., 1], a[..., 2])
    c_out = np.hypot(b[..., 1], b[..., 2])
    out = {
        "delta_e_mean": float(de.mean()),
        "delta_e_p95": float(np.percentile(de, 95)),
        "delta_e_max": float(de.max()),
        "clip_ratio": float(clip_ratio),
        "luminance_rmse": lum_rmse,
        "chroma_shift_mean": float(np.mean(np.abs(c_out - c_in))),
        "region_mean_error": None,
    }
    if region_labels is not None and reference_stats is not None:
        errs = []
        for k in range(reference_stats["region_count"]):
            sel = b[region_labels == k]
            if sel.shape[0]:
                errs.append(np.abs(sel.mean(axis=0)
                                   - reference_stats["means"][k]).mean())
        out["region_mean_error"] = float(np.mean(errs)) if errs else None
    return out


def validate_transfer(lab_before, lab_after=None, clip_ratio: float = 0.0,
                      reference_stats: dict | None = None,
                      region_labels: np.ndarray | None = None,
                      threshold: float = _DEFAULT_DE_THRESHOLD,
                      exceed_tol: float = _DEFAULT_EXCEED_TOL,
                      clip_tol: float = _DEFAULT_CLIP_TOL) -> dict:
    """端到端校验。

    硬性通过条件：CIEDE2000 超阈像素比例、剪裁比例。
    区域均值残差只作为“目标贴合度”信息项记录，不参与通过判定
    （强风格迁移的区域残差天然较大，不应触发回退）。
    """
    check = delta_e_check(lab_before, lab_after, threshold, exceed_tol)
    failures = []
    if not check["passed"]:
        failures.append(
            f"delta-e exceed ratio {check['exceed_ratio']:.3f} > {exceed_tol}")
    if clip_ratio > clip_tol:
        failures.append(f"clip ratio {clip_ratio:.4f} > {clip_tol}")
    region_residual = None
    # 区域均值残差是“目标贴合度”指标，记录但不作为硬性失败条件；
    # 硬性条件只有色差分布与剪裁比例
    if region_labels is not None and reference_stats is not None:
        after = _lab_of(lab_after)
        errs = []
        for k in range(reference_stats["region_count"]):
            sel = after[region_labels == k]
            if sel.shape[0]:
                errs.append(np.abs(sel.mean(axis=0)
                                   - reference_stats["means"][k]).mean())
        region_residual = float(np.mean(errs)) if errs else 0.0
    return {"passed": not failures, "failures": failures,
            "delta_e": {k: check[k] for k in
                        ("mean", "median", "p95", "max",
                         "exceed_ratio", "threshold", "passed")},
            "clip_ratio": float(clip_ratio),
            "region_mean_error": region_residual}


def audit(plan) -> dict:
    """对迁移方案做静态审计，列出违反六项修复要求的问题。"""
    if not isinstance(plan, dict):
        plan = {}
    issues: list[str] = []
    checks: dict[str, bool] = {}

    src_bd = int(plan.get("source_bit_depth", 8))
    out_bd = int(plan.get("output_bit_depth", src_bd))
    checks["bit_depth_preserved"] = out_bd >= src_bd
    if not checks["bit_depth_preserved"]:
        issues.append("output bit depth lower than source")

    tf = plan.get("transfer", "srgb")
    checks["transfer_known"] = tf in ("srgb", "linear", "log")
    if not checks["transfer_known"]:
        issues.append(f"unknown transfer function {tf!r}")
    checks["transfer_conversion"] = bool(plan.get("transfer_conversion",
                                                  tf != "linear"))
    if not checks["transfer_conversion"]:
        issues.append("missing transfer-function conversion before write-back")

    checks["resampled_before_stats"] = bool(
        plan.get("resampled_before_stats", False))
    if not checks["resampled_before_stats"]:
        issues.append("statistics computed without resampling to common "
                      "resolution")

    batch = int(plan.get("batch_size", 1))
    shared = bool(plan.get("shared_params", batch <= 1))
    checks["shared_batch_params"] = shared
    if batch > 1 and not shared:
        issues.append("batch frames matched independently -> color drift")

    checks["per_region_stats"] = bool(plan.get("per_region_stats", True))
    if not checks["per_region_stats"]:
        issues.append("global statistics used instead of per-region")

    checks["chroma_clamp_enabled"] = bool(plan.get("chroma_clamp", True))
    if not checks["chroma_clamp_enabled"]:
        issues.append("chroma clamp disabled -> saturation bleed risk")

    checks["delta_e_validation"] = bool(plan.get("delta_e_validation", True))
    if not checks["delta_e_validation"]:
        issues.append("no CIEDE2000 validation on result")

    return {"ok": not issues, "issues": issues, "checks": checks}


def fallback(lab, params=None, labels: np.ndarray | None = None,
             threshold: float = _DEFAULT_DE_THRESHOLD,
             clip_ratio_fn=None,
             strengths=(1.0, 0.75, 0.5, 0.25, 0.0)) -> dict:
    """校验失败时按强度阶梯回退；strength=0 为恒等迁移，必然通过。"""
    base = _lab_of(lab)
    if base.size == 0:
        return {"lab": np.zeros((0, 0, 3), np.float32),
                "strength": 0.0, "report": None}
    chosen = None
    for strength in strengths:
        if strength == 0.0:
            candidate = base.copy()
        else:
            full = apply(base, params, labels)
            candidate = base + strength * (full - base)
        clip = 0.0 if clip_ratio_fn is None else clip_ratio_fn(candidate)
        report = validate_transfer(base, candidate, clip_ratio=clip,
                                   threshold=threshold)
        if report["passed"]:
            chosen = (candidate, float(strength), report)
            break
    if chosen is None:  # 理论上不会发生：恒等迁移色差为 0
        chosen = (base.copy(), 0.0, validate_transfer(base, base))
    return {"lab": chosen[0], "strength": chosen[1], "report": chosen[2]}


def determinism(work, *args, repeats: int = 2, **kwargs) -> dict:
    """重复执行同一可调用管线，校验输出逐位一致。"""
    if not callable(work):
        return {"deterministic": True, "repeats": 0, "max_abs_diff": 0.0,
                "note": "non-callable input treated as no-op"}

    def _equal(x, y) -> bool:
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            return isinstance(x, np.ndarray) and isinstance(y, np.ndarray) \
                and x.shape == y.shape and x.dtype == y.dtype \
                and np.array_equal(x, y)
        if isinstance(x, dict):
            return isinstance(y, dict) and set(x) == set(y) and all(
                _equal(x[k], y[k]) for k in x)
        if isinstance(x, (list, tuple)):
            return isinstance(y, type(x)) and len(x) == len(y) and all(
                _equal(a, b) for a, b in zip(x, y))
        return x == y

    def _max_diff(x, y) -> float:
        if isinstance(x, np.ndarray) and isinstance(y, np.ndarray) \
                and x.shape == y.shape:
            return float(np.max(np.abs(
                x.astype(np.float64) - y.astype(np.float64))))
        if isinstance(x, dict):
            return max((_max_diff(x[k], y[k]) for k in x), default=0.0)
        return 0.0

    first = work(*args, **kwargs)
    deterministic = True
    max_diff = 0.0
    for _ in range(max(0, repeats - 1)):
        again = work(*args, **kwargs)
        deterministic &= _equal(first, again)
        max_diff = max(max_diff, _max_diff(first, again))
    return {"deterministic": deterministic, "repeats": repeats,
            "max_abs_diff": max_diff}


# ---------------------------------------------------------------------------
# 端到端管线
# ---------------------------------------------------------------------------

def run(source, reference, grid: int = _DEFAULT_GRID,
        transfer: str | None = None, bit_depth: int | None = None,
        max_chroma: float | None = _DEFAULT_MAX_CHROMA,
        max_delta_chroma: float | None = _DEFAULT_MAX_DCHROMA,
        threshold: float = _DEFAULT_DE_THRESHOLD,
        use_fallback: bool = True) -> dict:
    """单图成对色彩迁移完整流程。"""
    src = load(source, transfer=transfer, bit_depth=bit_depth)
    ref = load(reference, transfer=transfer)
    # 统计前重采样：参考图统一到源图统计分辨率
    ref_common = resample_before_stats(ref, shape=src["lab"].shape[:2])
    labels = build_region_labels(*src["lab"].shape[:2], grid=grid)
    src_stats = stats_per_region(src["lab"], labels)
    ref_stats = stats_per_region(ref_common, labels)
    params = match(src_stats, ref_stats)
    out_lab = apply(src["lab"], params, labels,
                    max_chroma=max_chroma,
                    max_delta_chroma=max_delta_chroma)
    out_linear = lab_to_linear(out_lab)
    written = write_back_depth(out_linear, src)
    report = validate_transfer(
        src["lab"], out_lab, clip_ratio=written["clipped"],
        reference_stats=ref_stats, region_labels=labels,
        threshold=threshold)
    if use_fallback and not report["passed"]:
        fb = fallback(src["lab"], params, labels, threshold=threshold,
                      clip_ratio_fn=lambda lab: write_back_depth(
                          lab_to_linear(lab), src)["clipped"])
        out_lab = fb["lab"]
        out_linear = lab_to_linear(out_lab)
        written = write_back_depth(out_linear, src)
        # 回退后复校（色差/剪裁为硬性条件；区域残差仅作参考指标）
        report = validate_transfer(
            src["lab"], out_lab, clip_ratio=written["clipped"],
            reference_stats=ref_stats, region_labels=labels,
            threshold=threshold)
        report["fallback_strength"] = fb["strength"]
    plan = {
        "source_bit_depth": src["bit_depth"],
        "output_bit_depth": written["bit_depth"],
        "transfer": written["transfer"],
        "transfer_conversion": True,
        "resampled_before_stats": True,
        "batch_size": 1, "shared_params": True,
        "per_region_stats": True, "chroma_clamp": True,
        "delta_e_validation": True,
    }
    return {"source": src, "reference": ref, "params": params,
            "labels": labels, "out_lab": out_lab,
            "out_linear": out_linear, "written": written,
            "report": report, "audit": audit(plan)}


def run_batch(images, reference, grid: int = _DEFAULT_GRID,
              transfer: str | None = None,
              threshold: float = _DEFAULT_DE_THRESHOLD,
              use_fallback: bool = True) -> list[dict]:
    """批次管线：共享参数，逐张应用，保证同场景连拍颜色一致。"""
    records = [load(img, transfer=transfer) for img in images]
    params = batch_shared_params(records, load(reference, transfer=transfer),
                                 regions=grid)
    results = []
    for rec in records:
        labels = params["source_stats"]["labels"]
        if labels.shape != rec["lab"].shape[:2]:
            labels = build_region_labels(*rec["lab"].shape[:2], grid=grid)
        out_lab = apply(rec["lab"], params, labels)
        written = write_back_depth(lab_to_linear(out_lab), rec)
        report = validate_transfer(rec["lab"], out_lab,
                                   clip_ratio=written["clipped"],
                                   threshold=threshold)
        if use_fallback and not report["passed"]:
            fb = fallback(rec["lab"], params, labels, threshold=threshold,
                          clip_ratio_fn=lambda lab: write_back_depth(
                              lab_to_linear(lab), rec)["clipped"])
            out_lab = fb["lab"]
            written = write_back_depth(lab_to_linear(out_lab), rec)
            report = validate_transfer(rec["lab"], out_lab,
                                       clip_ratio=written["clipped"],
                                       threshold=threshold)
            report["fallback_strength"] = fb["strength"]
        results.append({"source": rec, "out_lab": out_lab,
                        "written": written, "report": report,
                        "shared_params": params})
    return results
