"""촘촘히 로딩된 시료 분리: 빈 홀더 기준 영상 차분 + 개수를 아는 marker-controlled watershed.

왜 단순 임계값(Otsu)으로는 부족한가
 - Si 조각은 정반사 때문에 Platter View 에서 홀더보다 밝게도, 어둡게도 보인다.
 - 위/아래 시료 간격이 1~3 px 이면 임계값 마스크에서 두 조각이 한 덩어리로 붙는다.

이 모듈의 방법
 1. 빈 홀더 기준 영상(같은 카메라·조명)을 위상상관으로 정렬해 차분한다.
    → 시료가 밝든 어둡든 '홀더와 다르면' 전경. 간격 사이로 보이는 홀더는 차분이 ~0.
    기준 영상이 없으면 칸별 Otsu 로 대신한다(정확도 낮음, 경고 표시).
 2. 로딩 기록에서 각 칸에 몇 개(위/아래)가 있는지 안다 → 서브슬롯마다 씨앗(marker) 1개,
    확실한 홀더 영역은 배경 씨앗.
 3. 경사 크기 영상 위에서 watershed 를 돌리면 씨앗 개수만큼 영역이 나오므로,
    간격이 1 px 이거나 일부가 맞닿아 있어도 두 조각이 반드시 나뉜다(경계는 가장 강한 모서리).
 4. 각 영역에 최소 외접 회전 직사각형을 맞춰 직사각형도·면적·이웃 접촉 길이를 검사하고,
    기준을 벗어난 시료만 사람에게 확인을 요청한다.
 5. 경계 불확실성만큼(edge_margin_px) 마스크를 깎아 측정점 선택에 쓴다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .holder_geometry import HolderGeometry, polygon_mask
from .platter import otsu_threshold


# ---------------------------------------------------------------- 정렬·전경
def phase_correlation_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """b 를 (dy, dx) 만큼 옮기면 a 와 맞는 정수 이동량."""
    fa, fb = np.fft.fft2(a - a.mean()), np.fft.fft2(b - b.mean())
    r = fa * np.conj(fb)
    r /= np.abs(r) + 1e-12
    corr = np.fft.ifft2(r).real
    dy, dx = np.unravel_index(int(np.argmax(corr)), corr.shape)
    h, w = a.shape
    return (dy - h if dy > h // 2 else dy), (dx - w if dx > w // 2 else dx)


def align_reference(img: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """기준 영상을 정렬하고 밝기(노출)를 맞춘다. 시료가 큰 면적을 가려도 홀더 무늬로 정렬된다."""
    g_img = img.mean(axis=2) if img.ndim == 3 else img
    g_ref = ref.mean(axis=2) if ref.ndim == 3 else ref
    dy, dx = phase_correlation_shift(g_img.astype(float), g_ref.astype(float))
    shifted = ndimage.shift(ref.astype(float), (dy, dx) + ((0,) if ref.ndim == 3 else ()), order=1, mode="nearest")
    return shifted, (dy, dx)


def difference_score(img: np.ndarray, ref_aligned: np.ndarray,
                     calib: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """|영상 - 기준*노출비| (채널 최대). 반환: (차분 영상, 잡음 σ).

    calib: 항상 홀더가 보이는 영역(격자 바깥 프레임 등). 시료가 격자를 거의 다 덮어도
    노출비·잡음을 여기서 추정하므로 흔들리지 않는다. 없으면 차분이 작은 픽셀로 반복 추정.
    """
    a, b = img.astype(float), ref_aligned.astype(float)
    if a.ndim == 2:
        a, b = a[..., None], b[..., None]
    sel = calib if calib is not None and calib.sum() > 500 else np.ones(a.shape[:2], bool)
    ratio = np.ones(a.shape[2])
    for _ in range(4):  # 차분이 작은(=홀더) 픽셀만으로 노출비 재추정
        d = np.abs(a - b * ratio).max(axis=2)
        cut = np.percentile(d[sel], 50)
        use = sel & (d <= cut)
        ratio = np.median(a[use], axis=0) / np.maximum(np.median(b[use], axis=0), 1e-6)
    # 중앙값 필터를 쓰지 않는다: 1~2 px 간격선이 지워진다
    d = np.abs(a - b * ratio).max(axis=2)
    sel_d = d[sel]
    med = np.median(sel_d[sel_d <= np.percentile(sel_d, 50)])
    sigma = 1.4826 * np.median(np.abs(sel_d[sel_d <= np.percentile(sel_d, 50)] - med)) + med
    return d, float(max(sigma, 1.0))


def local_ncc(a: np.ndarray, b: np.ndarray, win: int = 7) -> np.ndarray:
    """국소 정규화 상호상관. 홀더가 실제로 보이는 곳은 기준 영상과 무늬가 같아 높고,
    균일한 웨이퍼 면은 밝기가 비슷해도 무늬가 없어 낮다."""
    a = a.astype(float)
    b = b.astype(float)
    f = lambda x: ndimage.uniform_filter(x, win)
    ma, mb = f(a), f(b)
    va = f(a * a) - ma * ma
    vb = f(b * b) - mb * mb
    cov = f(a * b) - ma * mb
    return cov / np.sqrt(np.maximum(va, 1e-6) * np.maximum(vb, 1e-6))


def copper_mask(rgb: np.ndarray, hue_deg: tuple[float, float] = (5, 45),
                min_sat: float = 0.3, min_val: float = 0.2) -> np.ndarray:
    """구리색 클립(시료 고정 클립, 판 고정 클립) 픽셀. Si 시료와 홀더는 채도가 낮아 구분된다."""
    from PIL import Image

    if rgb.ndim != 3:
        return np.zeros(rgb.shape, bool)
    hsv = np.asarray(Image.fromarray(rgb.astype(np.uint8)).convert("HSV"), float) / 255
    h = hsv[..., 0] * 360
    m = (h >= hue_deg[0]) & (h <= hue_deg[1]) & (hsv[..., 1] >= min_sat) & (hsv[..., 2] >= min_val)
    m = ndimage.binary_opening(m, iterations=1)
    return ndimage.binary_closing(m, iterations=1)


# ---------------------------------------------------------------- 형태 검사
def min_area_rect(mask: np.ndarray) -> tuple[float, float, float]:
    """(긴 변 px, 짧은 변 px, 각도 deg) — 볼록 껍질 회전 캘리퍼스."""
    return _min_area_rect(mask)[:3]


def convex_hull_mask(mask: np.ndarray) -> np.ndarray:
    return _min_area_rect(mask)[3]


def _min_area_rect(mask: np.ndarray):
    edge = mask & ~ndimage.binary_erosion(mask)
    ys, xs = np.nonzero(edge)
    if len(xs) < 3:
        return 0.0, 0.0, 0.0, mask.copy()
    pts = np.unique(np.column_stack([xs, ys]), axis=0).astype(float)
    pts = np.vstack([pts, pts + [1, 0], pts + [0, 1], pts + [1, 1]])  # 픽셀을 면적으로
    pts = np.unique(pts, axis=0)
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    best = (math.inf, 0.0, 0.0, 0.0)
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        ang = math.atan2(e[1], e[0])
        c, s = math.cos(ang), math.sin(ang)
        rot = hull @ np.array([[c, -s], [s, c]])
        w = np.ptp(rot[:, 0])
        h = np.ptp(rot[:, 1])
        if w * h < best[0]:
            best = (w * h, max(w, h), min(w, h), math.degrees(ang))
    hull_m = polygon_mask(mask.shape, hull - 0.5)
    return best[1], best[2], best[3], hull_m | mask


@dataclass
class SampleRegion:
    slot_id: str
    name: str
    mask: np.ndarray            # 분리된 시료 전체
    usable: np.ndarray          # 경계 여유를 깎은 측정 가능 면
    area_mm2: float
    rect_mm: tuple[float, float]
    rectangularity: float
    touching_px: int            # 같은 칸 이웃 시료와 배경 없이 맞닿은 경계 길이
    gap_px: float | None        # 같은 칸 이웃 시료와의 최소 간격(대략값, 판정에는 쓰지 않음)
    flags: list[str] = field(default_factory=list)
    clip_px: int = 0             # 시료를 덮은 클립 면적(px) — 정보용, 확인 요청 아님

    @property
    def ok(self) -> bool:
        return not self.flags


# ---------------------------------------------------------------- 본체
@dataclass(frozen=True)
class SegmentConfig:
    um_per_px: float
    edge_margin_px: int = 2
    min_size_mm: float = 3.0
    max_size_mm: float = 30.0
    min_rectangularity: float = 0.85
    max_touching_fraction: float = 0.3   # 짧은 변 대비 맞닿은 길이
    fg_sigma: float = 4.0                # 씨앗 전경: 평활 차분 > fg_sigma * σ (그리고 > min_contrast)
    bg_sigma: float = 2.5                # 확실한 배경: 차분 < bg_sigma * σ
    ncc_window: int = 7
    ncc_min: float = 0.4                 # 배경 씨앗: 기준 영상과 국소 무늬 상관이 이 이상
    gap_trim_px: int = 3                 # 가장자리에서 간격 판정을 하는 깊이
    clip_detect: bool = True             # 구리색 클립 자동 제외 (컬러 영상일 때)
    clip_hue_deg: tuple = (5.0, 45.0)
    clip_min_sat: float = 0.3
    clip_keepout_um: float = 300.0       # 클립에서 측정 가능 면까지 띄울 거리
    touch_keepout_um: float = 500.0      # 간격 미검출 시 이웃 쪽 금지 띠 폭
    min_area_ratio: float = 0.6          # 같은 로딩 시료 면적 중앙값 대비 이보다 작으면 플래그
    min_contrast: float = 10.0           # 그레이 레벨. 홀더와 이보다 비슷한 시료는 구분 못 함 → 플래그

    @classmethod
    def from_config(cls, cfg: dict, um_per_px: float) -> "SegmentConfig":
        cfg = dict(cfg)
        if "clip_hue_deg" in cfg:
            cfg["clip_hue_deg"] = tuple(cfg["clip_hue_deg"])
        return cls(um_per_px=um_per_px, **cfg)


def _gradient(score: np.ndarray, gray: np.ndarray) -> np.ndarray:
    def mag(x):
        # σ=1 가우시안 미분: 잡음 경사를 줄이되 1~2 px 간격의 모서리는 유지
        return ndimage.gaussian_gradient_magnitude(x.astype(float), 1.0)
    g = mag(score) / (np.percentile(score, 99.5) + 1e-6) + mag(gray) / (np.percentile(gray, 99.5) + 1e-6)
    g = g / (g.max() + 1e-12) * 65535
    return g.astype(np.uint16)


def _seed(fg: np.ndarray, region: np.ndarray, min_core_px: float = 2) -> np.ndarray | None:
    """서브슬롯 안 전경 중 가장 안쪽 부분(내부 거리 최대값의 60% 이상)을 씨앗으로.
    내부 거리가 min_core_px 보다 작으면(먼지·나사 구멍 정렬 오차 등) 시료 없음으로 본다."""
    m = fg & region
    if m.sum() < 20:
        return None
    sl = ndimage.find_objects(region.astype(np.uint8))[0]
    dist = ndimage.distance_transform_edt(np.pad(m[sl], 1))[1:-1, 1:-1]
    if dist.max() < max(min_core_px, 2):
        return None
    core = dist >= 0.6 * dist.max()
    lab, n = ndimage.label(core)
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    out = np.zeros_like(m)
    out[sl] = lab == lab[y, x]
    return out


def _trim_gap(m: np.ndarray, score: np.ndarray, bg_sure: np.ndarray, depth: int) -> np.ndarray:
    """watershed 영역 가장자리에서 홀더처럼 보이는 픽셀(간격)을 떼어낸다.

    시료 자기 대비의 절반 미만인 픽셀만 지우되, 가장자리 depth px 안에서만 지운다.
    (어두운 시료 내부에 비치는 홀더 무늬 때문에 영역이 잘리는 것을 막는다)
    """
    if not m.any():
        return m
    sl = ndimage.find_objects(m.astype(np.uint8))[0]
    sl = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in sl)
    mm = m[sl]
    med = float(np.median(score[sl][mm]))
    low = (score[sl] < 0.5 * med) | bg_sure[sl]
    inner = ndimage.distance_transform_edt(mm) > depth
    keep = mm & (inner | ~low)
    keep = ndimage.binary_opening(keep)
    keep = ndimage.binary_fill_holes(keep)
    out = np.zeros_like(m)
    out[sl] = keep
    return out


def segment_samples(img: np.ndarray, geometry: HolderGeometry, samples: dict[str, str],
                    cfg: SegmentConfig, reference: np.ndarray | None = None,
                    exclusions: dict[str, list] | None = None) -> tuple[list[SampleRegion], dict]:
    """samples: {'A-T': 시료명, 'A-B': 시료명, ...}. 반환: (시료 영역 목록, 진단 정보)."""
    gray = (img.mean(axis=2) if img.ndim == 3 else img).astype(float)
    info: dict = {}
    shape = gray.shape
    holder_mask = polygon_mask(shape, geometry.polygon(0, 0, 1, 1))
    calib = ~ndimage.binary_dilation(holder_mask, iterations=5)
    if reference is not None:
        ref_al, shift = align_reference(img, reference)
        score, sigma = difference_score(img, ref_al, calib)
        info["reference_shift_px"] = tuple(int(v) for v in shift)
        info["noise_sigma"] = round(sigma, 2)
        info["method"] = "reference-difference"
    else:
        score = None
        info["method"] = "otsu-fallback"
    markers = np.zeros(shape, dtype=np.int32)
    sub_masks = {sid: polygon_mask(shape, geometry.subslot_polygon(sid)) for sid in samples}

    # 전경 확률
    if score is not None:
        # 씨앗용 전경은 잡음에 강하게(중앙값 필터), 배경 판정은 원본 해상도로(가는 간격 보존)
        # 확실한 배경 씨앗은 약하게 평활한 차분으로: 어두운 시료는 차분에 홀더 무늬가 비쳐
        # 내부에 낮은 점이 생기는데, 이것이 배경 씨앗이 되면 시료가 파먹힌다.
        # 씨앗용 전경: 평활(σ=2)하면 잡음이 ~1/3 로 줄어 대비가 작은(어두운) 시료도 큰 씨앗을 얻는다
        smooth = ndimage.gaussian_filter(score, 1.5)
        fg = ndimage.gaussian_filter(score, 2.0) > max(cfg.fg_sigma * sigma, cfg.min_contrast)
        g_ref = ref_al.mean(axis=2) if ref_al.ndim == 3 else ref_al
        ncc = local_ncc(gray, g_ref, cfg.ncc_window)
        info["ncc_used"] = True
        bg_sure = (smooth < cfg.bg_sigma * sigma) & (ncc > cfg.ncc_min)
    else:
        fg = np.zeros(shape, bool)
        bg_sure = np.zeros(shape, bool)
        for label in geometry.labels:
            cm = polygon_mask(shape, geometry.cell_polygon(label))
            vals = gray[cm]
            t = otsu_threshold(vals)
            hi = vals > t
            # 칸 테두리에 많은 쪽을 배경으로 본다
            edge = cm & ~ndimage.binary_erosion(cm, iterations=3)
            bright_bg = (gray[edge] > t).mean() > 0.5
            fg |= cm & ((gray <= t) if bright_bg else (gray > t))
            score_t = abs(gray - t)
            bg_sure |= cm & ~fg & (score_t > 0.3 * np.std(vals))
        score = gray
        info["warning"] = "빈 홀더 기준 영상 없음: 정확도가 낮아 결과를 반드시 확인해야 함"
    fg = ndimage.binary_opening(fg, iterations=1)
    bg_sure = ndimage.binary_erosion(bg_sure, iterations=1)

    # 구리색 클립: 빈 홀더와 달라 전경으로 잡히므로 별도 영역으로 떼어낸다
    clip = np.zeros(shape, bool)
    if cfg.clip_detect and img.ndim == 3:
        clip = ndimage.binary_dilation(copper_mask(img, cfg.clip_hue_deg, cfg.clip_min_sat), iterations=1)
        fg &= ~clip
        bg_sure &= ~clip
        info["clip_px"] = int(clip.sum())

    ids = list(samples)
    missing = []
    for k, sid in enumerate(ids, start=1):
        min_core = cfg.min_size_mm * 1000 / cfg.um_per_px / 4   # 짧은 변 최소의 1/4
        s = _seed(fg, ndimage.binary_erosion(sub_masks[sid], iterations=cfg.edge_margin_px + 1), min_core)
        if s is None:
            missing.append(sid)
            continue
        markers[s] = k
    bg_label = len(ids) + 1
    clip_label = len(ids) + 2
    markers[(bg_sure | ~holder_mask) & (markers == 0)] = bg_label
    markers[clip] = clip_label
    # 기록상 빈 서브슬롯은 배경으로
    for label in geometry.labels:
        for sub in ("T", "B"):
            sid = f"{label}-{sub}"
            if sid not in samples:
                empty = ndimage.binary_erosion(polygon_mask(shape, geometry.subslot_polygon(sid)), iterations=3)
                markers[empty & ~fg] = bg_label

    ws = ndimage.watershed_ift(_gradient(score, gray), markers)
    info["missing"] = missing

    regions = []
    px_mm = cfg.um_per_px / 1000
    labels_by_id = {sid: k for k, sid in enumerate(ids, start=1)}
    for sid in ids:
        k = labels_by_id[sid]
        m = ws == k
        flags = []
        if sid in missing or m.sum() == 0:
            regions.append(SampleRegion(sid, samples[sid], m, m, 0.0, (0.0, 0.0), 0.0, 0, None,
                                        ["시료를 찾지 못함 (로딩 기록·이미지 확인)"]))
            continue
        # 간격 사이로 보이는 홀더 픽셀 제거: 시료마다 자기 대비의 절반 미만이면 홀더로 본다
        # (어두운 시료처럼 대비가 작은 경우에도 적응적으로 동작)
        m = _trim_gap(m, score, bg_sure, cfg.gap_trim_px)
        m = ndimage.binary_fill_holes(m)
        lab, n = ndimage.label(m)
        if n > 1:  # 가장 큰 덩어리만
            sizes = ndimage.sum(m, lab, range(1, n + 1))
            m = lab == (int(np.argmax(sizes)) + 1)
        # 클립이 시료 일부를 덮어도 모양 판정이 나빠지지 않도록, 시료 볼록 껍질 안의 클립은 시료로 본다
        L, S, _, hull_m = _min_area_rect(m)
        covered = clip & hull_m
        full = m | covered
        rect = full.sum() / max(L * S, 1)
        # 같은 칸 이웃
        label, _, sub = sid.partition("-")
        other = f"{label}-{'B' if sub == 'T' else 'T'}"
        touching, gap = 0, None
        if other in labels_by_id:
            om = _trim_gap(ws == labels_by_id[other], score, bg_sure, cfg.gap_trim_px)
            touching = int((m & ndimage.binary_dilation(om)).sum())
            cell_sl = ndimage.find_objects(polygon_mask(shape, geometry.cell_polygon(label)).astype(np.uint8))[0]
            if om[cell_sl].any():
                d = ndimage.distance_transform_edt(~om[cell_sl])
                mm = m[cell_sl]
                border = mm & ~ndimage.binary_erosion(mm)
                gap = float(d[border].min()) - 1 if border.any() else None
        # 다른 칸으로 새어 나갔는지
        own_cell = polygon_mask(shape, geometry.cell_polygon(label))
        leak = 1 - (full & own_cell).sum() / full.sum()

        size_mm = (L * px_mm, S * px_mm)
        if not (cfg.min_size_mm <= size_mm[1] and size_mm[0] <= cfg.max_size_mm):
            flags.append(f"크기 범위 밖 {size_mm[0]:.1f}x{size_mm[1]:.1f} mm")
        if rect < cfg.min_rectangularity:
            flags.append(f"직사각형도 낮음 {rect:.2f} (이웃과 붙었거나 일부만 검출)")
        if S > 0 and touching / S > cfg.max_touching_fraction:
            flags.append(f"이웃 시료와 간격 미검출 {touching}px (경계는 추정값)")
        if leak > 0.05:
            flags.append(f"다른 칸으로 {leak:.0%} 넘침")
        usable = ndimage.binary_erosion(m, iterations=cfg.edge_margin_px)
        # 모든 이웃 시료 영역(watershed 원 영역)에서 최소 띠를 둔다. 간격 미검출이면 더 넓게.
        neighbors = (ws >= 1) & (ws <= len(ids)) & (ws != k)
        band = cfg.edge_margin_px + 2
        if other in labels_by_id and S > 0 and touching / S > cfg.max_touching_fraction:
            band = max(band, int(round(cfg.touch_keepout_um / cfg.um_per_px)))
        cell_sl = ndimage.find_objects(m.astype(np.uint8))[0]
        clip_band = int(round(cfg.clip_keepout_um / cfg.um_per_px))
        pad = max(band, clip_band) + 2
        cell_sl = tuple(slice(max(a.start - pad, 0), a.stop + pad) for a in cell_sl)
        near = ndimage.distance_transform_edt(~neighbors[cell_sl]) <= band
        usable[cell_sl] &= ~near
        if clip[cell_sl].any():
            usable[cell_sl] &= ndimage.distance_transform_edt(~clip[cell_sl]) > clip_band
        for e in (exclusions or {}).get(sid, []):
            x0, y0, x1, y1 = e
            usable[y0:y1, x0:x1] = False
        regions.append(SampleRegion(sid, samples[sid], m, usable, float(full.sum() * px_mm ** 2),
                                    size_mm, float(rect), touching, gap, flags,
                                    clip_px=int(covered.sum())))
    if info["method"] != "reference-difference":
        # 기준 영상 없이는 안전을 보장할 수 없으므로(합성 시험에서 플래그 없는 오검출 발생) 전부 확인 요청
        for r in regions:
            r.flags.append("빈 홀더 기준 영상 없이 분리됨 — 확인 필요")
    areas = [r.area_mm2 for r in regions if r.area_mm2 > 0]
    if len(areas) >= 3:
        med_area = float(np.median(areas))
        for r in regions:
            if 0 < r.area_mm2 < cfg.min_area_ratio * med_area:
                r.flags.append(f"면적이 다른 시료보다 작음 {r.area_mm2:.0f}/{med_area:.0f} mm² (일부만 검출 가능성)")
    return regions, info
