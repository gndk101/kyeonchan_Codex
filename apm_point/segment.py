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
    ratio = _exposure_ratio(a, b, sel)
    # 중앙값 필터를 쓰지 않는다: 1~2 px 간격선이 지워진다
    d = np.abs(a - b * ratio).max(axis=2)
    sel_d = d[sel]
    med = np.median(sel_d[sel_d <= np.percentile(sel_d, 50)])
    sigma = 1.4826 * np.median(np.abs(sel_d[sel_d <= np.percentile(sel_d, 50)] - med)) + med
    return d, float(max(sigma, 1.0))


def _exposure_ratio(a: np.ndarray, b: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """채널별 노출비 a ≈ ratio·b. 8비트 정수 영상의 중앙값끼리 나누면 1단계(~1%)씩 틀리므로
    차분이 큰 10%를 뺀 픽셀의 평균으로 구한다."""
    ratio = np.ones(a.shape[2])
    for _ in range(4):
        d = np.abs(a - b * ratio).max(axis=2)
        use = sel & (d <= np.percentile(d[sel], 90))
        ratio = a[use].sum(axis=0) / np.maximum(b[use].sum(axis=0), 1e-6)
    return ratio


def smoothed_difference(img, ref_raw, ref_med, use_raw, calib, smooth_px: float = 2.0):
    """max_c |G(영상_c - 노출비_c·기준_c)|. 드러난 홀더 무늬(use_raw)에서는 원본 기준, 그 밖은 각인을 지운
    기준과 비교한다. 반환: (점수, 격자 바깥 프레임에서 잰 점수 잡음 σ)."""
    a = img.astype(float)
    if a.ndim == 2:
        a, ref_raw, ref_med = a[..., None], ref_raw[..., None], ref_med[..., None]
    sel = calib if calib is not None and calib.sum() > 500 else np.ones(a.shape[:2], bool)
    out = np.zeros(a.shape[:2])
    ratio = _exposure_ratio(a, ref_raw.astype(float), sel)
    for ch in range(a.shape[2]):
        d = np.where(use_raw, a[..., ch] - ratio[ch] * ref_raw[..., ch], a[..., ch] - ratio[ch] * ref_med[..., ch])
        out = np.maximum(out, np.abs(ndimage.gaussian_filter(d, smooth_px)))
    v = out[sel]
    sig = float(np.median(v) + 1.4826 * np.median(np.abs(v - np.median(v))))
    return out, max(sig, 0.3)


_REF_CACHE: dict = {}


def _median_reference(ref_al: np.ndarray, k: int) -> np.ndarray:
    """기준 영상 중앙값 필터(느림, 수 초). 같은 기준 영상이면 다시 계산하지 않는다."""
    import hashlib

    key = (hashlib.sha1(np.ascontiguousarray(ref_al).tobytes()).hexdigest(), ref_al.shape, k)
    if key not in _REF_CACHE:
        if ref_al.ndim == 3:
            out = np.stack([ndimage.median_filter(ref_al[..., i], size=k) for i in range(ref_al.shape[2])], axis=2)
        else:
            out = ndimage.median_filter(ref_al, size=k)
        if len(_REF_CACHE) >= 8:
            _REF_CACHE.pop(next(iter(_REF_CACHE)))
        _REF_CACHE[key] = out
    return _REF_CACHE[key]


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


def anchored_clips(copper: np.ndarray, geometry: HolderGeometry, clip_prior: dict,
                   anchor_frac: float = 0.18, pad_px: float = 10.0) -> np.ndarray:
    """클립 예상 자리에 뿌리를 둔 세로 띠 안의 구리색 픽셀만 클립으로 남긴다.

    현장 배치: 위 시료(T) 왼쪽 끝을 누르는 클립은 칸 아래쪽(B 쪽 반)의 왼쪽 가장자리에서,
    아래 시료(B) 오른쪽 끝을 누르는 클립은 칸 위쪽 반의 오른쪽 가장자리에서 세로로 뻗어 온다.
    그 '뿌리' 영역(칸 폭의 anchor_frac, 시료가 없는 홀더 면)에서 구리색 픽셀을 찾고, 그 가로 범위
    (홀더 세로 방향 기준) ± pad_px 의 세로 띠를 칸 안에서 클립으로 본다. 띠 밖의 구리색(금색 막 등)은
    클립이 아니다.
    """
    out = np.zeros_like(copper)
    shape = copper.shape
    for label in geometry.labels:
        u0, v0, u1, v1 = geometry.cell_uv(label)
        vm = (v0 + v1) / 2
        cell = polygon_mask(shape, geometry.cell_polygon(label))
        for sub, side in clip_prior.items():
            va, vb = (vm, v1) if sub == "T" else (v0, vm)
            w = anchor_frac * (u1 - u0)
            ua, ub = (u0, u0 + w) if side == "left" else (u1 - w, u1)
            root = copper & polygon_mask(shape, geometry.polygon(ua, va, ub, vb))
            if root.sum() < 10:
                continue
            ys, xs = np.nonzero(root)
            # 홀더 세로 방향(칸 가운데 u 에서 v0→v1)에 수직인 좌표로 띠 폭을 잰다
            uc = (ua + ub) / 2
            pa, pb = np.array(geometry.to_px(uc, v0)), np.array(geometry.to_px(uc, v1))
            t = (pb - pa) / np.linalg.norm(pb - pa)
            nrm = np.array([-t[1], t[0]])
            q = (xs - pa[0]) * nrm[0] + (ys - pa[1]) * nrm[1]
            lo, hi = np.percentile(q, 1) - pad_px, np.percentile(q, 99) + pad_px
            cy, cx = np.nonzero(cell)
            qc = (cx - pa[0]) * nrm[0] + (cy - pa[1]) * nrm[1]
            inband = (qc >= lo) & (qc <= hi)
            strip = np.zeros_like(copper)
            strip[cy[inband], cx[inband]] = True
            out |= copper & strip
    return out


# ---------------------------------------------------------------- 형태 검사
def min_area_rect(mask: np.ndarray) -> tuple[float, float, float]:
    """(긴 변 px, 짧은 변 px, 각도 deg) — 볼록 껍질 회전 캘리퍼스."""
    return _min_area_rect(mask)[:3]


def convex_hull_mask(mask: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull

    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return mask.copy()
    pts = np.column_stack([xs, ys]).astype(float)
    try:
        h = ConvexHull(pts)
    except Exception:
        return mask.copy()
    return polygon_mask(mask.shape, pts[h.vertices]) | mask


def min_rect_mask(mask: np.ndarray) -> np.ndarray:
    """최소 외접 회전 직사각형 내부."""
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
    best = (math.inf, 0.0, 0.0, 0.0, None)
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        ang = math.atan2(e[1], e[0])
        c, s = math.cos(ang), math.sin(ang)
        rot = hull @ np.array([[c, -s], [s, c]])
        w = np.ptp(rot[:, 0])
        h = np.ptp(rot[:, 1])
        if w * h < best[0]:
            r0, r1 = rot[:, 0].min(), rot[:, 0].max()
            q0, q1 = rot[:, 1].min(), rot[:, 1].max()
            box = np.array([[r0, q0], [r1, q0], [r1, q1], [r0, q1]]) @ np.array([[c, s], [-s, c]])
            best = (w * h, max(w, h), min(w, h), math.degrees(ang), box)
    rect_m = polygon_mask(mask.shape, best[4] - 0.5)
    return best[1], best[2], best[3], rect_m | mask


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
    notes: list[str] = field(default_factory=list)   # 정보용 (확인 요청 아님)
    rect_fit: object = None                           # rectfit.RectFit (보조 검출을 시도한 경우)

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
    ref_median_um: float = 800.0         # 기준 영상에서 지울 각인·잔무늬 크기(십자선 폭의 2배 정도)
    ncc_window: int = 7
    ncc_min: float = 0.4                 # 배경 씨앗: 기준 영상과 국소 무늬 상관이 이 이상
    gap_trim_px: int = 3                 # 가장자리에서 간격 판정을 하는 깊이
    clip_detect: bool = True             # 구리색 클립 자동 제외 (컬러 영상일 때)
    clip_hue_deg: tuple = (5.0, 45.0)
    clip_min_sat: float = 0.3
    clip_keepout_um: float = 300.0       # 클립에서 측정 가능 면까지 띄울 거리
    clip_prior: dict | None = None       # 현장: {"T": "left", "B": "right"} (config/default.yaml)
    clip_anchor_frac: float = 0.18       # 클립 뿌리(시료 없는 홀더 면) 폭 / 칸 폭
    clip_strip_pad_um: float = 600.0     # 클립 띠 폭 여유(끝의 넓은 누름판, 기울기)
    clip_zone_um: float = 2500.0         # 클립 예상 끝에서 측정 금지 길이 (클립 검출과 별개로 항상 적용)
    pair_line_split: bool = True         # 같은 칸 위/아래 시료를 직선 간격으로 나눔
    pair_max_offset_um: float = 1500.0   # 칸 중간선에서 간격 직선을 찾는 범위
    pair_min_evidence: float = 1.5       # 위/아래 경계 증거(간격 대비·색 단차 / 잡음 σ) 최소값
    rect_assist: bool = True             # 확인 필요/점 없음 시료에 직사각형 테두리 보조 검출
    rect_search_um: float = 1500.0       # 예상 위치에서 각 변을 찾을 범위
    rect_angle_deg: float = 3.0
    rect_size_tol: float = 0.12          # 사전 크기(같은 로딩 정상 시료 중앙값) 허용 편차
    rect_min_continuity: float = 0.5     # 검출 변으로 볼 최소 연속성
    rect_null_margin: float = 0.15       # 귀무(홀더만) 연속성 99% 분위수보다 이만큼 높아야 검출 변
    rect_unc_floor_px: float = 3.0       # 검출 변 위치 오차 최소값 (가상 시험: 오차 90% 분위 3.1 px)
    pair_located_px: float = 8.0         # 경계 불확실 폭이 이 이하면 위치를 안다고 본다(이웃 띠만 적용)
    fg_smooth_px: float = 2.0            # 전경 판정용 부호 차분 평활(가우스 σ, px)
    engrave_min_diff: float = 20.0       # 기준 영상에서 각인·구멍으로 볼 (원본-중앙값) 밝기 차
    touch_keepout_um: float = 500.0      # 간격 미검출 시 이웃 쪽 금지 띠 폭
    min_area_ratio: float = 0.6          # 같은 로딩 시료 면적 중앙값 대비 이보다 작으면 플래그
    min_contrast: float = 10.0           # 그레이 레벨. 홀더와 이보다 비슷한 시료는 구분 못 함 → 플래그

    @classmethod
    def from_config(cls, cfg: dict, um_per_px: float) -> "SegmentConfig":
        cfg = dict(cfg)
        if "clip_hue_deg" in cfg:
            cfg["clip_hue_deg"] = tuple(cfg["clip_hue_deg"])
        if "clip_prior" in cfg and cfg["clip_prior"] is not None:
            cfg["clip_prior"] = dict(cfg["clip_prior"])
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


def split_pair_by_line(union: np.ndarray, score: np.ndarray, p0, p1, max_offset_px: float,
                       max_angle_deg: float = 4.0, color: np.ndarray | None = None,
                       sigma: float = 1.0, valid: np.ndarray | None = None,
                       min_evidence: float = 1.5) -> tuple[np.ndarray, float, float, float, dict]:
    """한 칸의 위/아래 시료 합집합을 가장 그럴듯한 경계 직선으로 나눈다.

    칸 중간선(p0→p1) 주변 ±max_offset_px, ±max_angle_deg 범위의 직선마다 두 가지 증거를 잰다.
      - 간격: 선 위 차분이 양옆보다 낮다(홀더가 비침).
      - 색 단차: 선 위쪽 띠와 아래쪽 띠의 평균 색이 다르다. 같은 웨이퍼의 C/E 조각도 막 두께가
        조금 달라 색이 다르므로, 간격 없이 맞닿아도 경계가 보인다.
    증거 = max(간격 대비, 색 단차) / 잡음 σ (픽셀당 대비). 가장 큰 직선을 고르고,
    증거가 min_evidence 미만이거나 비슷한 다른 후보가 있으면 경계 위치를 모르는 것으로 보고
    불확실 폭을 탐색 범위 전체로 돌려준다(호출 측이 그 띠를 측정 면에서 뺀다).
    반환: (위쪽 마스크, 간격 대비(선/시료 차분), 증거, 불확실 반폭 px, 직선 {c, a, off})
    """
    if union.sum() < 50:
        return union.copy(), 1.0, 0.0, max_offset_px, {}
    med = float(np.median(score[union])) + 1e-6
    hull = convex_hull_mask(union)
    if valid is not None:
        hull &= valid
    ys, xs = np.nonzero(hull)
    vals = score[ys, xs]
    cols = None if color is None else color[ys, xs].astype(float).reshape(len(ys), -1)
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    base = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    c = (p0 + p1) / 2
    bw = 0.5
    side_bins = 6          # 단차를 볼 양쪽 띠 폭 3 px
    best = None
    for da in np.linspace(-max_angle_deg, max_angle_deg, 17):
        a = base + math.radians(da)
        nx, ny = -math.sin(a), math.cos(a)            # 아래쪽(B 쪽)을 향하는 법선
        d = (xs - c[0]) * nx + (ys - c[1]) * ny
        lim = max_offset_px + 2 + side_bins * bw + 2
        sel = np.abs(d) <= lim
        if sel.sum() < 20:
            continue
        bins = np.round((d[sel] + lim) / bw).astype(int)
        nb = int(bins.max()) + 1
        cnt = np.bincount(bins, minlength=nb).astype(float)
        sm = np.bincount(bins, weights=vals[sel], minlength=nb)
        win = np.ones(3)
        cnt_s = np.convolve(cnt, win, "same")
        line = np.where(cnt_s > 0, np.convolve(sm, win, "same") / np.maximum(cnt_s, 1), np.inf)
        offs = np.arange(nb) * bw - lim
        k_side = np.ones(side_bins)
        # 선 양쪽 띠(선에서 1.5 px 떨어진 곳부터 3 px)의 평균
        def band(x, cnt_):
            s_ = np.convolve(x, k_side, "full")[:nb]          # [i-side_bins+1 .. i]
            n_ = np.convolve(cnt_, k_side, "full")[:nb]
            return s_, n_
        sa, na = band(sm, cnt)
        g = 3                                                   # 선 중심에서 띠까지 건너뛸 bin
        def shift(x, k):  # x[i+k]
            out = np.zeros_like(x)
            if k > 0:
                out[:-k] = x[k:]
            elif k < 0:
                out[-k:] = x[:k]
            else:
                out[:] = x
            return out
        above_s, above_n = shift(sa, -g), shift(na, -g)          # bins [i-g-side+1 .. i-g]
        below_s, below_n = shift(sa, g + side_bins - 1), shift(na, g + side_bins - 1)
        ma = np.where(above_n > 0, above_s / np.maximum(above_n, 1), np.nan)
        mb = np.where(below_n > 0, below_s / np.maximum(below_n, 1), np.nan)
        gap_ev = (np.fmin(ma, mb) - line) / sigma
        step_ev = np.zeros(nb)
        if cols is not None:
            diff2 = np.zeros(nb)
            for ch in range(cols.shape[1]):
                smc = np.bincount(bins, weights=cols[sel, ch], minlength=nb)
                scs, _ = band(smc, cnt)
                ca = shift(scs, -g) / np.maximum(above_n, 1)
                cb = shift(scs, g + side_bins - 1) / np.maximum(below_n, 1)
                diff2 = np.maximum(diff2, np.abs(ca - cb))
            step_ev = diff2 / sigma
        ev = np.nan_to_num(np.maximum(gap_ev, step_ev), nan=0.0, neginf=0.0, posinf=0.0)
        need = 0.5 * np.percentile(cnt_s[cnt_s > 0], 75)
        ok = ((np.abs(offs) <= max_offset_px) & (cnt_s >= need) & (above_n >= need * side_bins / 3)
              & (below_n >= need * side_bins / 3))
        if not ok.any():
            continue
        evm = np.where(ok, ev, -np.inf)
        i = int(np.argmax(evm))
        # 증거가 최댓값의 60% 이상인 위치들의 퍼짐 = 경계 위치 불확실 폭 (간격이 보이면 양쪽 가장자리 포함)
        strong = ok & (evm >= 0.6 * evm[i])
        spread = float(np.abs(offs[strong] - offs[i]).max()) if strong.any() else 0.0
        cand = (float(evm[i]), a, float(offs[i]), float(line[i]) / med, spread)
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None:
        return union.copy(), 1.0, 0.0, max_offset_px, {}
    evidence, a, off, contrast, spread = best
    unc = min(spread + 2.0, max_offset_px) if evidence >= min_evidence else max_offset_px
    nx, ny = -math.sin(a), math.cos(a)
    yy, xx = np.nonzero(union)
    top = np.zeros_like(union)
    above = (xx - c[0]) * nx + (yy - c[1]) * ny < off
    top[yy[above], xx[above]] = True
    return top, contrast, evidence, unc, {"c": (float(c[0]), float(c[1])), "a": a, "off": off}


def line_band(shape, line: dict, half_width_px: float, bbox=None) -> np.ndarray:
    """split_pair_by_line 이 돌려준 직선 둘레 ±half_width_px 띠 마스크."""
    out = np.zeros(shape, bool)
    if not line:
        return out
    sl = bbox if bbox is not None else (slice(0, shape[0]), slice(0, shape[1]))
    yy, xx = np.mgrid[sl]
    nx, ny = -math.sin(line["a"]), math.cos(line["a"])
    d = (xx - line["c"][0]) * nx + (yy - line["c"][1]) * ny - line["off"]
    out[sl] = np.abs(d) <= half_width_px
    return out


def _end_zone(mask: np.ndarray, side: str, zone_px: float) -> np.ndarray:
    """시료 긴 축 기준 왼쪽/오른쪽 끝에서 zone_px 안의 픽셀 (클립 예상 위치)."""
    ys, xs = np.nonzero(mask)
    out = np.zeros_like(mask)
    if len(xs) < 10 or zone_px <= 0:
        return out
    pts = np.column_stack([xs, ys]).astype(float)
    mu = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mu, full_matrices=False)
    axis = vt[0] if vt[0][0] >= 0 else -vt[0]      # 오른쪽을 향하는 긴 축
    t = (pts - mu) @ axis
    sel = t <= t.min() + zone_px if side == "left" else t >= t.max() - zone_px
    out[ys[sel], xs[sel]] = True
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
        # 홀더의 가는 각인(십자선)·잔무늬를 지운 기준과 비교한다. 시료가 덮은 곳에서 각인이
        # 차분에 비쳐 시료 내부에 가짜 경계가 생기는 것을 막는다. (간격으로 보이는 홀더 면은 그대로 낮음)
        k = max(3, int(round(cfg.ref_median_um / cfg.um_per_px)) | 1)
        ref_cmp = _median_reference(ref_al, k)
        score_med, sigma = difference_score(img, ref_cmp, calib)
        score_raw, _ = difference_score(img, ref_al, calib)
        # 드러난 각인·구멍(무늬가 기준과 일치)은 원본 기준 차분으로 배경 처리,
        # 그 밖(시료가 덮은 곳, 간격)은 각인을 지운 기준 차분을 쓴다
        g_ref0 = ref_al.mean(axis=2) if ref_al.ndim == 3 else ref_al
        ncc0 = local_ncc(gray, g_ref0, cfg.ncc_window)
        score = np.where(ncc0 > cfg.ncc_min, np.minimum(score_raw, score_med), score_med)
        # 전경(씨앗) 판정: 채널별 '부호 있는' 차분을 먼저 평활하고 크기를 잰다. |차분|을 평활하면 잡음의
        # 양의 편향이 남아 홀더와 밝기가 비슷한 시료(맨 Si, 회색 막)를 놓친다.
        # 각인·구멍(원본 기준과 각인을 지운 기준이 크게 다른 곳)만 각인을 지운 기준과 비교한다.
        g_med = ref_cmp.mean(axis=2) if ref_cmp.ndim == 3 else ref_cmp
        engr = ndimage.binary_dilation(np.abs(g_ref0.astype(float) - g_med) > cfg.engrave_min_diff, iterations=1)
        fg_score, fg_sigma_s = smoothed_difference(img, ref_al, ref_cmp, (ncc0 > cfg.ncc_min) | ~engr, calib,
                                                   cfg.fg_smooth_px)
        info["fg_noise_sigma"] = round(fg_sigma_s, 2)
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
        fg = fg_score > max(cfg.fg_sigma * fg_sigma_s, cfg.min_contrast)
        ncc = ncc0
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
    # 배경 씨앗(watershed 용)은 넓은 홀더 영역에만 둔다. 간격처럼 가는 띠의 배경 씨앗은 시료 경계 바로
    # 옆에 놓여 경사 장벽 없이 시료 안으로 번질 수 있다. (간격 픽셀은 이후 _trim_gap 에서 떼어낸다)
    bg_seed = ndimage.binary_erosion(bg_sure, iterations=3)
    bg_sure = ndimage.binary_erosion(bg_sure, iterations=1)

    # 구리색 클립: 빈 홀더와 달라 전경으로 잡히므로 별도 영역으로 떼어낸다
    clip = np.zeros(shape, bool)
    if cfg.clip_detect and img.ndim == 3:
        copper = copper_mask(img, cfg.clip_hue_deg, cfg.clip_min_sat)
        if cfg.clip_prior:
            # 막 간섭색(금색·갈색 SiO2/Si3N4)도 구리색일 수 있다: 클립 예상 자리에서 시작하는 띠만 클립
            copper = anchored_clips(copper, geometry, cfg.clip_prior, cfg.clip_anchor_frac,
                                    cfg.clip_strip_pad_um / cfg.um_per_px)
        clip = ndimage.binary_dilation(copper, iterations=1)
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
    markers[(bg_seed | ~holder_mask) & (markers == 0)] = bg_label
    markers[clip] = clip_label
    # 기록상 빈 서브슬롯은 배경으로
    for label in geometry.labels:
        for sub in ("T", "B"):
            sid = f"{label}-{sub}"
            if sid not in samples:
                empty = ndimage.binary_erosion(polygon_mask(shape, geometry.subslot_polygon(sid)), iterations=3)
                markers[empty & ~fg] = bg_label

    grad = _gradient(score, gray)
    ws = ndimage.watershed_ift(grad, markers)
    leaked = (ws == clip_label) & ~clip
    if leaked.any():
        # 클립 표지가 클립 밖(시료 끝의 대비 낮은 부분 등)으로 번진 픽셀은 클립 표지 없이 다시 나눈다
        m2 = markers.copy()
        m2[m2 == clip_label] = 0
        ws[leaked] = ndimage.watershed_ift(grad, m2)[leaked]
    info["missing"] = missing

    # 같은 칸 위/아래 쌍은 직선 간격으로 다시 나눈다 (클립이 가로질러도, 경계가 구불구불해도)
    pair_gap: dict[str, float] = {}
    pair_line: dict[str, tuple] = {}
    sigma_n = float(info.get("noise_sigma", 1.0) or 1.0)
    if cfg.pair_line_split:
        for label in geometry.labels:
            t_id, b_id = f"{label}-T", f"{label}-B"
            if t_id not in samples or b_id not in samples or t_id in missing or b_id in missing:
                continue
            kt, kb = ids.index(t_id) + 1, ids.index(b_id) + 1
            union = (ws == kt) | (ws == kb)
            u0, v0, u1, v1 = geometry.cell_uv(label)
            vm = (v0 + v1) / 2
            p0, p1 = geometry.to_px(u0, vm), geometry.to_px(u1, vm)
            off_px = cfg.pair_max_offset_um / cfg.um_per_px
            top, contrast, ev, unc, line = split_pair_by_line(
                union, score, p0, p1, off_px, color=img if img.ndim == 3 else gray, sigma=sigma_n,
                valid=~clip, min_evidence=cfg.pair_min_evidence)
            ws[union & top] = kt
            ws[union & ~top] = kb
            pair_gap[label] = contrast
            pair_line[label] = (line, unc, ev)
        info["pair_gap_contrast"] = {k: round(v, 2) for k, v in pair_gap.items()}
        info["pair_boundary"] = {k: {"evidence": round(v[2], 2), "uncertainty_px": round(v[1], 1)}
                                 for k, v in pair_line.items()}
        info["_pair_lines"] = pair_line          # 내부용: (직선, 불확실 반폭 px, 증거)

    regions = []
    px_mm = cfg.um_per_px / 1000
    labels_by_id = {sid: k for k, sid in enumerate(ids, start=1)}

    # 1단계: 시료마다 간격 픽셀을 떼어낸 영역
    trimmed: dict[str, np.ndarray] = {}
    for sid in ids:
        m = ws == labels_by_id[sid]
        if sid in missing or not m.any():
            continue
        # 간격 사이로 보이는 홀더 픽셀 제거: 시료마다 자기 대비의 절반 미만이면 홀더로 본다
        m = _trim_gap(m, score, bg_sure, cfg.gap_trim_px)
        m = ndimage.binary_fill_holes(m)
        lab, n = ndimage.label(m)
        if n > 1:
            # 클립이 시료를 가로지르면 여러 조각이 된다: 가장 큰 조각의 10% 이상인 조각은 모두 남긴다
            sizes = np.asarray(ndimage.sum(m, lab, range(1, n + 1)))
            keep = np.nonzero(sizes >= 0.1 * sizes.max())[0] + 1
            m = np.isin(lab, keep)
        if m.any():
            trimmed[sid] = m

    # 2단계: 모양·이웃 검사와 측정 가능 면
    for sid in ids:
        k = labels_by_id[sid]
        flags = []
        if sid not in trimmed:
            m = ws == k
            regions.append(SampleRegion(sid, samples[sid], m, np.zeros_like(m), 0.0, (0.0, 0.0), 0.0, 0, None,
                                        ["시료를 찾지 못함 (로딩 기록·이미지 확인)"]))
            continue
        m = trimmed[sid]
        # 클립이 시료 일부(모서리 포함)를 덮어도 모양 판정이 나빠지지 않도록,
        # 보이는 부분의 최소 외접 직사각형 안에 있는 클립은 시료로 본다
        L, S, _, rect_m = _min_area_rect(m)
        covered = clip & rect_m
        full = m | covered
        rect = full.sum() / max(L * S, 1)
        label, _, sub = sid.partition("-")

        # 이웃 시료(같은 칸 위/아래 + 옆 칸 시료 모두)와 배경 없이 맞닿은 길이
        pad = int(round(max(cfg.touch_keepout_um, cfg.clip_keepout_um) / cfg.um_per_px)) + cfg.edge_margin_px + 4
        bb = ndimage.find_objects(m.astype(np.uint8))[0]
        bb = tuple(slice(max(a.start - pad, 0), a.stop + pad) for a in bb)
        mb = m[bb]
        touching, gap, touch_with = 0, None, None
        others_b = np.zeros_like(mb)
        for oid, om in trimmed.items():
            if oid == sid:
                continue
            ob = om[bb]
            if not ob.any():
                continue
            others_b |= ob
            t = int((mb & ndimage.binary_dilation(ob)).sum())
            if t > touching:
                touching, touch_with = t, oid
        if others_b.any():
            d = ndimage.distance_transform_edt(~others_b)
            border = mb & ~ndimage.binary_erosion(mb)
            gap = float(d[border].min()) - 1 if border.any() else None
        is_touching = S > 0 and touching / S > cfg.max_touching_fraction
        partner = f"{label}-{'B' if sub == 'T' else 'T'}"
        pair_info = pair_line.get(label)
        # 같은 칸 짝과 맞닿음: 경계는 직선 분리로 정했고, 위치를 모르면 불확실 띠를 측정 면에서 뺀다.
        # 측정원이 들어가지 못하면 그때 확인 요청(여유 부족)이 된다.
        touch_partner = is_touching and touch_with == partner and pair_info is not None
        notes = []

        # 다른 칸으로 새어 나갔는지
        own_cell = polygon_mask(shape, geometry.cell_polygon(label))
        leak = 1 - (full & own_cell).sum() / full.sum()

        size_mm = (L * px_mm, S * px_mm)
        if not (cfg.min_size_mm <= size_mm[1] and size_mm[0] <= cfg.max_size_mm):
            flags.append(f"크기 범위 밖 {size_mm[0]:.1f}x{size_mm[1]:.1f} mm")
        if rect < cfg.min_rectangularity:
            flags.append(f"직사각형도 낮음 {rect:.2f} (이웃과 붙었거나 일부만 검출)")
        if is_touching and not touch_partner:
            flags.append(f"이웃 시료({touch_with})와 간격 미검출 {touching}px (경계는 추정값)")
        elif touch_partner:
            notes.append(f"짝 시료({partner})와 간격 없이 맞닿음 — 경계 증거 {pair_info[2]:.1f}")
        if leak > 0.05:
            flags.append(f"다른 칸으로 {leak:.0%} 넘침")

        usable = ndimage.binary_erosion(m, iterations=cfg.edge_margin_px)
        side = cfg.clip_prior.get(sub) if cfg.clip_prior else None
        if side:
            zone = _end_zone(full, side, cfg.clip_zone_um / cfg.um_per_px)
            usable &= ~zone
            if cfg.clip_detect and img.ndim == 3 and not (clip & ndimage.binary_dilation(zone, iterations=3)).any():
                flags.append(f"예상 위치({'왼쪽' if side == 'left' else '오른쪽'} 끝)에 클립이 보이지 않음")
        # 모든 이웃 시료(watershed 원 영역)에서 최소 띠. 간격 미검출이면 더 넓게.
        neighbors_b = (ws[bb] >= 1) & (ws[bb] <= len(ids)) & (ws[bb] != k)
        band = cfg.edge_margin_px + 2
        if is_touching:
            band = max(band, int(round(cfg.touch_keepout_um / cfg.um_per_px)))
        ub = usable[bb]
        if neighbors_b.any():
            ub &= ndimage.distance_transform_edt(~neighbors_b) > band
        clip_band = int(round(cfg.clip_keepout_um / cfg.um_per_px))
        if clip[bb].any():
            ub &= ndimage.distance_transform_edt(~clip[bb]) > clip_band
        if pair_info is not None and pair_info[1] > cfg.pair_located_px:
            half = pair_info[1] + cfg.edge_margin_px + int(round(cfg.touch_keepout_um / cfg.um_per_px))
            ub &= ~line_band(shape, pair_info[0], half, bb)[bb]
            notes.append(f"위/아래 경계 위치 불확실 ±{pair_info[1] * cfg.um_per_px:.0f} µm — 그 띠를 측정 면에서 뺌")
        usable[bb] = ub
        for e in (exclusions or {}).get(sid, []):
            x0, y0, x1, y1 = e
            usable[y0:y1, x0:x1] = False
        regions.append(SampleRegion(sid, samples[sid], m, usable, float(full.sum() * px_mm ** 2),
                                    size_mm, float(rect), touching, gap, flags,
                                    clip_px=int(covered.sum()), notes=notes))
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
    if cfg.rect_assist and info["method"] == "reference-difference" and any(r.flags for r in regions):
        _rect_assist(regions, img, ref_al, calib, bg_sure, holder_mask, clip, geometry, cfg, info, exclusions)
    return regions, info


# 보조 검출이 직사각형으로 다시 검증하는 경고들. 이 밖의 경고는 승인되어도 지우지 않는다.
_RECT_RESOLVES = ("직사각형도 낮음", "면적이 다른 시료보다 작음", "크기 범위 밖", "시료를 찾지 못함",
                  "이웃 시료(", "다른 칸으로", "예상 위치(")


def _rect_resolvable(flag: str) -> bool:
    return flag.startswith(_RECT_RESOLVES)


def _pair_gap(ft, fb) -> float:
    """위 시료(T) 아래 변과 아래 시료(B) 위 변 사이 거리(px), B 좌표계의 v 축(영상 아래쪽이 +) 기준.
    +: 두 변 사이가 떨어져 있음, 0: 정확히 맞닿음, -: T 가 B 안으로 겹침.
    B 좌표계에서 top < bottom 이므로 B 위 변 좌표에서 T 아래 변 투영값을 뺀다."""
    pt = np.mean(ft.side_segments()["bottom"], axis=0)
    vb = np.array([-math.sin(fb.angle), math.cos(fb.angle)])
    return float(fb.edges["top"] - (pt - np.array(fb.center)) @ vb)


def _pair_crosscheck(cand: dict, labels, max_gap_px: float):
    """같은 칸 위·아래가 둘 다 복구된 경우의 대조.
    반환: (agreed — 맞닿은 두 변이 모두 검출이고 위치가 서로 맞는 슬롯, rejected — {slot: 겹친 px})
    - 두 직사각형이 작은 쪽 면적의 3% 넘게 겹치면 둘 다 불승인.
    - 두 변의 간격이 -tol(위치 오차 합 + 2 px 만큼의 겹침) 이상, max_gap_px 이하일 때만 일치로 본다.
      겹침 면적이 3% 미만이어도 겹친 깊이가 tol 을 넘으면 일치가 아니므로 불확실 띠는 유지된다."""
    agreed: set[str] = set()
    rejected: dict[str, int] = {}
    for label in labels:
        t, bt = f"{label}-T", f"{label}-B"
        if t not in cand or bt not in cand:
            continue
        (ft, rt), (fb, rb) = cand[t], cand[bt]
        ov = int((rt & rb).sum())
        if ov > 0.03 * min(rt.sum(), rb.sum()):
            rejected[t] = rejected[bt] = ov
            continue
        if ft.status["bottom"] == "detected" and fb.status["top"] == "detected":
            gap = _pair_gap(ft, fb)
            tol = ft.unc["bottom"] + fb.unc["top"] + 2
            if -tol <= gap <= max_gap_px:
                agreed |= {t, bt}
    return agreed, rejected


def _rect_assist(regions, img, ref_al, calib, bg_sure, holder_mask, clip, geometry, cfg, info, exclusions):
    """확인 필요/점 없음 시료만 직사각형 테두리로 다시 찾는다 (apm_point/rectfit.py).

    1단계: 모든 후보를 복구 전 상태만 보고 맞춘다(처리 순서와 무관).
    2단계: 같은 칸 위·아래가 둘 다 복구되면 최종 직사각형끼리 겹침·경계 일치를 대조한다.
    3단계: 최종 마스크(복구된 것은 직사각형, 나머지는 원래 영역)로 이웃 띠, 클립 띠, C/E 불확실 띠를 적용한다.
    """
    from . import rectfit

    shape = img.shape[:2]
    pri = rectfit.priors_from_regions(regions, geometry)
    if pri is None:
        info["rect_assist"] = "정상 시료가 3개 미만이라 사전 크기를 정할 수 없음"
        return
    a = img.astype(float)
    b = ref_al.astype(float)
    if a.ndim == 2:
        a, b = a[..., None], b[..., None]
    sel = calib if calib.sum() > 500 else np.ones(shape, bool)
    ratio = _exposure_ratio(a, b, sel)
    d = a - b * ratio
    sig = 1.4826 * np.median(np.abs(d[sel] - np.median(d[sel], axis=0)), axis=0)
    d = d / np.maximum(sig, 0.5)
    holder_vis = bg_sure & holder_mask
    rng = np.random.default_rng(0)
    null_q, null_n = rectfit._null_continuity(d, holder_vis, 0.8 * pri["L"], rng, frame=calib)
    info["rect_assist"] = {"null_q99": round(null_q, 3), "null_n": null_n,
                           "prior_mm": (round(pri["L"] * cfg.um_per_px / 1000, 2), round(pri["S"] * cfg.um_per_px / 1000, 2))}
    by_id = {r.slot_id: r for r in regions}
    good = {r.slot_id: r.mask for r in regions if not r.flags and r.mask.any()}
    pre = {r.slot_id: r.mask for r in regions if r.mask.any()}
    pair_lines = info.get("_pair_lines", {})
    color = img.ndim == 3
    px_mm = cfg.um_per_px / 1000

    # 1단계: 후보 맞춤 (복구 전 상태만 사용 → 순서 무관)
    cand: dict[str, tuple] = {}
    for r in sorted((r for r in regions if r.flags), key=lambda r: r.slot_id):
        ctr = rectfit.expected_center(geometry, r.slot_id, pri)
        if ctr is None:
            r.notes.append("직사각형 보조 검출 생략: 같은 종류(위/아래) 정상 시료가 없어 예상 위치를 정할 수 없음")
            continue
        label, _, sub = r.slot_id.partition("-")
        partner = f"{label}-{'B' if sub == 'T' else 'T'}"
        occl = clip.copy()
        for sid, m in pre.items():
            if sid != r.slot_id and (sid in good or sid == partner):
                occl |= m
        fit = rectfit.fit_rectangle(d, occl, holder_vis, {"center": ctr, "angle": pri["angle"], "L": pri["L"],
                                                           "S": pri["S"]}, cfg.um_per_px, cfg.rect_search_um,
                                    cfg.rect_angle_deg, cfg.rect_size_tol, null_q, cfg.rect_min_continuity,
                                    cfg.rect_null_margin, cfg.rect_unc_floor_px)
        r.rect_fit = fit
        if fit.accepted:
            reason = _rect_consistency(fit, r, shape, geometry, label, sub, bg_sure, clip, good, cfg, color)
            if reason:
                fit.accepted, fit.reason = False, reason
        if not fit.accepted:
            r.notes.append(f"직사각형 보조 검출 불승인: {fit.reason}")
            continue
        rect = polygon_mask(shape, np.array(fit.corners())) & polygon_mask(shape, geometry.cell_polygon(label))
        cand[r.slot_id] = (fit, rect)

    # 2단계: 같은 칸 위·아래가 둘 다 복구되면 최종 직사각형끼리 대조
    agreed, rejected = _pair_crosscheck(cand, geometry.labels, cfg.pair_max_offset_um / cfg.um_per_px)
    for sid, ov in rejected.items():
        by_id[sid].rect_fit.accepted = False
        by_id[sid].rect_fit.reason = f"복구된 위·아래 직사각형이 {ov}px 겹침"
        by_id[sid].notes.append(f"직사각형 보조 검출 불승인: 위·아래 직사각형이 {ov}px 겹침")
        cand.pop(sid)

    # 3단계: 최종 마스크로 측정 가능 면
    final = dict(pre)
    for sid, (fit, rect) in cand.items():
        final[sid] = rect & ~clip
    for sid, (fit, rect) in cand.items():
        r = by_id[sid]
        label, _, sub = sid.partition("-")
        partner = f"{label}-{'B' if sub == 'T' else 'T'}"
        mask = final[sid]
        if partner in final:
            mask = mask & ~final[partner]          # 남은 미세 겹침은 양쪽에서 뺀다
        shrink = {k: fit.unc[k] + cfg.edge_margin_px for k in fit.unc}
        usable = polygon_mask(shape, np.array(fit.corners(shrink))).copy()
        side = cfg.clip_prior.get(sub) if cfg.clip_prior else None
        if side:
            usable &= ~_rect_end_zone(fit, shape, side, cfg.clip_zone_um / cfg.um_per_px)
        if clip.any():
            usable &= ndimage.distance_transform_edt(~clip) > cfg.clip_keepout_um / cfg.um_per_px
        others = np.zeros(shape, bool)
        for osid, m in final.items():
            if osid != sid:
                others |= m
        if others.any():
            usable &= ndimage.distance_transform_edt(~others) > cfg.edge_margin_px + 2
        # C/E 경계 불확실 띠: 맞닿은 쪽 변을 새로 검출했고(위·아래 모두 복구면 서로 일치) 그때만 좁힌다
        facing = "bottom" if sub == "T" else "top"
        pl = pair_lines.get(label)
        if pl is not None and pl[1] > cfg.pair_located_px:
            narrowed = fit.status[facing] == "detected" and (partner not in cand or sid in agreed)
            if narrowed:
                r.notes.append(f"위/아래 경계: 보조 검출로 {facing} 변을 검출해 불확실 띠를 ±{fit.unc[facing] * cfg.um_per_px:.0f} µm 로 좁힘")
            else:
                half = pl[1] + cfg.edge_margin_px + int(round(cfg.touch_keepout_um / cfg.um_per_px))
                usable &= ~line_band(shape, pl[0], half)
                r.notes.append(f"위/아래 경계 불확실 ±{pl[1] * cfg.um_per_px:.0f} µm 띠를 보조 검출 후에도 유지")
        for e in (exclusions or {}).get(sid, []):
            x0, y0, x1, y1 = e
            usable[y0:y1, x0:x1] = False
        old = [f for f in r.flags]
        kept = [f for f in old if not _rect_resolvable(f)]
        r.mask = mask
        r.usable = usable & mask
        r.area_mm2 = float(rect.sum() * px_mm ** 2)
        r.rect_mm = (float((fit.edges["right"] - fit.edges["left"]) * px_mm),
                     float((fit.edges["bottom"] - fit.edges["top"]) * px_mm))
        r.rectangularity = 1.0
        r.flags = kept
        det = ", ".join(f"{k}:{'검출' if v == 'detected' else '추정'}±{fit.unc[k] * cfg.um_per_px:.0f}µm"
                        for k, v in fit.status.items())
        r.notes.append(f"직사각형 보조 검출로 재판정 ({fit.reason}; {det}) — 해제한 사유: "
                       f"{'; '.join(f for f in old if _rect_resolvable(f))}")


def _rect_end_zone(fit, shape, side, zone_px):
    """맞춘 직사각형의 왼쪽/오른쪽 끝 zone_px (클립 예상 위치)."""
    yy, xx = np.indices(shape)
    u = np.array([math.cos(fit.angle), math.sin(fit.angle)])
    al = (xx - fit.center[0]) * u[0] + (yy - fit.center[1]) * u[1]
    if side == "left":
        return al <= fit.edges["left"] + zone_px
    return al >= fit.edges["right"] - zone_px


def _rect_consistency(fit, r, shape, geometry, label, sub, bg_sure, clip, good, cfg, color: bool = True) -> str:
    """맞춘 직사각형이 영상의 다른 증거와 어긋나면 사유를 돌려준다(빈 문자열이면 통과)."""
    rect = polygon_mask(shape, np.array(fit.corners()))
    n = max(int(rect.sum()), 1)
    cell = polygon_mask(shape, geometry.cell_polygon(label))
    if (rect & ~cell).sum() / n > 0.03:
        return "직사각형이 칸 밖으로 나감"
    inner = polygon_mask(shape, np.array(fit.corners({k: fit.unc[k] + 2 for k in fit.unc})))
    if inner.any() and (inner & bg_sure).sum() / inner.sum() > 0.03:
        return f"직사각형 안에 홀더 무늬가 보임 {(inner & bg_sure).sum() / inner.sum():.0%}"
    for sid, m in good.items():
        if (rect & m).sum() / n > 0.03:
            return f"직사각형이 정상 시료 {sid} 와 겹침"
    if r.mask.any():
        dil = ndimage.binary_dilation(rect, iterations=3)
        inside = (r.mask & dil).sum() / r.mask.sum()
        if inside < 0.85:
            return f"기존 검출 영역의 {1 - inside:.0%} 가 직사각형 밖"
    side = cfg.clip_prior.get(sub) if cfg.clip_prior else None
    # 클립이 필수인 배치(clip_prior)이고 클립을 색으로 찾을 수 있는 영상이면, 화면 전체에 클립이 0건이어도
    # 반드시 검사한다(0건이면 실패). 0건일 때 검사를 건너뛰면 '클립이 보이지 않음' 경고가 지워질 수 있다.
    if side and cfg.clip_detect and color:
        zone = _rect_end_zone(fit, shape, side, cfg.clip_zone_um / cfg.um_per_px) & ndimage.binary_dilation(rect, iterations=4)
        if not (zone & clip).any():
            return "직사각형의 클립 예상 끝에 클립이 없음"
    return ""
