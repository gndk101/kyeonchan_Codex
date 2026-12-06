"""Platter View 이미지에서 시료별 측정점 후보 선택.

방법
1. 슬롯 ROI 안에서 Otsu 임계값으로 시료 영역을 분리하고 가장 큰 연결 영역을 시료로 본다.
   (시료가 배경보다 밝은지/어두운지는 `sample_brighter` 로 지정)
2. 클립·테이프 등 제외 영역을 지운다.
3. 시료 경계·제외 영역까지의 유클리드 거리 변환을 구한다.
4. 필요한 여유 반경 = max(X-ray spot 반경, 에칭 래스터의 외접원 반경) + 안전 여유.
   이 거리 이상인 픽셀만 후보이며, 가장 안쪽(거리 최대) 점을 고른다.
   여러 점이 필요하면 이미 고른 점끼리 최소 간격을 두고 다음 점을 고른다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .holder import Slot


@dataclass(frozen=True)
class Clearance:
    spot_um: float        # X-ray spot 지름
    etch_raster_um: float  # 에칭 래스터 한 변 (정사각형 가정)
    safety_um: float = 0.0

    def required_radius_um(self) -> float:
        etch_r = self.etch_raster_um * math.sqrt(2) / 2  # 정사각형 외접원 (보수적)
        return max(self.spot_um / 2, etch_r) + self.safety_um


@dataclass(frozen=True)
class Candidate:
    slot_id: str
    name: str
    px: tuple[float, float]
    clearance_um: float
    required_um: float
    seg_flags: tuple[str, ...] = ()   # 시료 분리 단계에서 나온 확인 요청

    @property
    def ok(self) -> bool:
        return self.clearance_um >= self.required_um

    @property
    def needs_review(self) -> bool:
        return not self.ok or bool(self.seg_flags)


def otsu_threshold(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m = np.cumsum(hist * centers)
    mu0 = np.divide(m, w0, out=np.zeros_like(m, dtype=float), where=w0 > 0)
    mu1 = np.divide(m[-1] - m, w1, out=np.zeros_like(m, dtype=float), where=w1 > 0)
    between = w0 * w1 * (mu0 - mu1) ** 2
    return float(centers[int(np.argmax(between))])


def sample_mask(gray: np.ndarray, slot: Slot, sample_brighter: bool = True) -> np.ndarray:
    """전체 이미지 크기의 bool 마스크(시료 유효 면 = True)."""
    x0, y0, x1, y1 = slot.roi
    roi = gray[y0:y1, x0:x1].astype(float)
    t = otsu_threshold(roi)
    m = roi > t if sample_brighter else roi < t
    m = ndimage.binary_opening(m, iterations=2)
    labels, n = ndimage.label(m)
    if n == 0:
        raise ValueError(f"슬롯 {slot.slot_id}: 시료 영역을 찾지 못함")
    sizes = ndimage.sum(m, labels, range(1, n + 1))
    m = labels == (int(np.argmax(sizes)) + 1)
    m = ndimage.binary_fill_holes(m)
    full = np.zeros(gray.shape, dtype=bool)
    full[y0:y1, x0:x1] = m
    for ex0, ey0, ex1, ey1 in slot.exclusions:
        full[ey0:ey1, ex0:ex1] = False
    return full


def pick_points(mask: np.ndarray, um_per_px: float, clearance: Clearance,
                n_points: int, min_separation_um: float) -> list[tuple[tuple[float, float], float]]:
    """(픽셀 (x, y), 경계까지 거리 µm) 목록. 여유가 부족해도 가장 좋은 점을 돌려준다(ok 판정은 호출 측)."""
    # 이미지 가장자리도 경계로 취급하도록 패딩
    dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] * um_per_px
    chosen: list[tuple[tuple[float, float], float]] = []
    work = dist.copy()
    yy, xx = np.indices(mask.shape)
    for _ in range(n_points):
        if work.max() <= 0:
            break
        y, x = np.unravel_index(int(np.argmax(work)), work.shape)
        chosen.append(((float(x), float(y)), float(dist[y, x])))
        r_px = min_separation_um / um_per_px
        work[(xx - x) ** 2 + (yy - y) ** 2 < r_px ** 2] = 0
    return chosen


def find_candidates(gray: np.ndarray, slots: list[Slot], um_per_px: float,
                    clearance: Clearance, points_per_sample: int = 1,
                    min_separation_um: float | None = None,
                    sample_brighter: bool = True, naming_cfg: dict | None = None) -> list[Candidate]:
    from .naming import point_names

    req = clearance.required_radius_um()
    sep = min_separation_um if min_separation_um is not None else 2 * req
    out = []
    for slot in slots:
        mask = sample_mask(gray, slot, sample_brighter)
        picks = pick_points(mask, um_per_px, clearance, points_per_sample, sep)
        names = point_names(slot.sample_name, points_per_sample, naming_cfg)
        for name, (px, clr) in zip(names, picks):
            out.append(Candidate(slot.slot_id, name, px, clr, req))
    return out


def candidates_from_regions(regions, um_per_px: float, clearance: Clearance,
                            points_per_sample: int = 1, min_separation_um: float | None = None,
                            naming_cfg: dict | None = None) -> list[Candidate]:
    """segment.segment_samples 결과(시료별 usable 마스크)에서 측정점 후보를 만든다."""
    from .naming import point_names

    req = clearance.required_radius_um()
    sep = min_separation_um if min_separation_um is not None else 2 * req
    out = []
    for r in regions:
        names = point_names(r.name, points_per_sample, naming_cfg)
        if not r.usable.any():
            out.append(Candidate(r.slot_id, names[0], (float("nan"), float("nan")), 0.0, req, tuple(r.flags)))
            continue
        picks = pick_points(r.usable, um_per_px, clearance, points_per_sample, sep)
        for name, (px, clr) in zip(names, picks):
            out.append(Candidate(r.slot_id, name, px, clr, req, tuple(r.flags)))
    return out


def draw_regions_overlay(rgb: np.ndarray, regions, candidates: list[Candidate], um_per_px: float,
                         geometry=None):
    """분리된 시료 윤곽(정상 초록 / 확인 필요 주황), 측정점과 여유 반경, 칸 격자."""
    from PIL import Image, ImageDraw

    img = np.asarray(Image.fromarray(rgb).convert("RGB")).copy()
    for r in regions:
        if not r.mask.any():
            continue
        edge = r.mask & ~ndimage.binary_erosion(r.mask)
        img[edge] = (255, 150, 0) if r.flags else (0, 220, 0)
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    # 직사각형 보조 검출: 검출한 변(청록 실선)과 추정한 변(자홍 점선)을 구분
    for r in regions:
        f = getattr(r, "rect_fit", None)
        if f is None or not f.edges:
            continue
        for side, (p0, p1) in f.side_segments().items():
            st = f.status.get(side)
            if st == "detected":
                d.line([p0, p1], fill=(0, 230, 230), width=2)
            else:
                n = max(int(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 8), 1)
                col = (255, 0, 255) if st == "estimated" else (255, 60, 60)
                for i in range(0, n, 2):
                    a = (p0[0] + (p1[0] - p0[0]) * i / n, p0[1] + (p1[1] - p0[1]) * i / n)
                    b = (p0[0] + (p1[0] - p0[0]) * (i + 1) / n, p0[1] + (p1[1] - p0[1]) * (i + 1) / n)
                    d.line([a, b], fill=col, width=2)
        if not f.accepted:
            c = f.side_segments()["top"][0]
            d.text((c[0] + 2, c[1] - 12), "RECT?", fill=(255, 60, 60))
    if geometry is not None:
        for lab in geometry.labels:
            poly = [tuple(p) for p in geometry.cell_polygon(lab)]
            d.polygon(poly, outline=(80, 160, 255))
            d.text((poly[0][0] + 3, poly[0][1] + 2), lab, fill=(80, 160, 255))
    for c in candidates:
        x, y = c.px
        if not np.isfinite(x):
            continue
        rr = c.required_um / um_per_px
        color = (230, 0, 0) if c.needs_review else (0, 255, 0)
        d.ellipse([x - rr, y - rr, x + rr, y + rr], outline=color, width=2)
        d.line([x - 4, y, x + 4, y], fill=color, width=2)
        d.line([x, y - 4, x, y + 4], fill=color, width=2)
        d.text((x - rr, y + rr + 2), c.slot_id + (" [CHECK]" if c.needs_review else ""), fill=color)
    return pil


def draw_overlay(rgb: np.ndarray, candidates: list[Candidate], um_per_px: float, slots: list[Slot]):
    """후보 점, 필요 여유 반경, 시료명을 그린 PIL 이미지."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(rgb).convert("RGB")
    d = ImageDraw.Draw(img)
    for s in slots:
        d.rectangle(s.roi, outline=(80, 160, 255), width=2)
        for e in s.exclusions:
            d.rectangle(e, outline=(255, 160, 0), width=2)
    for c in candidates:
        x, y = c.px
        r = c.required_um / um_per_px
        color = (0, 200, 0) if c.ok else (230, 0, 0)
        d.ellipse([x - r, y - r, x + r, y + r], outline=color, width=2)
        d.line([x - 4, y, x + 4, y], fill=color, width=2)
        d.line([x, y - 4, x, y + 4], fill=color, width=2)
        d.text((x + r + 3, y - 6), c.name + ("" if c.ok else " [LOW MARGIN]"), fill=color)
    return img
