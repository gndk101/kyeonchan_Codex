"""저대비 시료 보조 검출: 예상 위치 둘레의 좁은 띠에서 직사각형 테두리를 찾는다.

segment.segment_samples 가 '확인 필요'/'점 없음'으로 낸 시료에만 쓴다. 기존 검출·형태 검사를 대체하지 않는다.

원리
- 시료 안쪽 평균색 대신 **각 변을 가로지르는 색 변화가 변을 따라 얼마나 이어지는지**(연속성)를 잰다.
  변을 따라 4 px 마다 '안쪽 띠(1–3 px) 평균 − 바깥쪽 띠 평균'(빈 홀더 기준 차분, 채널별)을 구해
  잡음 대비 z_edge 이상인 구간의 비율이 연속성이다. 홀더 무늬·잡음은 변을 따라 이어지지 않는다.
- 크기·각도·위치는 같은 로딩에서 문제없이 검출된 시료들의 중앙값을 사전 정보로 쓰고,
  컷팅·장착 편차만큼(±search_um, ±angle_deg, ±size_tol) 움직여 본다.
- 바깥 띠가 클립·이웃 시료 위에 있는 구간은 '가려짐'으로 빼고 연속성을 계산한다.
  가려진 변(맞닿은 C/E 경계, 클립 아래)은 맞은편 검출 변 + 사전 크기로 추정하고 그만큼 위치 오차를 키운다.
- 귀무 검정: 같은 영상에서 홀더가 드러난 곳(각인·구멍 포함)에 같은 길이의 선분을 무작위로 놓고 연속성을
  잰다. 검출 변은 그 99% 분위수보다 확실히 높아야 한다. 빈 칸·각인만으로 비슷한 점수가 나오면 승인하지 않는다.
- 승인 시 측정 가능 면 = 각 변을 자기 위치 오차 + 가장자리 여유만큼 안쪽으로 줄인 직사각형(클립 예상 끝,
  클립·이웃 띠 제외). 측정원이 이 안에 들어가지 않으면 후보 단계에서 '여유 부족'으로 확인 요청이 된다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

SIDES = ("top", "bottom", "left", "right")


@dataclass
class RectFit:
    accepted: bool
    reason: str
    center: tuple = (0.0, 0.0)
    angle: float = 0.0
    edges: dict = field(default_factory=dict)        # side -> 위치(중심 기준 좌표, px)
    unc: dict = field(default_factory=dict)          # side -> 위치 오차(px)
    status: dict = field(default_factory=dict)       # side -> detected / estimated
    score: dict = field(default_factory=dict)        # side -> 연속성
    null_q: float = 0.0

    def corners(self, shrink: dict | None = None):
        s = shrink or {}
        u = np.array([math.cos(self.angle), math.sin(self.angle)])
        v = np.array([-math.sin(self.angle), math.cos(self.angle)])
        c = np.array(self.center)
        t, b = self.edges["top"] + s.get("top", 0), self.edges["bottom"] - s.get("bottom", 0)
        l, r = self.edges["left"] + s.get("left", 0), self.edges["right"] - s.get("right", 0)
        return [tuple(c + l * u + t * v), tuple(c + r * u + t * v), tuple(c + r * u + b * v), tuple(c + l * u + b * v)]

    def side_segments(self):
        p = self.corners()
        return {"top": (p[0], p[1]), "right": (p[1], p[2]), "bottom": (p[2], p[3]), "left": (p[3], p[0])}

    def as_dict(self):
        return {"accepted": self.accepted, "reason": self.reason, "status": self.status,
                "continuity": {k: round(v, 2) for k, v in self.score.items()},
                "uncertainty_px": {k: round(v, 1) for k, v in self.unc.items()}, "null_q99": round(self.null_q, 2)}


def _poly_mask(shape, pts):
    from .holder_geometry import polygon_mask
    return polygon_mask(shape, np.asarray(pts, float))


def _edge_profile(d, occl, c0, u, v, along_rng, off_rng, outward, along_bin=8.0, off_bin=0.5,
                  band=(1.0, 3.0), z_edge=3.0):
    """한 변의 오프셋별 (연속성, 유효 구간 비율, 평균 강도) 프로파일.

    d: (H, W, C) 잡음 σ 로 나눈 부호 차분. occl: 가려짐 마스크.
    좌표: along = (p-c0)·u, off = (p-c0)·v. outward = +1 이면 off 가 큰 쪽이 바깥.
    """
    H, W = d.shape[:2]
    lo_o, hi_o = off_rng[0] - band[1] - 1, off_rng[1] + band[1] + 1
    # 관심 픽셀만 (변 둘레 직사각형 bbox)
    corners = [c0 + a * u + o * v for a in along_rng for o in (lo_o, hi_o)]
    xs_, ys_ = [p[0] for p in corners], [p[1] for p in corners]
    x0, x1 = max(int(min(xs_)) - 1, 0), min(int(max(xs_)) + 2, W)
    y0, y1 = max(int(min(ys_)) - 1, 0), min(int(max(ys_)) + 2, H)
    if x1 <= x0 or y1 <= y0:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    al = (xx - c0[0]) * u[0] + (yy - c0[1]) * u[1]
    of = (xx - c0[0]) * v[0] + (yy - c0[1]) * v[1]
    sel = (al >= along_rng[0]) & (al < along_rng[1]) & (of >= lo_o) & (of < hi_o)
    if sel.sum() < 50:
        return None
    ja = ((al[sel] - along_rng[0]) / along_bin).astype(int)
    jo = ((of[sel] - lo_o) / off_bin).astype(int)
    na = int(ja.max()) + 1
    no = int(math.ceil((hi_o - lo_o) / off_bin)) + 1
    idx = ja * no + jo
    cnt = np.bincount(idx, minlength=na * no).reshape(na, no).astype(float)
    occ = np.bincount(idx, weights=occl[yy[sel], xx[sel]].astype(float), minlength=na * no).reshape(na, no)
    C = d.shape[2]
    sums = np.stack([np.bincount(idx, weights=d[yy[sel], xx[sel], ch], minlength=na * no).reshape(na, no)
                     for ch in range(C)], axis=2)
    cs_cnt = np.concatenate([np.zeros((na, 1)), np.cumsum(cnt, axis=1)], axis=1)
    cs_occ = np.concatenate([np.zeros((na, 1)), np.cumsum(occ, axis=1)], axis=1)
    cs_sum = np.concatenate([np.zeros((na, 1, C)), np.cumsum(sums, axis=1)], axis=1)
    b0, b1 = int(round(band[0] / off_bin)), int(round(band[1] / off_bin))

    def win(cs, i0, i1):  # bins [i0, i1)
        i0 = np.clip(i0, 0, no)
        i1 = np.clip(i1, 0, no)
        return cs[:, i1] - cs[:, i0]

    offs = np.arange(off_rng[0], off_rng[1] + 1e-9, off_bin)
    cont, valid, strength = [], [], []
    for o in offs:
        io = int(round((o - lo_o) / off_bin))
        hi_idx = (io + b0, io + b1 + 1)        # off 가 큰 쪽 띠
        lo_idx = (io - b1, io - b0 + 1)        # off 가 작은 쪽 띠
        n_hi, n_lo = win(cs_cnt, *hi_idx), win(cs_cnt, *lo_idx)
        o_hi, o_lo = win(cs_occ, *hi_idx), win(cs_occ, *lo_idx)
        m_hi = win(cs_sum, *hi_idx) / np.maximum(n_hi, 1)[:, None]
        m_lo = win(cs_sum, *lo_idx) / np.maximum(n_lo, 1)[:, None]
        # 안쪽·바깥쪽 띠 어느 쪽이든 클립·이웃 시료가 섞이면 그 구간은 가려짐으로 뺀다
        ok = (n_hi >= 3) & (n_lo >= 3) & (o_hi <= 0.2 * np.maximum(n_hi, 1)) & (o_lo <= 0.2 * np.maximum(n_lo, 1))
        # 띠 평균 차의 잡음 σ: d 가 픽셀 σ=1 로 정규화되어 있으므로 sqrt(1/n1 + 1/n2)
        se = np.sqrt(1 / np.maximum(n_hi, 1) + 1 / np.maximum(n_lo, 1))
        z = np.abs(m_hi - m_lo).max(axis=1) / se
        nv = ok.sum()
        valid.append(nv / max(na, 1))
        if nv == 0:
            cont.append(0.0)
            strength.append(0.0)
            continue
        cont.append(float((z[ok] > z_edge).mean()))
        strength.append(float(np.median(z[ok])))
    return offs, np.array(cont), np.array(valid), np.array(strength)


def _null_continuity(d, holder_vis, length, rng, n=80, along_bin=8.0, frame=None):
    """홀더가 드러난 곳에 무작위 선분(가로/세로)을 놓고 잰 연속성의 99% 분위수와 표본 수.

    표본이 모자라면 선분을 줄이고, 그래도 모자라면 격자 바깥 프레임(frame)에서 잰다.
    끝까지 모자라면 1.0 을 돌려 보조 검출이 아무 변도 검출하지 못하게 한다(조용히 0 을 쓰지 않음).
    """
    H, W = d.shape[:2]
    for region, L in ((holder_vis, min(length, 200)), (holder_vis, min(length, 200) / 2),
                      (frame, min(length, 200)), (frame, min(length, 200) / 2)):
        if region is None:
            continue
        ys, xs = np.nonzero(ndimage.binary_erosion(region, iterations=4))
        if len(xs) < 100:
            continue
        vals, tries = [], 0
        while len(vals) < n and tries < n * 8:
            tries += 1
            i = rng.integers(len(xs))
            ang = rng.choice([0.0, math.pi / 2]) + rng.normal(0, 0.03)
            u = np.array([math.cos(ang), math.sin(ang)])
            v = np.array([-u[1], u[0]])
            c0 = np.array([xs[i], ys[i]], float)
            pts = [c0 + t * u + o * v for t in np.linspace(-L / 2, L / 2, 9) for o in (-4, 4)]
            if not all(0 <= p[0] < W and 0 <= p[1] < H and region[int(p[1]), int(p[0])] for p in pts):
                continue
            prof = _edge_profile(d, np.zeros((H, W), bool), c0, u, v, (-L / 2, L / 2), (0.0, 0.0), +1, along_bin)
            if prof is None or prof[2][0] < 0.5:
                continue
            vals.append(prof[1][0])
        if len(vals) >= 20:
            return float(np.percentile(vals, 99)), len(vals)
    return 1.0, 0


def fit_rectangle(d, occl, holder_vis, prior, cfg_um_per_px, search_um=1500.0, angle_deg=3.0,
                  size_tol=0.12, null_q=0.0, min_cont=0.5, null_margin=0.15, unc_floor=3.0) -> RectFit:
    """prior: {'center': (x, y), 'angle': rad, 'L': px, 'S': px}. 반환: RectFit (accepted 는 호출 측이 최종 결정)."""
    c0 = np.array(prior["center"], float)
    L0, S0 = prior["L"], prior["S"]
    R = search_um / cfg_um_per_px
    need = max(min_cont, null_q + null_margin)
    best = None
    for da in np.linspace(-angle_deg, angle_deg, 13):
        a = prior["angle"] + math.radians(da)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-math.sin(a), math.cos(a)])
        res = {}
        # 긴 변(위/아래)은 긴 축 방향 가운데 80%, 짧은 변은 짧은 축 가운데 70% 를 따라 잰다
        spans = {"top": ((-0.4 * L0, 0.4 * L0), (-S0 / 2 - R, -S0 / 2 + R), -1, u, v),
                 "bottom": ((-0.4 * L0, 0.4 * L0), (S0 / 2 - R, S0 / 2 + R), +1, u, v),
                 "left": ((-0.35 * S0, 0.35 * S0), (-L0 / 2 - R, -L0 / 2 + R), -1, v, u),
                 "right": ((-0.35 * S0, 0.35 * S0), (L0 / 2 - R, L0 / 2 + R), +1, v, u)}
        for side, (arng, orng, outward, ua, vo) in spans.items():
            prof = _edge_profile(d, occl, c0, ua, vo, arng, orng, outward)
            if prof is None:
                res[side] = (None, 0.0, 0.0, 0.0, R)
                continue
            offs, cont, valid, strength = prof
            score = np.where(valid >= 0.3, cont, 0.0)
            i = int(np.argmax(score + 1e-3 * strength))
            strong = score >= 0.8 * score[i]
            spread = float(np.abs(offs[strong] - offs[i]).max()) if score[i] > 0 else R
            res[side] = (float(offs[i]), float(score[i]), float(valid[i]), float(strength[i]), spread + 1.0)
        tot = sum(r[1] * r[2] for r in res.values())
        if best is None or tot > best[0]:
            best = (tot, a, res)
    _, a, res = best
    fit = RectFit(False, "", tuple(c0), a, null_q=null_q)
    det = {s: (res[s][0] is not None and res[s][1] >= need and res[s][2] >= 0.3) for s in SIDES}
    for s in SIDES:
        fit.score[s] = res[s][1]
    # 위치: 검출 변은 그대로, 가려진/미검출 변은 맞은편 + 사전 크기
    pairs = {"top": ("bottom", S0, -1), "bottom": ("top", S0, +1), "left": ("right", L0, -1), "right": ("left", L0, +1)}
    for s in SIDES:
        opp, size, sign = pairs[s]
        if det[s]:
            fit.edges[s], fit.unc[s], fit.status[s] = res[s][0], max(res[s][4], unc_floor), "detected"
        elif det[opp]:
            fit.edges[s] = res[opp][0] + sign * size
            fit.unc[s] = res[opp][4] + size_tol * size
            fit.status[s] = "estimated"
        else:
            fit.edges[s] = sign * size / 2
            fit.unc[s] = R + size_tol * size
            fit.status[s] = "unknown"
    n_det = sum(det.values())
    # 크기 일관성: 맞은편 두 변을 모두 검출했으면 사전 크기와 맞아야 한다
    for s1, s2, size in (("top", "bottom", S0), ("left", "right", L0)):
        if det[s1] and det[s2]:
            meas = fit.edges[s2] - fit.edges[s1]
            if abs(meas - size) > size_tol * size + 3:
                fit.reason = f"검출 변 간격 {meas:.0f}px 가 예상 크기 {size:.0f}px 와 다름"
                return fit
    if fit.status["top"] == "unknown" or fit.status["left"] == "unknown":
        fit.reason = f"변 증거 부족 (검출 {n_det}/4, 귀무 {null_q:.2f})"
        return fit
    if n_det < 2:
        fit.reason = f"검출 변 {n_det}/4"
        return fit
    fit.accepted = True
    fit.reason = f"검출 변 {n_det}/4"
    return fit


def _long_axis(mask):
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(float)
    mu = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mu, full_matrices=False)
    ax = vt[0] if vt[0][0] >= 0 else -vt[0]
    return mu, math.atan2(ax[1], ax[0])


def _cell_frame(geometry, label):
    u0, v0, u1, v1 = geometry.cell_uv(label)
    p00 = np.array(geometry.to_px(u0, v0))
    pu = np.array(geometry.to_px(u1, v0)) - p00
    pv = np.array(geometry.to_px(u0, v1)) - p00
    return p00, np.column_stack([pu, pv])


def priors_from_regions(regions, geometry):
    """문제없이 검출된 시료들로부터 서브슬롯 종류(T/B)별 칸 안 상대 위치, 크기, 각도 중앙값."""
    from .segment import _min_area_rect

    rel = {"T": [], "B": []}
    sizes, angles = [], []
    for r in regions:
        if r.flags or not r.mask.any() or "-" not in r.slot_id:
            continue
        label, _, sub = r.slot_id.partition("-")
        L, S, _, rm = _min_area_rect(r.mask)
        ctr, ang = _long_axis(rm)
        p00, A = _cell_frame(geometry, label)
        rel.setdefault(sub, []).append(np.linalg.solve(A, ctr - p00))
        sizes.append((L, S))
        angles.append(ang)
    if len(sizes) < 3:
        return None
    sz = np.median(np.array(sizes), axis=0)
    return {"rel": {k: (np.median(np.array(v), axis=0) if v else None) for k, v in rel.items()},
            "L": float(sz[0]), "S": float(sz[1]), "angle": float(np.median(angles)), "n": len(sizes)}


def expected_center(geometry, slot_id, pri):
    label, _, sub = slot_id.partition("-")
    st = pri["rel"].get(sub)
    if st is None:
        return None
    p00, A = _cell_frame(geometry, label)
    return p00 + A @ st
