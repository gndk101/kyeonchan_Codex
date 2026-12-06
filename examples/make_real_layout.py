"""현장 배치를 따른 합성 Platter View.

- 홀더 60 x 60 mm, 3x3 칸(칸 한 변 20 mm), 칸마다 가운데 십자 각인과 네 모서리 구멍
- 칸마다 시료 2개를 위/아래로 엇갈리게 놓아 칸을 거의 채움 (현장 스케치):
    위 시료는 왼쪽으로, 아래 시료는 오른쪽으로 치우침, 사이 간격 gap_mm
- 클립은 세로 띠로 위에서 눌러 고정(top view 에서 시료 끝을 가림):
    왼쪽 클립(칸 아래쪽 고정) → 위로 올라가 위 시료 왼쪽 끝을 덮음
    오른쪽 클립(칸 위쪽 고정) → 아래로 내려와 아래 시료 오른쪽 끝을 덮음
    엇갈린 배치 덕분에 클립이 다른 시료 위를 지나가지 않는다
- 빈 홀더 기준 영상: 시료·클립 없음, 몇 px 이동 + 노출 차이

치수는 현장 답변(시료 10x5 mm, 클립 배치)과 Harvard CNS SOP133(표준 홀더 60x60 mm) 기준이며,
칸 크기·구멍 위치·여백은 실측 전 가정값이다.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

SS = 4
COPPER = np.array([186.0, 116.0, 66.0])
HOLDER_MM = 60.0
CELL_MM = 20.0
HOLE_INSET_MM = 1.5   # 칸 모서리에서 구멍 중심까지 (가정)
HOLE_R_MM = 0.6


def _rect(cx, cy, w, h, ang):
    c, s = math.cos(ang), math.sin(ang)
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in
            [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]]


def _cover(polys, W, H):
    big = Image.new("L", (W * SS, H * SS), 0)
    d = ImageDraw.Draw(big)
    for poly in polys:
        d.polygon([(x * SS, y * SS) for x, y in poly], fill=255)
    return np.asarray(big.resize((W, H), Image.BOX), float) / 255


def _capsule(p0, p1, width):
    (x0, y0), (x1, y1) = p0, p1
    ang = math.atan2(y1 - y0, x1 - x0)
    L = math.hypot(x1 - x0, y1 - y0)
    return _rect((x0 + x1) / 2, (y0 + y1) / 2, L, width, ang)


def _film_plan(rng):
    """칸(=웨이퍼)마다 막 종류와 중심 두께(nm). 맨 Si(자연 산화막)도 섞는다."""
    kind = rng.choice(["SiO2", "Si3N4", "bare"], p=[0.5, 0.3, 0.2])
    if kind == "bare":
        return "SiO2", rng.uniform(1.0, 3.0)
    return kind, rng.uniform(20.0, 1000.0)


def make_real(um_per_px=60.0, gap_mm=0.1, seed=0, n_empty=0, shift=(3, -2), noise=4.0,
              clips=True, perspective=0.0, sample_frac=(0.75, 0.3), side_margin_frac=0.04,
              films=False, si_brightness=None, return_meta=False, film_plan=None):
    """sample_frac: 시료 (가로, 세로) / 칸 한 변. side_margin_frac: 칸 옆 경계에서 시료 끝까지 / 칸 한 변.

    films=True: 시료 색을 Si 위 막의 박막 간섭색으로 그린다(thinfilm.py). 칸 하나 = 웨이퍼 하나,
      위(T)=중심 조각 C, 아래(B)=가장자리 조각 E. E 는 막이 조금 얇고 긴 변 방향으로 두께 기울기가 크다.
      si_brightness: 맨 Si 의 8비트 밝기(조명·노출). None 이면 60–220 에서 무작위(홀더 회색 95 근처 포함).
      film_plan: 칸별 [(막, 두께 nm), ...] 9개를 직접 지정(시험용). None 이면 무작위.
    """
    rng = np.random.default_rng(seed)
    s = 1000.0 / um_per_px            # px per mm
    margin = int(round(4 * s))
    H = W = int(round(HOLDER_MM * s)) + 2 * margin
    x0 = y0 = margin

    # 원근: 위쪽 변을 좁게 (perspective = 위쪽 변 축소 비율)
    full = HOLDER_MM * s
    k = perspective * full / 2
    corners = np.array([[x0 + k, y0], [x0 + full - k, y0], [x0 + full, y0 + full], [x0, y0 + full]])

    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from apm_point.holder_geometry import HolderGeometry
    geom = HolderGeometry.from_config({"corners_px": {"tl": corners[0].tolist(), "tr": corners[1].tolist(),
                                                      "br": corners[2].tolist(), "bl": corners[3].tolist()}})
    hm = lambda u_mm, v_mm: geom.to_px(u_mm / HOLDER_MM, v_mm / HOLDER_MM)  # noqa: E731

    # 홀더 무늬 + 십자 + 구멍
    tex = 95 + np.kron(rng.normal(0, 4, (H // 8 + 4, W // 8 + 4)), np.ones((8, 8)))[: H + 20, : W + 20]
    engr, holes = [], []
    for r in range(3):
        for c in range(3):
            cu, cv = (c + 0.5) * CELL_MM, (r + 0.5) * CELL_MM
            engr.append(_capsule(hm(cu - 6, cv), hm(cu + 6, cv), 0.35 * s))
            engr.append(_capsule(hm(cu, cv - 6), hm(cu, cv + 6), 0.35 * s))
            for du, dv in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
                hu = cu + du * (CELL_MM / 2 - HOLE_INSET_MM)
                hv = cv + dv * (CELL_MM / 2 - HOLE_INSET_MM)
                holes.append(hm(hu, hv))
    engr_c = _cover([[(x + 10, y + 10) for x, y in e] for e in engr], W + 20, H + 20)
    yy, xx = np.indices((H + 20, W + 20))
    hole_m = np.zeros((H + 20, W + 20))
    for hx, hy in holes:
        hole_m = np.maximum(hole_m, np.clip(HOLE_R_MM * s + 0.5 - np.hypot(xx - hx - 10, yy - hy - 10), 0, 1))
    tex = tex * (1 - engr_c) + 60 * engr_c
    tex = tex * (1 - hole_m) + 25 * hole_m

    def holder(off):
        oy, ox = off
        return tex[10 + oy:10 + oy + H, 10 + ox:10 + ox + W].copy()

    img = holder((0, 0))
    ref = holder(shift) * 1.04 + rng.normal(0, noise, (H, W))

    labels = "ABCDEFGHI"
    slots = [f"{l}-{t}" for l in labels for t in "TB"]
    empty = set(rng.choice(slots, size=n_empty, replace=False)) if n_empty else set()
    samples, gt, clip_polys = {}, {}, []
    sw, sh = sample_frac[0] * CELL_MM, sample_frac[1] * CELL_MM
    img = np.repeat(img[..., None], 3, axis=2)
    meta = {}
    if films:
        from thinfilm import decode_srgb, film_rgb, linear_rgb
        b_si = rng.uniform(60, 220) if si_brightness is None else si_brightness
        gain = float(decode_srgb(b_si) / linear_rgb(2.0).mean())
        meta["si_brightness"] = round(float(b_si), 1)
    side = side_margin_frac * CELL_MM
    for i, l in enumerate(labels):
        r, c = divmod(i, 3)
        cu0, cv = c * CELL_MM, (r + 0.5) * CELL_MM
        film, t0 = (film_plan[i] if film_plan else _film_plan(rng)) if films else (None, None)
        for sub in "TB":
            sid = f"{l}-{sub}"
            ang = math.radians(rng.uniform(-0.8, 0.8))
            jitter = rng.uniform(-0.3, 0.3)
            if sub == "T":
                pu = cu0 + side + sw / 2 + jitter
                pv = cv - (gap_mm / 2 + sh / 2)
            else:
                pu = cu0 + CELL_MM - side - sw / 2 + jitter
                pv = cv + (gap_mm / 2 + sh / 2)
            poly = [hm(a, b) for a, b in _rect(pu, pv, sw, sh, ang)]
            if sid in empty:
                continue
            cover = _cover([poly], W, H)
            if films:
                if sub == "T":   # 중심 조각
                    tc, grad = t0 * (1 + rng.normal(0, 0.01)), rng.normal(0, 0.01)
                else:            # 가장자리 조각: 얇고 반경 방향 기울기가 큼
                    tc, grad = t0 * rng.uniform(0.90, 0.97), rng.choice([-1, 1]) * rng.uniform(0.03, 0.08)
                ys, xs = np.nonzero(cover > 0)
                cx_px, cy_px = hm(pu, pv)
                along = ((xs - cx_px) * math.cos(ang) + (ys - cy_px) * math.sin(ang)) / (sw * s / 2)
                t_px = tc * (1 + grad * along / 2) + rng.normal(0, 0.3, xs.size)
                col = np.full((H, W, 3), 0.0)
                col[ys, xs] = film_rgb(np.maximum(t_px, 0.5), film, gain)
                meta[sid] = {"film": film, "thickness_nm": round(float(tc), 1),
                             "rgb": [int(v) for v in film_rgb(tc, film, gain).round()]}
            else:
                val = rng.choice([rng.uniform(150, 230), rng.uniform(35, 70)])
                col = (val + rng.normal(0, 3, (H, W)))[..., None]
            img = img * (1 - cover[..., None]) + col * cover[..., None]
            gt[sid] = cover > 0.5
            samples[sid] = f"LOT{100 + i}_W{i + 1:02d}_{'C' if sub == 'T' else 'E'}"
            if clips:
                if sub == "T":   # 왼쪽 클립: 칸 아래쪽에서 올라와 위 시료 왼쪽 끝을 덮음
                    x = pu - sw / 2 + 1.1
                    a, b = (x, cv + gap_mm / 2 + sh + 0.8), (x, pv)
                else:            # 오른쪽 클립: 칸 위쪽에서 내려와 아래 시료 오른쪽 끝을 덮음
                    x = pu + sw / 2 - 1.1
                    a, b = (x, cv - gap_mm / 2 - sh - 0.8), (x, pv)
                clip_polys.append([hm(u, v) for u, v in _capsule(a, b, 1.2)])
                clip_polys.append([hm(u, v) for u, v in _rect(b[0], b[1], 1.8, 1.8, 0)])
    rgb = img + rng.normal(0, noise, (H, W))[..., None] + rng.normal(0, noise / 2, (H, W, 3))
    meta["clip_mask"] = np.zeros((H, W), bool)
    if clip_polys:
        cc = _cover(clip_polys, W, H)
        meta["clip_mask"] = cc > 0.5
        rgb = rgb * (1 - cc[..., None]) + (COPPER + rng.normal(0, 5, (H, W, 3))) * cc[..., None]
    img = np.clip(rgb, 0, 255).astype(np.uint8)
    ref = np.clip(np.repeat(ref[..., None], 3, axis=2), 0, 255).astype(np.uint8)
    cfg = {"corners_px": {"tl": corners[0].tolist(), "tr": corners[1].tolist(),
                          "br": corners[2].tolist(), "bl": corners[3].tolist()},
           "rows": 3, "cols": 3, "labels": "ABCDEFGHI",
           "holes": {"inset_mm": HOLE_INSET_MM, "radius_mm": HOLE_R_MM, "holder_mm": HOLDER_MM}}
    if return_meta:
        return img, ref, cfg, samples, gt, meta
    return img, ref, cfg, samples, gt


if __name__ == "__main__":
    import sys
    from pathlib import Path

    import yaml

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "examples/real_layout")
    gap = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    out.mkdir(parents=True, exist_ok=True)
    films = len(sys.argv) > 3 and sys.argv[3] == "films"     # 박막 간섭색 시료 18개
    img, ref, geom, samples, _ = make_real(gap_mm=gap, n_empty=0 if films else 2, films=films)
    Image.fromarray(img).save(out / "platter.png")
    Image.fromarray(ref).save(out / "empty_holder.png")
    (out / "loading.yaml").write_text(yaml.safe_dump({
        "um_per_px": 60, "points_per_sample": 1, "recipe": "Si_native_oxide",
        "holder": geom, "reference_image": "empty_holder.png", "samples": samples,
    }, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print("written", out, len(samples), "samples, gap", gap, "mm")
