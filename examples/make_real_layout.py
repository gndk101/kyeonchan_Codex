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


def make_real(um_per_px=60.0, gap_mm=0.1, seed=0, n_empty=0, shift=(3, -2), noise=4.0,
              clips=True, perspective=0.0, sample_frac=(0.75, 0.3), side_margin_frac=0.04):
    """sample_frac: 시료 (가로, 세로) / 칸 한 변. side_margin_frac: 칸 옆 경계에서 시료 끝까지 / 칸 한 변."""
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
    side = side_margin_frac * CELL_MM
    for i, l in enumerate(labels):
        r, c = divmod(i, 3)
        cu0, cv = c * CELL_MM, (r + 0.5) * CELL_MM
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
            val = rng.choice([rng.uniform(150, 230), rng.uniform(35, 70)])
            img = img * (1 - cover) + (val + rng.normal(0, 3, (H, W))) * cover
            gt[sid] = cover > 0.5
            samples[sid] = f"LOT{100 + i}_W{1 + (sub == 'B'):02d}_{'C' if sub == 'T' else 'E'}"
            if clips:
                if sub == "T":   # 왼쪽 클립: 칸 아래쪽에서 올라와 위 시료 왼쪽 끝을 덮음
                    x = pu - sw / 2 + 1.1
                    a, b = (x, cv + gap_mm / 2 + sh + 0.8), (x, pv)
                else:            # 오른쪽 클립: 칸 위쪽에서 내려와 아래 시료 오른쪽 끝을 덮음
                    x = pu + sw / 2 - 1.1
                    a, b = (x, cv - gap_mm / 2 - sh - 0.8), (x, pv)
                clip_polys.append([hm(u, v) for u, v in _capsule(a, b, 1.2)])
                clip_polys.append([hm(u, v) for u, v in _rect(b[0], b[1], 1.8, 1.8, 0)])
    img = img + rng.normal(0, noise, (H, W))
    rgb = np.repeat(img[..., None], 3, axis=2)
    if clip_polys:
        cc = _cover(clip_polys, W, H)
        rgb = rgb * (1 - cc[..., None]) + (COPPER + rng.normal(0, 5, (H, W, 3))) * cc[..., None]
    img = np.clip(rgb, 0, 255).astype(np.uint8)
    ref = np.clip(np.repeat(ref[..., None], 3, axis=2), 0, 255).astype(np.uint8)
    cfg = {"corners_px": {"tl": corners[0].tolist(), "tr": corners[1].tolist(),
                          "br": corners[2].tolist(), "bl": corners[3].tolist()},
           "rows": 3, "cols": 3, "labels": "ABCDEFGHI",
           "holes": {"inset_mm": HOLE_INSET_MM, "radius_mm": HOLE_R_MM, "holder_mm": HOLDER_MM}}
    return img, ref, cfg, samples, gt


if __name__ == "__main__":
    import sys
    from pathlib import Path

    import yaml

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "examples/real_layout")
    gap = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    out.mkdir(parents=True, exist_ok=True)
    img, ref, geom, samples, _ = make_real(gap_mm=gap, n_empty=2)
    Image.fromarray(img).save(out / "platter.png")
    Image.fromarray(ref).save(out / "empty_holder.png")
    (out / "loading.yaml").write_text(yaml.safe_dump({
        "um_per_px": 60, "points_per_sample": 1, "recipe": "Si_native_oxide",
        "holder": geom, "reference_image": "empty_holder.png", "samples": samples,
    }, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print("written", out, len(samples), "samples, gap", gap, "mm")
