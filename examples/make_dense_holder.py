"""3x3(A~I) 홀더에 칸당 위/아래 2개, 최대 18개 시료가 촘촘히 놓인 합성 Platter View.

- 시료마다 밝기가 다름(정반사: 홀더보다 밝거나 어두움), 약간씩 회전
- 위/아래 간격 gap_px (1 px 이하도 가능), 4배 슈퍼샘플링으로 경계가 부분 픽셀
- 빈 홀더 기준 영상은 몇 px 이동 + 노출 차이 + 잡음
반환: image, reference, geometry cfg, samples, ground-truth masks
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

SS = 4


def _holder_texture(rng, H, W):
    base = 95 + rng.normal(0, 4, (H // 8 + 1, W // 8 + 1))
    tex = np.kron(base, np.ones((8, 8)))[:H, :W]
    yy, xx = np.indices((H, W))
    tex += 6 * np.sin(xx / 23.0) * np.cos(yy / 31.0)
    return tex


def _rect_poly(cx, cy, w, h, ang):
    c, s = math.cos(ang), math.sin(ang)
    pts = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]


COPPER = np.array([186.0, 116.0, 66.0])


def make(gap_px=2.0, seed=0, n_empty=0, size=900, margin=30, shift=(3, -2), noise=4.0, clips=False):
    """clips=True: 시료마다 바깥쪽(간격 반대편) 모서리를 누르는 구리색 클립을 그린다(현장과 같이)."""
    rng = np.random.default_rng(seed)
    H = W = size
    tex = _holder_texture(rng, H + 20, W + 20)
    # 나사 구멍(어두운 점) — 기준 영상에도 있음
    holes = [(rng.uniform(40, W - 40), rng.uniform(40, H - 40)) for _ in range(12)]

    def holder(off):
        oy, ox = off
        t = tex[10 + oy:10 + oy + H, 10 + ox:10 + ox + W].copy()
        yy, xx = np.indices((H, W))
        for hx, hy in holes:
            t[(xx - hx - ox) ** 2 + (yy - hy - oy) ** 2 < 36] = 30
        return t

    img = holder((0, 0))
    ref = holder(shift) * 1.04 + rng.normal(0, noise, (H, W))

    x0 = y0 = margin
    cell = (size - 2 * margin) / 3
    labels = "ABCDEFGHI"
    slots = [f"{l}-{s}" for l in labels for s in "TB"]
    empty = set(rng.choice(slots, size=n_empty, replace=False)) if n_empty else set()
    samples, gt = {}, {}
    clip_cover = []
    for i, l in enumerate(labels):
        r, c = divmod(i, 3)
        cx = x0 + (c + 0.5) * cell
        cy_mid = y0 + (r + 0.5) * cell
        w = cell * rng.uniform(0.78, 0.9)
        ang = math.radians(rng.uniform(-1.2, 1.2))
        # 위/아래 높이: 칸의 거의 절반씩, 간격 gap_px
        h_top = (cell * 0.92 - gap_px) / 2 * rng.uniform(0.9, 1.0)
        h_bot = (cell * 0.92 - gap_px) / 2 * rng.uniform(0.9, 1.0)
        # 회전 후에도 최소 간격이 유지되도록 회전으로 생기는 수직 오프셋만큼 띄운다
        rot_pad = abs(math.sin(ang)) * w / 2 * 0  # 두 조각이 같은 각도이므로 평행
        for sub, h, cy in (("T", h_top, cy_mid - gap_px / 2 - h_top / 2 - rot_pad),
                           ("B", h_bot, cy_mid + gap_px / 2 + h_bot / 2 + rot_pad)):
            sid = f"{l}-{sub}"
            if sid in empty:
                continue
            # 두 조각 모두 칸 중심 기준으로 같은 각도로 회전 → 간격이 평행하게 유지
            dx, dy = 0.0, cy - cy_mid
            ca, sa = math.cos(ang), math.sin(ang)
            pcx, pcy = cx + (-dy * sa), cy_mid + dy * ca
            poly = _rect_poly(pcx, pcy, w, h, ang)
            big = Image.new("L", (W * SS, H * SS), 0)
            ImageDraw.Draw(big).polygon([(x * SS, y * SS) for x, y in poly], fill=255)
            cover = np.asarray(big.resize((W, H), Image.BOX), float) / 255
            val = rng.choice([rng.uniform(150, 230), rng.uniform(35, 70)])  # 밝거나 어두움
            val_map = val + rng.normal(0, 3, (H, W)) + 8 * (np.indices((H, W))[1] / W)
            img = img * (1 - cover) + val_map * cover
            gt[sid] = cover > 0.5
            if clips:
                # 바깥쪽 긴 변 위로 비스듬히 걸친 클립 (홀더 → 시료)
                edge_dy = -h / 2 if sub == "T" else h / 2
                ex = pcx + rng.uniform(-0.25, 0.25) * w
                ey = pcy + edge_dy
                cang = math.radians(rng.uniform(55, 80)) * (1 if rng.random() < 0.5 else -1)
                cpoly = _rect_poly(ex, ey, 10, 46, cang)
                cb = Image.new("L", (W * SS, H * SS), 0)
                ImageDraw.Draw(cb).polygon([(x * SS, y * SS) for x, y in cpoly], fill=255)
                clip_cover.append(np.asarray(cb.resize((W, H), Image.BOX), float) / 255)
            samples[sid] = f"LOT{100 + i}_W{1 + (sub == 'B'):02d}_{'C' if sub == 'T' else 'E'}"
    img = img + rng.normal(0, noise, (H, W))
    rgb = np.repeat(img[..., None], 3, axis=2)
    for cc in clip_cover:
        cu = COPPER + rng.normal(0, 5, (H, W, 3))
        rgb = rgb * (1 - cc[..., None]) + cu * cc[..., None]
    img = np.clip(rgb, 0, 255).astype(np.uint8)
    ref = np.clip(np.repeat(ref[..., None], 3, axis=2), 0, 255).astype(np.uint8)
    geom = {"corners_px": {"tl": [x0, y0], "tr": [size - margin, y0],
                           "br": [size - margin, size - margin], "bl": [x0, size - margin]},
            "rows": 3, "cols": 3, "labels": "ABCDEFGHI"}
    return img, ref, geom, samples, gt


if __name__ == "__main__":
    import sys
    from pathlib import Path

    import yaml

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "examples/dense")
    gap = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    out.mkdir(parents=True, exist_ok=True)
    img, ref, geom, samples, _ = make(gap_px=gap, n_empty=2, clips=True)
    Image.fromarray(img).save(out / "platter.png")
    Image.fromarray(ref).save(out / "empty_holder.png")
    (out / "loading.yaml").write_text(yaml.safe_dump({
        "um_per_px": 50, "points_per_sample": 1, "recipe": "Si_native_oxide",
        "holder": geom, "reference_image": "empty_holder.png", "samples": samples,
    }, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print("written", out, len(samples), "samples, gap", gap, "px")
