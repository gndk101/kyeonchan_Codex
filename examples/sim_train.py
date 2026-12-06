"""가상 18개 시료 로딩으로 시료 분리기를 시험하고 파라미터를 학습(탐색)한다.

    python examples/sim_train.py baseline            # 현재 설정으로 학습/시험 세트 평가
    python examples/sim_train.py search --trials 40  # 파라미터 탐색 → 최적값 출력, 시험 세트로 확인

가상 로딩: make_real_layout.make_real(films=True)
  - 3x3 홀더, 칸마다 같은 웨이퍼의 C(위)/E(아래) 조각, 18개 모두 장착
  - 시료 색 = Si 위 SiO2/Si3N4 막(1–1000 nm)의 박막 간섭색, E 조각은 두께 기울기
  - 맨 Si 밝기(조명) 60–220 무작위, 위/아래 간격 0–0.5 mm, 잡음, 회전 ±0.8°, 세로 구리 클립

점수: 확인 표시 없이 측정원이 시료 밖/클립 위에 놓이면(위험) 큰 벌점, 그다음 확인 요청 수를 줄이고,
IoU 를 높인다. 학습 세트로 고르고 따로 만든 시험 세트로 확인한다(과적합 점검).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from apm_point.holder_geometry import HolderGeometry  # noqa: E402
from apm_point.platter import Clearance, candidates_from_regions  # noqa: E402
from apm_point.segment import SegmentConfig, segment_samples  # noqa: E402
from make_real_layout import make_real  # noqa: E402

UMPP = 60.0
GAPS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
CLEAR = Clearance(spot_um=400, etch_raster_um=2000, safety_um=200)
CACHE = Path(os.environ.get("SIM_CACHE", "/tmp/apm_sim_cache"))

# 탐색 공간: (최소, 최대, 정수 여부)
SPACE = {
    "fg_sigma": (2.5, 6.0, False),
    "bg_sigma": (1.5, 4.0, False),
    "min_contrast": (5.0, 20.0, False),
    "ncc_min": (0.2, 0.6, False),
    "pair_min_evidence": (0.8, 4.0, False),
    "gap_trim_px": (2, 4, True),
    "fg_smooth_px": (1.0, 4.0, False),
}


def load_case(seed: int):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"case_{seed}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return z["img"], z["ref"], z["geom"].item(), z["samples"].item(), z["gt"].item(), z["meta"].item()
    rng = np.random.default_rng(10_000 + seed)
    gap = float(rng.choice(GAPS))
    noise = float(rng.uniform(3, 6))
    kw = {}
    stress = seed >= 3000
    if stress:
        # 스트레스 세트: 맨 Si 가 홀더 회색 근처, 절반은 간격 0 (맞닿은 C/E), 빈 자리 2개 중 1개는
        # 로딩 기록에는 시료가 있다고 적힌 '유령' 자리(실제로는 비어 있음 → 반드시 확인 요청이어야 함)
        gap = 0.0 if rng.random() < 0.5 else gap
        kw = {"si_brightness": float(rng.uniform(80, 115)), "n_empty": 2}
    img, ref, geom, samples, gt, meta = make_real(um_per_px=UMPP, gap_mm=gap, seed=seed, noise=noise,
                                                  films=True, return_meta=True, **kw)
    meta.update(gap_mm=gap, noise=round(noise, 2), seed=seed)
    if stress:
        present = set(samples)
        empty = sorted(f"{l}-{t}" for l in "ABCDEFGHI" for t in "TB" if f"{l}-{t}" not in present)
        if empty:
            ph = empty[0]
            samples[ph] = f"PHANTOM_{ph}"
            gt[ph] = np.zeros(img.shape[:2], bool)
            meta["phantom"] = ph
    np.savez_compressed(f, img=img, ref=ref, geom=np.array(geom, dtype=object),
                        samples=np.array(samples, dtype=object), gt=np.array(gt, dtype=object),
                        meta=np.array(meta, dtype=object))
    return img, ref, geom, samples, gt, meta


def evaluate_case(seed: int, cfg: SegmentConfig) -> dict:
    img, ref, geom, samples, gt, meta = load_case(seed)
    clip_gt = meta["clip_mask"]
    regs, _ = segment_samples(img, HolderGeometry.from_config(geom), samples, cfg, ref)
    R = CLEAR.required_radius_um() / UMPP
    out = {"n": 0, "review": 0, "unsafe": 0, "unsafe_unflagged": 0, "no_point": 0, "ious": [], "fails": [],
           "per": {}}
    rf = {r.slot_id: r for r in regs}
    for r in regs:
        g = gt[r.slot_id] & ~clip_gt
        out["ious"].append(float((r.mask & g).sum() / max((r.mask | g).sum(), 1)))
    for c in candidates_from_regions(regs, UMPP, CLEAR):
        out["n"] += 1
        out["review"] += bool(c.needs_review)
        if not np.isfinite(c.px[0]):
            out["no_point"] += 1
            out["per"][f"{seed}:{c.slot_id}"] = {"review": True, "unsafe": False, "no_point": True, "rect": False,
                                                 "phantom": meta.get("phantom") == c.slot_id}
            m = meta.get(c.slot_id, {})
            out["fails"].append({"seed": seed, "slot": c.slot_id, "gap_mm": meta["gap_mm"], "film": m.get("film"),
                                 "nm": m.get("thickness_nm"), "rgb": m.get("rgb"), "si": meta.get("si_brightness"),
                                 "unsafe": False, "flags": ["점 없음"] + list(c.seg_flags)})
            continue
        x0, y0 = int(c.px[0] - R - 2), int(c.px[1] - R - 2)
        x1, y1 = int(c.px[0] + R + 3), int(c.px[1] + R + 3)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        circ = (xx - c.px[0]) ** 2 + (yy - c.px[1]) ** 2 <= R * R
        ok = gt[c.slot_id][y0:y1, x0:x1] & ~clip_gt[y0:y1, x0:x1]
        bad = bool((circ & ~ok).any())
        r_ = rf.get(c.slot_id)
        out["per"][f"{seed}:{c.slot_id}"] = {"review": bool(c.needs_review), "unsafe": bad, "no_point": False,
                                             "rect": bool(r_ is not None and r_.rect_fit is not None and r_.rect_fit.accepted),
                                             "phantom": meta.get("phantom") == c.slot_id}
        if (circ & ~ok).any():
            out["unsafe"] += 1
            out["unsafe_unflagged"] += not c.needs_review
        if c.needs_review or (circ & ~ok).any():
            m = meta.get(c.slot_id, {})
            out["fails"].append({"seed": seed, "slot": c.slot_id, "gap_mm": meta["gap_mm"],
                                 "film": m.get("film"), "nm": m.get("thickness_nm"), "rgb": m.get("rgb"),
                                 "si": meta.get("si_brightness"), "unsafe": bool((circ & ~ok).any()),
                                 "flags": list(c.seg_flags)})
    return out


def _work(args):
    seeds, cfgs = args
    res = []
    for ci, cfg in enumerate(cfgs):
        for s in seeds:
            res.append((ci, s, evaluate_case(s, cfg)))
    return res


def evaluate(cfgs: list[SegmentConfig], seeds: list[int], workers: int = 4) -> list[dict]:
    chunks = [seeds[i::workers] for i in range(workers)]
    with Pool(workers) as pool:
        parts = pool.map(_work, [(c, cfgs) for c in chunks if c])
    agg = [{"n": 0, "review": 0, "unsafe": 0, "unsafe_unflagged": 0, "no_point": 0, "ious": [], "fails": []}
           for _ in cfgs]
    for part in parts:
        for ci, _, o in part:
            for k in ("n", "review", "unsafe", "unsafe_unflagged", "no_point"):
                agg[ci][k] += o[k]
            agg[ci]["ious"] += o["ious"]
            agg[ci]["fails"] += o["fails"]
            agg[ci].setdefault("per", {}).update(o["per"])
    for a in agg:
        a["iou_min"] = round(min(a["ious"]), 3) if a["ious"] else 0.0
        a["iou_mean"] = round(float(np.mean(a["ious"])), 3) if a["ious"] else 0.0
        a["loss"] = 100 * a["unsafe_unflagged"] + a["review"] + 20 * (1 - a["iou_mean"])
    return agg


def summary(a: dict) -> str:
    return (f"시료 {a['n']}  확인필요 {a['review']}  위험(표시없음) {a['unsafe_unflagged']}  "
            f"측정원 밖(표시됨 포함) {a['unsafe']}  점 없음 {a['no_point']}  "
            f"IoU 최소/평균 {a['iou_min']}/{a['iou_mean']}  손실 {a['loss']:.2f}")


def compare(seeds, name):
    """직사각형 보조 검출 끔/켬을 같은 로딩에서 시료별로 비교."""
    base = base_config()
    off, on = evaluate([replace(base, rect_assist=False), replace(base, rect_assist=True)], seeds)
    print(f"[{name} 보조검출 끔] {summary(off)}\n[{name} 보조검출 켬] {summary(on)}")
    cat = {}
    for k, a in off["per"].items():
        b = on["per"].get(k)
        if b is None:
            continue
        if a["review"] and not b["review"]:
            key = "확인→자동승인 (안전)" if not b["unsafe"] else "확인→자동승인 (위험!)"
        elif not a["review"] and b["review"]:
            key = "자동→확인"
        elif a["review"] and b["review"]:
            key = "확인 유지"
        else:
            key = "자동 유지" + (" (위험!)" if b["unsafe"] else "")
        if a["no_point"] and not b["no_point"]:
            cat.setdefault("점 없음→점 생김", []).append(k)
        if b["unsafe"] and b["review"]:
            cat.setdefault("측정원 밖이지만 확인 표시", []).append(k)
        if b["phantom"]:
            cat.setdefault("유령 자리 결과: " + ("확인" if b["review"] else "자동승인(위험!)"), []).append(k)
        cat.setdefault(key, []).append(k)
    for k, v in sorted(cat.items()):
        print(f"  {k}: {len(v)}  {v if len(v) <= 12 else v[:12] + ['…']}")


def base_config() -> SegmentConfig:
    import yaml
    seg = yaml.safe_load((ROOT / "config/default.yaml").read_text(encoding="utf-8"))["segmentation"]
    return SegmentConfig.from_config(seg, UMPP)


def sample_params(rng, center: dict | None = None, scale: float = 1.0) -> dict:
    p = {}
    for k, (lo, hi, is_int) in SPACE.items():
        if center is None:
            v = rng.uniform(lo, hi)
        else:
            v = center[k] + rng.normal(0, 0.15 * scale * (hi - lo))
        v = min(max(v, lo), hi)
        p[k] = int(round(v)) if is_int else round(float(v), 3)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["baseline", "search", "compare"])
    ap.add_argument("--set", default="test", choices=["test", "fresh", "stress"],
                    help="compare 대상: test=시험 로딩(1000~), fresh=새 로딩(2000~), stress=저대비·맞닿음·유령 자리(3000~)")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--train", type=int, default=16, help="학습 로딩 수 (로딩당 18개 시료)")
    ap.add_argument("--test", type=int, default=12, help="시험 로딩 수")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--out", default="sim_result.json")
    a = ap.parse_args()
    if a.mode == "compare":
        start = {"test": 1000, "fresh": 2000, "stress": 3000}[a.set]
        seeds = list(range(start, start + a.n))
        for sd in seeds:
            load_case(sd)
        compare(seeds, a.set)
        return
    train = list(range(a.train))
    test = list(range(1000, 1000 + a.test))
    t0 = time.time()
    for s in train + test:
        load_case(s)
    print(f"가상 로딩 준비 {len(train)}+{len(test)}개 ({time.time() - t0:.0f}s)", flush=True)
    base = base_config()

    if a.mode == "baseline":
        for name, seeds in (("학습", train), ("시험", test)):
            r = evaluate([base], seeds)[0]
            print(f"[{name}] {summary(r)}", flush=True)
            for f in r["fails"]:
                print("   ", json.dumps(f, ensure_ascii=False), flush=True)
        return

    rng = np.random.default_rng(0)
    cur = {k: getattr(base, k) for k in SPACE}
    tried = [cur]
    best_p, best = cur, evaluate([base], train)[0]
    print(f"[현재 설정] {cur}\n   {summary(best)}", flush=True)
    batch = 4
    n_rand = a.trials // 2
    i = 0
    while i < a.trials:
        if i < n_rand:
            ps = [sample_params(rng) for _ in range(batch)]
        else:
            scale = max(0.3, 1 - (i - n_rand) / max(a.trials - n_rand, 1))
            ps = [sample_params(rng, best_p, scale) for _ in range(batch)]
        res = evaluate([replace(base, **p) for p in ps], train)
        for p, r in zip(ps, res):
            tried.append(p)
            mark = ""
            if r["loss"] < best["loss"]:
                best_p, best, mark = p, r, "  ← 최적"
            print(f"[{i + 1:3d}] {p}\n      {summary(r)}{mark}", flush=True)
            i += 1
    print(f"\n최적 파라미터: {best_p}\n[학습] {summary(best)}", flush=True)
    rb, rt = evaluate([base, replace(base, **best_p)], test)
    print(f"[시험·현재 설정] {summary(rb)}\n[시험·학습 결과] {summary(rt)}", flush=True)
    Path(a.out).write_text(json.dumps({
        "best_params": best_p, "base_params": {k: getattr(base, k) for k in SPACE},
        "train": {k: v for k, v in best.items() if k not in ("ious",)},
        "test_base": {k: v for k, v in rb.items() if k not in ("ious",)},
        "test_best": {k: v for k, v in rt.items() if k not in ("ious",)},
    }, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
