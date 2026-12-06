"""apm-point run --config config/default.yaml --apm-cs req.csv --loading loading.yaml --image platter.png --out out/"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from .calibration import fit_affine
from .holder import Slot, check_against_request, load_slots
from .holder_geometry import HolderGeometry
from .naming import load_apm_cs_csv
from .platter import (Clearance, candidates_from_regions, draw_overlay, draw_regions_overlay,
                      find_candidates)
from .segment import SegmentConfig, segment_samples
from .tree import build_tree
from .validate import load_reference, validate


def run(args) -> int:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    loading = yaml.safe_load(Path(args.loading).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    samples = load_apm_cs_csv(args.apm_cs, cfg["naming"])
    expected = [s.name(cfg["naming"]) for s in samples]
    holder_mode = "holder" in loading
    if holder_mode:
        loaded = {str(k): str(v) for k, v in loading["samples"].items()}
        slots = [Slot(k, (0, 0, 1, 1), v) for k, v in loaded.items()]
    else:
        slots = load_slots(loading)
    problems = check_against_request(slots, expected)
    for p in problems:
        print("[로딩 불일치]", p)
    if problems and not args.force:
        print("의뢰와 로딩 기록이 맞지 않아 중단합니다 (--force 로 무시 가능).")
        return 2

    img = Image.open(args.image)
    rgb = np.asarray(img.convert("RGB"))
    gray = np.asarray(img.convert("L"))
    um_per_px = float(loading["um_per_px"])
    cl = Clearance(**cfg["clearance"])
    pps = int(loading.get("points_per_sample", 1))
    if holder_mode:
        geom = HolderGeometry.from_config(loading["holder"])
        ref = None
        if loading.get("reference_image"):
            ref_path = Path(args.loading).parent / loading["reference_image"]
            ref = np.asarray(Image.open(ref_path).convert("L"))
        else:
            print("[경고] 빈 홀더 기준 영상(reference_image)이 없어 정확도가 크게 떨어집니다.")
        seg_cfg = SegmentConfig.from_config(cfg.get("segmentation", {}), um_per_px)
        regions, info = segment_samples(gray, geom, loaded, seg_cfg, ref, loading.get("exclusions"))
        print("[분리]", {k: v for k, v in info.items() if k != "ncc_used"})
        cands = candidates_from_regions(regions, um_per_px, cl, pps, naming_cfg=cfg["naming"])
        overlay = draw_regions_overlay(rgb, regions, cands, um_per_px, geom)
        for r in regions:
            touch = "-" if r.gap_px is None else f"{r.touching_px}px"
            print(f"  {r.slot_id:4s} {r.name:20s} {r.rect_mm[0]:5.1f}x{r.rect_mm[1]:4.1f} mm "
                  f"직사각형도 {r.rectangularity:.2f} 이웃과 맞닿은 길이 {touch:>6s} {'OK' if r.ok else '확인: ' + '; '.join(r.flags)}")
    else:
        cands = find_candidates(gray, slots, um_per_px, cl, points_per_sample=pps,
                                sample_brighter=bool(loading.get("sample_brighter", True)),
                                naming_cfg=cfg["naming"])
        overlay = draw_overlay(rgb, cands, um_per_px, slots)

    stage = None
    if loading.get("calibration"):
        aff = fit_affine(loading["calibration"])
        print(f"[보정] RMS {aff.rms_mm*1000:.1f} µm, 최대 {aff.max_mm*1000:.1f} µm")
        stage = {c.name: aff.apply(c.px) for c in cands}

    tree = build_tree(cands, stage, cfg, args.recipe or loading.get("recipe"))
    (out / "tree.json").write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8")
    overlay.save(out / "overlay.png")
    for c in cands:
        print(f"{c.name:24s} slot={c.slot_id:6s} px=({c.px[0]:.0f},{c.px[1]:.0f}) "
              f"여유 {c.clearance_um:.0f}/{c.required_um:.0f} µm "
              f"{'확인 필요' if c.needs_review else 'OK'}")
    n_rev = sum(c.needs_review for c in cands)
    print(f"[요약] {len(cands)}점 중 확인 필요 {n_rev}점")

    if args.reference:
        rep = validate(tree, load_reference(args.reference), args.project_dir)
        (out / "validation.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[검증]", "통과" if rep["passed"] else "실패", "→", out / "validation.json")
        return 0 if rep["passed"] else 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="apm-point")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="후보 점 생성 + 트리 초안 + (선택) 검증")
    r.add_argument("--config", required=True)
    r.add_argument("--apm-cs", required=True, help="APM_CS 의뢰 CSV")
    r.add_argument("--loading", required=True, help="로딩 기록 YAML (슬롯·ROI·보정점)")
    r.add_argument("--image", required=True, help="Platter View 원본 이미지")
    r.add_argument("--out", default="out")
    r.add_argument("--recipe", help="승인된 에칭 레시피 키 (loading.yaml 의 recipe 보다 우선)")
    r.add_argument("--reference", help="기존 측정 건 정답 CSV")
    r.add_argument("--project-dir", help="Survey 파일 존재 확인용 Avantage 프로젝트 폴더")
    r.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
