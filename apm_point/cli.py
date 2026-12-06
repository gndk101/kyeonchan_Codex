"""apm-point run --config config/default.yaml --apm-cs req.csv --loading loading.yaml --image platter.png --out out/"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from .calibration import fit_affine
from .holder import check_against_request, load_slots
from .naming import load_apm_cs_csv
from .platter import Clearance, draw_overlay, find_candidates
from .tree import build_tree
from .validate import load_reference, validate


def run(args) -> int:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    loading = yaml.safe_load(Path(args.loading).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    samples = load_apm_cs_csv(args.apm_cs, cfg["naming"])
    expected = [s.name(cfg["naming"]) for s in samples]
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
    cands = find_candidates(gray, slots, um_per_px, cl,
                            points_per_sample=int(loading.get("points_per_sample", 1)),
                            sample_brighter=bool(loading.get("sample_brighter", True)),
                            naming_cfg=cfg["naming"])

    stage = None
    if loading.get("calibration"):
        aff = fit_affine(loading["calibration"])
        print(f"[보정] RMS {aff.rms_mm*1000:.1f} µm, 최대 {aff.max_mm*1000:.1f} µm")
        stage = {c.name: aff.apply(c.px) for c in cands}

    tree = build_tree(cands, stage, cfg, args.recipe or loading.get("recipe"))
    (out / "tree.json").write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8")
    draw_overlay(rgb, cands, um_per_px, slots).save(out / "overlay.png")
    for c in cands:
        print(f"{c.name:24s} slot={c.slot_id:6s} px=({c.px[0]:.0f},{c.px[1]:.0f}) "
              f"여유 {c.clearance_um:.0f}/{c.required_um:.0f} µm {'OK' if c.ok else '부족'}")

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
