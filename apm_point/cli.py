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
from .segment import SegmentConfig, align_reference, segment_samples
from .tree import build_tree
from .validate import load_reference, validate


def write_summary(path: Path, cands, regions=None, info=None) -> None:
    """이미지 없이 공유할 수 있는 텍스트 요약 (시료명·좌표·판정·사유만, 영상 정보 없음)."""
    lines = []
    if info:
        lines.append(f"method: {info.get('method')}  noise_sigma: {info.get('noise_sigma')}  "
                     f"shift_px: {info.get('reference_shift_px')}  clip_px: {info.get('clip_px')}")
        lines.append(f"fg_noise_sigma: {info.get('fg_noise_sigma')}")
        if info.get("pair_boundary"):
            lines.append("pair_boundary (evidence/uncertainty_px): " + ", ".join(
                f"{k}={v['evidence']}/{v['uncertainty_px']}" for k, v in info["pair_boundary"].items()))
    if regions:
        lines.append("slot\tsample\tsize_mm\trect\ttouch_px\tclip_px\tflags\tnotes")
        for r in regions:
            lines.append(f"{r.slot_id}\t{r.name}\t{r.rect_mm[0]:.1f}x{r.rect_mm[1]:.1f}\t{r.rectangularity:.2f}\t"
                         f"{r.touching_px}\t{r.clip_px}\t{'; '.join(r.flags) or 'OK'}\t{'; '.join(r.notes)}")
    lines.append("point\tslot\tclearance_um\trequired_um\tneeds_review")
    for c in cands:
        lines.append(f"{c.name}\t{c.slot_id}\t{c.clearance_um:.0f}\t{c.required_um:.0f}\t{c.needs_review}")
    n_rev = sum(c.needs_review for c in cands)
    lines.append(f"summary: {len(cands)} points, {n_rev} need review")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args) -> int:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    loading = yaml.safe_load(Path(args.loading).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.apm_cs:
        samples = load_apm_cs_csv(args.apm_cs, cfg["naming"])
        expected = [s.name(cfg["naming"]) for s in samples]
    else:
        expected = None
        print("[안내] 의뢰 파일 없이 실행합니다: 로딩표의 시료명을 그대로 씁니다.")
    holder_mode = "holder" in loading
    if holder_mode:
        loaded = {str(k): str(v) for k, v in loading["samples"].items()}
        slots = [Slot(k, (0, 0, 1, 1), v) for k, v in loaded.items()]
    else:
        slots = load_slots(loading)
    problems = [] if expected is None else check_against_request(slots, expected)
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
    coord_shift = (0.0, 0.0)   # 기준(빈 홀더) 영상 좌표 → 이번 영상 좌표 (dx, dy)
    if holder_mode:
        ref = None
        if loading.get("reference_image"):
            ref_path = Path(args.loading).parent / loading["reference_image"]
            ref = np.asarray(Image.open(ref_path).convert("RGB"))   # 컬러: 구리색 클립 검출에 필요
        else:
            print("[경고] 빈 홀더 기준 영상(reference_image)이 없어 정확도가 크게 떨어집니다.")
        hcfg = dict(loading["holder"])
        if loading.get("coords_on") == "reference":
            if ref is None:
                print("[중단] coords_on: reference 인데 빈 홀더 영상이 없습니다.")
                return 2
            # 모서리·보정점을 빈 홀더 사진에서 읽은 경우: 이번 사진에서 홀더가 옮겨 간 만큼 같이 옮긴다
            _, (dy, dx) = align_reference(rgb, ref)
            coord_shift = (float(dx), float(dy))
            hcfg["corners_px"] = {k: [v[0] + dx, v[1] + dy] for k, v in hcfg["corners_px"].items()}
            print(f"[정렬] 빈 홀더 사진 대비 이번 사진의 홀더 이동 (가로 {dx}, 세로 {dy}) px")
        geom = HolderGeometry.from_config(hcfg)
        seg_cfg = SegmentConfig.from_config(cfg.get("segmentation", {}), um_per_px)
        regions, info = segment_samples(rgb, geom, loaded, seg_cfg, ref, loading.get("exclusions"))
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
        sx, sy = coord_shift
        aff = fit_affine([{"px": [p["px"][0] + sx, p["px"][1] + sy], "stage": p["stage"]}
                          for p in loading["calibration"]])
        print(f"[보정] RMS {aff.rms_mm*1000:.1f} µm, 최대 {aff.max_mm*1000:.1f} µm")
        stage = {c.name: aff.apply(c.px) for c in cands}

    recipe = args.recipe or loading.get("recipe") or next(iter(cfg.get("recipes", {})), None)
    tree = build_tree(cands, stage, cfg, recipe)
    (out / "tree.json").write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8")
    overlay.save(out / "overlay.png")
    for c in cands:
        print(f"{c.name:24s} slot={c.slot_id:6s} px=({c.px[0]:.0f},{c.px[1]:.0f}) "
              f"여유 {c.clearance_um:.0f}/{c.required_um:.0f} µm "
              f"{'확인 필요' if c.needs_review else 'OK'}")
    n_rev = sum(c.needs_review for c in cands)
    print(f"[요약] {len(cands)}점 중 확인 필요 {n_rev}점")
    write_summary(out / "summary.txt", cands, holder_mode and regions or None, holder_mode and info or None)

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
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--apm-cs", help="APM_CS 의뢰 CSV")
    g.add_argument("--no-request", action="store_true", help="의뢰 파일 없이 로딩표 시료명 사용")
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
