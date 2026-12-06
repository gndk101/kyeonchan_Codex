"""현장 키트: 엑셀로 채울 수 있는 파일들이 든 폴더 하나로 실행한다.

폴더 안 파일 (이름 고정, 영문):
  holder.yaml          홀더 정보 (홀더마다 한 번): um_per_px, 네 모서리 픽셀, 칸 이름 순서
  loading_table.csv    이번 로딩: slot(A~I), pos(top/bottom), sample(시료명)
  platter.(png|bmp|jpg|tif)        이번 로딩 Platter View 원본
  empty_holder.(png|bmp|jpg|tif)   같은 홀더를 비운 상태의 Platter View
  calibration.csv      (선택) 대응점: name, use(fit/check), px_x, px_y, stage_x_um, stage_y_um
  request.csv          (선택) APM_CS 의뢰 내보내기 — 있으면 로딩표와 시료명을 대조

결과는 폴더 안 result/ 에 쓴다:
  overlay.png  (눈으로 확인), points.csv (Avantage 입력용 µm 좌표), tree.json, summary.txt (공유용 텍스트)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import yaml

from .calibration import fit_affine

IMG_EXT = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")
POS = {"top": "T", "t": "T", "위": "T", "c": "T", "bottom": "B", "b": "B", "아래": "B", "e": "B"}


class FieldError(Exception):
    """사용자에게 그대로 보여 줄 쉬운 오류 문장."""


def _find_image(folder: Path, stem: str) -> Path:
    for ext in IMG_EXT:
        for p in (folder / f"{stem}{ext}", folder / f"{stem}{ext.upper()}"):
            if p.exists():
                return p
    raise FieldError(f"'{stem}' 영상이 없습니다. 폴더에 {stem}.png (또는 .bmp/.jpg/.tif) 로 넣어 주세요.")


def _read_csv(path: Path) -> list[dict]:
    for enc in ("utf-8-sig", "cp949"):          # 엑셀 저장 형식(UTF-8 / 한국어 ANSI) 둘 다
        try:
            with open(path, newline="", encoding=enc) as fh:
                rows = [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
                        for r in csv.DictReader(fh)]
            return [r for r in rows if any(r.values())]
        except UnicodeDecodeError:
            continue
    raise FieldError(f"{path.name} 을(를) 읽을 수 없습니다. 엑셀에서 'CSV UTF-8' 로 다시 저장해 주세요.")


def read_loading_table(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FieldError("loading_table.csv 가 없습니다. 이번 로딩의 칸·위치·시료명을 적어 주세요.")
    samples: dict[str, str] = {}
    for i, r in enumerate(_read_csv(path), start=2):
        slot, pos, name = r.get("slot", "").upper(), r.get("pos", "").lower(), r.get("sample", "")
        if not name:
            continue                               # 빈 자리
        if len(slot) != 1 or pos not in POS:
            raise FieldError(f"loading_table.csv {i}번째 줄: slot 은 A~I, pos 는 top 또는 bottom 이어야 합니다 "
                             f"(지금: slot='{slot}', pos='{pos}').")
        sid = f"{slot}-{POS[pos]}"
        if sid in samples:
            raise FieldError(f"loading_table.csv: {slot} {pos} 자리가 두 번 적혀 있습니다.")
        samples[sid] = name
    if not samples:
        raise FieldError("loading_table.csv 에 시료가 하나도 없습니다.")
    return samples


def read_calibration(path: Path) -> tuple[list[dict], list[dict]]:
    """반환: (보정에 쓸 점, 확인용 점). 스테이지 값은 µm 로 적고 mm 로 바꿔 돌려준다."""
    if not path.exists():
        return [], []
    fit, check = [], []
    for i, r in enumerate(_read_csv(path), start=2):
        if not any(r.get(k) for k in ("px_x", "px_y", "stage_x_um", "stage_y_um")):
            continue                               # 아직 안 채운 줄
        try:
            p = {"name": r.get("name") or f"row{i}",
                 "px": [float(r["px_x"]), float(r["px_y"])],
                 "stage": [float(r["stage_x_um"]) / 1000.0, float(r["stage_y_um"]) / 1000.0]}
        except (KeyError, ValueError):
            raise FieldError(f"calibration.csv {i}번째 줄에 빈 칸이나 숫자가 아닌 값이 있습니다.") from None
        (check if r.get("use", "fit").lower().startswith("c") else fit).append(p)
    return fit, check


def calibration_report(fit: list[dict], check: list[dict]) -> tuple[object, list[str]]:
    lines: list[str] = []
    if not fit:
        lines.append("calibration: none (스테이지 좌표 없이 픽셀 위치만 출력)")
        return None, lines
    if len(fit) < 3:
        raise FieldError(f"calibration.csv: 보정용(use=fit) 점이 {len(fit)}개입니다. 일직선 위에 있지 않은 3개 이상이 필요합니다.")
    try:
        aff = fit_affine(fit)
    except ValueError:
        raise FieldError("calibration.csv: 보정용 점들이 거의 일직선 위에 있습니다. 홀더의 서로 다른 모서리 쪽 점을 골라 주세요.") from None
    lines.append(f"calibration: fit_points {len(fit)}  rms_um {aff.rms_mm * 1000:.1f}  max_um {aff.max_mm * 1000:.1f}")
    for p in check:
        x, y = aff.apply(tuple(p["px"]))
        err = math.hypot(x - p["stage"][0], y - p["stage"][1]) * 1000
        lines.append(f"calibration_check: {p['name']}  error_um {err:.1f}")
    if not check:
        lines.append("calibration_check: none (보정에 쓰지 않은 확인용 점을 1개 이상 넣는 것을 권장)")
    return aff, lines


def build_inputs(folder: Path) -> tuple[Path, Path, list[str]]:
    """폴더 → (생성한 loading.yaml, platter 영상, 보정 보고 줄)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FieldError(f"폴더가 없습니다: {folder}")
    hp = folder / "holder.yaml"
    if not hp.exists():
        raise FieldError("holder.yaml 이 없습니다. 예시 폴더의 holder.yaml 을 복사해 값을 바꿔 주세요.")
    holder = yaml.safe_load(hp.read_text(encoding="utf-8")) or {}
    if "corners_px" not in holder:
        raise FieldError("holder.yaml 에 'corners_px'(홀더 네 모서리 픽셀) 가 없습니다.")
    cp = holder["corners_px"]
    try:
        pts = [cp[k] for k in ("tl", "tr", "br", "bl")]
        if all(float(v) == 0 for p in pts for v in p):
            raise FieldError("holder.yaml 의 홀더 네 모서리(corners_px)를 아직 적지 않았습니다 (모두 0).")
    except (KeyError, TypeError, ValueError):
        raise FieldError("holder.yaml 의 corners_px 는 tl, tr, br, bl 네 줄에 [가로, 세로] 숫자로 적어 주세요.") from None
    platter = _find_image(folder, "platter")
    empty = _find_image(folder, "empty_holder")
    samples = read_loading_table(folder / "loading_table.csv")
    fit, check = read_calibration(folder / "calibration.csv")
    aff, cal_lines = calibration_report(fit, check)
    upp = holder.get("um_per_px", "auto")
    if str(upp).lower() == "auto":
        if aff is None:
            raise FieldError("holder.yaml 의 um_per_px 가 auto 인데 calibration.csv 보정점이 없습니다. "
                             "보정점 3개 이상을 넣거나 um_per_px 숫자를 적어 주세요.")
        upp = math.sqrt(abs(np.linalg.det(aff.m[:, :2]))) * 1000.0
        cal_lines.append(f"um_per_px: auto {upp:.2f} (보정점에서 계산)")
    else:
        upp = float(upp)
        if aff is not None:
            est = math.sqrt(abs(np.linalg.det(aff.m[:, :2]))) * 1000.0
            cal_lines.append(f"um_per_px: given {upp:.2f}  from_calibration {est:.2f}")

    out = folder / "result"
    out.mkdir(exist_ok=True)
    loading = {
        "um_per_px": float(upp),
        "points_per_sample": int(holder.get("points_per_sample", 1)),
        "holder": {"corners_px": holder["corners_px"], "labels": str(holder.get("labels", "ABCDEFGHI")),
                   "rows": int(holder.get("rows", 3)), "cols": int(holder.get("cols", 3))},
        "reference_image": str(Path("..") / empty.name),
        "coords_on": "reference",          # 모서리·보정점은 빈 홀더 사진에서 읽음
        "samples": samples,
    }
    if holder.get("recipe"):
        loading["recipe"] = str(holder["recipe"])
    if fit:
        loading["calibration"] = [{"px": p["px"], "stage": p["stage"]} for p in fit]
    (out / ".names.json").write_text(json.dumps(samples, ensure_ascii=False), encoding="utf-8")
    lp = out / "loading_generated.yaml"
    lp.write_text(yaml.safe_dump(loading, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return lp, platter, cal_lines


def write_points_csv(out: Path, tree: dict) -> None:
    """Avantage Point Object 창에 옮겨 적기 쉬운 표 (µm)."""
    rows = []
    for node in tree.get("experiment", {}).get("points", []):
        st = node.get("stage_mm")
        px = node.get("platter_px") or ["", ""]
        reasons = list(node.get("segmentation_flags") or [])
        if not node.get("clearance_ok", True):
            reasons.append(f"여유 부족 {node.get('clearance_um')}/{node.get('required_um')} µm")
        rows.append({
            "order": len(rows) + 1,
            "point_name": node.get("name"),
            "slot": node.get("slot"),
            "stage_x_um": "" if not st else f"{st[0] * 1000:.1f}",
            "stage_y_um": "" if not st else f"{st[1] * 1000:.1f}",
            "check_needed": "YES" if node.get("needs_review") else "",
            "reason": "; ".join(reasons),
            "px_x": px[0], "px_y": px[1],
        })
    with open(out / "points.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["order"])
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    from .cli import main as cli_main

    ap = argparse.ArgumentParser(prog="apm-point-folder", description="현장 키트 폴더 하나로 실행")
    ap.add_argument("folder")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "config" / "default.yaml"))
    a = ap.parse_args(argv)
    folder = Path(a.folder)
    try:
        lp, platter, cal_lines = build_inputs(folder)
    except FieldError as e:
        print("\n[입력 확인 필요]", e)
        return 2
    for line in cal_lines:
        print("[보정]", line)
    out = folder / "result"
    args = ["run", "--config", a.config, "--loading", str(lp), "--image", str(platter), "--out", str(out)]
    req = folder / "request.csv"
    use_req = req.exists()
    if use_req:
        from .naming import load_apm_cs_csv
        cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
        try:
            load_apm_cs_csv(req, cfg["naming"])
        except KeyError as e:
            print(f"[안내] request.csv 의 열 이름이 설정과 달라 의뢰 대조를 건너뜁니다: {e}")
            print("       (열 이름 첫 줄을 Claude 에게 알려 주시면 맞춰 드립니다)")
            use_req = False
    args += ["--apm-cs", str(req)] if use_req else ["--no-request"]
    rc = cli_main(args)
    if (out / "tree.json").exists():
        tree = json.loads((out / "tree.json").read_text(encoding="utf-8"))
        write_points_csv(out, tree)
        s = out / "summary.txt"
        if s.exists():
            text = s.read_text(encoding="utf-8") + "\n".join(cal_lines) + "\n"
            names = json.loads((out / ".names.json").read_text(encoding="utf-8"))
            for sid, name in sorted(names.items(), key=lambda kv: -len(kv[1])):   # 시료명(로트 번호) 대신 자리 이름
                text = text.replace(name, f"sample_{sid}")
            s.write_text(text, encoding="utf-8")
    print(f"\n결과 폴더: {out.resolve()}")
    print("  overlay.png  — 그림으로 확인 (초록 = 자동 OK, 주황/빨강 = 사람이 확인)")
    print("  points.csv   — Avantage 에 넣을 좌표(µm)")
    print("  summary.txt  — Claude 에게 보낼 텍스트 (영상 없음)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
