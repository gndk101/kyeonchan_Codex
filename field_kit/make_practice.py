"""연습용 가상 자료 폴더 만들기 (실제 장비 자료 아님).

python field_kit/make_practice.py field_kit/practice
"""
import csv
import sys
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT))
from make_real_layout import make_real  # noqa: E402


def fake_stage_um(x, y):
    """연습용 가짜 스테이지 좌표: 픽셀 60 µm, 원점 (10 mm, 20 mm). 실제 장비와 무관."""
    return 10000 + 60.0 * x, 20000 + 60.0 * y


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    img, ref, geom, samples, _ = make_real(gap_mm=0.2, seed=7, films=True, n_empty=0)
    # 현장처럼 모서리·표식은 빈 홀더 사진에서 읽는다: 빈 홀더 사진 속 홀더 위치로 옮겨 적는다
    from apm_point.segment import align_reference
    _, (dy, dx) = align_reference(img, ref)
    dy, dx = int(dy), int(dx)
    geom = dict(geom, corners_px={k: [float(v[0]) - dx, float(v[1]) - dy] for k, v in geom["corners_px"].items()})
    Image.fromarray(img).save(out / "platter.png")
    Image.fromarray(ref).save(out / "empty_holder.png")
    (out / "holder.yaml").write_text(
        "# 연습용 값입니다. 실제 홀더는 안내서 3단계에서 직접 잽니다.\n" +
        yaml.safe_dump({"um_per_px": "auto", "corners_px": geom["corners_px"],
                        "labels": geom.get("labels", "ABCDEFGHI")}, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    with open(out / "loading_table.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["slot", "pos", "sample"])
        for sid, name in samples.items():
            w.writerow([sid[0], "top" if sid.endswith("T") else "bottom", name])
    c = geom["corners_px"]
    rows = [("corner_TL", "fit", c["tl"]), ("corner_TR", "fit", c["tr"]),
            ("corner_BR", "fit", c["br"]), ("corner_BL", "check", c["bl"])]
    with open(out / "calibration.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "use", "px_x", "px_y", "stage_x_um", "stage_y_um"])
        for name, use, (x, y) in rows:
            sx, sy = fake_stage_um(x + dx, y + dy)     # 가짜 스테이지는 이번 사진 기준 픽셀로 정의
            w.writerow([name, use, round(x), round(y), round(sx, 1), round(sy, 1)])
    print("연습 자료를 만들었습니다:", out.resolve())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent / "practice"))
