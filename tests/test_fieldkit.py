import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "field_kit"))

from apm_point import fieldkit  # noqa: E402


def test_practice_folder_end_to_end(tmp_path):
    import make_practice
    make_practice.main(tmp_path)
    assert fieldkit.main([str(tmp_path)]) == 0
    res = tmp_path / "result"
    rows = list(csv.DictReader(open(res / "points.csv", encoding="utf-8-sig")))
    assert len(rows) == 18
    assert all(r["stage_x_um"] and r["stage_y_um"] for r in rows)
    # 연습 자료의 가짜 스테이지 변환(60 µm/px, 원점 10 mm, 20 mm)과 일치
    r = rows[0]
    assert abs(float(r["stage_x_um"]) - (10000 + 60 * float(r["px_x"]))) < 1.0
    text = (res / "summary.txt").read_text(encoding="utf-8")
    assert "LOT" not in text                         # 공유용 요약에는 시료명(로트) 대신 자리 이름
    assert "um_per_px: auto 60.00" in text and "calibration_check" in text


def test_friendly_errors(tmp_path):
    import shutil
    shutil.copytree(ROOT / "field_kit" / "my_data", tmp_path / "d")
    with pytest.raises(fieldkit.FieldError, match="모서리"):
        fieldkit.build_inputs(tmp_path / "d")
    (tmp_path / "d" / "loading_table.csv").write_text("slot,pos,sample\nA,middle,X\n", encoding="utf-8")
    with pytest.raises(fieldkit.FieldError, match="top 또는 bottom"):
        fieldkit.read_loading_table(tmp_path / "d" / "loading_table.csv")
    p = tmp_path / "cal.csv"
    p.write_text("name,use,px_x,px_y,stage_x_um,stage_y_um\na,fit,0,0,0,0\nb,fit,10,10,1,1\nc,fit,20,20,2,2\n",
                 encoding="utf-8")
    fit, check = fieldkit.read_calibration(p)
    with pytest.raises(fieldkit.FieldError, match="일직선"):
        fieldkit.calibration_report(fit, check)


def test_kit_check_runs():
    import kit
    assert kit.main(["check"]) == 0
