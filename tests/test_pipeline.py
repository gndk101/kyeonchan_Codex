import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from apm_point.calibration import fit_affine
from apm_point.holder import Slot, check_against_request
from apm_point.naming import Sample, point_names, record_to_sample
from apm_point.platter import Clearance, find_candidates
from apm_point.validate import validate

NAMING = {"fields": {"lot_id": "LotID", "wafer": "WaferNo", "cut": "CutPosition"},
          "format": "{lot}_W{wafer:02d}_{cut}", "point_suffix": "_P{idx:02d}"}
ROOT = Path(__file__).resolve().parents[1]


def test_naming_from_record():
    s = record_to_sample({"LotID": "LOT123", "WaferNo": "W7", "CutPosition": "e"}, NAMING["fields"])
    assert s.name(NAMING) == "LOT123_W07_E"


def test_invalid_cut_rejected():
    with pytest.raises(ValueError):
        record_to_sample({"LotID": "L", "WaferNo": "1", "CutPosition": "X"}, NAMING["fields"])


def test_point_suffix_only_when_multiple():
    assert point_names("A", 1) == ["A"]
    assert point_names("A", 2, NAMING) == ["A_P01", "A_P02"]


def test_loading_mismatch_detected():
    slots = [Slot("L", (0, 0, 10, 10), "LOT_W01_C"), Slot("R", (0, 0, 10, 10), "LOT_W01_C")]
    probs = check_against_request(slots, ["LOT_W01_C", "LOT_W01_E"])
    assert any("여러 슬롯" in p for p in probs) and any("LOT_W01_E" in p for p in probs)


def test_clearance_uses_etch_circumradius():
    c = Clearance(spot_um=400, etch_raster_um=2000, safety_um=0)
    assert c.required_radius_um() == pytest.approx(1000 * math.sqrt(2))


def test_candidate_avoids_clip_and_edges():
    img = np.full((200, 200), 30, np.uint8)
    img[20:180, 20:180] = 200
    slot = Slot("A", (0, 0, 200, 200), "S", exclusions=((20, 20, 100, 180),))  # 왼쪽 절반 클립
    (c,) = find_candidates(img, [slot], um_per_px=10, clearance=Clearance(100, 300))
    assert c.px[0] > 110 and c.ok


def test_candidate_flagged_when_sample_too_small():
    img = np.full((100, 100), 30, np.uint8)
    img[40:60, 40:60] = 200  # 20 px * 10 µm = 200 µm 조각
    (c,) = find_candidates(img, [Slot("A", (0, 0, 100, 100), "S")], 10, Clearance(100, 2000))
    assert not c.ok


def test_affine_recovers_transform():
    pairs = [{"px": p, "stage": (5 + 0.05 * p[0], 30 - 0.05 * p[1])}
             for p in [(0, 0), (800, 0), (0, 400), (400, 200)]]
    aff = fit_affine(pairs)
    assert aff.apply((200, 100)) == pytest.approx((15.0, 25.0))
    assert aff.rms_mm < 1e-9


def test_validate_detects_swapped_names():
    tree = {"experiment": {"points": [
        {"name": "L_C", "stage_mm": [10, 10], "clearance_ok": True},
        {"name": "L_E", "stage_mm": [30, 10], "clearance_ok": True}]}}
    ref = [{"name": "L_E", "stage_x_mm": 10.1, "stage_y_mm": 10},
           {"name": "L_C", "stage_x_mm": 30.0, "stage_y_mm": 10}]
    assert validate(tree, ref, None)["passed"] is False


def test_end_to_end_synthetic(tmp_path):
    data = tmp_path / "syn"
    subprocess.run([sys.executable, str(ROOT / "examples/make_synthetic.py"), str(data)], check=True)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "apm_point.cli", "run",
                        "--config", str(ROOT / "config/default.yaml"),
                        "--apm-cs", str(data / "apm_cs.csv"), "--loading", str(data / "loading.yaml"),
                        "--image", str(data / "platter.png"), "--out", str(out),
                        "--reference", str(data / "reference.csv"), "--project-dir", str(data / "project")],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (out / "overlay.png").exists() and (out / "tree.json").exists()
