import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from make_dense_holder import make  # noqa: E402

from apm_point.holder_geometry import HolderGeometry
from apm_point.platter import Clearance, candidates_from_regions
from apm_point.segment import SegmentConfig, local_ncc, min_area_rect, phase_correlation_shift, segment_samples

UM = 50
CFG = SegmentConfig(um_per_px=UM, max_size_mm=20)


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


@pytest.fixture(scope="module")
def gap2():
    img, ref, geom, samples, gt = make(gap_px=2, seed=3, n_empty=2)
    regs, info = segment_samples(img, HolderGeometry.from_config(geom), samples, CFG, ref)
    return img, gt, samples, regs, info


def test_geometry_labels_and_subslots():
    g = HolderGeometry.from_config({"corners_px": {"tl": [0, 0], "tr": [300, 0], "br": [300, 300], "bl": [0, 300]}})
    top = g.subslot_polygon("E-T")
    bot = g.subslot_polygon("E-B")
    assert top[:, 0].min() == pytest.approx(100) and top[:, 1].max() == pytest.approx(150)
    assert bot[:, 1].min() == pytest.approx(150) and bot[:, 1].max() == pytest.approx(200)
    with pytest.raises(ValueError):
        g.subslot_polygon("E-X")


def test_phase_correlation_recovers_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(128, 128))
    b = np.roll(a, (-3, 2), axis=(0, 1))
    assert phase_correlation_shift(a, b) == (3, -2)


def test_ncc_high_on_same_texture_low_on_flat():
    rng = np.random.default_rng(1)
    t = rng.normal(100, 10, (64, 64))
    flat = np.full((64, 64), 60.0) + rng.normal(0, 1, (64, 64))
    assert np.median(local_ncc(t * 1.05 + 3, t)) > 0.9
    assert abs(np.median(local_ncc(flat, t))) < 0.3


def test_min_area_rect_of_axis_aligned_box():
    m = np.zeros((50, 80), bool)
    m[10:30, 10:70] = True
    L, S, _ = min_area_rect(m)
    assert L == pytest.approx(60, abs=1) and S == pytest.approx(20, abs=1)


def test_dense_2px_gap_all_separated(gap2):
    _, gt, samples, regs, info = gap2
    assert info["method"] == "reference-difference" and not info["missing"]
    assert len(regs) == len(samples) == 16
    for r in regs:
        assert iou(r.mask, gt[r.slot_id]) > 0.9, r.slot_id
        assert r.ok, (r.slot_id, r.flags)


def test_usable_never_on_other_sample(gap2):
    _, gt, _, regs, _ = gap2
    for r in regs:
        others = np.logical_or.reduce([g for k, g in gt.items() if k != r.slot_id])
        assert not (r.usable & others).any(), r.slot_id


def test_points_inside_own_sample_with_clearance(gap2):
    img, gt, _, regs, _ = gap2
    cl = Clearance(spot_um=400, etch_raster_um=1000, safety_um=100)
    cands = candidates_from_regions(regs, UM, cl)
    yy, xx = np.indices(img.shape)
    R = cl.required_radius_um() / UM
    for c in cands:
        assert c.ok
        circ = (xx - c.px[0]) ** 2 + (yy - c.px[1]) ** 2 <= R * R
        assert not (circ & ~gt[c.slot_id]).any(), c.slot_id


def test_touching_samples_are_flagged_or_safe():
    """간격 0 px(맞닿음): 경계가 틀릴 수 있으므로, 다른 시료를 침범한 경우는 반드시 플래그가 있어야 한다."""
    img, ref, geom, samples, gt = make(gap_px=0, seed=2, n_empty=0)
    regs, _ = segment_samples(img, HolderGeometry.from_config(geom), samples, CFG, ref)
    for r in regs:
        others = np.logical_or.reduce([g for k, g in gt.items() if k != r.slot_id])
        if (r.usable & others).any():
            assert r.flags, r.slot_id


def test_missing_sample_is_flagged():
    img, ref, geom, samples, gt = make(gap_px=2, seed=4, n_empty=1)
    all_ids = [f"{l}-{s}" for l in "ABCDEFGHI" for s in "TB"]
    empty = next(i for i in all_ids if i not in samples)
    samples = dict(samples)
    samples[empty] = "GHOST_W01_C"     # 로딩 기록에는 있는데 실제로는 빈 자리
    regs, info = segment_samples(img, HolderGeometry.from_config(geom), samples, CFG, ref)
    ghost = next(r for r in regs if r.slot_id == empty)
    assert not ghost.ok and empty in info["missing"]
