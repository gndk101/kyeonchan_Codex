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
    yy, xx = np.indices(img.shape[:2])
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


def test_homography_handles_perspective():
    # 사다리꼴(원근)로 보인 홀더: 네 모서리는 정확히 맞고, 먼 쪽(좁은 위쪽) 절반이 짧게 보이므로
    # 홀더 중심은 이미지 중간(150)보다 위에 찍힌다. 쌍선형 보간은 150 을 준다.
    g = HolderGeometry.from_config({"corners_px": {"tl": [100, 0], "tr": [200, 0], "br": [300, 300], "bl": [0, 300]}})
    for uv, xy in [((0, 0), (100, 0)), ((1, 0), (200, 0)), ((1, 1), (300, 300)), ((0, 1), (0, 300))]:
        assert g.to_px(*uv) == pytest.approx(xy)
    assert g.to_px(0.5, 0.5)[1] < 140


@pytest.fixture(scope="module")
def clipped():
    img, ref, geom, samples, gt = make(gap_px=2, seed=5, n_empty=2, clips=True)
    regs, info = segment_samples(img, HolderGeometry.from_config(geom), samples, CFG, ref)
    return img, gt, regs, info


def test_clips_detected_and_not_flagged(clipped):
    img, gt, regs, info = clipped
    assert info["clip_px"] > 0
    for r in regs:
        assert r.ok, (r.slot_id, r.flags)
        assert r.clip_px > 0, r.slot_id


def test_usable_area_keeps_away_from_clips(clipped):
    from scipy import ndimage
    from apm_point.segment import copper_mask
    img, gt, regs, _ = clipped
    near_clip = ndimage.distance_transform_edt(~copper_mask(img)) * UM < CFG.clip_keepout_um
    for r in regs:
        assert not (r.usable & near_clip).any(), r.slot_id


def test_points_with_clips_stay_inside_sample(clipped):
    img, gt, regs, _ = clipped
    cl = Clearance(spot_um=400, etch_raster_um=1000, safety_um=100)
    yy, xx = np.indices(img.shape[:2])
    R = cl.required_radius_um() / UM
    for c in candidates_from_regions(regs, UM, cl):
        circ = (xx - c.px[0]) ** 2 + (yy - c.px[1]) ** 2 <= R * R
        assert not (circ & ~gt[c.slot_id]).any(), c.slot_id


# ---- 현장 배치(엇갈린 위/아래 시료, 세로 클립) ----
from make_real_layout import make_real  # noqa: E402

SITE_CFG = SegmentConfig(um_per_px=60, clip_prior={"T": "left", "B": "right"})


@pytest.fixture(scope="module")
def site():
    img, ref, geom, samples, gt = make_real(um_per_px=60, gap_mm=0.3, seed=1, n_empty=2)
    regs, info = segment_samples(img, HolderGeometry.from_config(geom), samples, SITE_CFG, ref)
    return img, gt, regs, info


def test_site_layout_samples_recovered(site):
    from apm_point.segment import copper_mask
    img, gt, regs, _ = site
    cm = copper_mask(img)
    for r in regs:
        g = gt[r.slot_id] & ~cm
        assert iou(r.mask, g) > 0.85, r.slot_id


def test_site_layout_points_avoid_clip_end_and_edges(site):
    from apm_point.segment import copper_mask
    img, gt, regs, _ = site
    cm = copper_mask(img)
    cl = Clearance(spot_um=400, etch_raster_um=2000, safety_um=200)
    yy, xx = np.indices(img.shape[:2])
    R = cl.required_radius_um() / 60
    for c in candidates_from_regions(regs, 60, cl):
        circ = (xx - c.px[0]) ** 2 + (yy - c.px[1]) ** 2 <= R * R
        assert not (circ & ~(gt[c.slot_id] & ~cm)).any(), c.slot_id


def test_site_layout_clip_prior_excludes_expected_end(site):
    """위 시료는 왼쪽 끝, 아래 시료는 오른쪽 끝 clip_zone 안에 측정 가능 면이 없어야 한다."""
    _, gt, regs, _ = site
    zone_px = SITE_CFG.clip_zone_um / 60
    for r in regs:
        if not r.usable.any():
            continue
        xs = np.nonzero(gt[r.slot_id])[1]
        ux = np.nonzero(r.usable)[1]
        if r.slot_id.endswith("-T"):
            assert ux.min() > xs.min() + zone_px - 2, r.slot_id
        else:
            assert ux.max() < xs.max() - zone_px + 2, r.slot_id


# ---------------------------------------------------------------- 박막 간섭색 시료 (가상 18개 로딩)
from make_real_layout import make_real  # noqa: E402
from thinfilm import film_rgb  # noqa: E402


def _hsv(rgb):
    import colorsys
    return colorsys.rgb_to_hsv(*(np.asarray(rgb, float) / 255))


def test_thinfilm_colors_follow_oxide_color_chart():
    h, s, _ = _hsv(film_rgb(2, "SiO2"))
    assert s < 0.15                                   # 맨 Si(자연 산화막): 회색
    h, s, _ = _hsv(film_rgb(110, "SiO2"))
    assert 200 / 360 < h < 260 / 360 and s > 0.3     # ~100 nm: 짙은 파랑/보라
    h, s, _ = _hsv(film_rgb(225, "SiO2"))
    assert 5 / 360 < h < 50 / 360 and s > 0.3        # ~225 nm: 금색 → 구리색 클립과 색이 겹침


def test_exposure_ratio_is_not_quantized():
    from apm_point.segment import _exposure_ratio
    rng = np.random.default_rng(0)
    b = np.clip(95 + rng.normal(0, 4, (200, 200, 3)), 0, 255).round()
    a = np.clip(b * 0.961 + rng.normal(0, 3, b.shape), 0, 255).round()
    r = _exposure_ratio(a, b, np.ones((200, 200), bool))
    assert np.all(np.abs(r - 0.961) < 0.005)


def _film_case(plan, gap_mm=0.1, si=150, seed=0):
    img, ref, geom, samples, gt, meta = make_real(um_per_px=60, gap_mm=gap_mm, seed=seed, films=True,
                                                  si_brightness=si, film_plan=plan, return_meta=True)
    regs, info = segment_samples(img, HolderGeometry.from_config(geom), samples, SITE_CFG, ref)
    return regs, gt, meta


def _check_points_safe(regs, gt, clip_gt):
    cl = Clearance(spot_um=400, etch_raster_um=2000, safety_um=200)
    R = cl.required_radius_um() / 60
    for c in candidates_from_regions(regs, 60, cl):
        if c.needs_review or not np.isfinite(c.px[0]):
            continue
        yy, xx = np.mgrid[: gt[c.slot_id].shape[0], : gt[c.slot_id].shape[1]]
        circ = (xx - c.px[0]) ** 2 + (yy - c.px[1]) ** 2 <= R * R
        assert not (circ & ~(gt[c.slot_id] & ~clip_gt)).any(), c.slot_id


def test_gold_films_are_not_taken_for_copper_clips():
    plan = [("SiO2", 225.0)] * 9                      # 18개 모두 금색 막
    regs, gt, meta = _film_case(plan)
    assert len(regs) == 18
    for r in regs:
        g = gt[r.slot_id] & ~meta["clip_mask"]
        iou = (r.mask & g).sum() / (r.mask | g).sum()
        assert iou > 0.85, (r.slot_id, iou)
        assert not any("클립이 보이지" in f for f in r.flags), (r.slot_id, r.flags)
    _check_points_safe(regs, gt, meta["clip_mask"])


def test_touching_same_wafer_pair_located_by_color_step():
    # C/E 조각이 간격 없이 맞닿아도 막 두께 차이에 따른 색 단차로 경계를 찾는다
    plan = [("SiO2", 120.0), ("Si3N4", 300.0), ("SiO2", 500.0)] * 3
    regs, gt, meta = _film_case(plan, gap_mm=0.0)
    review = [r.slot_id for r in regs if r.flags]
    assert len(review) <= 2, review
    _check_points_safe(regs, gt, meta["clip_mask"])


# ---------------------------------------------------------------- 직사각형 보조 검출 회귀 사례
def _sim_case(seed, tmp_path):
    import sim_train
    sim_train.CACHE = tmp_path
    return sim_train, sim_train.load_case(seed)


def _points_status(sim_train, case, cfg):
    img, ref, geom, samples, gt, meta = case
    regs, info = segment_samples(img, HolderGeometry.from_config(geom), samples, cfg, ref)
    cl = sim_train.CLEAR
    R = cl.required_radius_um() / 60
    out = {}
    for c in candidates_from_regions(regs, 60, cl):
        if not np.isfinite(c.px[0]):
            out[c.slot_id] = (True, False)
            continue
        yy, xx = np.indices(gt[c.slot_id].shape)
        circ = (xx - c.px[0]) ** 2 + (yy - c.px[1]) ** 2 <= R * R
        out[c.slot_id] = (bool(c.needs_review), bool((circ & ~(gt[c.slot_id] & ~meta["clip_mask"])).any()))
    return out, {r.slot_id: r for r in regs}


def test_rect_assist_regression_1006_gt(tmp_path):
    """1006 G-T: 보조 검출 전에는 측정원이 시료 밖에 걸쳤으나 확인 표시됨. 보조 검출 후에도
    측정원이 걸친 채 자동 승인되면 안 된다(확인 유지 또는 안전한 점으로 이동)."""
    sim_train, case = _sim_case(1006, tmp_path)
    cfg = sim_train.base_config()
    st, regs = _points_status(sim_train, case, cfg)
    for sid, (review, unsafe) in st.items():
        assert review or not unsafe, sid          # 확인 표시 없는 위험 배치 0
    review, unsafe = st["G-T"]
    assert review or not unsafe
    # 자동 승인된 보조 검출 시료는 검출 변과 추정 변이 기록되어 있어야 한다
    for r in regs.values():
        if r.rect_fit is not None and r.rect_fit.accepted:
            assert set(r.rect_fit.status) == {"top", "bottom", "left", "right"}
            assert any(v == "detected" for v in r.rect_fit.status.values())


def test_rect_assist_never_approves_phantom_slot(tmp_path):
    """로딩 기록에는 있지만 실제로 비어 있는 자리(홀더·각인만 보임)는 직사각형을 끼워 맞추지 않는다."""
    sim_train, case = _sim_case(3000, tmp_path)
    ph = case[5]["phantom"]
    st, regs = _points_status(sim_train, case, sim_train.base_config())
    assert st[ph][0], (ph, regs[ph].notes)
    assert regs[ph].rect_fit is None or not regs[ph].rect_fit.accepted
    for sid, (review, unsafe) in st.items():
        assert review or not unsafe, sid
