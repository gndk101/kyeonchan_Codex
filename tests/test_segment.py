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
    """1006 G-T: 보조 검출 전에는 측정원이 시료 밖에 걸친 채 확인 표시만 됨(README 기록 사례).
    보조 검출을 켜면 유효한 점이 생기고, 검수 플래그가 해제되며, 측정 범위 전체가 정답 시료 안에 있고
    클립과 겹치지 않아야 한다."""
    from dataclasses import replace
    sim_train, case = _sim_case(1006, tmp_path)
    img, ref, geom, samples, gt, meta = case
    cfg = sim_train.base_config()
    off, _ = _points_status(sim_train, case, replace(cfg, rect_assist=False))
    assert off["G-T"] == (True, True)                 # 보조 검출 전: 확인 표시된 위험 배치
    st, regs = _points_status(sim_train, case, cfg)
    for sid, (review, unsafe) in st.items():
        assert review or not unsafe, sid              # 확인 표시 없는 위험 배치 0
    r = regs["G-T"]
    assert r.rect_fit is not None and r.rect_fit.accepted
    assert r.flags == []
    c = [c for c in candidates_from_regions(list(regs.values()), 60, sim_train.CLEAR) if c.slot_id == "G-T"][0]
    assert np.isfinite(c.px[0]) and not c.needs_review
    R = sim_train.CLEAR.required_radius_um() / 60
    yy, xx = np.indices(img.shape[:2])
    circ = (xx - c.px[0]) ** 2 + (yy - c.px[1]) ** 2 <= R * R
    assert not (circ & ~gt["G-T"]).any()
    assert not (circ & meta["clip_mask"]).any()
    assert c.clearance_um >= c.required_um


def _lowcontrast_touching(seed):
    img, ref, geom, samples, gt, meta = make_real(um_per_px=60, gap_mm=0.0, seed=seed, films=True,
                                                  si_brightness=100.0, film_plan=[("SiO2", 2.0)] * 9,
                                                  return_meta=True)
    return img, ref, geom, samples, gt, meta


def test_rect_assist_keeps_uncertain_pair_band_unless_edge_detected():
    """저대비 C/E 가 맞닿아 경계를 추정한 경우: 복구 후에도 불확실 띠를 측정 면에서 빼야 한다.
    맞닿은 변을 새로 검출해 띠를 좁힌 경우에도 측정원은 정답 시료 안이어야 한다."""
    from apm_point.segment import line_band
    import sim_train
    cfg = sim_train.base_config()
    img, ref, geom, samples, gt, meta = _lowcontrast_touching(4)
    regs, info = segment_samples(img, HolderGeometry.from_config(geom), samples, cfg, ref)
    cands = {c.slot_id: c for c in candidates_from_regions(regs, 60, sim_train.CLEAR)}
    R = sim_train.CLEAR.required_radius_um() / 60
    yy, xx = np.indices(img.shape[:2])
    lines = info["_pair_lines"]
    n_kept = n_narrow = 0
    for r in regs:
        lab, _, sub = r.slot_id.partition("-")
        if r.rect_fit is None or not r.rect_fit.accepted or lab not in lines or lines[lab][1] <= cfg.pair_located_px:
            continue
        band = line_band(img.shape[:2], lines[lab][0], lines[lab][1])
        if any("좁힘" in n for n in r.notes):
            n_narrow += 1
            assert r.rect_fit.status["bottom" if sub == "T" else "top"] == "detected"
        else:
            n_kept += 1
            assert not (r.usable & band).any(), r.slot_id
            c = cands[r.slot_id]
            if np.isfinite(c.px[0]):
                assert not (((xx - c.px[0]) ** 2 + (yy - c.px[1]) ** 2 <= R * R) & band).any(), r.slot_id
    assert n_kept + n_narrow > 0
    for sid, c in cands.items():
        if np.isfinite(c.px[0]) and not c.needs_review:
            circ = (xx - c.px[0]) ** 2 + (yy - c.px[1]) ** 2 <= R * R
            assert not (circ & ~(gt[sid] & ~meta["clip_mask"])).any(), sid


def test_rect_assist_both_recovered_uses_final_masks_and_is_order_independent():
    import sim_train
    cfg = sim_train.base_config()
    img, ref, geom, samples, gt, meta = _lowcontrast_touching(3)
    G = HolderGeometry.from_config(geom)
    regs, _ = segment_samples(img, G, samples, cfg, ref)
    rev = {k: samples[k] for k in sorted(samples, key=lambda s: (s[0], s[-1] != "B"))}
    regs2, _ = segment_samples(img, G, rev, cfg, ref)
    by1, by2 = {r.slot_id: r for r in regs}, {r.slot_id: r for r in regs2}
    both = 0
    for lab in "ABCDEFGHI":
        t, b = by1[f"{lab}-T"], by1[f"{lab}-B"]
        if t.rect_fit and b.rect_fit and t.rect_fit.accepted and b.rect_fit.accepted:
            both += 1
            assert not (t.mask & b.mask).any(), lab
            assert not (t.usable & b.mask).any() and not (b.usable & t.mask).any(), lab
    assert both > 0
    for sid in samples:
        assert by1[sid].flags == by2[sid].flags, sid
        assert np.array_equal(by1[sid].usable, by2[sid].usable), sid


def test_rect_consistency_requires_clip_even_when_none_detected():
    """클립 필수 배치에서 화면 전체 클립 검출이 0건이어도 클립 검사를 건너뛰지 않는다."""
    from apm_point.rectfit import RectFit
    from apm_point.segment import _rect_consistency, _rect_resolvable, SampleRegion
    img, ref, geom, samples, gt = make_real(um_per_px=60, seed=0, clips=False)
    G = HolderGeometry.from_config(geom)
    ys, xs = np.nonzero(gt["A-T"])
    fit = RectFit(True, "", (xs.mean(), ys.mean()), 0.0,
                  edges={"top": ys.min() - ys.mean(), "bottom": ys.max() - ys.mean(),
                         "left": xs.min() - xs.mean(), "right": xs.max() - xs.mean()},
                  unc={k: 3.0 for k in ("top", "bottom", "left", "right")},
                  status={k: "detected" for k in ("top", "bottom", "left", "right")})
    shape = img.shape[:2]
    r = SampleRegion("A-T", "x", np.zeros(shape, bool), np.zeros(shape, bool), 0, (0, 0), 0, 0, None, [])
    none = np.zeros(shape, bool)
    reason = _rect_consistency(fit, r, shape, G, "A", "T", none, none, {}, SITE_CFG, color=True)
    assert "클립" in reason
    # 색으로 클립을 찾을 수 없는 영상(흑백)에서는 클립 경고 자체가 생기지 않으므로 검사도 하지 않는다
    assert _rect_consistency(fit, r, shape, G, "A", "T", none, none, {}, SITE_CFG, color=False) == ""
    # 보조 검출이 다시 검증하지 않는 경고는 승인되어도 지우지 않는다
    assert not _rect_resolvable("빈 홀더 기준 영상 없이 분리됨 — 확인 필요")
    assert _rect_resolvable("예상 위치(왼쪽 끝)에 클립이 보이지 않음")


def test_rect_assist_keeps_clip_warning_when_no_clip_in_image():
    """clip_prior 를 위 시료에만 두고 영상에 클립이 하나도 없을 때: 위 시료의 클립 경고가 남아야 한다."""
    from dataclasses import replace
    import sim_train
    cfg = replace(sim_train.base_config(), clip_prior={"T": "left"})
    img, ref, geom, samples, gt, meta = make_real(um_per_px=60, gap_mm=0.3, seed=0, films=True, clips=False,
                                                  si_brightness=100.0,
                                                  film_plan=[("SiO2", 2.0), ("SiO2", 120.0), ("SiO2", 300.0)] * 3,
                                                  return_meta=True)
    regs, _ = segment_samples(img, HolderGeometry.from_config(geom), samples, cfg, ref)
    for r in regs:
        if r.slot_id.endswith("-T"):
            assert any("클립이 보이지" in f for f in r.flags), (r.slot_id, r.flags, r.notes)


def test_rect_assist_never_approves_phantom_slot(tmp_path):
    """로딩 기록에는 있지만 실제로 비어 있는 자리(홀더·각인만 보임)는 직사각형을 끼워 맞추지 않는다."""
    sim_train, case = _sim_case(3000, tmp_path)
    ph = case[5]["phantom"]
    st, regs = _points_status(sim_train, case, sim_train.base_config())
    assert st[ph][0], (ph, regs[ph].notes)
    assert regs[ph].rect_fit is None or not regs[ph].rect_fit.accepted
    for sid, (review, unsafe) in st.items():
        assert review or not unsafe, sid


def _box_fit(cx, cy, L, S, angle=0.0, unc=3.0):
    from apm_point.rectfit import RectFit
    sides = ("top", "bottom", "left", "right")
    return RectFit(True, "", (float(cx), float(cy)), angle,
                   edges={"top": -S / 2, "bottom": S / 2, "left": -L / 2, "right": L / 2},
                   unc={k: unc for k in sides}, status={k: "detected" for k in sides})


def _pair_cand(t_bottom, b_top, L=600, S=400, shape=(1400, 900)):
    """T 의 아래 변 y=t_bottom, B 의 위 변 y=b_top (영상 좌표, 아래가 +)."""
    from apm_point.segment import polygon_mask
    ft = _box_fit(450, t_bottom - S / 2, L, S)
    fb = _box_fit(450, b_top + S / 2, L, S)
    return {"A-T": (ft, polygon_mask(shape, np.array(ft.corners())).copy()),
            "A-B": (fb, polygon_mask(shape, np.array(fb.corners())).copy())}


def test_pair_gap_sign_separated_touching_overlap():
    from apm_point.segment import _pair_gap
    # B 좌표계에서 B 위 변은 -10 px(B 중심 기준), T 아래 변이 -15 px 이면 실제 간격 +5 px
    ft = _box_fit(0, -15 - 20, 100, 40)          # 아래 변 y = -15
    fb = _box_fit(0, 0, 100, 20)                 # 위 변 y = -10
    assert abs(_pair_gap(ft, fb) - 5.0) < 1e-6
    c = _pair_cand(500, 505)
    assert abs(_pair_gap(c["A-T"][0], c["A-B"][0]) - 5.0) < 1e-6     # 분리
    c = _pair_cand(500, 500)
    assert abs(_pair_gap(c["A-T"][0], c["A-B"][0])) < 1e-6           # 정확히 맞닿음
    c = _pair_cand(510, 500)
    assert abs(_pair_gap(c["A-T"][0], c["A-B"][0]) + 10.0) < 1e-6    # 10 px 겹침
    # 회전해도 부호가 같아야 한다
    ft, fb = _box_fit(0, -35, 100, 40, angle=0.05), _box_fit(0, 0, 100, 20, angle=0.05)
    assert _pair_gap(ft, fb) > 0


def test_pair_crosscheck_agreement_uses_correct_sign():
    from apm_point.segment import _pair_crosscheck
    max_gap = 10.0                               # 허용 최대 간격(px); tol = 3 + 3 + 2 = 8 px
    agreed, rej = _pair_crosscheck(_pair_cand(500, 505), "A", max_gap)
    assert agreed == {"A-T", "A-B"} and not rej                       # 분리 5 px: 일치
    agreed, rej = _pair_crosscheck(_pair_cand(500, 500), "A", max_gap)
    assert agreed == {"A-T", "A-B"} and not rej                       # 맞닿음: 일치
    agreed, rej = _pair_crosscheck(_pair_cand(500, 515), "A", max_gap)
    assert agreed == set() and not rej                                # 15 px 떨어짐: 허용 간격 초과
    agreed, rej = _pair_crosscheck(_pair_cand(506, 500), "A", max_gap)
    assert agreed == {"A-T", "A-B"} and not rej                       # 6 px 겹침: 위치 오차 안
    # 10 px 겹침: 면적은 작은 쪽의 2.5% 라 3% 겹침 검사는 통과하지만 위치 오차 8 px 를 넘으므로 불일치
    c = _pair_cand(510, 500)
    ov = int((c["A-T"][1] & c["A-B"][1]).sum())
    assert 0 < ov < 0.03 * c["A-T"][1].sum()
    agreed, rej = _pair_crosscheck(c, "A", max_gap)
    assert agreed == set() and not rej
    # 큰 겹침은 둘 다 불승인
    agreed, rej = _pair_crosscheck(_pair_cand(540, 500), "A", max_gap)
    assert set(rej) == {"A-T", "A-B"} and agreed == set()
