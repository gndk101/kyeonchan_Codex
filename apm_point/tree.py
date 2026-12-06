"""시료별 Experiment Tree 초안: Point → Survey + Depth Profile.

에칭 조건은 승인된 레시피(config 의 `recipes`)에서만 가져오며, 레시피는 분석자가
확인해야 하는 초안으로 표시된다(`requires_review: true`).
"""
from __future__ import annotations

from .platter import Candidate


def build_tree(candidates: list[Candidate], stage_xy: dict[str, tuple[float, float]] | None,
               cfg: dict, recipe_key: str) -> dict:
    recipes = cfg.get("recipes", {})
    if recipe_key not in recipes:
        raise KeyError(f"승인된 레시피에 없음: {recipe_key} (가능: {sorted(recipes)})")
    recipe = recipes[recipe_key]
    survey = cfg.get("survey", {})
    points = []
    for c in candidates:
        node = {
            "name": c.name,
            "slot": c.slot_id,
            "platter_px": [round(c.px[0], 1), round(c.px[1], 1)],
            "stage_mm": None,
            "clearance_um": round(c.clearance_um, 1),
            "required_um": round(c.required_um, 1),
            "clearance_ok": c.ok,
            "spot_um": cfg["clearance"]["spot_um"],
            "children": [
                {"type": "Survey", "phase": "pre-etch", **survey},
                {
                    "type": "DepthProfile",
                    "recipe": recipe_key,
                    "etch": recipe["etch"],
                    "regions": recipe["regions"],
                    "end_criteria": recipe.get("end_criteria", []),
                    "requires_review": True,
                },
            ],
        }
        if stage_xy and c.name in stage_xy:
            node["stage_mm"] = [round(v, 4) for v in stage_xy[c.name]]
        points.append(node)
    return {"experiment": {"points": points}}
