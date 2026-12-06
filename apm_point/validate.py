"""기존 측정 건(정답)과 자동 결과를 비교하는 오프라인 검증.

정답 CSV 열: name, stage_x_mm, stage_y_mm, survey_file
 - Avantage 프로젝트의 각 Point `Position` 속성과 해당 Survey 파일 경로를 옮겨 적은 것.

검증 항목
 ① C/E 이름이 올바른 조각에 붙었는지: 자동 점이 정답 점 중 가장 가까운 것과 이름이 같은가
 ② 자동 후보가 에칭 여유를 확보했는지
 ③ 각 점에서 해당 Survey 가 존재하는지(프로젝트 폴더 내 파일 존재)
"""
from __future__ import annotations

import csv
import math
from pathlib import Path


def load_reference(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["stage_x_mm"] = float(r["stage_x_mm"])
        r["stage_y_mm"] = float(r["stage_y_mm"])
    return rows


def _sample_of(name: str) -> str:
    # _P01 같은 점 접미사를 떼고 시료명만 비교
    base, sep, tail = name.rpartition("_P")
    return base if sep and tail.isdigit() else name


def validate(tree: dict, reference: list[dict], project_dir: str | Path | None) -> dict:
    results = []
    for p in tree["experiment"]["points"]:
        r = {"name": p["name"], "clearance_ok": p["clearance_ok"]}
        if p.get("stage_mm") is not None and reference:
            x, y = p["stage_mm"]
            nearest = min(reference, key=lambda q: math.hypot(q["stage_x_mm"] - x, q["stage_y_mm"] - y))
            r["nearest_reference"] = nearest["name"]
            r["distance_mm"] = round(math.hypot(nearest["stage_x_mm"] - x, nearest["stage_y_mm"] - y), 4)
            r["name_ok"] = _sample_of(nearest["name"]) == _sample_of(p["name"])
            sf = nearest.get("survey_file", "")
            if project_dir is not None and sf:
                r["survey_ok"] = (Path(project_dir) / sf).exists()
        else:
            r["name_ok"] = None
        results.append(r)
    checks = [v for r in results for k, v in r.items() if k.endswith("_ok") and v is not None]
    return {"passed": bool(checks) and all(checks), "points": results}
