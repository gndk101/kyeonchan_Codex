"""로딩 기록: 홀더 슬롯 ↔ 시료명 연결."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Slot:
    slot_id: str
    roi: tuple[int, int, int, int]  # Platter View 픽셀 (x0, y0, x1, y1)
    sample_name: str
    exclusions: tuple[tuple[int, int, int, int], ...] = ()  # 클립·테이프 등 (x0,y0,x1,y1)


def load_slots(loading: dict) -> list[Slot]:
    slots = []
    for s in loading["slots"]:
        roi = tuple(int(v) for v in s["roi"])
        if roi[2] <= roi[0] or roi[3] <= roi[1]:
            raise ValueError(f"잘못된 ROI: {s['id']} {roi}")
        excl = tuple(tuple(int(v) for v in e) for e in s.get("exclusions", []))
        slots.append(Slot(str(s["id"]), roi, str(s["sample"]), excl))
    return slots


def check_against_request(slots: list[Slot], expected_names: list[str]) -> list[str]:
    """의뢰 시료와 로딩 기록이 1:1로 맞는지 검사. 문제 목록을 반환(빈 목록이면 정상)."""
    problems = []
    loaded = [s.sample_name for s in slots]
    for name in sorted(set(loaded)):
        if loaded.count(name) > 1:
            problems.append(f"같은 시료가 여러 슬롯에 지정됨: {name}")
    for name in expected_names:
        if name not in loaded:
            problems.append(f"의뢰 시료가 로딩 기록에 없음: {name}")
    for name in loaded:
        if name not in expected_names:
            problems.append(f"로딩 기록에 의뢰에 없는 시료가 있음: {name}")
    return problems
