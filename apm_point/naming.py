"""APM_CS 의뢰 레코드 → 시료명.

필드명과 표기 규칙은 config/default.yaml 의 `naming` 섹션에서 바꿉니다.
실제 APM_CS 필드명은 의뢰 샘플로 확인 후 수정해야 합니다.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

VALID_CUTS = {"C", "E"}


@dataclass(frozen=True)
class Sample:
    lot_id: str
    wafer: int
    cut: str  # 원래 웨이퍼에서 잘라낸 위치: C(center) / E(edge)

    def name(self, cfg: dict) -> str:
        fmt = cfg.get("format", "{lot}_W{wafer:02d}_{cut}")
        return fmt.format(lot=self.lot_id, wafer=self.wafer, cut=self.cut)


def point_names(sample_name: str, n_points: int, cfg: dict | None = None) -> list[str]:
    """한 시료에 점이 하나면 시료명 그대로, 둘 이상이면 _P01, _P02 … 를 붙인다."""
    if n_points < 1:
        raise ValueError("n_points must be >= 1")
    if n_points == 1:
        return [sample_name]
    suffix = (cfg or {}).get("point_suffix", "_P{idx:02d}")
    return [sample_name + suffix.format(idx=i) for i in range(1, n_points + 1)]


def _parse_wafer(raw: str) -> int:
    digits = "".join(ch for ch in str(raw) if ch.isdigit())
    if not digits:
        raise ValueError(f"wafer 번호를 해석할 수 없음: {raw!r}")
    return int(digits)


def record_to_sample(record: dict, fields: dict) -> Sample:
    lot = str(record[fields["lot_id"]]).strip()
    wafer = _parse_wafer(record[fields["wafer"]])
    cut = str(record[fields["cut"]]).strip().upper()
    if cut not in VALID_CUTS:
        raise ValueError(f"컷팅 위치는 C 또는 E 여야 함: {cut!r} (lot={lot})")
    if not lot:
        raise ValueError("Lot ID 가 비어 있음")
    return Sample(lot, wafer, cut)


def load_apm_cs_csv(path: str | Path, naming_cfg: dict) -> list[Sample]:
    """APM_CS 의뢰 내보내기(CSV)를 읽어 Sample 목록으로 변환."""
    fields = naming_cfg["fields"]
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    missing = [v for v in fields.values() if rows and v not in rows[0]]
    if missing:
        raise KeyError(f"APM_CS CSV 에 없는 필드: {missing}")
    return [record_to_sample(r, fields) for r in rows]
