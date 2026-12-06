"""Platter View 픽셀 → 스테이지 좌표(mm) 아핀 변환.

같은 로딩에서 Avantage 에 이미 찍은 점(또는 홀더 기준 표식) 3개 이상의
(픽셀, 스테이지 X/Y) 쌍으로 최소제곱 맞춤을 한다. 잔차가 크면 이미지 왜곡이나
대응점 오류를 의심해야 한다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Affine:
    m: np.ndarray  # 2x3
    rms_mm: float
    max_mm: float

    def apply(self, px: tuple[float, float]) -> tuple[float, float]:
        x, y = px
        v = self.m @ np.array([x, y, 1.0])
        return float(v[0]), float(v[1])


def fit_affine(pairs: list[dict]) -> Affine:
    if len(pairs) < 3:
        raise ValueError("아핀 보정에는 대응점이 3개 이상 필요")
    A = np.array([[p["px"][0], p["px"][1], 1.0] for p in pairs])
    B = np.array([[p["stage"][0], p["stage"][1]] for p in pairs])
    if np.linalg.matrix_rank(A) < 3:
        raise ValueError("대응점이 한 직선 위에 있어 보정할 수 없음")
    sol, *_ = np.linalg.lstsq(A, B, rcond=None)
    m = sol.T
    resid = np.linalg.norm(A @ sol - B, axis=1)
    return Affine(m, float(np.sqrt(np.mean(resid ** 2))), float(resid.max()))
