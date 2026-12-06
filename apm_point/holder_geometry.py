"""NEXSA 시료 홀더 3x3(A~I) 격자와 칸별 위/아래 서브슬롯 좌표.

Platter View 카메라는 고정이므로 홀더 네 모서리의 픽셀 좌표를 한 번 측정해 두면
모든 칸의 ROI 를 자동으로 만든다. 칸 이름 순서는 좌상단부터 행 우선 A,B,C / D,E,F / G,H,I
(로드록 카메라 화면 왼쪽 열에 A, D, G 각인 — Harvard CNS SOP133 사진과 현장 확인).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SUB_TOP, SUB_BOTTOM = "T", "B"


@dataclass(frozen=True)
class HolderGeometry:
    corners: np.ndarray            # 4x2 픽셀: tl, tr, br, bl
    rows: int = 3
    cols: int = 3
    labels: tuple[str, ...] = tuple("ABCDEFGHI")
    cell_margin: float = 0.0       # 칸 경계에서 안쪽으로 줄일 비율(칸 벽·나사 제외용)

    @classmethod
    def from_config(cls, cfg: dict) -> "HolderGeometry":
        c = cfg["corners_px"]
        corners = np.array([c["tl"], c["tr"], c["br"], c["bl"]], dtype=float)
        labels = tuple(cfg.get("labels", "ABCDEFGHI"))
        rows, cols = int(cfg.get("rows", 3)), int(cfg.get("cols", 3))
        if len(labels) != rows * cols:
            raise ValueError("labels 개수가 rows*cols 와 다름")
        return cls(corners, rows, cols, labels, float(cfg.get("cell_margin", 0.0)))

    def homography(self) -> np.ndarray:
        """정규 좌표 단위 정사각형 → 이미지 네 모서리 원근 변환(3x3).
        로드록 카메라는 원형 창을 통해 비스듬히 찍으므로 홀더가 사다리꼴로 보인다."""
        src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        A = []
        for (u, v), (x, y) in zip(src, self.corners):
            A.append([u, v, 1, 0, 0, 0, -x * u, -x * v, -x])
            A.append([0, 0, 0, u, v, 1, -y * u, -y * v, -y])
        _, _, vt = np.linalg.svd(np.array(A))
        H = vt[-1].reshape(3, 3)
        return H / H[2, 2]

    def to_px(self, u: float, v: float) -> tuple[float, float]:
        """홀더 정규 좌표 (u: 왼→오, v: 위→아래, 0~1) → 픽셀 (원근 변환)."""
        H = self.homography()
        x, y, w = H @ np.array([u, v, 1.0])
        return float(x / w), float(y / w)

    def cell_uv(self, label: str) -> tuple[float, float, float, float]:
        i = self.labels.index(label)
        r, c = divmod(i, self.cols)
        m = self.cell_margin
        u0, u1 = c / self.cols, (c + 1) / self.cols
        v0, v1 = r / self.rows, (r + 1) / self.rows
        du, dv = (u1 - u0) * m, (v1 - v0) * m
        return u0 + du, v0 + dv, u1 - du, v1 - dv

    def polygon(self, u0, v0, u1, v1) -> np.ndarray:
        return np.array([self.to_px(u0, v0), self.to_px(u1, v0),
                         self.to_px(u1, v1), self.to_px(u0, v1)])

    def cell_polygon(self, label: str) -> np.ndarray:
        return self.polygon(*self.cell_uv(label))

    def subslot_polygon(self, slot_id: str) -> np.ndarray:
        """'A-T' (A칸 위), 'A-B' (A칸 아래), 'A' (칸 전체)."""
        label, _, sub = slot_id.partition("-")
        u0, v0, u1, v1 = self.cell_uv(label)
        vm = (v0 + v1) / 2
        if sub == SUB_TOP:
            return self.polygon(u0, v0, u1, vm)
        if sub == SUB_BOTTOM:
            return self.polygon(u0, vm, u1, v1)
        if sub == "":
            return self.polygon(u0, v0, u1, v1)
        raise ValueError(f"서브슬롯 표기 오류: {slot_id} (예: A-T, A-B)")


def polygon_mask(shape: tuple[int, int], poly: np.ndarray) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.new("1", (shape[1], shape[0]), 0)
    ImageDraw.Draw(img).polygon([tuple(p) for p in poly], fill=1)
    return np.asarray(img, dtype=bool)
