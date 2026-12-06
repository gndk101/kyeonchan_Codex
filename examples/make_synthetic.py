"""장비 자료 없이 파이프라인을 돌려보기 위한 합성 Platter View 와 입력 파일 생성."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

out = Path(sys.argv[1] if len(sys.argv) > 1 else "examples/synthetic")
out.mkdir(parents=True, exist_ok=True)

W, H = 800, 400  # 1 px = 50 µm 가정 → 40 x 20 mm
img = Image.new("L", (W, H), 40)
d = ImageDraw.Draw(img)
d.polygon([(80, 80), (330, 70), (340, 320), (90, 330)], fill=200)   # 왼쪽 = C 조각
d.polygon([(470, 90), (720, 90), (700, 310), (480, 300)], fill=190)  # 오른쪽 = E 조각
d.rectangle([80, 180, 140, 230], fill=90)    # 클립
d.rectangle([660, 90, 720, 140], fill=90)    # 테이프
rng = np.random.default_rng(0)
arr = np.clip(np.asarray(img, float) + rng.normal(0, 6, (H, W)), 0, 255).astype(np.uint8)
Image.fromarray(arr).save(out / "platter.png")

(out / "apm_cs.csv").write_text("LotID,WaferNo,CutPosition\nLOT123,7,C\nLOT123,W07,E\n", encoding="utf-8")
(out / "loading.yaml").write_text("""um_per_px: 50
points_per_sample: 1
sample_brighter: true
recipe: Si_native_oxide
slots:
  - {id: L, sample: LOT123_W07_C, roi: [40, 40, 380, 360], exclusions: [[70, 170, 150, 240]]}
  - {id: R, sample: LOT123_W07_E, roi: [440, 40, 760, 360], exclusions: [[650, 80, 730, 150]]}
calibration:   # 픽셀 → 스테이지 mm (합성: x_mm = 5 + 0.05*px, y_mm = 30 - 0.05*py)
  - {px: [0, 0], stage: [5.0, 30.0]}
  - {px: [800, 0], stage: [45.0, 30.0]}
  - {px: [0, 400], stage: [5.0, 10.0]}
  - {px: [800, 400], stage: [45.0, 10.0]}
""", encoding="utf-8")
proj = out / "project"
proj.mkdir(exist_ok=True)
for n in ("LOT123_W07_C", "LOT123_W07_E"):
    (proj / f"{n}_Survey.vgd").write_text("placeholder")
(out / "reference.csv").write_text(
    "name,stage_x_mm,stage_y_mm,survey_file\n"
    "LOT123_W07_C,15.6,20.2,LOT123_W07_C_Survey.vgd\n"
    "LOT123_W07_E,34.9,20.4,LOT123_W07_E_Survey.vgd\n", encoding="utf-8")
print("written to", out)
