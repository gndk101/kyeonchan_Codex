# APM_CS → Platter View → Avantage Point 자동 지정 (오프라인 검증)

장비를 움직이지 않고 다음 흐름을 검증하기 위한 도구입니다.

1. **이름**: APM_CS 의뢰 CSV의 `Lot ID`, `Wafer 번호`, `컷팅 위치(C/E)`로 `LOT123_W07_C` 형태의 시료명을 만듭니다. 한 시료에 점이 둘 이상일 때만 `_P01`, `_P02`를 붙입니다.
2. **로딩 연결**: `loading.yaml`에 서브슬롯과 시료명을 연결합니다. 의뢰 시료와 1:1로 맞지 않으면 중단합니다.
3. **시료 분리**: 아래 [시료 분리](#시료-분리) 참고.
4. **후보 점**: 측정 가능 면에서 경계·제외 영역·이웃 시료로부터 가장 먼 점을 고릅니다. 필요한 여유 반경은 `max(spot 반경, 에칭 래스터 외접원 반경) + 안전 여유`입니다.
5. **좌표 변환**: 같은 로딩에서 이미 찍은 점 3개 이상(픽셀 ↔ 스테이지 mm)으로 아핀 보정을 하고 RMS/최대 잔차를 출력합니다.
6. **트리 초안**: `Point → Survey(에칭 전) + Depth Profile(승인 레시피, Region, 종료 기준)`을 `tree.json`으로 씁니다. Depth Profile은 항상 `requires_review: true`입니다.
7. **검증**: 기존 측정 건의 정답 CSV(`name, stage_x_mm, stage_y_mm, survey_file`)와 비교해 ① C/E 이름이 올바른 조각에 붙었는지 ② 에칭 여유 ③ Survey 파일 존재를 확인합니다.

## 시료 분리

촘촘한 로딩(3x3 홀더 A~I, 칸당 위/아래 2개, 최대 18개)을 위해 `loading.yaml`에 `holder:`가 있으면 `apm_point/segment.py`의 분리기를 씁니다. 사람이 칸마다 ROI를 그리지 않습니다.

1. **홀더 격자**: Platter View 카메라는 고정이므로 홀더 네 모서리 픽셀을 한 번 재 두면 A~I 칸과 위(`-T`)/아래(`-B`) 서브슬롯이 자동으로 정해집니다. 로드록 카메라는 원형 창을 통해 비스듬히 찍기 때문에 홀더가 사다리꼴로 보입니다. 그래서 칸 위치는 원근 변환(호모그래피)으로 계산합니다. 칸 이름은 좌상단부터 행 우선입니다(A·B·C / D·E·F / G·H·I). 카메라 화면 왼쪽 열에 A, D, G가 각인되어 있습니다.
2. **빈 홀더 기준 영상 차분**: 같은 홀더를 빈 상태로 찍은 Platter View를 위상상관으로 정렬(이동 보정)하고, 격자 바깥 프레임에서 노출비(채널별, 절사 평균)와 잡음 σ를 추정해 차분합니다. Si 조각이 정반사로 홀더보다 **밝든 어둡든**, 막 색이 무엇이든 홀더와 다르면 전경이 됩니다. 씨앗용 전경은 채널별 *부호 있는* 차분을 평활한 뒤 크기를 재므로, 홀더와 밝기가 비슷한(10 단계 안팎) 맨 Si·회색 막도 잡습니다.
3. **국소 무늬 상관(NCC)**: 홀더가 실제로 보이는 곳은 기준 영상과 무늬가 같고, 웨이퍼 면은 무늬가 없습니다. 차분이 작고 *동시에* 무늬가 일치하는 곳만 '확실한 배경'으로 씁니다. 어두운 시료 안에 홀더 무늬가 비쳐 보여 생기는 오분리를 막습니다.
4. **개수를 아는 watershed**: 로딩 기록에서 각 서브슬롯에 시료가 있는지 알기 때문에 서브슬롯마다 씨앗 하나를 두고 watershed를 돌립니다. 간격이 1 px이거나 일부 맞닿아도 반드시 두 영역으로 나뉩니다.
5. **간격 판정은 원 해상도로**: 평활은 씨앗에만 쓰고, 간격(홀더가 보이는 1~2 px 선) 판정은 필터를 쓰지 않은 차분으로 합니다. 시료 가장자리 3 px 안에서만 간격 픽셀을 떼어냅니다.
6. **형태 검사 → 필요한 것만 사람에게**: 시료마다 회전 최소 외접 직사각형을 맞춰 크기, 직사각형도, 위/아래 이웃과 맞닿은 길이, 다른 칸 침범, 면적 이상치를 검사합니다. 벗어나면 `needs_review`이고 오버레이에 주황 윤곽과 빨간 점으로 표시합니다. 로딩 기록에는 있지만 이미지에 없는 시료도 표시합니다.
7. **구리색 클립 제외**: 현장은 클립으로 시료를 고정합니다. 클립도 빈 홀더와 달라 전경으로 잡히므로, 색(구리색: 색상 5–45°, 채도 0.3 이상)으로 찾아 별도 영역으로 떼어냅니다. 단, SiO2 ~220 nm·~400 nm, Si3N4 ~50 nm 막은 간섭색이 금색·갈색이라 구리색과 겹칩니다. 그래서 `clip_prior`가 있으면 **클립 뿌리**(위 시료용은 칸 아래쪽 반의 왼쪽 가장자리, 아래 시료용은 칸 위쪽 반의 오른쪽 가장자리, 시료가 없는 홀더 면)에서 시작하는 세로 띠 안의 구리색만 클립으로 봅니다. 클립이 덮은 부분은 모양 검사에서는 시료로 계산해 불필요한 확인 요청을 막습니다. 측정 가능 면은 클립에서 `clip_keepout_um`(기본 300 µm) 떨어지게 잡습니다.
8. **안전 띠**: 측정 가능 면은 경계에서 `edge_margin_px`만큼, 이웃 시료에서 최소 몇 px 떨어지도록 잡습니다. 간격이 검출되지 않은 쌍은 `touch_keepout_um`(기본 500 µm)만큼 이웃 쪽을 비웁니다.
9. **위/아래 경계: 간격 + 색 단차, 모르면 띠를 비움**: 같은 칸의 두 조각은 직선 경계로 나눕니다. 직선마다 ① 간격(홀더가 비쳐 차분이 낮음)과 ② 색 단차(같은 웨이퍼의 C/E 조각도 막 두께가 몇 % 달라 색이 다름)를 잡음 대비로 재서 가장 강한 직선을 고릅니다. 맞닿아 있어도 색 단차로 경계를 찾습니다. 증거가 약하면 '경계 위치 불확실'로 보고 탐색 범위(±`pair_max_offset_um`) 띠 전체를 두 시료의 측정 면에서 뺍니다. 그래도 측정원이 들어가면 사람 확인 없이 넘어가고, 안 들어가면 '여유 부족'으로 확인 요청이 됩니다. 이 판단은 `summary.txt`의 notes 열과 `pair_boundary`에 남습니다.

### 합성 Platter View 시험 결과 (`examples/make_dense_holder.py`)

16개 시료, 시료마다 구리색 클립 1개, 밝은 시료와 어두운 시료를 섞고 ±1.2° 회전, 경계는 부분 픽셀, 기준 영상은 (3, −2) px 이동과 노출 4% 차이, 잡음 σ 4. 간격마다 4회(64개 시료) 실행했습니다. 측정원은 spot 400 µm, 에칭 1 mm, 여유 100 µm입니다.

| 위/아래 간격 | 기준 영상 | IoU 최소 / 평균 | 확인 필요 | 측정원이 자기 시료 밖으로 나감 |
|---|---|---|---|---|
| 0 px (맞닿음) | 있음 | 0.85 / 0.95 | 36/64 | 0 |
| 1 px | 있음 | 0.94 / 0.96 | 21/64 | 0 |
| 2 px | 있음 | 0.95 / 0.96 | 0/64 | 0 |
| 3 px | 있음 | 0.94 / 0.97 | 1/64 | 0 |
| 0–3 px | **없음** (클립 없이 시험) | 0.00 / 0.70 | 전부 확인 요청 | 0.5 px 이하에서 1건 |

### 현장 배치 시험 (`examples/make_real_layout.py`)

현장 배치를 흉내 낸 합성 영상입니다. 칸 20 mm, 칸마다 시료 2개를 엇갈려 놓습니다(위 시료는 왼쪽으로, 아래 시료는 오른쪽으로 치우침). 시료 하나가 칸 폭의 약 75 %를 차지합니다. 세로 구리 클립이 위 시료의 왼쪽 끝과 아래 시료의 오른쪽 끝을 덮습니다. 해상도는 60 µm/px이고, 간격마다 3회(48개 시료) 실행했습니다. `segmentation.clip_prior: {T: left, B: right}`를 켜면 클립이 검출되지 않아도 예상 위치 끝 `clip_zone_um`(2.5 mm)은 측정 면에서 뺍니다.

| 위/아래 간격 | IoU 최소 / 평균 | 확인 필요 | 측정원이 시료 밖·클립 위 |
|---|---|---|---|
| 0 mm (맞닿음) | 0.93 / 0.95 | 10/48 | 0 |
| 0.05 mm (0.8 px) | 0.93 / 0.95 | 6/48 | 0 |
| 0.1 mm (1.7 px) | 0.93 / 0.95 | 4/48 | 0 |
| 0.2 mm (3.3 px) | 0.93 / 0.95 | 2/48 | 0 |
| 0.5 mm (8.3 px) | 0.93 / 0.95 | 0/48 | 0 |

간격이 아주 좁으면 해당 쌍을 확인 요청으로 표시합니다. 확인 요청 없이 틀린 위치를 주는 경우는 없었습니다. 현장에서 실제로 넘어갈 수 있는 최소 간격(mm)은 Platter View의 µm/px에 따라 달라집니다. 경험적으로 간격이 2 px 이상이면 됩니다.

→ **빈 홀더 기준 영상은 사실상 필수**입니다. 합성 시험에서 사람 확인 없이 넘어가려면 위/아래 간격이 Platter View에서 2 px 이상 보여야 했습니다. 실제 영상에서도 같은지는 아래 자료로 확인해야 합니다. 기준 영상이 없으면 모든 결과를 확인 요청으로 표시합니다.

### 현장에서 준비할 것

- **빈 홀더 Platter View**(홀더별 1장, 조명·카메라 설정 고정): `reference_image`
- **홀더 네 모서리 픽셀 좌표**와 칸 이름 순서, 위/아래 방향 확인: `holder.corners_px`, `holder.labels`
- **Platter View µm/px**: 1~2 px 간격이 실제로 몇 µm인지 판단하는 데 필요합니다.
- 실제 로딩 영상 몇 장으로 `config/default.yaml`의 `segmentation` 값을 조정합니다.
- 홀더가 회전해서 들어오는 경우는 아직 보정하지 않습니다(이동만 보정).
- 칸마다 새겨진 십자(+)와 모서리 구멍을 기준 표식으로 써서 홀더 네 모서리를 자동으로 찾는 기능은 실제 Platter View를 받은 뒤 붙입니다.

```yaml
# loading.yaml (홀더 모드)
um_per_px: 50
reference_image: empty_holder.png   # loading.yaml 기준 상대 경로
holder:
  corners_px: {tl: [30, 30], tr: [870, 30], br: [870, 870], bl: [30, 870]}
  labels: ABCDEFGHI          # 좌상단부터 행 우선 (실제 홀더 표기와 확인 필요)
samples:                     # 서브슬롯 → 시료명 (빈 자리는 적지 않음)
  A-T: LOT123_W07_C
  A-B: LOT123_W07_E
exclusions:                  # 선택: 클립 등 (x0, y0, x1, y1)
  A-T: [[30, 30, 60, 60]]
calibration:                 # 선택: 픽셀 → 스테이지 mm 대응점 3개 이상
  - {px: [0, 0], stage: [5.0, 30.0]}
```

`slots:`(ROI 직접 지정) 방식은 칸별 Otsu 임계값을 쓰는 이전 방식으로 남겨 두었습니다. 촘촘한 로딩에는 홀더 모드를 쓰세요.

## 실행

```bash
pip install -e '.[test]'
python examples/make_dense_holder.py examples/dense 2      # 합성 자료 (3x3 홀더, 간격 2 px)
python examples/make_synthetic.py examples/synthetic      # 합성 자료 (ROI 방식, 2개 + 검증용 정답)
apm-point run --config config/default.yaml \
  --apm-cs examples/synthetic/apm_cs.csv --loading examples/synthetic/loading.yaml \
  --image examples/synthetic/platter.png --out out \
  --reference examples/synthetic/reference.csv --project-dir examples/synthetic/project
pytest -q
```

출력: `out/overlay.png`(검토용 이미지), `out/tree.json`, `out/validation.json`, `out/summary.txt`.

`summary.txt`에는 영상이 들어 있지 않습니다. 슬롯별 크기·직사각형도·클립 픽셀 수·판정과 점별 좌표·여유·확인 사유만 텍스트로 씁니다. 회사 영상은 밖으로 가져갈 수 없으니, 회사 PC에서 돌린 뒤 이 파일 내용만 공유하면 파라미터를 조정할 수 있습니다.

```bash
python examples/make_real_layout.py examples/real 0.1   # 현장 배치 합성 자료 (간격 0.1 mm)
```

## 실제 자료로 바꿀 부분 (TODO)

| 항목 | 위치 | 필요한 자료 |
|---|---|---|
| APM_CS 열 이름·웨이퍼 번호 표기 | `config/default.yaml` → `naming` | 의뢰 예시 1건 |
| Spot Size, 에칭 래스터 크기 | `config/default.yaml` → `clearance` | 현장 조건 |
| 에칭 조건·종료 기준 | `config/default.yaml` → `recipes` | 승인된 레시피 |
| 시료 분리 파라미터 | `config/default.yaml` → `segmentation` | 실제 로딩 Platter View 몇 장 |
| 홀더 모서리, 기준 영상, µm/px | `loading.yaml` | 빈 홀더 Platter View |
| 픽셀 ↔ 스테이지 보정점 | `loading.yaml` → `calibration` | 같은 로딩의 Avantage 포인트 `Position` 값 |
| 정답 CSV | `--reference` | 측정 점들의 Position, Survey 파일 경로 |

## 참고 자료에서 확인한 사실

[Harvard CNS SOP133 (K-Alpha+ / Nexsa, 2020)](https://cns1.rc.fas.harvard.edu/facilities/docs/SOP133_r4_0_TSXPS.pdf) 기준입니다. Thermo 원본 매뉴얼(`HA600129`)은 자동 접근이 막혀 아직 확인하지 못했습니다.

- X-ray spot 30–400 µm(5 µm 단위). 단원자 Ar 에칭 영역은 spot의 약 5배입니다.
- Auto height: 상대 범위 ±1000 µm, step 50 µm(작은 영역 측정 때는 사용하지 않음).
- Depth Profile: etch 후 delay 최소 5초 → 레시피의 `delay_after_etch_s`
- 홀더 로딩: 글자 "A"가 분석 챔버(장비 오른쪽)를 향하게 합니다. 표준 홀더는 60 × 60 mm입니다.
- 데이터 파일: VGD / VGP / VGX. `DataSpace_BatchDump.exe`(Avantage `Bin` 폴더)로 AVG로 바꾸면 CasaXPS에서 열립니다. `Reporting` → Excel 내보내기도 있습니다.

## 범위 밖 (아직 확인 필요)

- **Avantage로 Point 가져오기**: Thermo Maps XPS XML 가져오기가 후보입니다. 하지만 설치된 NEXSA/Avantage 버전에서 쓸 수 있는지, 가져온 점에 Survey·Depth Profile을 붙일 수 있는지 아직 확인하지 못했습니다. 그래서 이 도구는 `tree.json`까지만 만듭니다.
- **C/E 조각 식별**: 이미지만으로는 판단하지 않고 로딩 기록(서브슬롯 ↔ 시료명)을 신뢰합니다.
