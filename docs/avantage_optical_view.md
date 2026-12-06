# Avantage Optical View 화면 정리

근거 문서: Thermo Scientific **Nexsa Surface Analysis System Operator Manual**, Issue 2, 문서번호 **HA600129**, 2018년 1월판.
- Figure 19 "Optical View Window"(29쪽) 캡처를 읽은 내용과, 본문 29–30·33·38–40·44쪽의 설명을 정리했다.
- 캡처 해상도가 낮아 작은 글자는 추정이 섞여 있으며, 해당 항목은 (추정)으로 표시했다.

> **값의 구분**
> - **[그림 예시]**: Figure 19 캡처에서 읽은 값이다. 그 화면 한 장의 값일 뿐이며 회사 장비 값이 아니다.
> - **[합성 시험 값]**: 이 저장소의 가상 영상 시험에 쓴 값이다.
> - **[현장 검증]**: 회사 장비에서 확인해야 하는 항목이다.

## 화면 구성 (Figure 19)

```
┌ 메뉴(File Edit View Window Help) ┬ 기능 탭: Analysis · Compare/Overlay · Modify · Profile · Arithmetic · Image · Utilities · Angle Resolved XPS │ Display Modes · Display Options · Reporting
│ Experiment 창 (Experimental Tree)  │ Control toolbar
│  Experiment                        ├──────────────────────────────┬───────────────────────────
│   └ X-Ray025 30um - FG ON          │ Platter View (홀더 사진)       │ SnapMap
│       └ Point                      │                              │
│ [Experiment | Sample | Cache] 탭   ├──────────────────────────────┴───────────────────────────
│ Point Object 창                    │ Live View (실시간 광학 카메라)
│  [Position|Spectrum|Auto Height|   │  - 노란 점선 십자선, 축척 막대 100.0 µm
│   AutoAnalyse|Lighting|General]    │  - 상하좌우 화살표, 좌하단 Z+/Z−, 우하단 회전
└ 상태줄: X-Ray · Ion · Flood · …    └ 상태줄: FOV 1.492 × 1.130 mm · X 35.837 mm · Y 36.229 mm · Z 33.400 mm · A 0.0°
```

### 왼쪽: Experiment 창 (실험 트리)
- **도구 모음**
  - 스펙트럼, 점, 선, 격자 등을 추가하는 아이콘이 있다.
  - 오른쪽에 실행, 이어 실행, 일시정지, 정지, 경고(!) 버튼이 있다.
- **트리 [그림 예시]**: `Experiment` → `X-Ray025 30um - FG ON` → `Point`
  - 노드 이름은 X선 spot 30 µm, Flood Gun 켬을 뜻한다.
  - X선 조건 노드 아래에 Point가 있고, Point 아래에 측정(Survey, Depth Profile 등)이 붙는 층 구조다.
- **아래 탭**: Experiment / Sample / Cache

### 왼쪽 아래: Point Object 창 (Position 탭)
- **Native Coordinates 체크 상자**
  - 체크됨: Defined Point, Enable Auto-Height
  - 체크 안 됨: Stored Point, Save Video Image, Enable Auto-Analyse, Optimise Acquisition Time
- **좌표 입력란(µm) [그림 예시]**: X 35822.2, Y 36203.3, Z 33400.4, Tilt 0.000(비활성), Azimuth 0.000
- **버튼**
  - Read / Move / Stop
  - 맨 아래: Apply / Reset / Close

### 오른쪽 위: Control toolbar (탭 "Optical View (Live Video)")
- 홀더 선택 드롭다운(`TopPlate`, 추정)
- 점 종류 드롭다운(`Point`)
- 카메라(이미지) 버튼
- `Spot Size (µm)` 입력란: 30 [그림 예시]
- **조명 제어 3개 (29–30쪽)**: 동축광(coaxial), 측면광(side), 로드록 위 벤치 조명

### 오른쪽: 세 화면
| 화면 | 내용 | 자동화에서의 쓰임 |
|---|---|---|
| Platter View (좌상단) | 홀더 전체 광학 영상 | 분할·측정점 계산의 입력 영상 |
| SnapMap (우상단) | X선으로 만든 위치 지도 | 광학으로 안 보이는 저대비 시료 확인 후보 (추후) |
| Live View (하단, 본문의 TTL View) | 분석 위치 주변의 실시간 광학 영상 | 위치 미세 조정, 점 위치 최종 확인 |

## 조작 절차 (매뉴얼 본문 기준)

1. **해당 위치로 이동 (38쪽)**
   - Platter View 또는 TTL View에서 더블클릭하면 XY 스테이지가 그 위치로 이동한다.
   - 위치 미세 조정은 TTL View에서 한다.
2. **높이 맞춤 (39–40쪽)**
   - 넓고 균일한 시료는 Auto-Height를 쓴다.
   - 작은 특징은 Height Adjust 절차를 따른다.
3. **측정 Point 등록 (44쪽)**
   - 실험 트리에 측정 Point를 삽입하는 것은 이동과 **별개의 절차**다.
   - 등록한 Point 아래에 Survey와 Depth Profile을 붙인다.
4. **영상 저장 (33쪽)**
   - Optical View의 `Save Image`로 영상을 저장한다.
   - 광학 이미지를 `.vgd`로 저장하면 시야 정보가 함께 저장된다.

> 자동화 문서와 도구에서도 **'해당 위치로 이동'** 과 **'Survey에 사용할 Point 등록'** 을 별도 단계로 다룬다. 이동만으로는 트리에 Point가 생기지 않는다.

## 좌표와 단위

- **단위 환산**: `mm × 1000 = µm`
  - 상태줄은 mm, Point Object 창은 µm로 표시된다.
- **두 표시값은 같다고 보지 않는다.**
  - Figure 19에서 상태줄 `X 35.837 mm`, `Y 36.229 mm`는 `35837 µm`, `36229 µm`다.
  - Point 입력란의 `35822.2 µm`, `36203.3 µm`와는 각각 14.8 µm, 25.7 µm 차이가 난다.
  - 이 그림만으로는 이 차이를 장비 오차로 해석할 근거가 없다. 상태줄은 현재 스테이지 위치이고, 입력란은 저장된 Point 값일 수 있다.
  - 두 표시값의 관계는 **이동 완료 후 `Read`를 누른 같은 시점에** 대조한다.
- **Z(높이)**
  - 첫 구현은 **XY 후보만 제안**한다.
  - Z는 해당 시료의 검증된 레시피(Auto-Height 또는 Height Adjust)를 따른다.

## 영상 축척의 적용 범위

- Figure 19의 시야 `약 1.49 × 1.13 mm`와 축척 `100 µm`는 **그 화면의 Live View 값**이다 [그림 예시].
- Platter View의 `µm/px`는 이 값과 다르다. 홀더 전체를 찍은 **원본 영상에서 따로 보정**해야 한다 [현장 검증].

## 우리 코드와의 연결

1. **보정 (`apm_point/calibration.py`)**: Platter View 픽셀을 스테이지 X/Y로 바꾸는 2차원 아핀 보정이다.
   - **일직선 위에 있지 않은 대응점이 최소 3개** 필요하다.
   - 대응점 수집:
     1. 홀더 표식(모서리, 나사 구멍 등)으로 이동한다(더블클릭 후 TTL View에서 미세 조정).
     2. `Read`를 누른다.
     3. 이때의 X/Y(µm)와 Platter View 픽셀 위치를 한 쌍으로 기록한다.
   - **보정 재사용은 [현장 검증] 항목이다.**
     - 정확도는 보정에 쓰지 않은 홀더 안 다른 지점에서 확인한다.
     - 홀더를 다시 로딩한 뒤에도 확인한다.
     - 한 지점만 대조해서는 홀더 회전이나 축척 변화를 판별할 수 없다.
2. **출력 단위**: tree.json은 `stage_mm`다. Point Object 창에 넣을 때는 ×1000 해서 µm로 넣는다.
3. **트리 구조**: `Experiment → X선 조건(spot, FG) → Point(시료 이름) → Survey + Depth Profile`
4. **측정원 크기**
   - `config/default.yaml`의 `spot_um: 400`, `etch_raster_um: 2000`, `safety_um: 200`은 [합성 시험 값]이다. Figure 19의 30 µm는 [그림 예시]다.
   - 측정원 반지름은 spot 반지름과 에칭 래스터 외접원 반지름 중 큰 쪽에 여유를 더한 값이다. 지금 값으로는 에칭 래스터가 반지름을 정한다.
   - 실제 X선 spot과 에칭 래스터 크기는 [현장 검증] 항목이다. 확인한 값으로 바꾼다.

## 첫 현장 자료 (확인 목록)

1. **Platter View 원본 영상과 픽셀 크기**
   - Platter View에서 `Save Image` 또는 `.vgd`로 저장한 원본 영상
   - 그 영상의 픽셀 크기(µm/px)
2. **같은 Point의 좌표 캡처**
   - 같은 Point에서 `Read`를 누른 직후의 상태줄과 Position 탭을 한 장에 담은 캡처
3. **회사 장비 값**
   - 실제 홀더 이름
   - X-ray spot 크기(그림의 30 µm는 예시)
   - 에칭 래스터 크기(합성 시험의 spot 400 µm, 래스터 2000 µm는 예시)
4. **소프트웨어**
   - 설치된 Avantage 버전
   - 점 목록 가져오기(import) 메뉴 유무. 없으면 좌표를 Point Object 창에 직접 입력한다.
