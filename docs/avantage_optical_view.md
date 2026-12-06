# Avantage Optical View 화면 (NEXSA 운용 매뉴얼 Figure 19)

출처: Thermo NEXSA 운용 매뉴얼 29쪽 "Figure 19: Optical View Window" 캡처. 해상도가 낮아 작은 글자는 추정이 섞여 있으며, 확실하지 않은 것은 (추정)으로 표시했다.

## 화면 구성

```
┌ 메뉴(File Edit View Window Help) ┬ 기능 탭: Analysis · Compare/Overlay · Modify · Profile · Arithmetic · Image · Utilities · Angle Resolved XPS │ Display Modes · Display Options · Reporting
│ Experiment 창 (Experimental Tree)  │ Control toolbar
│  Experiment                        ├──────────────────────────────┬───────────────────────────
│   └ X-Ray025 30um - FG ON          │ Platter View (홀더 사진)       │ SnapMap
│       └ Point                      │  - 현재 위치 녹색 표시          │  - X선으로 본 위치 지도
│ [Experiment | Sample | Cache] 탭   ├──────────────────────────────┴───────────────────────────
│ Point Object 창                    │ Live View (실시간 광학 카메라)
│  [Position|Spectrum|Auto Height|   │  - 노란 점선 십자선 = 분석 위치, 녹색 표시
│   AutoAnalyse|Lighting|General]    │  - 축척 막대 100.0 µm, 상하좌우 화살표로 스테이지 이동
│                                    │  - 좌하단 Z+/Z− (높이), 우하단 회전
└ 상태줄: X-Ray · Ion · Flood · …    └ 상태줄: FOV 1.492 × 1.130 mm · X 35.837 mm · Y 36.229 mm · Z 33.400 mm · A 0.0°
```

### 왼쪽: Experiment 창(실험 트리)
- 도구 모음: 스펙트럼/점/선/격자(배열)/… 추가 아이콘, 오른쪽에 실행(▶), 이어 실행, 일시정지, 정지, 경고(!)
- 트리 예: `Experiment` → `X-Ray025 30um - FG ON`(X선 spot 30 µm, Flood Gun 켬) → `Point`
  - X선 조건 노드 아래에 Point 가 들어가고, Point 아래에 Survey·Snapshot·Depth Profile 같은 측정이 붙는 구조(우리 tree.py 출력과 같은 층 구조).
- 아래 탭: Experiment / Sample / Cache

### 왼쪽 아래: Point Object 창 (Position 탭)
- Native Coordinates
  - ☑ Defined Point, ☐ Stored Point, ☐ Save Video Image
  - ☑ Enable Auto-Height, ☐ Enable Auto-Analyse, ☐ Optimise Acquisition Time
- 좌표 입력 칸(µm): `X 35822.2`, `Y 36203.3`, `Z 33400.4`, `Tilt 0.000`(비활성), `Azimuth 0.000`
- 버튼: **Read**(현재 스테이지 위치를 칸에 읽어옴), **Move**(칸의 좌표로 이동), **Stop**
- 맨 아래: Apply / Reset / Close
- 다른 탭: Spectrum, Auto Height, AutoAnalyse, Lighting, General

### 오른쪽 위: Control toolbar (Optical View 탭 "Optical View (Live Video)")
- 홀더(플래터) 선택 드롭다운: `TopPlate` (추정)
- 이동/추가/삭제 아이콘, 점 종류 드롭다운 `Point`
- 카메라(스냅샷) 버튼
- `Spot Size (µm)` 입력: 30
- 슬라이더 3개: 조명 밝기·확대·초점 계열(추정)
- 기타: 이미지 관련 버튼, 위치 표시(⊕)

### 오른쪽: 세 화면
| 화면 | 내용 | 우리 자동화에서의 쓰임 |
|---|---|---|
| Platter View (좌상단) | 홀더 전체 사진. 현재 위치가 녹색으로 표시됨 | **분할·측정점 계산의 입력 영상** (지금 코드가 다루는 영상) |
| SnapMap (우상단) | X선(이차전자/광전자)으로 그린 작은 위치 지도 | 광학으로 안 보이는 저대비 시료 확인 후보(추후) |
| Live View (하단) | 실시간 광학 카메라. FOV 약 1.49 × 1.13 mm, 축척 100 µm, 십자선 = 분석 위치 | 점 위치 최종 확인, 고배율 가장자리 확인(추후) |

## 좌표 관계

- 스테이지 좌표는 상태줄은 mm, Point Object 창은 µm 로 표시된다(35.837 mm ≈ 35837 µm 수준).
- Platter View 에서 위치를 누르면 스테이지가 그 위치로 이동하고, Live View 는 그 주변 약 1.5 mm 를 보여 준다(매뉴얼 그림과 일반 사용 방식에 근거, 본문 미확인).
- Z(높이)는 Auto-Height 가 시료마다 맞추므로 자동화는 X·Y 만 정하면 된다.

## 우리 코드와 연결

1. **보정 대응점 수집(`apm_point/calibration.py`)**: Platter View 픽셀 → 스테이지 X/Y 아핀 변환은 대응점 3개 이상이 필요하다.
   - Platter View 에서 홀더 모서리·나사 구멍 같은 표식을 눌러 이동 → Point Object 의 **Read** → X/Y(µm)를 기록하면 (픽셀, 스테이지) 쌍 하나가 된다.
   - 같은 홀더면 한 번 구한 변환을 계속 쓸 수 있고, 매 로딩 1점으로 잔차만 확인하면 된다.
2. **출력 단위**: tree.json 은 `stage_mm` 를 쓴다. Point Object 창에 넣을 때는 ×1000 해서 µm 로 넣는다.
3. **트리 구조**: `Experiment → X선 조건(spot·FG) → Point(시료 이름) → Survey + Depth Profile`. spot 은 Control toolbar 의 Spot Size 와 X선 노드 이름(예: X-Ray025 30um)에 같은 값이 들어가야 한다. 측정원 계산(`Clearance.spot_um`)도 이 값과 맞춘다.
4. **Auto-Height**: Point 마다 켜 둔다(그림에서도 켜짐). 높이는 자동화 대상에서 뺀다.
5. **Live View 확인(추후)**: 자동 승인 점으로 이동했을 때 십자선 주변 FOV 안에 시료 가장자리·클립이 없는지 사람이 한 번 보는 단계로 쓸 수 있다. 축척(100 µm 막대)이 있으므로, 화면 캡처를 받으면 가장자리 거리 자동 검사도 가능하다.

## 아직 모르는 것 (확인 요청)
- Platter View 영상의 실제 해상도(µm/px)와 내보내기 방법(파일 저장 가능 여부)
- 점 목록을 파일로 불러오는 기능(가져오기/매크로) 유무 — 없으면 좌표를 Point Object 창에 손으로 넣어야 함
- 회사 장비의 홀더 이름(TopPlate 등)과 Platter View 좌표 원점·축 방향
