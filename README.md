# 자연어 지시 드론 차량 추적의 실패 감지와 유형별 복구

*Failure-Aware Language-Guided Aerial Target Following*

> **핵심 요약**
> - **문제:** 자연어로 지정한 차량을 따라가는 드론은 비슷한 차로 넘어가거나 처음부터 다른 차를 골라도 화면에 차량이 남아 있어 스스로 실패를 모를 수 있다.
> - **구현:** CARLA 환경에서 영어·한국어 지시 차량 추적 시스템(백본 1, 모듈형), 실시간 3층 실패 감시기(v2·v3), 실패 유형별 자동 복구 3종(색 필터 재지정 · 도로 경로 재탐색 · 시선 3D 재정렬 및 쌍둥이 안전 정지)을 구축하고, 같은 자기 신뢰도 맹점이 End-to-End VLA(백본 2, `Qwen3-VL-2B-OFT`)에서도 나타나는지 교차 확인했다.
> - **결과:** 봉인 본평가(170회)에서 v2는 오경보를 자기 신뢰도 기준 대비 1/5(2.4% 대 11.2%)로 줄였고, 미학습 공개 확인에서 v3는 ID switch·이탈 감지를 6/22에서 19/22로 높였다. 자동 복구는 초기 지정 오류 8/12(4장면), 고가도로 가림 소실 16/20(8/10장면, 기존 1/28), ID switch·이탈 10/14 복구 + 3 안전 정지를 기록했다. 순수 End-to-End VLA는 미학습 84회(42장면)에서 평균 목표 유지 78.3%(중앙값 85.3%, 평균 거리 오차 14.5 m·중앙값 5.3 m)를 보였고, ID switch 30건 중 28건에서 자체 불확실도가 0.05 미만으로 남아 같은 맹점이 재현됐다.

[![고가도로 아래 가림 뒤 도로 경로 재탐색으로 원래 목표를 다시 잡는 장면](car_follow/outputs/examples/demo_gif_overpass_recover.gif)](car_follow/outputs/examples/readme_highlights.mp4)

*공개 개발 시험 `fdev-A3-001`(한국어 `"가장 앞에 있는 검은색 세단을 따라가"`). 27.0초 고가도로 가림 소실 경보 뒤, 정적 도로 중심선을 따라 22 m 고도로 고가도로를 넘어 33.1초에 원래 목표를 재획득한다.*

[복구 3종 + End-to-End VLA 하이라이트 영상 (56.5초, 6.6 MB)](car_follow/outputs/examples/readme_highlights.mp4) · [직접 지시문을 입력하는 시연 조작 영상](car_follow/outputs/examples/demo_operation.mp4)

---

## 1. 문제 정의와 연구 질문

자연어 지시로 차량을 추적하는 드론은 목표 지정, 프레임 간 신원 유지, 3차원 위치 추정과 제어라는 세 단계를 연속해서 수행한다. 이 가운데 하나가 틀어져도 드론 카메라에는 여전히 차량이 보일 수 있다. 고가도로 아래처럼 차체가 아예 사라지면 탐지 점수가 떨어져 실패가 드러나지만, 신호 대기열에서 3차원 추정 위치만 앞차로 밀리거나 처음부터 다른 색 차량을 고른 경우에는 탐지기와 언어 모델 모두 높은 확신을 유지한 채 잘못된 차를 따라간다.

본 프로젝트의 중심 목표는 탐지 점수가 떨어지지 않은 채 다른 차로 넘어가는 ID switch를 포함해, 차량 정답 없이 비행 중 관측만으로 실패의 발생과 유형을 판별하고 유형에 맞게 자동으로 복구하거나 구분할 수 없는 쌍둥이 상황에서는 안전하게 정지하는 것이다.

### 용어 통일

이 문서에서는 실패 유형과 복구 방법을 아래 이름으로 통일해 사용한다.

| 구분 | 문서 표기 | 영문 / 의미 | 구현 모듈 |
|---|---|---|---|
| 실패 1 | 초기 지정 오류 | first-pick error (시작 시 지시문과 다른 차 선택) | – |
| 실패 2 | 가림 소실 | occlusion loss (고가도로 등으로 차체 관측 단절) | – |
| 실패 3 | ID switch·이탈 | silent ID switch / drift (상자 전환 · 추정 위치 전환 · 위치 이탈) | – |
| 복구 1 | 색 필터 재지정 | 문장 색과 맞는 후보만 남겨 VLM 재질의 | `redesignate.py` |
| 복구 2 | 도로 경로 재탐색 | 정적 도로 중심선 · 22 m 상승 · 3D 고도 · 외형 기반 재획득 | `reacquire_v2.py` |
| 복구 3 | 시선 재정렬 · 시점 확장 | 카메라 시선 3D 재초기화 / 상승 재식별 · 쌍둥이 안전 정지 | `switch_recover.py` |

### 연구 질문

1. **관측 가능성(RQ1).** 탐지 점수, 트랙 연결 비용, VLM 확신 같은 단일 자기 신뢰도는 어떤 실패에서 반응하고 어떤 실패에서 정상 범위에 남는가?
2. **감지와 진단(RQ2).** 문장–차체 색 대조, 트랙 운동, 영상 시선과 3D 추정 위치의 기하 관계를 결합하면 오경보를 억제하면서 ID switch·이탈과 초기 지정 오류를 추가로 포착할 수 있는가?
3. **유형별 복구(RQ3).** 초기 지정 오류, 가림 소실, ID switch 각각에 맞춘 인과적 자동 복구는 정지만 하는 대응과 비교해 실제 목표 복구와 안전 정지 결과를 어떻게 바꾸는가?
4. **VLA 교차 확인(RQ4).** 탐지기·추적기 없이 RGB와 자연어만으로 연속 제어하는 End-to-End VLA 백본에서도 ID switch 시 자기 신뢰도 맹점이 동일하게 나타나는가?

**저장소 구성.** 이 문서의 본문은 Phase 2(`car_follow/`, 자연어 지시 차량 추적과 실패 감지·복구 및 VLA 교차 확인)를 다루며, 선행 단계인 Phase 1(`landing_vla/`, Project AirSim 착륙 VLA)은 9절에 요약한다.

---

## 2. 시스템 구조

```mermaid
flowchart LR
    S[입력 문장<br/>영어·한국어] --> C[문장 형식 확인]
    C --> V[초기 지정<br/>Qwen3-VL-4B QLoRA]
    R[드론 RGB 카메라] --> D[차량 탐지<br/>RF-DETR-Small]
    DC[깊이 카메라] --> E[3D 위치 추정]
    D --> E --> T[세계 좌표 추적기]
    D --> V
    V --> T
    T --> F[추종 제어<br/>뒤 20 m · 위 15 m]
    DC --> G[고도 회피] --> F
    T --> M[3층 감시기 v3<br/>0.14 ms/tick]
    D --> M
    V --> M
    M -->|초기 지정 오류| H1[색 필터 재지정]
    M -->|가림 소실| H2[도로 경로 재탐색]
    M -->|ID switch| H3[시선 재정렬 / 시점 확장<br/>쌍둥이 시 안전 정지]
    R -.->|RQ4 교차 확인| VLA[백본 2: End-to-End VLA<br/>Qwen3-VL-2B-OFT · 95.5 ms]
    S -.-> VLA
    VLA -.->|5D 연속 행동 청크 + p_vis| F
```

전체 파이프라인은 단일 12 GB GPU(RTX 5070)에서 CARLA 0.9.16(Town05, 동기 모드 20 Hz)과 함께 동작한다.

- **백본 1 (모듈형 주 시스템):** RF-DETR-Small이 차량 후보 상자를 검출하면, 후보에 번호를 붙인 화면(Set-of-Mark)과 문장을 4-bit QLoRA로 미세조정한 Qwen3-VL-4B에 3회 번호를 섞어 질의해 초기 목표를 정한다. 이후 깊이 영상으로 각 상자의 3D 세계 좌표를 추정해 ByteTrack 방식으로 추적하며, 자체 점질량 동역학 모델(최고 속도 25 m/s, 가속도 6 m/s², 지연 0.5초)과 깊이 기반 고도 회피가 차량 뒤 20 m · 위 15 m를 유지한다.
- **3층 실패 감시기 (v2 → v3):** 1층 지정 확인(VLM 외부 차체 색 대조), 2층 운동·기하(미연결 지속, 상자 모양 변화, 깊이 시야·화면 경계), 3층 자기 신뢰도(탐지 점수, 연결 비용, VLM 확신)를 개발 정상 구간 기준 백분위 순위로 통합해 경보를 내고 2초 뒤 유형을 확정한다(감시기 연산 0.14 ms/tick). v3는 여기에 대기열의 추정 위치 전환을 잡기 위한 기하 규칙(상자 하단 중앙 시선과 추정 위치의 잔차가 최근 10초 중앙값보다 1.25 m 초과 증가하고, 동시에 20회 이상 연결된 다른 트랙이 2.5 m 이내 존재)을 더했다.
- **유형별 자동 복구 3종 (`recovery.py`):**
  1. *색 필터 재지정:* 초기 지정 오류 경보 시 문장 색과 호환되는 후보(`G1c < 0.5`)만 남겨 VLM에 재질의한다.
  2. *도로 경로 재탐색:* 가림 소실 확정 시 가림 직전 정상 추정치를 정적 오프라인 OpenDRIVE 도로 중심선에 스냅해 `z_road + 22 m` 고도로 고가도로 상판을 넘어 출구 회랑을 탐색하고, 3D 고도(`|z - z_road| <= 2.5 m`) · 도달 가능 거리 · 동일 차선 우선 · 색 호환 · 가림 전 Lab 외형 원형 · 3틱 연속 일치를 통과한 후보만 재획득한다.
  3. *시선 재정렬 · 시점 확장:* ID switch 경보 시 상자가 직전 정상 상자와 연속적이고 외형이 일치하면 카메라 시선과 도로 평면 교점(`+1.90 m`)으로 새 트랙을 즉시 재초기화한다. 상자 자체가 튄 경우에는 `+6.5 m` 상승해 외형으로 재식별하되, 외형이 구분되지 않는 쌍둥이 차량 앞에서는 억지 선택 대신 `identity_unknown` 안전 정지를 유지한다.
- **백본 2 (End-to-End 추적 VLA, RQ4 교차 확인용):** `Qwen/Qwen3-VL-2B-Instruct`(bf16 + LoRA 19.02M) 위에 OpenVLA-OFT 방식의 병렬 연속 행동 청크 헤드(`4 step × 5D = 0.80 s`, 5 Hz)와 보조 목표 위치·가시성 헤드(`u, v, p_visible`)를 결합했다. 탐지기·추적기·깊이 없이 RGB 3프레임 `[I_0(시작 참조), I_{t-0.4s}, I_t]`(`336×196`), 영어·한국어 문장, 카메라 피치만으로 비행한다.

세부 모듈 목록은 [car_follow README 2절](car_follow/README.md#2-시스템-구성), 복구·VLA 세부 설계는 [recovery_and_vla.md](car_follow/docs/recovery_and_vla.md)에 정리되어 있다.

---

## 3. 시연

아래 네 장면은 모두 공개 시험을 실제로 비행해 녹화한 화면이다. 백본 1 시연의 하단 우측 지도는 시뮬레이터 기준 역할(초록: 실제 목표, 주황: 닮은 차)을 표시 전용으로 그리며 드론과 감시기에는 전달되지 않는다. 위험도 막대는 감시 점수 자체에 따라 색이 바뀐다(임계 이상 빨강, 근접 주황, 정상 초록).

### 3.1 가림 소실 → 도로 경로 재탐색

상단 대표 GIF와 같은 장면이다(`fdev-A3-001`, 한국어 `"가장 앞에 있는 검은색 세단을 따라가"`). 27.0초 고가도로 아래에서 목표를 놓친 뒤, 29.0초에 22 m 고도로 도로 중심선을 따라 고가도로를 넘어 33.1초에 원래 검은 세단을 재획득해 비행 끝까지 추적한다. 기존 정지 전용 비교 시연은 [demo_gif_occlusion_loss.gif](car_follow/outputs/examples/demo_gif_occlusion_loss.gif)에 남아 있다.

### 3.2 ID switch → 시선 3D 재정렬

![대기열에서 ID switch 감지 후 시선 기반 3D 재정렬로 원래 목표 복구](car_follow/outputs/examples/demo_gif_switch_recover.gif)

*미학습 공개 시험 `open5_a2 / gen-A2-02`(영어 `"follow the blue hatchback furthest back"`, 경보 전후 0.45배속). 버스 옆 밀집 대기열에서 18.8초에 v3 기하 규칙이 ID switch를 감지하면 주황 경보 띠(`ID switch 감지 → 3D 위치 재정렬`)와 함께 상자 시선–도로 평면 교점으로 트랙을 재초기화한다. 이후 비행 끝까지 추가 경보 없이 원래 파란 해치백을 유지한다(기존 정지 전용 시연: [demo_gif_switch_alarm.gif](car_follow/outputs/examples/demo_gif_switch_alarm.gif)).*

### 3.3 초기 지정 오류 → 색 필터 재지정

![초기 지정 오류 경보 뒤 색이 맞는 후보 2대 중 다시 골라 원래 목표로 추적 전환](car_follow/outputs/examples/demo_gif_redesignate.gif)

*공개 개발 시험 `fdev-A2-028`(영어 `"follow the black hatchback furthest ahead"`, 0.75배속). VLM이 파란 차를 고르자 1.25초에 주황 띠(`재지정 중 · 고른 차의 색이 문장과 다름`)가 뜨며 색이 맞는 후보 2대만으로 다시 질의해 검은 해치백으로 추적을 전환한다. 재지정 뒤 2초 구간과 이후 비행 전체에서 목표 일치율은 100%였다.*

### 3.4 비교 백본: 순수 End-to-End VLA 폐루프 추적

![탐지기·추적기 없이 RGB 3프레임과 한국어 문장만으로 추종하는 End-to-End VLA](car_follow/outputs/examples/demo_gif_vla_tracking.gif)

*미학습 공개 시험 `open5_a3 / gen-A3-01`(한국어 지시, 후반 1.4배속). 탐지기·추적기·깊이·지도 없이 RGB 3프레임과 한국어 문장, 카메라 피치만으로 `vla_v2`가 연속 행동 청크를 출력해 곡선과 교차로 구간을 추종한다(목표 유지 100.0%, 평균 거리 오차 1.67 m; 녹색 원은 보조 헤드의 목표 위치 예측, 상단은 `vis`·`stac` 실시간 출력).*

---

## 4. 실험 설계와 평가 절차

### 실험 자료

모든 시험은 차량 40여 대의 주행을 1회 기록해 재생하므로 비교 대상이 동일한 교통을 본다. 한 장면의 영어·한국어 비행은 교통 기록을 공유하므로 비행 수와 독립 장면 수를 함께 적는다.

| 단계 | 자료 | 규모 (장면 / 비행) | 목적 |
|---|---|---:|---|
| 기준 추종 | 첫 데모 봉인 본평가 | 30 / 60 | 실패 주입 없는 정상 도로 추적 성능 |
| 실패 지도 | 공개 개발 (`dev` + 대기열 보강) | 128 / 256 | 단일 신호 맹점(RQ1) 및 감시기 설계 |
| 감시기 v2 | 봉인 보정 · 봉인 본평가 | 보정 51 · 본평가 85 / 170 | 사후 튜닝 없는 감시기 비교(α = 0.10) |
| 감시기 v3 | 미학습 공개 확인 (`open3`) | 56 / 112 | v2 대비 v3 기하 규칙 짝지은 비교 |
| 복구 1 (재지정) | 미학습 공개 확인 (`open4_a2`) | 40 / 80 | 색 필터 재지정의 복구 이득과 정상 훼손 |
| 복구 2·3 | 개발 A3·A2 / 미학습 `open5_a3`·`open5_a2` | 미학습 30 / 60 | 도로 경로 재탐색 · 시선 재정렬 동결 검증 |
| 백본 2 (VLA) | DART 학습 / 미학습 폐루프 3종 | 학습 135 / 평가 42 / 84 | 순수 VLA 추적 성능 및 H1 교차 확인 |

### 라벨, 입력 범위와 무결성 규칙

- **입력 분리:** 백본 1과 감시기는 RGB·깊이 영상, 입력 문장, 탐지·추적 결과, 드론 자신의 위치·자세·속도(및 도로 경로 재탐색의 정적 오프라인 OpenDRIVE 지도)만 사용한다. 백본 2(VLA)는 RGB 3프레임, 문장, 카메라 피치만 사용한다. 목표 차량의 실제 좌표와 instance segmentation은 비행 종료 후 라벨링·채점과 시연 지도 표시에만 쓴다.
- **정답 라벨:** 채점기는 추적 상자가 다른 차로 넘어간 *상자 전환*(box switch), 3D 추정만 다른 차로 넘어간 *추정 위치 전환*(estimate switch), 추정 오차가 4 m를 0.5초 이상 초과한 *위치 이탈*(drift)을 ID switch·이탈로 묶고 원인 분석 시 분리한다. 백본 2(VLA)는 명시적 상자가 없으므로 드론의 자세·시선으로 추종 대상을 사후 정의했다(`vla_eval.py`).
- **사전 동결과 봉인:** 봉인 목록(`calibration`, `main`)은 해시와 함께 봉인해 v2 본평가에 1회만 사용했고, 이후 개선(v3, 복구 3종, VLA)에는 열지 않았다. v3와 복구 3종은 확인용 새 공개 시험을 생성하기 전에 규칙 파일(`monitor_rule_v3.json`, `redesignate_rule.json`, `recovery_rule.json`)에 지정 핵심 파일의 SHA-256과 채택 기준을 고정한 뒤 1회만 실행했다.
- **통계 해석 주의:** 영어·한국어 비행이 동일 교통 장면을 공유하므로 비행 단위 95% 신뢰구간과 McNemar p값은 참고값으로 읽어야 하며, 독립 장면 수를 함께 제시한다.

---

## 5. 실험 결과

### 5.1 기준 추종 성능 (첫 데모 봉인 본평가)

실패 사건을 주입하지 않은 봉인 본평가 30장면(영어·한국어 각 30회)에서 백본 1은 네 가지 기준을 모두 통과했다.

**표 1. 백본 1 기준 추종 성능 (봉인 30장면, 60회 비행)**

| 언어 | 초기 지정 (≥ 90%) | ID switch 없음 (≥ 90%) | 목표 유지 (≥ 95%) | 거리 오차 (≤ 3.0 m) |
|---|---:|---:|---:|---:|
| 영어 | 30/30 | 30/30 | 97.4% (평균) | 1.8 m |
| 한국어 | 30/30 | 29/30 | 97.4% (평균) | 1.8 m |

### 5.2 실패 지도와 단일 자기 신뢰도의 맹점 (RQ1)

공개 개발 256회 비행의 최초 실패를 집계한 결과, 신호 대기열 202회 중 18회(8.9%)에서 ID switch·이탈이 발생했으며 그중 12회가 추정 위치 전환, 4회가 상자 전환, 2회가 위치 이탈이었다. 같은 실패 장면 14개를 각 4회 재비행했을 때 재발 빈도는 22/56회(39.3%)로 교통을 재생해도 확률적 변동이 있었다.

![대기열 비행의 첫 실패 유형과 장면별 재발 횟수](car_follow/outputs/examples/queue_failure_analysis.png)

정상 비행 오경보를 제한한 문턱에서 탐지 점수 단독 기준은 가림 소실 41/41건을 모두 감지했지만 **ID switch·이탈 18건 중 12건을 놓쳤다.** 연결 비용 단독 기준은 정상 구간의 짧은 미연결 때문에 세 유형 모두 분리하지 못했다. 초기 지정 오류에서도 색을 놓친 16건 중 10건에서 VLM은 '분명함'으로 답했다. 즉 단일 자기 신뢰도는 대상이 사라질 때만 유효하고, 닮은 차가 화면을 채운 상태에서는 맹점을 가진다.

### 5.3 3층 감시기 비교: 봉인 본평가(v2)와 공개 확인(v3) (RQ2)

![감시기 결과: 봉인 본평가 v2와 미학습 공개 확인 v3](car_follow/outputs/examples/readme_monitor_results.png)

**표 2. 실패 유형별 감지율과 비행당 오경보율**

| 평가 자료 | 감시기 | ID switch·이탈 | 가림 소실 | 초기 지정 오류 | 비행당 오경보 |
|---|---|---:|---:|---:|---:|
| 봉인 본평가 (85장면 · 170회) | 자기 신뢰도만 | 10/29 | 4/4 | 0/6 | 19/170 (11.2%) |
| | 감시기 v2 | 7/29 | 4/4 | 4/6 | 4/170 (2.4%) |
| 새 공개 확인 `open3` (56장면 · 112회) | 감시기 v2 | 6/22 | 6/6 | 14/22 | 10/112 (8.9%) |
| | 감시기 v3 | 19/22 | 6/6 | 14/22 | 14/112 (12.5%) |

- **봉인 본평가에서 v2의 강점과 맹점:** 동일한 보정 기준(α = 0.10)에서 v2는 오경보를 11.2%에서 2.4%(95% 구간 0.6–5.9%)로 약 1/5로 줄이고 초기 지정 오류 4/6건을 유형까지 정확히 진단했다(자기 신뢰도 기준은 ID switch·이탈 유형 정확도 0/10, 초기 지정 0/6). 반면 ID switch·이탈 감지는 7/29에 그쳤고, 놓친 사례 대부분은 상자는 목표에 남고 3D 추정만 앞차로 밀린 추정 위치 전환(2/24 감지)이었다.
- **v3 기하 규칙의 효과와 비용:** 공개 개발 기록 532회로 원인을 분석해 추가한 v3 규칙은 새 공개 시험 `open3`에서 추정 위치 전환 감지를 1/17에서 14/17로, 전체 ID switch·이탈 감지를 6/22에서 19/22로 높였다(v3만 감지 13회, 반대 0회; 비행 단위 McNemar p = 0.0002). 유형 정확도도 2/6에서 15/19로 올랐다. 대신 오경보가 4회(8.9% → 12.5%, p = 0.125) 늘었으며, 늘어난 4회 중 3회는 추정 오차가 1.3–2.7 m 끌렸으나 채점 라벨 기준(3–4 m)에는 못 미친 대기열 비행이었다. 11개 비교군 전체 표는 [car_follow README 4.5–4.6절](car_follow/README.md#45-봉인-보정과-본평가)에 있다.

### 5.4 실패 유형별 자동 복구 3종 (RQ3)

![실패 유형별 자동 복구 결과: 고가도로 가림, ID switch, 미학습 3종 통합](car_follow/outputs/examples/readme_recovery_results.png)

**표 3. 초기 지정 오류 대응 비교 (미학습 `open4_a2` 40장면 · 80회 중 초기 오류 20회 / 10장면)**

| 대응 | 실제 목표 복구 | 정지 유지 | 다른 차 추종 |
|---|---:|---:|---:|
| 감시 없음 | 0 | 0 | 20 |
| 경보 시 정지 | 0 | 12 | 8 (미감지) |
| 색 필터 재지정 | 8 (4장면) | 2 (호환 후보 없음) | 10 (미감지 8 + 타 오답 2) |

- **초기 지정 오류 해석:** 경보가 난 12회 기준 복구는 8/12(66.7%, 4개 장면)이며, 초기 오류 전체 20회 기준으로는 8/20(40.0%)이다. 복구 판정은 재지정 직후 2초 구간 목표 일치율 80% 이상을 썼고, 복구된 8회 모두 이후 잔여 비행 전체에서 99.9–100% 목표를 유지했다. 처음 지정이 맞았던 60회 중 오경보 2회는 재지정 뒤에도 원래 목표를 유지했다.

**표 4. 가림 소실과 ID switch·이탈 자동 복구 결과 (규칙 동결 전후)**

| 실패 유형 · 평가 자료 | 비행 (장면) | 목표 복구 (장면) | 안전 정지 | 다른 차 오추적 | 잔여 유지 중앙값 |
|---|---:|---:|---:|---:|---:|
| 가림 소실 · 기존 `reacquire.py` (`dev+open2`) | 28 (14) | 1/28 (3.6%) | – (실패 16) | 24 | – |
| 가림 소실 · 도로 경로 재탐색 (`dev+open2`) | 32 (16) | 30/32 (15장면) | 0 (실패 0) | 2* | 1.000 |
| 가림 소실 · 도로 경로 재탐색 (미학습 `open5_a3`) | 20 (10) | 16/20 (8장면) | 0 (실패 0) | 4 | 1.000 |
| ID switch·이탈 · 시선 재정렬·확장 (`silent_dev`) | 14 (8) | 8/14 (5장면) | 5 (쌍둥이 4) | 1 (1장면) | 1.000 |
| ID switch·이탈 · 시선 재정렬·확장 (미학습 `open5_a2`) | 14 (8) | 10/14 (6장면) | 3 (쌍둥이 2) | 1 (1장면) | 1.000 |

* `dev+open2`의 다른 차 오추적 2건(`fdev-A3-006`)은 고가도로 진입 전 1.25초 그늘 오경보 재지정에서 이미 다른 파란 차로 이동한 비행이다.

- **고가도로 가림 복구 해석:** 기존 1/28 실패의 원인은 곡선 진입 직선 외삽 이탈, 출구 신호 정차 추월, 고가도로 상판(`z ≈ +6–8 m`) 차량 오추적이었다. 정적 OpenDRIVE 도로 중심선과 22 m 상승, 3D 고도 게이트(`|z - z_road| <= 2.5 m`), 외형 원형·연속 확인을 결합하자 미학습 쌍둥이 고가도로 시험 `open5_a3`에서 16/20회(8/10장면, 전체 평균 목표 유지 83.4%, 탐색 실패 0건)를 복구했고, 복구된 16회 모두 비행 끝까지 목표를 유지했다.
- **ID switch 복구 해석:** v3 경보 시점의 약 90%에서 영상 상자는 여전히 목표 위에 남아 있어, 카메라 시선–도로 평면 교점(`+1.90 m`) 기반 3D 재정렬이 미학습 `open5_a2`에서 10/11회 적중했다. 상자가 튄 쌍둥이 대기열에서는 억지 재지정 대신 `identity_unknown` 안전 정지로 대응해, 작동 14회 중 13회(92.9%)가 실제 목표 복구(10) 또는 안전 정지(3)로 귀결됐다.

### 5.5 교차 확인: End-to-End VLA에서의 추적과 자기 신뢰도 맹점 (RQ4)

![모듈형 대 End-to-End VLA 비교 및 End-to-End VLA에서의 H1 맹점](car_follow/outputs/examples/readme_vla_results.png)

먼저 프롬프트 설계 대조에서 자기회귀 지름길 문제를 확인했다. 자체 속도(`vf, vr, vz`)와 직전 행동을 프롬프트에 넣은 초기 모델(`vla_v1`)은 오프라인 검증 오차가 낮았으나(`val_act_l1 = 0.0248`), 폐루프 `demo1_dev` 6회 파일럿에서는 자체 속도를 복사하며 발산했다(목표 유지 2.5%, 평균 거리 오차 116.25 m). 속도·직전 행동을 제거하고 연속 Ornstein-Uhlenbeck 교란을 주입한 DART 교사 데이터(135장면, 26,595스텝)로 재학습한 `vla_v2`는 동일 6회에서 목표 유지 100.0%, 평균 거리 오차 3.61 m(추론 92.4 ms)로 개선됐다.

**표 5. 백본 2 End-to-End VLA (`vla_v2`) 미학습 84회(42장면) 폐루프 성능**

| 평가 세트 | 비행 (장면) | 평균 목표 유지 (중앙값) | 평균 거리 오차 (중앙값) | 추론 지연 |
|---|---:|---:|---:|---:|
| `demo1_dev` 영어 | 20 (20) | 74.9% (96.1%) | 23.2 m (4.70 m) | 92.8 ms |
| `demo1_dev` 한국어 | 20 (20) | 78.8% (96.6%) | 17.5 m (4.97 m) | 92.5 ms |
| `open5_a3` 고가도로 | 20 (10) | 79.1% (84.8%) | 8.48 m (4.95 m) | 99.8 ms |
| `open5_a2` 신호 대기열 | 24 (12) | 79.9% (80.1%) | 9.85 m (7.58 m) | 96.9 ms |
| 전체 합계 | 84 (42) | 78.3% (85.3%) | 14.5 m (5.30 m) | 95.5 ms |

**표 6. End-to-End VLA에서의 자기 신뢰도 맹점 (H1 교차 확인)**

| 평가 구간 | 행동 기반 전환 중 과신 (`1 - p_vis < 0.05`) | 가림 소실 중 고불확실 (`1 - p_vis >= 0.5`) | 정상 / 전환 / 소실 평균 `1 - p_vis` |
|---|---:|---:|---:|
| 실패 시험 `open5_a3 + open5_a2` (44회) | 17/17 (100%) | 19/22 (86.4%) | 0.0004 / 0.0804 / 0.6653 |
| 전체 84회 합계 | 28/30 (93.3%) | 29/38 (76.3%) | 0.0004 / 0.0979 / 0.6345 |

- **VLA 성능과 한계:** 순수 End-to-End VLA는 탐지기·추적기·깊이 없이도 28/84회 비행에서 99% 이상 목표를 유지하고 영어·한국어 양방향 10.5 Hz 제어를 보였다. 다만 일부 이탈 비행 때문에 전체 평균 거리 오차가 14.5 m(중앙값 5.30 m)로 백본 1(기준 1.8 m)보다 크며, 정밀 추종에서는 모듈형 백본이 앞선다.
- **H1 교차 확인:** 실패 시험 44회에서 VLA의 자체 가시성 불확실도는 가림 소실 시 0.6653(19/22)으로 치솟았지만, ID switch 17건 모두(전체 84회 기준 28/30건)에서 0.05 미만(95% 이상 자기 확신)을 유지했다. 시간적 행동 일관성(`STAC`) 역시 정상 0.027 대비 전환 0.056 · 소실 0.046에 그쳤다. ID switch에서의 자기 신뢰도 맹점은 모듈형뿐 아니라 End-to-End VLA에서도 재현되는 현상임을 확인했다. 상세 결과는 [recovery_and_vla.md](car_follow/docs/recovery_and_vla.md)에 있다.

---

## 6. 한계

1. **공개 시험 1회 검증:** 감시기 v3, 유형별 복구 3종, End-to-End VLA는 봉인 `main` 목록을 다시 열지 않고 별도 미학습 공개 시험에서 각 1회 확인했다. v3는 v2의 보정 문턱을 그대로 사용해 오경보율 12.5%는 보정 보장값이 아닌 관측값이다.
2. **적용 조건의 제약:** v3 기하 규칙은 같은 차선에서 근접한 대기열 상황을 전제로 해 옆 차선 교차에서 발생하는 ID switch에는 적용되지 않는다. 도로 경로 재탐색은 정적 오프라인 OpenDRIVE 도로 지도에 의존하며, 외형이 동일한 쌍둥이 차량이 교차한 뒤에는 신원 복구 대신 `identity_unknown` 안전 정지로 대응한다.
3. **색 판정과 렌더링:** CARLA에서 회색 차체는 조명·반사로 흰색·은색 또는 검정과 겹쳐(상자 색 판정 88.5%, 회색 단독 0/27) 무채색 호환 묶음을 썼고, 회색과 흰색 사이의 초기 지정 오류는 걸러내지 못한다.
4. **End-to-End VLA 추종 정밀도와 미통합:** `vla_v2`는 평균 거리 오차가 14.5 m(중앙값 5.30 m)로 이탈 사례가 남아 있으며, 외부 3층 감시기·복구 모듈과의 직접 결합 및 온라인 DAgger 보강은 후속 과제다.
5. **단일 시뮬레이터와 출발 조건:** 모든 실험은 CARLA Town05의 맑은 낮, 기록된 교통 재생, 자체 점질량 드론 동역학, 참 목표 위 출발 조건에 한정된다. 타 맵·악천후·야간·임의 출발·실제 드론 비행은 범위 밖이다.

전체 한계와 세부 논의는 [car_follow README 7절](car_follow/README.md#7-한계)에 정리되어 있다.

---

## 7. 결론

자연어 지시 항공 차량 추적에서 실패를 사후에 채점하는 것과 드론이 비행 중에 스스로 알아차리고 복구하는 것은 다른 문제다. 단일 자기 신뢰도는 고가도로 가림 소실에서는 잘 반응했지만, 닮은 차로 넘어가는 ID switch에서는 모듈형 백본(12/18 미감지)과 End-to-End VLA 백본(28/30 과신, 실패 시험 17/17) 모두에서 맹점을 보였다.

이에 문장–차체 색 대조와 영상 시선–추정 위치 기하 감시(v3, 0.14 ms/tick)를 결합하고, 세 실패 유형 각각에 맞춘 인과적 복구(색 필터 재지정 8/12, 도로 경로 재탐색 16/20, 시선 3D 재정렬 10/14 + 쌍둥이 안전 정지 3)를 구현해 미학습 공개 시험에서 효과를 확인했다. 향후 새 봉인 본평가, 타 맵·임의 출발 일반화, VLA와 외부 감시·복구의 결합으로 확장할 수 있다.

---

## 8. 실행과 재현 범위

### 8.1 외부에서 바로 실행 가능한 항목

| 항목 | 필요한 환경 | 실행 방법 |
|---|---|---|
| 단위 테스트 (208개) | Python 3.12 + `car_follow/requirements-test.txt` (GPU·시뮬레이터 불필요) | 아래 8.2절 |
| 백본 1 실시간 시연 | NVIDIA 12 GB GPU, CARLA 0.9.16 Windows 패키지, Hugging Face 공개 어댑터·`dev` 장면 | 아래 8.3절 |
| 결과표 검증 | Git에 포함된 `car_follow/outputs/failure_map/*.json` 및 그래프 스크립트 | `make_readme_figures.py`, `make_recovery_vla_figures.py` |

### 8.2 단위 테스트 실행 (GPU 없이)

```powershell
cd car_follow
pip install -r requirements-test.txt
python -m unittest discover -s tests                 # 단위 테스트 208개, 시뮬레이터 없이 수 초
```

같은 테스트가 push마다 GitHub Actions(`.github/workflows/tests.yml`, Ubuntu)에서 실행된다.

### 8.3 백본 1 시연 프로그램 실행

CARLA 0.9.16 Windows 패키지를 `car_follow/assets/carla-0.9.16/CarlaUE4.exe` 위치에 설치한 뒤([setup.md](car_follow/docs/setup.md)) 아래 명령을 실행한다. QLoRA 어댑터([gyann/failure-aware-car-follow-qlora](https://huggingface.co/gyann/failure-aware-car-follow-qlora))와 공개 `dev` 장면([gyann/failure-aware-car-follow-scenes](https://huggingface.co/datasets/gyann/failure-aware-car-follow-scenes))은 `fetch_assets.py`가 자동으로 내려받는다.

```powershell
cd car_follow
uv sync                                               # Python 3.12, PyTorch(CUDA 12.8), RF-DETR, bitsandbytes
uv run python scripts/fetch_assets.py                 # 기반 Qwen3-VL-4B, QLoRA 어댑터, 공개 dev 장면 받기
uv run python scripts/demo_app.py                     # 기본: 설치된 CARLA를 자동으로 띄워 시작 (v3 + 복구 3종)
uv run python scripts/demo_app.py --no-start          # CARLA가 이미 실행 중일 때 연결
```

어댑터와 장면만 받으려면 `fetch_assets.py --skip-base`를 쓴다. 복구 옵션을 끄려면 `--redesignate off`, `--no-search`, `--no-switch-recover`, `--monitor v2`를 붙인다.

### 8.4 로컬 재현 참고 (봉인 목록 및 백본 2 VLA)

- 봉인 목록(`lists/main`, `lists/calibration`), 원본 비행 녹화, 백본 2 VLA 체크포인트(`outputs/vla_models/`)는 평가 무결성과 저장소 용량 제한 때문에 Git·Hugging Face에 올리지 않았다.
- 백본 2 VLA를 외부에서 처음부터 재학습하려면 먼저 `scripts/make_failure_trials.py pilot`으로 공개 예행 교통 장면을 생성한 뒤(학습에 사용한 `final_confirm`, `confirm`, `a4_dev`, `a2_tight_fresh`, 공개 예행 `pilot` 폴더는 모두 봉인 `lists/pilot`과 시드 겹침이 없는 별도 공개 생성 폴더다), 아래 순서로 DART 수집 · 학습 · 폐루프 평가를 실행한다.

```powershell
cd car_follow
# 1) 공개 예행 교통 생성 후 DART 교사 데이터 수집 (예: vla_train 폴더 생성 시)
uv run python scripts/vla_collect.py --runs <생성한_공개_폴더들> --out outputs/vla_data/train_dart --dart-only --max-ticks 800
# 2) Qwen3-VL-2B-Instruct 기반 End-to-End VLA 학습 (12 GB GPU, 약 73분)
uv run python scripts/vla_train.py --data outputs/vla_data/train_dart --name vla_v2 --epochs 1.5
# 3) 폐루프 평가
uv run python scripts/vla_eval_run.py --ckpt outputs/vla_models/vla_v2/best --set demo1_dev --out outputs/vla_eval/vla_final_demo1_dev.json
```

---

## 9. Phase 1 선행 연구 요약 (종료)

![벽 뒤에서 시작한 AeroVLA-OFT가 올라가서 빨간 정육면체를 찾고 접근해 멈추는 비행](landing_vla/outputs/examples/generalization/climb_g1_v2.gif)

*Project AirSim. `Find the red cube.` 문장과 카메라 영상만 입력받은 AeroVLA-OFT가 미학습 시작 지점에서 벽을 넘어 목표를 찾아 접근 후 정지한다.*

2026-10-04부터 10-27까지 수행한 선행 단계이다. 공개 UAV VLA(AeroVLA)를 Project AirSim에 통합하고 OpenVLA-OFT 방식(NF4 + LoRA, 12 GB GPU)으로 재학습해 일반화, grounding, blur 견고성, 사람 개입 모드를 평가했다. 봉인 test 48개에서 47/48을 기록했으나 Gaussian Blur에서 46 → 40 → 24 → 8로 무너지고 새 착륙면(cube·cylinder) 학습은 기준에 미달했으며, 실패가 모델이 인지하지 못한 공중 정지·유사 물체 오선택으로 수렴하는 양상을 확인해 Phase 2 실패 감지 연구로 이어졌다. 전체 보고서는 [phase1_vla_report.md](landing_vla/docs/phase1_vla_report.md), 데모 안내는 [landing_vla/README.md](landing_vla/README.md)에 있다.

---

## 10. 진행 기록 · 저장소 구조 · 출처 및 라이선스

| 기간 | 단계 | 핵심 결과 |
|---|---|---|
| 2026-10-04 – 10-27 | Phase 1: Project AirSim 착륙 VLA | 봉인 test 47/48, blur·분포 이탈 한계 확인 (종료) |
| 2026-11-13 – 11-26 | Phase 2 기준 추종 (백본 1) | 봉인 30장면(60회) 통과 (유지 97.4%, 오차 1.8 m) |
| 2026-11-26 – 12-01 | 실패 지도 · 3층 감시기 v2 봉인 본평가 | 오경보 2.4%(기준 11.2%), 추정 위치 전환 맹점 확인 |
| 2026-12-02 – 12-03 | 감시기 v3 · 색 필터 재지정 · 시연 앱 | `open3` ID switch·이탈 19/22, `open4_a2` 재지정 8/12 |
| 2026-12-06 | 고가도로·ID switch 복구 및 백본 2 End-to-End VLA | `open5_a3` 16/20, `open5_a2` 10/14+안전정지 3, VLA 84회 78.3% · H1 28/30 재현 |

```text
README.md        전체 프로젝트 보고서 (이 문서)
car_follow/      Phase 2: 실패 감지·유형별 복구 차량 추종 및 End-to-End VLA (CARLA)
                 pyproject.toml  uv.lock  configs/  docs/  scripts/  src/  tests/  outputs/
landing_vla/     Phase 1: 자연어 지시 착륙·접근 VLA (Project AirSim, 종료)
                 configs/  docs/  scripts/  src/  tests/  outputs/
```

### 시뮬레이터 · 모델 · 라이브러리

| 구성 요소 | 역할 | 출처 | 라이선스 |
|---|---|---|---|
| CARLA 0.9.16 | Phase 2 도심 교통·센서 시뮬레이터 | [carla-simulator/carla](https://github.com/carla-simulator/carla) | MIT |
| Project AirSim | Phase 1 UAV 시뮬레이터 | [iamaisim/ProjectAirSim](https://github.com/iamaisim/ProjectAirSim) | MIT |
| Qwen3-VL-4B / 2B-Instruct | 백본 1 초기 지정 · 백본 2 End-to-End VLA 기반 모델 | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | Apache-2.0 |
| RF-DETR-Small (v1.12.1) | Phase 2 차량 탐지기 | [roboflow/rf-detr](https://github.com/roboflow/rf-detr) | Apache-2.0 |
| OpenVLA / AeroVLA | Phase 1 기준 모델 및 OFT 재학습 기반 | [openvla/openvla](https://github.com/openvla/openvla) · [XuPeng23/AeroVLA](https://github.com/XuPeng23/AeroVLA) | 각 저장소 라이선스 따름 |
| PyTorch · Transformers · PEFT | 추론 및 LoRA/QLoRA 학습 | [pytorch](https://github.com/pytorch/pytorch) · [huggingface](https://github.com/huggingface) | BSD-3-Clause / Apache-2.0 |
| bitsandbytes · OpenCV · NumPy · Pillow | 양자화, 영상·수치 처리 | 각 공식 저장소 | MIT / Apache-2.0 / BSD-3-Clause |

### 참고 문헌

- 언어 지정 · 추적 · VLA: Set-of-Mark ([arXiv:2310.11441](https://arxiv.org/abs/2310.11441)), ByteTrack ([arXiv:2110.06864](https://arxiv.org/abs/2110.06864)), RF-DETR ([arXiv:2511.09554](https://arxiv.org/abs/2511.09554)), Qwen3-VL ([arXiv:2511.21631](https://arxiv.org/abs/2511.21631)), QLoRA ([arXiv:2305.14314](https://arxiv.org/abs/2305.14314)), OpenVLA-OFT ([arXiv:2502.19645](https://arxiv.org/abs/2502.19645)), DART ([Laskey et al., CoRL 2017](https://arxiv.org/abs/1703.09327))
- 항공 추적 및 실패 감지: UAV-Track VLA ([arXiv:2604.02241](https://arxiv.org/abs/2604.02241)), TrackVLA ([arXiv:2505.23189](https://arxiv.org/abs/2505.23189)), TrackVLA++ ([arXiv:2510.07134](https://arxiv.org/abs/2510.07134)), Sentinel ([arXiv:2410.04640](https://arxiv.org/abs/2410.04640)), SAFE ([arXiv:2506.09937](https://arxiv.org/abs/2506.09937)), KnowNo ([arXiv:2307.01928](https://arxiv.org/abs/2307.01928))

전체 참고 문헌은 [Phase 2 연구 계획 10절](car_follow/docs/research_plan.md#10-참고문헌)과 [Phase 1 보고서 참고문헌](landing_vla/docs/phase1_vla_report.md#참고문헌)에 정리되어 있다.

### 저장소 라이선스

본 저장소의 코드와 문서는 [MIT License](LICENSE)를 따른다. Hugging Face에 공개한 QLoRA 어댑터는 Apache-2.0, 공개 `dev` 장면 자료는 MIT이며, 기여 방법은 [CONTRIBUTING.md](CONTRIBUTING.md)에 정리되어 있다.

