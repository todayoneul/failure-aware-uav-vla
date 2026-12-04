# 자연어 지시 기반 드론 차량 추적의 실패 감지와 대응

Failure-Aware Language-Guided Aerial Target Following: Real-Time Failure Detection, Diagnosis, and Safe Stop

CARLA 0.9.16 · Qwen3-VL-4B (4-bit, QLoRA) · RF-DETR-Small · 세계 좌표 다중 객체 추적 · 3층 실시간 감시기 · 단일 12 GB GPU

자연어 문장("가장 뒤에 있는 흰색 승합차를 따라가")으로 지정한 차량을 드론이 추적할 때, 추적 대상이 닮은 차량으로 바뀌거나 목표를 놓치거나 처음부터 잘못된 차를 고르는 실패를 시뮬레이터 정답 없이 비행 중에 감지하고 대응하는 시스템이다. 경보가 발생하면 드론을 정지시키고 실패 유형을 표시하며, 처음 지정이 틀린 경우에는 문장 색과 일치하는 후보 중에서 대상을 다시 고른다.

![시연: 흰 승합차 대기열에서 위치 추정의 ID switch 경보로 드론이 멈춤](car_follow/outputs/examples/demo_gif_switch_alarm.gif)

*공개 dev 시험 `fdev-A2-033`(영어 `"follow the white van furthest back"`). VLM이 후보 5대 중 맨 뒤 흰 승합차를 선택해(노란 상자) 추적한다(초록 상자). 신호 대기열에 진입한 29.4초에 감시기 v3가 위치 추정의 ID switch 경보를 내어 드론을 정지시키고 '다른 차로 바뀐 것으로 의심됨'을 표시한다. 같은 시험의 dev 비행 기록에서는 29.3초에 추정 위치가 앞차로 넘어갔다. 상단이 드론 카메라, 하단 좌측이 추격 시점, 하단 우측이 지도이다([3절](#3-시연)).*

저장소는 두 단계로 구성된다. 현재 본 연구는 Phase 2([`car_follow/`](car_follow/), [상세 보고서](car_follow/README.md))이며, 선행 작업인 Phase 1([`landing_vla/`](landing_vla/), 종료)은 Project AirSim에서 자연어 지시 착륙·접근 VLA를 학습하고 평가한 기록이다([7절](#7-phase-1-자연어-지시-착륙접근-vla-종료)).

ID switch는 추적하던 차량의 식별 정보가 다른 차량으로 넘어가는 현상이다. 화면의 상자는 원래 차량에 남아 있어도 추정 위치가 목표에서 벗어날 수 있다(drift). 이때 추적기가 계속 정상으로 보이는 경우를 silent ID switch / drift로 분류했다.

## 요약

실패 사건이 없는 첫 데모 봉인 본평가(30개 시험 × 2개 언어)에서 기준 추적 시스템은 처음 지정 영어 30/30 · 한국어 30/30, ID switch 없음 영어 30/30 · 한국어 29/30, 목표 유지 97.4%, 거리 오차 1.8 m를 기록했다.

공개 실패 시험 256회 분석 결과, 탐지 점수 같은 단일 자기 신뢰도는 occlusion loss 41회를 모두 포착했으나 silent ID switch / drift는 18회 중 12회를 놓쳤다. 색을 잘못 보고 엉뚱한 차를 고른 처음 지정 실패 16회 중 10회에서도 VLM은 높은 확신('분명함')을 출력했다.

봉인 보정(α = 0.10)을 거친 본평가 170회(1회 실행)에서 3층 감시기 v2의 비행당 오경보율은 2.4%로 자기 신뢰도 단독(11.2%)의 약 1/5 수준이었다. occlusion loss 4/4와 초기 목표 선택 오류 4/6(자기 신뢰도 단독 0/6)을 유형까지 맞혔으나, silent ID switch / drift는 29회 중 7회만 감지했다.

본평가 이후 공개 dev 기록만으로 위치 추정의 ID switch의 원인을 분석해 기하 일관성 규칙을 더한 감시기 v3는 새 공개 시험 112회에서 silent ID switch / drift 감지를 6/22에서 19/22로 높였다(오경보 8.9% → 12.5%, 봉인 평가 미실시). 초기 목표 선택 오류에 대한 색 필터링 재지정은 새 공개 시험 80회에서 경보가 난 틀린 지정 12회 중 8회를 실제 목표로 복구했고, 맞은 지정 60회를 다른 차로 바꾼 사례는 없었다. 감시기 연산은 tick당 0.14 ms이며, 시연 프로그램 전체는 19.5–21.3 tick/s로 20 Hz 시뮬레이터 주기에 맞춰 동작한다.

## 1. 문제 정의 및 평가 원칙

자연어 지시 드론 추적에서 탐지 점수가 떨어지는 occlusion loss은 쉽게 드러나지만, 닮은 차로 트랙이 넘어가거나 처음부터 다른 색 차를 확신하며 고르는 실패는 모델 내부 신뢰도만으로 구분되지 않는다. 공개 실패 시험 256회에서 정리한 실패 유형과 반응 신호는 표 1과 같다([failure_map.md](car_follow/docs/failure_map.md)).

**표 1. 실패 유형별 특성과 반응 신호**

| 실패 유형 | 발생 양상 | 자기 신뢰도(탐지 점수·VLM 확신) | 감지 신호 |
|---|---|---|---|
| silent ID switch / drift | 신호 대기열·끼어들기에서 추적 상자나 추정 위치가 닮은 차로 이동 | 18회 중 12회 미감지 | 운동·기하 일관성 (v3 규칙) |
| occlusion loss | 고가도로·건물 등에 목표가 장시간 가려짐 | 41/41 감지 | 자기 신뢰도, 미연결 비율 |
| 초기 목표 선택 오류 | VLM이 문장의 색 조건을 놓치고 앞선 다른 색 차를 선택 | 16회 중 10회 '분명함' 판정 | VLM 외부 색 일치 확인 |

연구 질문과 검증 결과는 다음과 같다([research_plan.md](car_follow/docs/research_plan.md)).

| 항목 | 질문 | 결과 |
|---|---|---|
| RQ1 | 어떤 실패가 어떤 신호에 드러나는가 | 탐지 점수는 occlusion loss에 민감하며 silent ID switch와 색 오류 지정에는 맹점이 존재한다(H1 부분 지지). |
| RQ2 | VLM 외부 확인을 포함한 다층 감시기가 실시간으로 더 나은 성능을 내는가 | v2 봉인 본평가에서 오경보를 약 1/5로 줄이고 초기 목표 선택 오류과 유형 판별을 개선했으나, silent ID switch는 자기 신뢰도 단독보다 높지 않았다(H2 부분 지지). 이후 추가한 v3 규칙은 새 공개 시험에서 19/22를 감지했다. |
| RQ3 | 실패 유형별 대응이 안전 정지나 복구로 이어지는가 | 모든 경보에서 정지한다. 초기 목표 선택 오류 뒤 재지정은 8/12를 실제 목표로 복구했다. 가림 뒤 재탐색은 28회 중 1회만 성공해 기본 대응에서 제외했다. |

실험 전반에 다음 평가 원칙을 적용했다.

1. 보정(51개)과 본평가(85개) 목록은 생성 시점에 해시와 함께 봉인했고, `보정 → pilot → smoke → 본평가` 순서로 1회만 열었다. 본평가 결과는 이후 개선에 사용하지 않았다.
2. v3와 재지정 규칙, 채택 기준은 확인용 새 공개 시험을 생성하기 전에 코드 해시와 함께 파일로 고정했다. 코드가 변경되거나 이미 실행한 규칙은 스크립트가 실행을 거부한다.
3. 드론과 감시기는 카메라 영상, 탐지 상자, 입력 문장만 입력받는다. 시뮬레이터의 차량 좌표와 instance segmentation 정답은 비행 종료 후 라벨링과 채점에만 사용한다.
4. 기준에 미달한 결과(가림 뒤 재탐색 1/28, 상자 색 판정 88.5%, v2의 silent ID switch 7/29)도 함께 보고한다.

## 2. 시스템 구성

```mermaid
flowchart LR
    S[입력 문장<br/>영어·한국어] --> C[문장 형식 확인]
    C --> V[처음 지정<br/>Qwen3-VL-4B QLoRA]
    R[드론 RGB 카메라] --> D[차량 탐지<br/>RF-DETR-Small]
    DC[깊이 카메라] --> E[3D 위치 추정]
    D --> E --> T[세계 좌표 추적기]
    D --> V
    V --> T
    T --> F[추종 제어<br/>뒤 20 m · 위 15 m]
    DC --> G[고도 회피] --> F
    T --> M[3층 감시기<br/>0.14 ms/tick]
    D --> M
    V --> M
    M -->|경보| H[정지 · 유형 표시<br/>초기 목표 선택 오류 시 재지정]
```

전체 파이프라인은 단일 12 GB GPU에서 CARLA 0.9.16(Town05, 동기 모드 20 Hz)과 함께 동작한다.

처음 지정은 RF-DETR-Small이 검출한 후보 상자에 번호를 표시(Set-of-Mark)해 4-bit QLoRA로 미세조정한 Qwen3-VL-4B에 질의하는 방식이다. 번호 편향을 줄이기 위해 번호를 3회 무작위 재배치해 확률을 평균한다.

추적과 추종은 깊이 카메라로 상자 중심의 3차원 세계 좌표를 추정해 ByteTrack 방식으로 연결한다(땅 평면 투영은 고가도로에서 중앙값 11.3 m 오차가 발생해 대체함). 자체 동역학 모델(최고 속도 25 m/s, 가속도 6 m/s², 응답 지연 0.5초)이 차량 뒤 20 m · 위 15 m를 유지하며, 깊이 카메라가 경로 장애물이나 시선 가림을 감지하면 고도를 높였다가 복귀한다.

3층 감시기는 지정 확인(VLM 외부 색 일치), 운동·기하(미연결 지속, 상자 모양 변화, v3의 시선–추정 어긋남 및 2.5 m 이내 근접 트랙 규칙), 자기 신뢰도 신호를 결합해 경보를 내고 2초 뒤 실패 유형을 확정한다. 시험마다 차량 40여 대의 주행을 1회 기록해 재생하므로 모든 비교 대상이 동일한 교통 상황에서 평가된다. 세부 구성과 모듈 목록은 [car_follow README 2절](car_follow/README.md#2-시스템-구성)에 정리되어 있다.

## 3. 시연

<video controls src="https://github.com/todayoneul/failure-aware-uav-vla/raw/refs/heads/main/car_follow/outputs/examples/demo_operation.mp4"></video>

[시연 프로그램 조작 영상 · MP4, 42초](car_follow/outputs/examples/demo_operation.mp4)

공개 시나리오에서 “follow the black hatchback furthest ahead”를 입력하고 비행을 시작했다. 영상에는 목표 문장 확인, 차량 선택, 추적과 경보가 나타나는 실제 프로그램 창을 담았다. 시뮬레이터 로딩과 조작 사이의 대기 구간은 편집했다.

```powershell
cd car_follow
uv run python scripts/demo_app.py
```

시연 창에서 공개 시험 시나리오를 선택하고 영어 또는 한국어 목표 문장을 입력하면 지정·추적·감시 과정을 실시간으로 확인할 수 있다. 문장은 평가 대상인 세 표현(차선, 가장 앞, 가장 뒤)만 허용하며, 범위 밖 입력은 사유를 표시하고 거절한다.

아래 화면은 공개 `dev` 시험을 `demo_app.py`로 비행해 기록한 결과이다. 상단 드론 카메라에 후보 번호(노란 상자), 추적 상자(초록 상자), 상단 감시 점수·기준선·상태, 하단 단계 표시와 입력 문장이 출력된다. 하단 우측 지도는 시뮬레이터 기준 역할(초록: 실제 목표, 주황: 같은 차종·색의 닮은 차)을 표시 전용으로 그리며, 이 정보는 드론과 감시기에 전달되지 않는다.

### 3.1 silent ID switch 의심 → 정지

문서 상단의 대표 GIF이다. 신호 대기열에서 추적 상자는 목표에 남아 있으나 추정 위치가 앞차 쪽으로 밀리는 위치 추정의 ID switch는 봉인 본평가에서 v2가 24회 중 2회만 감지했다. v3의 기하 일관성 규칙이 29.4초에 어긋남을 감지해 드론을 정지시킨다.

### 3.2 occlusion loss → 정지 및 유형 확정

![시연: 고가도로 아래 가림으로 목표를 놓치자 경보를 내고 정지](car_follow/outputs/examples/demo_gif_occlusion_loss.gif)

*공개 dev 시험 `fdev-A3-001`(한국어 `"가장 앞에 있는 검은색 세단을 따라가"`, 2026-12-01 녹화, 보정 전 dev 문턱의 감시기 v2). 후보 2대 중 앞차를 따라가다 22초 뒤 고가도로 아래로 진입한다. 26.65초에 경보가 발생해 드론이 정지하고, 2초 뒤 유형을 '목표를 놓침'으로 확정한다.*

### 3.3 초기 목표 선택 오류 → 재지정

![시연: 초기 목표 선택 오류 경보 뒤 색이 맞는 차 중에서 다시 골라 진짜 목표에 잠금](car_follow/outputs/examples/demo_gif_redesignate.gif)

*공개 dev 시험 `fdev-A2-028`(영어 `"follow the black hatchback furthest ahead"`, 0.75배속). VLM이 파란 차(3번)를 선택하자 1.25초에 지정 확인 경보로 정지한다. 문장 색과 일치하는 후보 2대만으로 다시 질의해 검은 해치백에 잠그고(상단 주황 줄), 2.55초부터 추적을 재개한다(초록 줄). 재잠금 뒤 2초 구간에서 상자 안의 차량은 100%, 이후 비행 전체에서는 99.8%가 실제 목표였다.*

조작 방법과 시나리오 목록은 [demo_app.md](car_follow/docs/demo_app.md), 첫 데모의 지정·락온 과정은 [demo1.md](car_follow/docs/demo1.md)에 정리되어 있다.

## 4. 실험 결과

### 4.1 추적 기준선 (첫 데모)

실패 사건을 넣지 않은 첫 데모 봉인 본평가 30개(영어·한국어 각 30회)에서 네 가지 합격 기준을 모두 통과했다.

**표 2. 첫 데모 봉인 본평가 30개 결과**

| 언어 | 처음 지정 (≥ 90%) | ID switch 없음 (≥ 90%) | 목표 유지 (≥ 95%) | 거리 오차 (≤ 3.0 m) |
|---|---|---|---|---|
| 영어 | 30/30 | 30/30 | 97.4% (두 언어 평균) | 1.8 m |
| 한국어 | 30/30 | 29/30 | 97.4% (두 언어 평균) | 1.8 m |

### 4.2 감시기 비교: 봉인 본평가(v2)와 새 공개 시험(v3)

![감시기 결과: 봉인 본평가의 자기 신뢰도만과 v2, 새 공개 시험의 v2와 v3](car_follow/outputs/examples/readme_monitor_results.png)

**표 3. 실패 유형별 감지율과 비행당 오경보율**

| 평가 자료 | 감시기 | silent ID switch / drift | occlusion loss | 초기 목표 선택 오류 | 비행당 오경보 |
|---|---|---|---|---|---|
| 봉인 본평가 170회 (1회) | 자기 신뢰도만 | 10/29 | 4/4 | 0/6 | 19/170 (11.2%) |
| | 감시기 v2 | 7/29 | 4/4 | 4/6 | 4/170 (2.4%) |
| 새 공개 시험 112회 (1회) | 감시기 v2 | 6/22 | 6/6 | 14/22 | 10/112 (8.9%) |
| | 감시기 v3 | 19/22 | 6/6 | 14/22 | 14/112 (12.5%) |

봉인 본평가에서는 모든 비교 대상을 동일한 오경보 기준(α = 0.10, 시험 단위 conformal risk control)으로 보정했다. v2는 자기 신뢰도 단독 대비 오경보를 1/5 수준(2.4%)으로 줄이고 초기 목표 선택 오류 4/6을 유형까지 포착했으나, silent ID switch / drift는 7/29에 머물렀다. 놓친 사례 대부분은 추정 위치만 앞차 쪽으로 이동한 위치 추정의 ID switch(24회 중 2회 감지)이었다.

본평가 이후에는 본평가 데이터를 다시 열지 않고 공개 `dev` 기록 532회로 원인을 분석해 v3 규칙(상자 시선과 추정 위치의 급격한 어긋남 및 2.5 m 이내 근접 트랙 존재)을 추가했다. 새 공개 시험 112회에서 v3만 추가로 감지한 silent ID switch / drift가 13회(반대 0회, McNemar p = 0.0002)였고, 오경보 4회 증가는 통계적으로 유의하지 않았다(p = 0.125). 비교 대상 11개 전체 표는 [car_follow README 4.5–4.6절](car_follow/README.md#45-봉인-보정과-본평가)에 있다.

### 4.3 대응 비교: 정지와 재지정

![초기 목표 선택 오류 20회에 대한 대응별 결과](car_follow/outputs/examples/readme_redesignate.png)

**표 4. 새 공개 시험 80회 중 처음 지정이 틀린 20회의 대응 결과** (감시기 v3 비행, 재지정 규칙 사전 고정)

| 대응 | 실제 목표 복구 | 정지 유지 | 다른 차 추종 |
|---|---|---|---|
| 감시 없음 | 0 | 0 | 20 |
| 경보 시 정지 | 0 | 12 | 8 (미감지) |
| 정지 후 재지정 | 8 | 2 (색 일치 후보 없음) | 10 (미감지 8 + 다른 오답 이동 2) |

처음 지정이 맞은 60회 중 오경보가 발생한 2회는 재지정 후에도 원래 목표를 유지했다. 사전 채택 기준(경보된 틀린 지정의 절반 이상 복구, 맞은 지정 훼손 건수 < 복구 건수)을 충족해 시연 기본 대응으로 적용했다. 상세 결과는 [car_follow README 4.7절](car_follow/README.md#47-유형별-대응-처음-지정-틀림-뒤-재지정-공개-자료만)과 [demo_app.md](car_follow/docs/demo_app.md) 8절에 있다.

## 5. 한계

1. v3와 재지정은 봉인 평가를 거치지 않았다. 각각 새 공개 시험 1회(silent ID switch / drift 22회, 경보된 틀린 지정 12회)에서만 확인했으며, v3는 v2의 보정 문턱을 그대로 사용해 오경보율 12.5%는 보정 보장값이 아닌 관측값이다.
2. v3 규칙은 같은 차선에서 근접한 두 차량 상황을 전제로 하므로, 옆 차선 차량과 엇갈리며 발생하는 바뀜에는 적용되지 않는다.
3. CARLA 렌더링에서 회색 차체는 조명과 반사로 흰색·은색 또는 검정과 겹친다(상자 기준 색 판정 88.5%, 회색 단독 0/27). 무채색 호환 묶음을 적용해 회색과 흰색 사이의 지정 오류는 걸러내지 못한다.
4. 자동 복구는 초기 목표 선택 오류에만 적용된다. 가림 뒤 예측 수색(재탐색)은 공개 가림 시험 28회 중 1회만 실제 목표를 되찾아 기본 대응에서 제외했고, silent ID switch 뒤의 자동 복구는 미구현 상태이다.
5. 모든 실험은 CARLA Town05의 맑은 낮, 기록된 교통 재생 환경에 한정된다. 악천후·야간·실제 드론 비행은 범위 밖이다.

전체 한계와 후속 과제는 [car_follow README 7–8절](car_follow/README.md#7-한계)에 기술되어 있다.

## 6. 실행

```powershell
cd car_follow
uv sync                                               # Python 3.12, PyTorch(CUDA 12.8), RF-DETR, bitsandbytes
uv run python -m unittest discover -s tests          # 시뮬레이터 없이 실행되는 단위 테스트 200개
uv run python scripts/demo_app.py                    # 시연 프로그램 (CARLA 0.9.16, VLM 가중치, LoRA 어댑터 필요)
```

CARLA 패키지, 모델 가중치, QLoRA 어댑터, 실행 원자료는 저장소에 포함하지 않는다. 환경 구성 절차는 [setup.md](car_follow/docs/setup.md)와 [car_follow README 6절](car_follow/README.md#6-실행-방법)에 정리되어 있다. 실행 환경은 RTX 5070(12 GB) 기준이며 시뮬레이터와 모델을 동시에 올릴 때 약 7.4 GB를 사용한다. 본 문서의 GIF와 그래프는 `car_follow/scripts/make_readme_gifs.py`와 `make_readme_figures.py`로 재생성할 수 있다.

## 7. Phase 1: 자연어 지시 착륙·접근 VLA (종료)

![벽 뒤에서 시작한 AeroVLA-OFT가 올라가서 빨간 정육면체를 찾고 접근해 멈추는 비행](landing_vla/outputs/examples/generalization/climb_g1_v2.gif)

*Project AirSim. `Find the red cube.` 문장과 카메라 영상만 입력받은 AeroVLA-OFT가 미학습 시작 지점에서 벽을 넘어 목표를 찾아 접근 후 정지한다.*

2026-10-04부터 10-27까지 수행한 선행 단계이다. 공개 UAV VLA(AeroVLA)를 Project AirSim closed loop에 통합하고 OpenVLA-OFT 방식(NF4 + LoRA, 12 GB GPU)으로 재학습해 일반화, grounding, blur 견고성, 사람 개입 모드를 평가했다. 분포 이탈 상황에서 모델이 실패를 인지하지 못한 채 공중 정지나 유사 물체 오선택으로 수렴하는 양상을 확인했고, 이는 Phase 2의 실패 감지 연구로 이어졌다. 전체 보고서는 [phase1_vla_report.md](landing_vla/docs/phase1_vla_report.md), 데모와 실행 안내는 [landing_vla/README.md](landing_vla/README.md)에 있다.

**표 5. Phase 1 실험 요약**

| 번호 | 작업 | 핵심 결과 | 보고서 |
|---|---|---|---|
| 1 | AeroVLA closed loop 통합 및 진단 | 좌표 기반 방향 힌트 의존 확인. 힌트 제거 시 13/13 첫 판단 착륙, 문장 단독 0/6 | 4.1 |
| 2 | OpenVLA-OFT 방식 재학습 (AeroVLA-OFT) | 12 GB 학습(최대 9.8 GiB), 판단 주기 6.3초 → 0.52초, 자기 구역 23/24 | 4.2 |
| 3 | 데이터 범위 확장 및 일반화 (Gen-v1, Gen-v2) | 미학습 시작 4/32 → 27/32 → 32/32, 미학습 장면 18/20 | 4.3 |
| 4 | 유사 물체 사이 목표 선택·착륙 (Gen-v3, Gen-v3c, FiLM) | 봉인 test 48개 중 47/48, `grounding_film` 동결(FiLM 기여 미입증) | 4.4 |
| 5 | Gaussian Blur 견고성 특성화 | 성공 46 → 40 → 24 → 8 (48개 중). 실패는 공중 정지로 수렴 | 4.5 |
| 6 | 임의 시작 자세 및 일반 착륙면(cube, cylinder, 판) 지원 | 판정기 scripted 검증 15/15. 정책은 새 착륙면에서 공중 정지 | 4.6 |
| 7 | cube·cylinder 착륙 학습 (Generic Landing 1–1d) | 네 단계 모두 기준 미달. teacher label 경계에서 정지로 평균화 | 4.7 |
| 8 | 사람 조종 및 개입(takeover) 모드 | 사람 개입 착륙 0.29–1.62 m 대 모델 단독 1.77–3.46 m(학습 미실시) | 4.8 |

<details>
<summary>Phase 1에서 다룬 개념</summary>

| 개념 | 관련 작업 |
|---|---|
| VLA 구조(시각 encoder, projector, 언어 모델, 행동 출력), 행동 토큰화와 디코딩 | 1 |
| 지름길 학습: 언어 대신 다른 단서를 따르는 모델 | 1 |
| 병렬 디코딩, 행동 chunk, 연속값 L1 회귀, receding horizon 실행 | 2 |
| 4비트 양자화(NF4), LoRA, adapter 적층으로 12 GB에서 7B 모델 학습 | 2 |
| 특권 teacher 모방 학습, data 범위와 held-out 수준, 실패 분류 기반 data 보강 | 2, 3 |
| 다중 모드 label 평균화(회귀 정책이 정지로 무너지는 이유) | 3, 7 |
| 언어–시각 grounding, hard negative, FiLM, 대조 실험과 원인 귀속 | 4 |
| 정책·실행기·판정기 책임 분리, 평가 설계(gate, 봉인 test, 동결 지문, 반복 변동) | 4, 6, 7 |
| 입력 손상과 견고성 측정 | 5 |
| 정지 대역과 label 여유, 교란 data와 회복 행동 | 7 |
| 공변량 이동, DAgger, 사람 개입(HG-DAgger), 연속 조작의 label화 | 8 |

수식과 참고문헌 24편은 [Phase 1 보고서 2절](landing_vla/docs/phase1_vla_report.md#2-배경-개념)에 수록되어 있다.

</details>

## 8. 진행 기록 및 저장소 구조

| 기간 | 단계 | 결과 |
|---|---|---|
| 2026-10-04 – 10-27 | Phase 1: Project AirSim 착륙·접근 VLA | 봉인 test 47/48, blur·분포 이탈 한계 확인 (종료) |
| 2026-11-13 – 11-26 | Phase 2 첫 데모: 지정·추적·추종·고도 회피 | 봉인 본평가 30개 영어·한국어 통과 (4.1절) |
| 2026-11-26 – 11-30 | 실패 시험 목록·자동 라벨·실패 지도·3층 감시기 | H1 부분 지지, 0.14 ms/tick 감시기 고정 |
| 2026-12-01 | 봉인 보정·본평가 및 시연 프로그램 | 감시기 v2 본평가 완료(4.2절), H2 부분 지지 |
| 2026-12-02 – 12-03 | 감시기 v3, 시연 검증, 재지정 대응 (공개 자료만) | 새 공개 시험에서 v3(19/22)·재지정(8/12) 채택 |

<details>
<summary>Phase 2 단계별 상세 기록 (1–18)</summary>

1. Phase 1 정리와 README 개편 (완료)
2. CARLA 설치 점검 (완료, [setup](car_follow/docs/setup.md)): uv Python 환경, CARLA 0.9.16. 차량 40대와 카메라 2–3대로 52–74 FPS. Town03/05 약 2.6 GB, Town10HD 인식 모델 예산 약 6 GB
3. 첫 데모 계획 (완료, [demo1_plan](car_follow/docs/demo1_plan.md)): Town05 자연어 지정 차량 추종 설계 및 합격 기준 확정(처음 지정 90%, ID switch 없음 90%, 목표 유지 95%, 거리 오차 3 m)
4. 첫 데모 1단계 장면·시험 목록 (완료, [demo1](car_follow/docs/demo1.md) 1절): Town05 시험 63개(dev 20, pilot 3, smoke 10, 봉인 본평가 30) 생성 및 검증
5. 연구 계획 (완료, [research_plan](car_follow/docs/research_plan.md)): 주제, 가설 3개, 방해 차 3단계(다른 차·닮은 차·쌍둥이), 3층 감시기, 실패 유형별 대응 및 지표 확정
6. CARLA-Air 검증 (완료, [carla_air_check](car_follow/docs/carla_air_check.md)): AirSim 드론 물리의 동기 tick 미준수로 미채택. CARLA 0.9.16 + 자체 동역학 모델 확정
7. 첫 데모 2단계 드론 동역학·추종 제어 (완료, [demo1](car_follow/docs/demo1.md) 2절): 25 m/s, 6 m/s², 지연 0.5초, 방향 필터 1초로 dev 20개 모두 3 m 이하(평균 1.22 m)
8. 첫 데모 3단계 화면 (완료, [demo1](car_follow/docs/demo1.md) 3절): 1인칭 락온, 3인칭 드론 투영, OpenDRIVE 지도 3분할 구성
9. 첫 데모 4단계 채점기 (완료, [demo1](car_follow/docs/demo1.md) 4.1–4.4절): 교통 재생(위치 오차 0.00003 m) 및 instance segmentation 채점 구현. 구성 1 dev 20개 통과, 고가도로 가림(5–22초) 확인
10. 가림 분리 채점 및 깊이 카메라 고도 회피 (완료, [demo1](car_follow/docs/demo1.md) 4.5–4.7절): 160×120 깊이 카메라 기반 고도 회피 추가. 가려진 시간 59.8초 → 37.0초, 3 m 이내 근접 0초
11. 첫 데모 5단계 탐지기·추적기 (완료, [demo1](car_follow/docs/demo1.md) 5절): 깊이 맵 위치 추정(0.12 m)과 세계 좌표 ByteTrack 도입. RF-DETR-Small(Apache-2.0, 8 ms, 0.5 GB) 적용 후 구성 2 dev 20개 통과(ID switch 없음 20/20, 유지 98.7%, 오차 1.52 m)
12. 첫 데모 6–7단계 VLM 지정 및 구성 3 평가 (완료, [demo1](car_follow/docs/demo1.md) 6–9절): Set-of-Mark + 3회 번호 섞기, Qwen3-VL-4B 4-bit QLoRA 학습 후 시작 화면 99–100%, dev·pilot·smoke 및 봉인 본평가 30개 통과
13. 실패 시험 및 자동 라벨 (완료, [failure_plan](car_follow/docs/failure_plan.md), [failure](car_follow/docs/failure.md)): 끼어들기·신호 대기열·고가도로 가림·차선 변경 대본과 자동 `t_fail` 라벨러, 공개 dev(68+60) 및 봉인 보정(51)·관문·본평가(85) 구축
14. 실패 지도 및 3층 감시기 (완료, [monitor_plan](car_follow/docs/monitor_plan.md), [failure_map](car_follow/docs/failure_map.md)): 공개 비행 256회 실패 지도 작성(탐지 점수 소실 41/41, silent ID switch 12/18 미감지), 0.14 ms/tick 감시기 고정
15. 봉인 보정 및 본평가 (완료, [eval_plan](car_follow/docs/eval_plan.md), [car_follow README 4.5절](car_follow/README.md#45-봉인-보정과-본평가)): 본평가 170회 1회 실행. v2 오경보 2.4%(자기 신뢰도 단독 11.2%), 소실 4/4, 초기 목표 선택 오류 4/6, silent ID switch 7/29
16. 감시기 v3 (완료, 공개 자료만, [failure_map](car_follow/docs/failure_map.md) 14절): 위치 추정의 ID switch 규칙 추가 후 새 공개 시험 112회에서 silent ID switch 6/22 → 19/22(오경보 8.9% → 12.5%)
17. 시연 프로그램 (완료, [demo_app](car_follow/docs/demo_app.md)): 영어·한국어 입력, 실시간 추적, 경보 정지·유형 표시(약 20 tick/s)
18. 초기 목표 선택 오류 뒤 재지정 (완료, 공개 자료만, [car_follow README 4.7절](car_follow/README.md#47-유형별-대응-처음-지정-틀림-뒤-재지정-공개-자료만)): 새 공개 시험 80회에서 경보된 틀린 지정 12회 중 8회 복구, 맞은 지정 훼손 0회. 가림 뒤 재탐색은 1/28로 실험 기능 유지

</details>

```text
README.md        전체 프로젝트 개요
car_follow/      Phase 2: 실패를 알아차리는 자연어 지시 차량 추종 (CARLA)
                 pyproject.toml  uv.lock  configs/  docs/  scripts/  src/  tests/  outputs/
landing_vla/     Phase 1: 자연어 지시 착륙·접근 VLA (Project AirSim, 종료)
                 configs/  docs/  scripts/  src/  tests/  outputs/
```

모델 가중치, 체크포인트, 시뮬레이터, 실행 원자료는 각 폴더 아래 `assets/`, `datasets/`, `outputs/`에 로컬 보관하며 Git에는 올리지 않는다.

## 9. 출처 및 라이선스

### 시뮬레이터 · 모델 · 라이브러리

| 구성 요소 | 역할 | 출처 | 라이선스 |
|---|---|---|---|
| CARLA 0.9.16 | Phase 2 도심 교통·센서 시뮬레이터 | [carla-simulator/carla](https://github.com/carla-simulator/carla) | MIT |
| Project AirSim | Phase 1 UAV 시뮬레이터 | [iamaisim/ProjectAirSim](https://github.com/iamaisim/ProjectAirSim) | MIT |
| Qwen3-VL-4B-Instruct | Phase 2 처음 지정 VLM (4-bit QLoRA) | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | Apache-2.0 |
| RF-DETR-Small (v1.12.1) | Phase 2 차량 탐지기 | [roboflow/rf-detr](https://github.com/roboflow/rf-detr) | Apache-2.0 |
| OpenVLA / AeroVLA | Phase 1 기준 모델 및 OFT 재학습 기반 | [openvla/openvla](https://github.com/openvla/openvla) · [XuPeng23/AeroVLA](https://github.com/XuPeng23/AeroVLA) | 각 저장소 라이선스 따름 |
| PyTorch / TorchVision | 추론 및 QLoRA 학습 (CUDA 12.8) | [pytorch/pytorch](https://github.com/pytorch/pytorch) | BSD-3-Clause |
| Transformers · PEFT · Accelerate | VLM 로딩 및 LoRA 학습 | [huggingface](https://github.com/huggingface) | Apache-2.0 |
| bitsandbytes (v0.50.2) | 4-bit 양자화 | [bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | MIT |
| OpenCV · NumPy · Pillow | 영상 처리, 수치 연산, 화면 렌더링 | [opencv](https://github.com/opencv/opencv) · [numpy](https://github.com/numpy/numpy) · [python-pillow](https://github.com/python-pillow/Pillow) | Apache-2.0 / BSD-3-Clause / MIT-CMU |

Phase 2의 인식 모델(`RF-DETR-Small`, `Qwen3-VL-4B`)은 실기 배포 가능성을 고려해 모두 Apache-2.0 라이선스 모델로 선정했다.

### 참고 문헌

- 언어 지정·추적·VLA: Set-of-Mark Prompting ([Yang et al., arXiv:2310.11441](https://arxiv.org/abs/2310.11441)), ByteTrack ([Zhang et al., ECCV 2022](https://arxiv.org/abs/2110.06864)), RF-DETR ([arXiv:2511.09554](https://arxiv.org/abs/2511.09554)), Qwen3-VL ([arXiv:2511.21631](https://arxiv.org/abs/2511.21631)), QLoRA ([Dettmers et al., NeurIPS 2023](https://arxiv.org/abs/2305.14314)), OpenVLA-OFT ([Kim et al., RSS 2025](https://arxiv.org/abs/2502.19645))
- 항공 추적 및 실패 감지: UAV-Track VLA ([arXiv:2604.02241](https://arxiv.org/abs/2604.02241)), TrackVLA ([arXiv:2505.23189](https://arxiv.org/abs/2505.23189)), TrackVLA++ ([arXiv:2510.07134](https://arxiv.org/abs/2510.07134)), OA-VAT ([arXiv:2604.21453](https://arxiv.org/abs/2604.21453)), SAFE ([arXiv:2506.09937](https://arxiv.org/abs/2506.09937)), KnowNo ([arXiv:2307.01928](https://arxiv.org/abs/2307.01928))

전체 참고 문헌은 [Phase 2 연구 계획 10절](car_follow/docs/research_plan.md#10-참고문헌)과 [Phase 1 보고서 참고문헌](landing_vla/docs/phase1_vla_report.md#참고문헌)에 정리되어 있다.

### 저장소 라이선스

별도의 `LICENSE` 파일을 추가하기 전까지 본 저장소 코드는 연구·열람 목적의 공개 저장소로 관리한다. 서드파티 시뮬레이터, 사전학습 모델 가중치, 라이브러리는 위 표에 명시된 각 원저작자의 라이선스를 따른다.
