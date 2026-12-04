# 기여 안내

이 저장소는 자연어 지시 드론 차량 추적의 실패 감지와 대응(Phase 2, `car_follow/`)을 다룬다. 버그 보고, 문서 수정, 새 실패 유형이나 감시 신호 제안을 환영한다. 이 문서의 경로와 명령은 따로 적지 않으면 `car_follow/` 폴더 기준이다.

## 1. 이슈

- 버그는 "버그 보고" 템플릿으로 올린다. 실행한 명령, 공개 `dev` 시험 id, 목표 문장, CARLA 버전을 함께 적으면 재현이 빠르다.
- 기능 제안은 "기능 제안" 템플릿으로 올린다. 어떤 실패 장면에서 필요한지와 공개 `dev` 목록에서 확인할 방법을 적는다.
- 로그에서 개인 경로와 계정 이름은 지우고 올린다.

## 2. 개발 환경

| 목적 | 준비 |
|---|---|
| 단위 테스트만 | `pip install -r requirements-test.txt` (GPU, 시뮬레이터, 모델 가중치 불필요) |
| 시연과 비행 | `uv sync`, `uv run python scripts/fetch_assets.py`, CARLA 0.9.16 설치 ([docs/setup.md](car_follow/docs/setup.md)) |

## 3. 변경 절차

1. 저장소를 fork하고 `main`에서 작업 브랜치를 만든다.
2. 코드를 고치면 관련 단위 테스트를 함께 추가하거나 고친다.
3. 단위 테스트를 모두 통과시킨다.

   ```
   cd car_follow
   python -m unittest discover -s tests
   ```

4. Pull request를 연다. 무엇을 왜 바꿨는지, 어떤 공개 시험으로 확인했는지 적는다. GitHub Actions의 `tests` 작업이 같은 테스트를 Ubuntu에서 실행한다.

## 4. 평가 무결성 규칙

보고서의 수치를 지키기 위해 아래 규칙을 따른다.

- **봉인 목록.** 본평가 `main` 목록과 봉인 `calibration` 목록은 공개하지 않으며, 새 방법을 맞추거나 고르는 데 쓰지 않는다. 개발과 확인은 공개 `dev` 목록으로 한다.
- **고정된 파일.** 본평가에 쓴 감시기, 신호, 채점, 보정 코드(`monitor*.py`, `signals*.py`, `colour_check.py`, `failure_metrics.py`, `labels.py`, `calibrate.py`, `eval_stage5.py`, `redesignate.py`, `shadow*.py`, `live_monitor.py`, `render_evidence.py` 등)는 해시로 고정되어 있다. 이 파일들은 고치지 말고 새 버전 파일(예: `monitor_v4.py`)을 추가한다.
- **결과 기록.** 새 실험은 `docs/` 아래 해당 문서에 번호 절로 설정, 결과, 한계를 남긴다. 채택하지 않은 결과도 지우지 않는다.

## 5. 코드와 문서 스타일

- Python 3.12, 표준 라이브러리 `unittest`를 쓴다. 테스트는 시뮬레이터와 GPU 없이 돌아가야 한다.
- 함수와 모듈의 docstring은 영어로, 무엇을 왜 하는지 적는다.
- 문서는 한국어, 번호 절 구조로 쓰고 이모지를 쓰지 않는다. 수치에는 어떤 목록, 몇 회 비행에서 얻었는지 함께 적는다.
- 큰 파일(모델 가중치, 교통 기록, 원본 녹화)은 git에 넣지 않는다. 공개가 필요하면 Hugging Face 저장소로 올리고 `scripts/fetch_assets.py`에 경로를 추가한다.

## 6. 라이선스

기여한 코드와 문서는 저장소와 같은 [MIT License](LICENSE)로 배포된다.
