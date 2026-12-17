# EvoSR

고등학교 큰가시고기 (*Gasterosteus aculeatus*) Eda 유전자 기호 회귀(symbolic regression) 연구 프로젝트입니다.

## 문서
- [REPORT.md](REPORT.md)
- [DECISIONS.md](DECISIONS.md)
- [PROGRESS.md](PROGRESS.md)
- [AGENTS.md](AGENTS.md)

## 원본 데이터
- 원본은 `data/raw/`에 보존하며 수정하지 않습니다.
- Dryad API 버전 97192의 SHA256 기준으로 13개 파일을 검증했습니다.
- 바이트는 Zenodo 공개 미러에서 받았습니다.

## 재현 (Windows)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe fetch.py
.\.venv\Scripts\python.exe measured.py
.\.venv\Scripts\python.exe synthetic.py all
.\.venv\Scripts\python.exe real.py
.\.venv\Scripts\python.exe mimic.py
.\.venv\Scripts\python.exe figures.py
.\.venv\Scripts\python.exe -m pytest tests -q
```

환경 정보:
- Python 3.12
- PySR 2.7.3
- Julia 1.11.9
- SymbolicRegression 2.7.2
- 날짜: 2026-12-16

## 산출물
- `artifacts/loberg.csv`
- `artifacts/pond.json`
- `artifacts/mimic.csv`
- `artifacts/mimic_points.csv`
- `artifacts/pilot_runs.csv`, `artifacts/pilot_pareto.csv`, `artifacts/pilot_config.json`
- `artifacts/main_runs.csv`, `artifacts/main_pareto.csv`
- `artifacts/real_parameters.csv`, `artifacts/real_pareto.csv`, `artifacts/real_predictions.csv`, `artifacts/real_metrics.csv`
- `artifacts/loberg.png`, `artifacts/structure.png`, `artifacts/synthetic.png`

## 주요 결과
- 원본 raw 파일 13개 검증 완료.
- 13개 CSV/JSON 산출물이 반복 실행에서 바이트 단위로 동일했습니다.
- 테스트 33개 통과 (Julia 없이 수학 부분).
- 이론과 일치하지 않은 결과: 18/18.
- 5개 시드 평균 rolling MAE/RMSE: PySR 0.030432 / 0.031079.
- theory 기준선: 0.023955 / 0.024926.
- persistence 기준선: 0.014200 / 0.014731.

## 방법 요약
- Loberg 호수 Eda 담수형 대립유전자 빈도 시계열을 쓴다.
- 처음 6개 전이를 훈련에 쓰고 마지막 3개 전이를 보류한다.
- 이론은 유계 최소제곱, PySR은 연간 변화량 g(p)를 적합한다.
- PySR에 이론 식이나 연산자 제약을 주지 않는다.

## 한계
- 훈련 6개 전이, 평가 3개 전이.
- 2005년 이후 빈도가 거의 변하지 않는 고원 구간.
- 연도 간격을 연간 갱신으로 바꾸는 가정.
- F3 분모와 개체 수 1 차이가 아직 확정되지 않았다.

## DOI
- 논문: https://doi.org/10.1073/pnas.1914889118
- 데이터: https://doi.org/10.5061/dryad.np5hqbzrc
