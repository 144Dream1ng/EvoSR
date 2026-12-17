# PROGRESS.md — EvoSR

고등학교 큰가시고기 (Gasterosteus aculeatus) Eda 유전자 기호 회귀(symbolic regression) 연구 진행 기록.
규칙은 `AGENTS.md`를 따른다.

## 현재 상태

- 단계: 구현 및 실측 데이터 준비 완료
- 구현된 코드: `setup.ps1`, `fetch.py`, `core.py`, `synthetic.py`, `real.py`, `measured.py`, `mimic.py`, `figures.py`, `tests/test_core.py`, `tests/test_real.py`, `tests/test_measured.py`, `tests/test_mimic.py`
- 원본 raw 파일: 13개 SHA256 검증 완료
- 실험 실행: 파일럿 4회, 본 실험 18회, 실측 5회, 모방 3회
- 13개 CSV/JSON 산출물: 반복 실행에서 바이트 단위 동일 (검사일 2026-12-17)
- 테스트: 33개 통과 (Julia 없이 수학 부분)
- 이론과 일치하지 않은 결과: 18/18
- 5개 시드 평균 rolling MAE/RMSE: PySR 0.030432 / 0.031079, theory 0.023955 / 0.024926, persistence 0.014200 / 0.014731
- Loberg 관측 행: 10개, 결측 18개
- F2 실제 유전형: 55, 99, 54; F3 유효 유전형: 66, 241, 140 (할당 474, 제외 27)
- 검증된 결과: 테스트 33개 통과 (Julia 없이 수학 부분)

## 환경

| 항목 | 값 |
|---|---|
| OS | Windows (Git Bash) |
| Python | 3.12 |
| PySR | 2.7.3 |
| Julia | 1.11.9 |
| SymbolicRegression | 2.7.2 |
| 데이터 버전(해시) | Dryad API 97192, 13개 파일 |

## 데이터

| 데이터셋 | 출처 | 합성/실측 | 연도/세대 | 대립유전자/표현형 | 비고 |
|---|---|---|---|---|---|
| Loberg | Dryad/Zenodo | 실측 | 연도 | 대립유전자 | F2–F3와 분리 |
| F2–F3 | measured.py | 실측 | 세대 | 대립유전자 | Loberg와 분리 |

- 원본 출처: Dryad API 버전 97192 (`https://datadryad.org/api/v2/versions/97192/files`), 13개 파일, `fetch.py`로 다운로드.
- 검증용 매니페스트: `manifest.json` (저장소 루트).

- 원본 데이터 위치: `data/raw/` (git 제외, 수정 금지)
- 시간순 분할: Loberg 처음 6 전이 train, 마지막 3 전이 test 보류.
- PySR 입력: 이론/방정식 형태 사전 정보 없음.

## 의사결정 기록

| 날짜 | 작업자 | 결정 | 이유 |
|---|---|---|---|
| 2026-12-16 | Freebuff | `AGENTS.md`, `PROGRESS.md`, `.gitignore` 생성 | 프로젝트 규칙과 기록 형식 마련 |
| 2026-12-16 | Freebuff | 종명을 큰가시고기 (Gasterosteus aculeatus), 용어를 대립유전자로 통일 | 정확한 분류명과 용어 사용 |
| 2026-12-16 | Freebuff | `setup.ps1`과 `fetch.py` 작성, 데이터는 `fetch.py`가 SHA256 검증 후 `data/raw`에 저장 | 재현 가능한 환경과 원본 데이터 확보 |
| 2026-12-16 | Freebuff | Dryad API 다운로드가 401을 반환해 파일 바이트는 Zenodo 공개 미러(`https://zenodo.org/records/4384753/files/{filename}?download=1`)에서 받고, SHA256은 Dryad API 값을 그대로 검증 | 공개 접근 가능한 출처로 원본 확보, 무결성 기준 유지 |
| 2026-12-16 | Freebuff | `setup.ps1`이 `py -3.12` 사용, `fetch.py`는 429/5xx에 재시도와 대기(backoff) 적용, 실제 바이트 출처를 출력와 매니페스트에 기록 | Inkscape의 `python` 혼동 방지, 일시적 제한 대응, 출처 추적 |
| 2026-12-16 | Freebuff | `core.py`에 1세대 이론 갱신(FF=1, FM=1-h*s, MM=1-s), k세대 합성, 훈련 전이만 사용한 유계 최소제곱 (s,h) 추정, SymPy 정확 유리수 비교, PySR 설정(직렬, 결정적, precision 64, + - * /, 템플릿 없음, 임시 출력) 구현 | 실험 전 이론 및 평가 기반 마련 |
| 2026-12-16 | Freebuff | `synthetic.py`에 파일럿(시드 71,72, s=h=0.5, 무잡음, n=60, maxsize 9 vs 17, niterations 15, populations 5)과 본 실험(시드 11,22,33 × n=8,60,300 × clean/binomial 2*50) 구현. 모델/설정 선택은 검증 그리드 RMSE, 보고용 RMSE는 보류 그리드, 결과는 `artifacts/` CSV에 증분 저장 | 누출 방지와 재현 가능한 실험 절차 |
| 2026-12-16 | Freebuff | `measured.py`, `mimic.py`, `DECISIONS.md`, `README.md` 추가; Loberg 관측 전용, F2/F3 분리, parentage 필터, binomial stress test 구현 | 실측 데이터와 합성 stress test 정리 |
| 2026-12-16 | Freebuff | `synthetic.py` 본 실험에 `symbolic_identity` 필드 추가(`sp.cancel(parsed - true_delta_sympy) == 0`), `tests/test_core.py` 기대값 1/40 수정 | 점 비교만이 아닌 기호 동일성 확인, 테스트 산술 수정 |
| 2026-12-16 | Freebuff | `real.py` 작성: zip에서 Loberg 호수 Eda 연도별 빈도 로드(NA 제거, p=EDAFcount/EDATotcount), 첫 6개 전이(2005년까지) 훈련, 마지막 3개(2007,08,10) 테스트 보류. 이론은 scipy 유계 최소제곱(s 0–0.9999, h 0–1), PySR은 연간 델타를 시드 11,22,33,44,55로 적합, 복잡도 ≤5 중 훈련 반복 MSE 최소 방정식 선택(클리핑 없음), 경계와 그리드 범위 기록, 롤링 관측 시작과 2005 재귀 평가, `artifacts/real_*.csv` 저장 | 연도 간격과 평가 누출 방지, 부정적 결과 포함 투명한 기록 |

## 실험 기록

- 파일럿(pilot): 4회 (시드 71, 72 × maxsize 9, 17)
- 본 실험(main): 18회 (시드 11, 22, 33 × n=8, 60, 300 × 잡음 없음/이항)
- 실측(real): 5회 (시드 11, 22, 33, 44, 55)
- 모방(mimic): 3회 (시드 11, 22, 33)
- 테스트: 33개 통과 (Julia 없이 수학 부분)
- 산출물: 13개 CSV/JSON 반복 실행 바이트 단위 동일
- 검사일: 2026-12-17

## 다음 단계

- 더 많은 독립 시드와 실험 계열 추가.
- F3 한 개체 차이(447 vs 446)와 분모(519/892 vs 519/948) 확정.

## 문서 링크

- [README.md](README.md)
- [REPORT.md](REPORT.md)
- [DECISIONS.md](DECISIONS.md)
- [artifacts](artifacts)

## 알려진 문제 및 부정적 결과

- 표본 수가 작고 평가점이 3개다.
- 세대 겹침을 모형에 넣지 않았다.
- F3 분모와 유효 개체 수 차이가 확정되지 않았다.
- 일부 실험은 근사(approximate) 계산이다.
