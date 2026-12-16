# PROGRESS.md — EvoSR

고등학교 큰가시고기 (Gasterosteus aculeatus) Eda 유전자 기호 회귀(symbolic regression) 연구 진행 기록.
규칙은 `AGENTS.md`를 따른다.

## 현재 상태

- 단계: 프로젝트 초기화
- 구현된 코드: `setup.ps1`, `fetch.py` (미실행)
- 실행된 실험: 없음
- 검증된 결과: 없음

## 환경

| 항목 | 값 |
|---|---|
| OS | Windows (Git Bash) |
| Python | 미기록 |
| PySR | 미기록 |
| 기타 패키지 | 미기록 |
| 데이터 버전(해시) | 미기록 |

## 데이터

| 데이터셋 | 출처 | 합성/실측 | 연도/세대 | 대립유전자/표현형 | 비고 |
|---|---|---|---|---|---|
| Loberg | 미기록 | 미기록 | 미기록 | 미기록 | F2–F3와 분리 |
| F2–F3 | 미기록 | 미기록 | 미기록 | 미기록 | Loberg와 분리 |

- 원본 출처: Dryad API 버전 97192 (`https://datadryad.org/api/v2/versions/97192/files`), 13개 파일, `fetch.py`로 다운로드.
- 검증용 매니페스트: `manifest.json` (저장소 루트).

- 원본 데이터 위치: `data/raw/` (git 제외, 수정 금지)
- 시간순 분할 기준: 미정. 테스트 세트는 보류(held out) 상태.
- PySR 입력: 이론/방정식 형태 사전 정보 없음.

## 의사결정 기록

| 날짜 | 작업자 | 결정 | 이유 |
|---|---|---|---|
| 2026-12-16 | Freebuff | `AGENTS.md`, `PROGRESS.md`, `.gitignore` 생성 | 프로젝트 규칙과 기록 형식 마련 |
| 2026-12-16 | Freebuff | 종명을 큰가시고기 (Gasterosteus aculeatus), 용어를 대립유전자로 통일 | 정확한 분류명과 용어 사용 |
| 2026-12-16 | Freebuff | `setup.ps1`과 `fetch.py` 작성, 데이터는 `fetch.py`가 SHA256 검증 후 `data/raw`에 저장 | 재현 가능한 환경과 원본 데이터 확보 |
| 2026-12-16 | Freebuff | Dryad API 다운로드가 401을 반환해 파일 바이트는 Zenodo 공개 미러(`https://zenodo.org/records/4384753/files/{filename}?download=1`)에서 받고, SHA256은 Dryad API 값을 그대로 검증 | 공개 접근 가능한 출처로 원본 확보, 무결성 기준 유지 |
| 2026-12-16 | Freebuff | `setup.ps1`이 `py -3.12` 사용, `fetch.py`는 429/5xx에 재시도와 대기(backoff) 적용, 실제 바이트 출처를 출력와 매니페스트에 기록 | Inkscape의 `python` 혼동 방지, 일시적 제한 대응, 출처 추적 |

## 실험 기록

아직 실험 없음. 실험을 추가할 때 아래 형식을 사용한다.

```
### 실험 NNN — 제목
- 날짜:
- 작업자(실행: Codex / 구현: Freebuff):
- 데이터셋: Loberg 또는 F2–F3
- 합성/실측:
- 입력 특징(연도/세대, 대립유전자/표현형 구분):
- 분할: 시간순, 테스트 보류 여부
- 시드:
- 버전(패키지, 데이터 해시):
- 계산 유형: 정확(exact) / 근사(approximate)
- 명령:
- 결과:
- 부정적 결과 포함 메모:
```

## 알려진 문제 및 부정적 결과

- 없음
