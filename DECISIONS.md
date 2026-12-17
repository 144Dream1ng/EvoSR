# DECISIONS.md — EvoSR 설계 결정

## 데이터 출처
- Dryad API 버전 97192의 SHA256을 기준으로, 바이트는 Zenodo 공개 미러에서 받았다.
- 원본 `data/raw`는 읽기 전용으로 보존한다.

## Loberg 시계열
- `EDAFcount`, `EDATotcount`는 `EDAFF`, `EDAFM`, `EDAMM` 유전형 수로 검증한다.
- 결측 연도는 보간하지 않고 제외한다.
- 세대 시작 빈도는 랜덤 교배 하디-바인베르크 평형을 가정한다.
- `n`은 유전자 복제본(copy) 수이며, `fish_n`은 추정 개체 수다.

## F2–F3 분리
- Loberg와 F2–F3는 별도 데이터셋으로 분리한다.
- F2는 `rqtlAll.geno.csv`의 `chrIV:12815024` marker와 `rqtlAll.pheno.csv`의 `noffspring.p0.6`를 사용한다.
- F3는 parentage 확률 0.6 이상이고 F2 암컷이 rqtl 표현형에 있는 개체만 사용한다.
- F3 marker는 `genotypes_all_crosses_454_markers.csv`에서 SNP.Name이 `chrIV:12815024|`로 시작하고 교배 F3, genotype AA/AC/CC, 확률 0.99 이상인 것만 사용한다.
- F2와 F3는 같은 표지 chrIV:12815024를 쓰지만 코딩이 다르다(F2 B, F3 C). 이것은 직접적인 인과 증명이 아니다.
- R 주석의 66, 241, 139, 28 NA와 0.5474684는 비교용으로만 보고하며 강제 일치시키지 않는다.
- R 주석의 519/948은 산술 추론이다. 유효 분모는 519/892다. 447과 446은 미해결이다.

## 분할과 누출 방지
- 시간순(chronological) 분할을 사용한다.
- Loberg는 처음 6 전이(train, target year <= 2005)와 마지막 3 전이(test, 2007/2008/2010)로 나눈다.
- 모든 전처리와 모델 선택은 학습 구간에만 적용한다.

## 연도와 세대
- 연도(year)와 세대(generation)를 구분한다.
- R 스크립트의 연간 갱신 가정(annual step)은 측정된 세대 간격이 아니라 모델 가정이다.

## 예측 방식
- `rolling_observed`: 각 test 전이를 관측된 시작값에서 예측한다.
- `recursive_2005`: 2005 관측값에서 재귀적으로 예측한다.
- 기준선: persistence 모델.

## PySR 설정
- 연산자는 `+`, `-`, `*`, `/`만 사용한다.
- 사전 이론, 방정식 형태, 연산자 제약은 제공하지 않는다.
- 결정적(serial, deterministic, precision 64)으로 실행한다.
- 파일럿에서 검증 RMSE 기준으로 maxsize 9(0.004864)보다 maxsize 17(0.003526)을 선택했다.
- 주 실험은 15 iteration, populations 5로 고정했다.

## 반복과 시드
- 합성 실험은 3개 시드(11, 22, 33)를 사용한다.
- 실측 실험은 5개 시드(11, 22, 33, 44, 55)를 사용하되, 전이가 6개뿐이라 test set 선택에는 사용하지 않는다.

## 한계
- 연간 갱신은 측정된 세대 간격이 아니다.
- Loberg 관측값은 간헐적이고 표본 수가 작다.
- F3 유전형에는 결측과 확률 미달 개체가 있다.
- 일부 실험은 근사(approximate) 계산이다.
