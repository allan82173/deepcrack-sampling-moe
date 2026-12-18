# 팀 실험 추가 규칙

한 실험을 **자기 GitHub ID 아래의 독립된 폴더 하나**로 올립니다. 기존 연구 폴더는 원래 실행 경로를 유지합니다.

## 1. 내 실험 폴더 만들기

저장소 루트에서 아래 예시의 `my-id`와 `boundary-loss`를 본인 GitHub ID와 실험명으로 바꿉니다. 실험명은 영문 소문자, 숫자와 하이픈으로 짧게 씁니다.

```sh
git switch main
git pull --ff-only
git switch -c exp/my-id/boundary-loss
mkdir -p experiments/team/my-id
cp -R templates/experiment experiments/team/my-id/boundary-loss
```

예시 구조입니다. 파일명은 모델과 실험에 맞게 바꿔도 됩니다.

```text
experiments/team/my-id/boundary-loss/
├── README.md          가설, 비교 조건, 실행 순서
├── train.py           학습
├── evaluate.py        평가
├── requirements.txt   기존 환경과 다른 의존성이 있을 때
└── outputs/           로컬 결과 전용, Git에서 제외
```

같은 가설의 시드와 설정 차이는 인자나 설정 파일로 구분합니다. 별도 가설은 새 폴더에 둡니다. 다른 사람의 실험을 바탕으로 작업했다면 원본 경로와 기준 커밋을 README에 적고, 원본을 덮어쓰지 않습니다.

## 2. 다른 사람이 재현할 수 있게 기록하기

[템플릿](templates/experiment/README.md)의 대괄호를 실제 값으로 채웁니다.

- 실험 질문과 대조군, 바꾼 조건과 고정한 조건을 구분합니다. 여러 요소를 함께 바꿨다면 개별 효과로 해석하지 않습니다.
- 데이터 출처, 분할 방법, 시드, 전처리, 장치, 학습 예산, 평가 단위와 임계값 결정 방법을 씁니다. 다른 과제라면 해당 실험의 지표와 기준을 사용합니다.
- 검증에서 후보를 고른 뒤 시험을 평가합니다. 시험 결과를 보고 바꾼 분석이나 일부 샘플을 뺀 비교는 사후 분석으로 표시하고 원래 평가 방법을 남깁니다.
- 저장소 루트 기준으로 준비·학습·평가 명령을 적습니다. 오래 걸리는 실험에는 학습 없이 확인할 수 있는 짧은 실행 예시도 남깁니다.

## 3. 공개 전 확인하고 PR 올리기

공개 범위는 **실험 코드, 실행에 필요한 설정과 의존성, 실행 안내**입니다. 원본·라벨·예측 이미지, 체크포인트, 결과표·로그·집계 배열, 발표 자료, 압축본은 로컬에 둡니다. 개인정보, 개인 경로, 비공개 공유 링크, API 키와 토큰을 넣지 않습니다. 노트북은 출력과 셀에 포함된 데이터를 지웁니다.

본인 폴더 안에서 안내한 명령을 확인한 뒤 저장소 루트에서 해당 경로만 스테이징합니다. 아래 예시는 Python 코드입니다.

```sh
python -m compileall -q experiments/team/my-id/boundary-loss
git add -- experiments/team/my-id/boundary-loss
git diff --cached --name-only
git diff --cached --check
git diff --cached
git commit -m "Add boundary loss experiment"
git push -u origin exp/my-id/boundary-loss
```

GitHub에서 `main` 대상으로 Pull Request를 엽니다. PR에는 실험 폴더 링크, 대조군, 바꾼 점, 실제 실행한 검증 명령을 남깁니다. 쓰기 권한이 없으면 개인 포크에 같은 브랜치를 올리고 원본 저장소로 PR을 보냅니다. 공용 코드 변경이 필요하면 영향을 받는 실험과 호환 여부도 적습니다.
