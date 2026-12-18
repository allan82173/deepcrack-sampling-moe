# Team 5 · 균열 분할 실험

가는 균열을 더 잘 찾기 위해 **학습에 쓸 사진과 타일을 고르는 방법**, **픽셀별 손실 가중치**, **U-Net에서 전문가를 나누는 위치**를 비교한 딥러닝 과제 저장소입니다.

[기존 실험 실행 안내](docs/RUNNING.md) · [팀원 실험 추가 규칙](CONTRIBUTING.md) · [새 실험 템플릿](templates/experiment/README.md)

## 빠르게 확인하기

Python 3.11 환경에서 저장소 루트 기준으로 실행합니다. 마지막 명령은 학습 데이터 없이 CPU로 6차 모델의 초기 출력, 기울기와 연산량을 확인합니다.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiments/deepcrack-moe/round6/check.py
```

실제 학습은 실험별 데이터와 장치가 필요합니다. 이 저장소에는 코드와 실행 안내만 있습니다. 사진, 정답 마스크, 가중치, 학습 로그, 수치 집계 및 발표 자료는 포함하지 않았습니다.

## 실험 지도

| 단계 | 실험 질문 | 코드 |
|---|---|---|
| A | 흐림 증강이 작은 균열에 미치는 영향 | [microcrack-study](experiments/microcrack-study/) |
| B | 현장 사진 5장을 이용한 적응과 임계값 재설정 | [crack-transfer](experiments/crack-transfer/) |
| C | 출발 모델의 학습 정도와 점·마스크 감독 비교 | [crack-maturity](experiments/crack-maturity/) |
| D | 정답을 보기 전에 라벨링할 사진 선택 | [crack-acquisition](experiments/crack-acquisition/) |
| E | S2DS에서 손실이 높은 타일 반복 | [crack-sampling](experiments/crack-sampling/) |
| F | 고유 타일 수와 반복 횟수를 맞춘 대조 | [crack-replay-matched](experiments/crack-replay-matched/) |
| G | 학습 난이도 예측과 표본 선택 | [crack-loss-layer](experiments/crack-loss-layer/) |
| H | 직전 에포크의 손실을 반영한 학습과 파라미터 추적 | [crack-epoch-feedback](experiments/crack-epoch-feedback/) |
| I·J | DeepCrack U-Net의 기울기, 표본 다양성, 디코더 개입 시점 | [deepcrack-loss-sampling](experiments/deepcrack-loss-sampling/) |
| K | 다른 사진의 학습 이득을 예측해 표본 교체 | [transfer-gain](experiments/deepcrack-loss-sampling/transfer-gain/) |
| L | 샘플링 강도, 손실, 데이터, 모델 용량 비교 | [deepcrack-bottleneck](experiments/deepcrack-bottleneck/) |
| MoE 초기 | 병목 분기와 고해상도 디코더 분기 | [초기 모델](experiments/deepcrack-moe/train_moe.py) · [고해상도 모델](experiments/deepcrack-moe/train_moe_v2.py) |
| 1~4차 | 균등·집중 추출과 디코더·인코더의 분기 위치 | [followup_train.py](experiments/deepcrack-moe/followup_train.py) |
| 5차 | 전문가 B에만 어려운 타일의 추가 기울기 전달 | [train_expert_b.py](experiments/deepcrack-moe/train_expert_b.py) |
| 6A~6C | 국소 명암 경로, 인접 픽셀 쌍, 방향 증강 | [모델](experiments/deepcrack-moe/round6/model.py) · [손실](experiments/deepcrack-moe/round6/pairs.py) · [학습](experiments/deepcrack-moe/round6/loop.py) |
| 사후 분석 | 두 시험 사진을 제외했을 때 결론이 달라지는지 확인 | [exclude_two.py](experiments/deepcrack-moe/round6/exclude_two.py) |

기존 실험은 이웃 폴더의 코드를 공유합니다. 폴더 이름과 상대 위치를 유지해 주세요. 새 실험은 [기여 안내](CONTRIBUTING.md)에 따라 `experiments/team/<GitHub ID>/<실험명>/`에 추가합니다.
