# 실험 실행 안내

기존 실험은 [실험 지도](../README.md)의 폴더에 보관했습니다. 폴더별로 데이터와 학습 예산이 다릅니다. 아래에서 필요한 단계만 선택하세요. 설명에 나오는 결과 파일은 로컬 실행으로 생성하거나 별도로 준비합니다.

## 1. DeepCrack 모델 한 개만 재학습하기

저장소 루트에서 Python 3.11 가상 환경을 사용합니다. 모델 구조 확인은 CPU, 아래 전체 학습은 Apple Silicon의 PyTorch MPS에서 실행합니다. 원본 데이터는 [DeepCrack 저장소의 실험 당시 버전](https://github.com/yhlleo/DeepCrack/tree/8202a60701068645c883ed68b95fd3f30914d90c/dataset)에서 구합니다. 데이터셋의 이용 조건을 확인해 주세요.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiments/deepcrack-moe/round6/check.py

export DEEPCRACK_ZIP="$HOME/.cache/deepcrack-study/DeepCrack.zip"
mkdir -p "$(dirname "$DEEPCRACK_ZIP")"
curl -fL https://raw.githubusercontent.com/yhlleo/DeepCrack/8202a60701068645c883ed68b95fd3f30914d90c/dataset/DeepCrack.zip -o "$DEEPCRACK_ZIP"
python experiments/deepcrack-moe/round6/prepare_cache.py "$DEEPCRACK_ZIP"
python experiments/deepcrack-moe/round6/retrain.py C
```

이미 ZIP이 있으면 다운로드를 생략합니다. 준비 스크립트는 원본과 학습·검증·시험 분할의 해시를 확인하고 로컬에 분할 목록과 캐시를 만듭니다. 학습 270장, 검증 30장, 시험 237장입니다. 각 학습 사진에서 256×256 타일 8개를 추출합니다.

| 마지막 인자 | 실행할 조건 |
|---|---|
| `e1` | 끝단 MoE, 균등 학습, 가는 균열 및 주변 3픽셀의 BCE 가중치 6배 |
| `A` | B 분기에 국소 명암 경로 추가 |
| `B` | A에 가는 정답 픽셀과 주변 배경의 순위 손실 추가 |
| `C` | B에 가로·세로 축 교환을 추가해 반사와 결합 |

이 경로는 단독 재학습용입니다. 시드 1201, 60에포크, 배치 16으로 학습하고 검증까지 실행합니다. 예를 들어 C의 가중치는 `experiments/deepcrack-moe/round6/reproduction/1201-six-C/final.pt`입니다. 아래의 원 실험 경로와 저장 위치가 다릅니다.

## 2. U-Net 대조군부터 MoE 6차까지 연결해 실행하기

앞에서 준비한 캐시를 사용합니다. 원 실험은 `~/.cache/deepcrack-study/cache`에서 배열을 읽습니다. 이 위치에 같은 캐시가 있다면 연결을 건너뜁니다. 경로가 이미 있다면 내용과 분할을 먼저 확인합니다.

```sh
cache="$HOME/.cache/deepcrack-study/cache"
if [ ! -e "$cache" ] && [ ! -L "$cache" ]; then
    ln -s "$PWD/experiments/deepcrack-moe/round6/reproduction/cache" "$cache"
fi
python experiments/deepcrack-bottleneck/train.py --seed 1201 --arm uniform
python experiments/deepcrack-bottleneck/train.py --seed 1201 --arm thinw
```

L의 추가 조건은 [train.py](../experiments/deepcrack-bottleneck/train.py)의 `ARMS`에 정의돼 있습니다. 전체 대조군을 학습할 때는 같은 폴더의 `run_all.py`가 교차 적합과 다중 시드 작업을 순서에 맞춰 실행합니다. 이 명령은 여러 작업을 동시에 실행합니다.

다음 명령은 루트에서 시작하며, 여러 모델을 새로 학습합니다. 각 단계의 이전 조건과 그때 생성된 파일을 사용합니다. 초기 학습기는 시험 집계도 생성하므로 새 미공개 시험셋에는 이 순서를 그대로 쓰지 않습니다.

```sh
cd experiments/deepcrack-moe
python run_moe_experiments.py
python run_moe_v2.py

python followup_train.py e1-w6-uniform
python followup_train.py e2-dec64-w6-sample
python followup_train.py e3-enc128-w6-sample
python followup_train.py e4-enc128-w6-uniform
python followup_eval.py val
python followup_eval.py test

python train_expert_b.py
python evaluate_expert_b.py
python round6/probe.py

python round6/train.py A
python round6/train.py B
python round6/train.py C
python round6/choose.py
python round6/evaluate.py
```

- `followup/`은 1~4차, `expert_b/`는 5차, `round6/`는 6차입니다. `followup/train_moe_v2.original`은 후속 실험을 추가하기 전 학습 코드의 보존본입니다.
- `round6/probe.py`가 1차와 5차의 검증 출력을 만듭니다. 6차 모델 비교에 이 출력과 1차의 에포크별 로그가 필요합니다.
- `round6/choose.py`가 검증 결과로 후보를 고정한 뒤 `round6/evaluate.py`가 시험 집계를 만듭니다. 6차의 주 비교는 배경 오탐률 0.6%에 맞춘 두께별 픽셀 재현율입니다. 검증 임계값을 고정한 시험 성능은 별도 항목입니다.
- 기존 체크포인트와 완료 파일을 재사용하는 스크립트가 있습니다. 새 설정은 별도 경로에서 실행합니다.

### 추가 분석과 추론

`experiments/deepcrack-moe`에서 실행합니다.

| 코드 | 입력과 용도 |
|---|---|
| `round6/data/audit.py`, `round6/data/logit_audit.py` | 원본 ZIP, 5차의 에포크별 정책과 가중치로 라벨·추가 신호 확인 |
| `round6/params/audit.py` | 1차·5차 파라미터, BN 채널과 출력층 교체 비교 |
| `round6/grad/probe.py`, `round6/grad/specificity.py` | 고정된 가중치에서 기울기 분해 후 동일 가중치 총량 대조 |
| `round6/check_pairs.py` | 6A 체크포인트로 B의 기울기 전달 범위 확인 |
| `round6/inference_cost.py` | 모델별 연산량과 추론 시간 측정 |
| `round6/error_decomposition.py`, `round6/depth.py` | 평가 확정 후 사진별·마스크 내부 거리별 오차 분석 |
| `round6/exclude_two.py` | U-Net, 1차, 6C의 전체 시험과 두 사진 제외 결과를 비교하는 사후 분석 |

`exclude_two.py`는 과제 마지막에 대화형으로 실행한 계산을 파일로 옮긴 것입니다. 전체 시험 결과를 먼저 보고 두 장 제외 결과는 민감도 분석으로만 해석합니다.

체크포인트와 `round6/results.json`이 생성된 뒤 아래 명령으로 CPU에서 이진 마스크를 만듭니다. 출력은 아직 존재하지 않는 경로를 지정합니다.

```sh
python round6/predict.py photo.jpg mask-6C.png
python round6/predict.py photo.jpg mask-E1.png --model e1
```

과제 보고서 생성·제출 묶음용 스크립트는 작성 당시의 비공개 템플릿, 그림, 결과 파일을 참조합니다. 공개본에는 생성 코드만 담았습니다. `round6/verify_result.py`도 로컬 집계 파일 `counts.npz`와 `results.json`을 사용합니다.

## 3. 초기 실험 A~D

각 행의 폴더에서 실행합니다. Python 3.11로 별도 환경을 만들고 각 폴더의 `requirements.txt`를 설치합니다. 초기 실험은 PyTorch 2.8 환경을 썼습니다. 도표를 생성하려면 matplotlib도 설치합니다.

| 단계 | 폴더와 실행 순서 |
|---|---|
| A | `microcrack-study`에서 `python study.py clean 17`을 실행하고 같은 방식으로 `all`, `absolute`, `relative`, `matched`를 실행합니다. 이후 `confirm.py → summarize.py → inspect_pairs.py` 순서입니다. |
| B | `crack-transfer`에서 `run.py → followup.py → reserve.py → source_scale.py → analyze.py → reserve_summary.py` |
| C | `crack-maturity`에서 `mature.py → source_test.py → evaluate.py → clicks.py → summarize.py → point_summary.py`. U-Net은 `unet_model.py → source_test.py --unet`, 외부 평가는 `external.py`를 사용합니다. |
| D | `crack-acquisition`에서 `acquire.py → train.py 29 → train.py 43 → analysis.py 29 → analysis.py 43 → stability.py` |

초기 스크립트가 읽는 ZIP 경로입니다. 각 자료는 원 배포처에서 준비합니다.

| 데이터 | 위치 |
|---|---|
| DeepCrack | `/tmp/deepcrack-study.zip` |
| [CrackForest](https://github.com/cuilimeng/CrackForest-dataset/tree/ed57c2d96754e6c7d105805cd29aeeb3a799f267) | `/tmp/crack-cfd.zip` |
| Aigle-RN · CrackTree200 | `/tmp/crack-aigle.zip` · `/tmp/crack-tree200.zip` |
| Edmonton · GAPs384 | `/tmp/edm-active-600.zip` · `/tmp/gaps-active-384.zip` |

D는 C의 학습 가중치를 읽습니다. D 폴더에서 `weights/`를 만들고 시드 17, 29, 43별로 C의 `checkpoints/<seed>-mature.pt`를 `weights/<seed>-mature.pt`로, C의 `unet/checkpoints/<seed>-mature.pt`를 `weights/unet-<seed>.pt`로 복사합니다.

## 4. S2DS 실험 E~H

별도 환경에서 루트의 `python -m pip install -r experiments/crack-sampling/requirements.txt`로 설치합니다. `CRACK_ASSETS`를 절대 경로로 지정합니다. 해당 위치에 [S2DS 배포 ZIP](https://github.com/ben-z-original/s2ds)을 `s2ds.download`로 두고, [MiT-B0 지정 버전](https://huggingface.co/nvidia/mit-b0/tree/80983a413c30d36a39c20203974ae7807835e2b4)의 `config.json`과 `pytorch_model.bin`은 `mit/` 아래 둡니다.

각 폴더에서 아래 순서로 실행합니다. F~H도 E의 `prepare.py`가 만든 배열을 사용합니다.

- E · `crack-sampling`에서 `prepare.py → experiment.py → evaluate.py → summarize.py`
- F · `crack-replay-matched`에서 `run.py dev → run.py confirm → secondary.py → analyze.py → overhead.py`
- G · `crack-loss-layer`에서 `run.py prediction → predict_stats.py → image_only.py prepare` 이후 `python -c "from predict_stats import stats; stats('rgb-')"`를 실행합니다. 이후 `run.py train → run.py evaluate → image_only.py train → image_only.py evaluate → results.py` 순서입니다.
- H · `crack-epoch-feedback`에서 아래 명령으로 파일럿과 본 실험을 실행합니다. 시간 예산을 계산할 때 macOS의 파일 생성 시각을 사용합니다.

```sh
python core.py 241 2
for policy in random hard shuffle; do
    python branch.py 241 2 "$policy" 0.12 105 "pilot-$policy"
done
python study.py
```

H의 `parameter-audit/`는 `checkpoints/`에서 가중치를 찾습니다. 실험 폴더의 이 경로를 `$CRACK_ASSETS/epoch-feedback-v1`에 연결합니다. `extension.py`는 같은 위치의 `cfd.zip`을 사용합니다.

## 5. DeepCrack 샘플링 실험 I~K

루트 가상 환경을 활성화하고 `experiments/deepcrack-loss-sampling`에서 `python prepare.py`로 `/tmp/deepcrack-study.zip`을 읽어 `/tmp/deepcrack-feedback-v1`을 만듭니다.

- I · `study.py` 학습을 마친 후 `finish.py`로 분석합니다. `update-audit/`에 파라미터 갱신 진단이 있습니다.
- J · `source-diversity/train.py`와 `early-decoder/train.py`는 I에서 생성한 선택 이력을 참조합니다. 조건부 분기는 `conditional-decoder/reference.py` 다음에 `conditional-decoder/pipeline.py`를 실행합니다.
- K · `transfer-gain/reference.py → transfer-gain/train_transfer.py → transfer-gain/evaluate_transfer.py` 순서로 실행합니다.

일부 `finish.py` 및 `pipeline.py`는 선행 실험의 완료 파일을 기다립니다. 학습이 완료됐는지 확인한 뒤 실행합니다.
