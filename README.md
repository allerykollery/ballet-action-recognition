# Ballet Action Recognition

MediaPipe Pose로 추출한 3D 관절 좌표(world landmarks)와 MLP로 발레 동작 3가지를 분류한다.

| 클래스 | 동작 |
|---|---|
| 0 `demi_plie` | 드미 플리에 — 두 발을 바닥에 둔 채 무릎을 굽혔다 편다 |
| 1 `grand_battement` | 그랑 바트망 — 다리를 빠르게 높이 찼다가 내린다 |
| 2 `arabesque` | 아라베스크 — 한 다리를 뒤로 뻗어 들고 자세를 유지한다 |

14주차 실습(단일 클래스 파이프라인 테스트)의 코드와 결과는 `week14_single_class/`에 그대로 보존했다.
그 실험은 클래스가 1개뿐이라 softmax 출력이 항상 1이 되어 loss가 1 epoch부터 0이었고, 가중치가 학습되지 않았다(실패 기록).

## 개발 환경

- Windows, Miniconda 환경 `ai_ml_final`, Python 3.10.22
- `pip install -r requirements.txt` (mediapipe 0.10.21, torch 2.8.0+cpu 등)

## 데이터

- 유튜브 공개 영상 24개(클래스당 8개)에서 한 사람이 해당 동작을 하는 구간만 잘라 사용했다. 출처·구간·채널은 `data/clips.csv`에 있다.
- **영상 파일은 저장소에 포함하지 않는다.** 추출한 관절 좌표만 `data/raw_keypoints/<class>/<clip>.npz`에 있다.
- 추출 통계(fps, 프레임 수, 미검출 프레임, 다리 visibility): `data/extraction_stats.json`
  - 미검출 프레임: 전체 24개 클립 중 3프레임(battement_04 1개, arabesque_01 2개)
- 추출 설정은 14주차와 같지만 `model_complexity=1`을 썼다. 무거운 모델(2)은 처음 실행할 때 구글 서버에서 모델 파일을 내려받는데, 추출한 환경에서는 그 다운로드가 막혀 있었다. `--complexity 2`로 14주차 설정을 재현할 수 있다.

### 분할 (영상 단위, `data/split.json`)

결과를 보기 전에 규칙을 먼저 정했다(`scripts/p0_make_split.py`).

1. 채널이 두 번 이상 나오는 클립(Ballet class, JoVal SUNify, Royal Ballet and Opera)은 모두 train에 둔다. 같은 채널·스튜디오가 train과 test에 동시에 들어가지 않게 하기 위해서다.
2. 나머지 클립에서 클래스별로 seed 42 난수 순열을 만들어 test 2개, val 1개를 고른다.
3. 결과: 클래스당 train 5 / val 1 / test 2 영상

| | demi plié | grand battement | arabesque |
|---|---|---|---|
| test | plie_03, plie_04 | battement_01, battement_08 | arabesque_01, arabesque_03 |
| val | plie_08 | battement_05 | arabesque_08 |

### 전처리 공통

- fps가 24 / 25 / 29.97 / 30으로 섞여 있어 모든 클립을 30 Hz로 선형 보간했다. 이렇게 해야 30프레임 창이 어느 영상에서나 1초가 된다.
- 창 길이 30프레임(1초), stride 15 (14주차와 같다)
- 학습 창 수가 불균형하다: demi plié 64 / grand battement 342 / arabesque 203

## 실행 방법 (Windows, 프로젝트 폴더에서)

```bat
conda activate ai_ml_final
run_all.bat
```

단계별로 실행하려면:

```bat
python scripts\p1_extract_keypoints.py --video_root C:\path\to\clips   :: 영상이 있을 때만 (선택)
python scripts\p0_make_split.py
python scripts\p2_create_dataset_ballet.py --mode raw --name E0_raw
python scripts\p3_train_mlp_ballet.py --name E0_raw --seed 42
python scripts\p4_predict_ballet.py --name E0_raw --seeds 42
python scripts\p5_time_analysis.py
python scripts\p6_summarize.py
python scripts\p8_failure_analysis.py
```

### 데모 실행

최종 모델(E1, seed 42)로 영상에 관절, 예측 라벨, 확신도, 정답 라벨을 그린다. 정답 라벨은 파일 이름(plie_ / battement_ / arabesque_)에서 읽는다.

```bat
python scripts\p7_demo.py --clips C:\clips\demi_plie\plie_04.mp4 C:\clips\arabesque\arabesque_01.mp4 --max_seconds 0 15 --out demo.mp4
```

제출한 데모 영상은 테스트 영상 6개(plie_04, battement_08, arabesque_03, plie_03, battement_01, arabesque_01)로 만들었다. 영상 파일은 저장소에 없으므로 `data/clips.csv`의 출처와 구간으로 다시 만들 수 있다.

| 스크립트 | 하는 일 |
|---|---|
| `p0_make_split.py` | 영상 단위 train/val/test 분할 |
| `p1_extract_keypoints.py` | 편집한 클립에서 관절 추출 (14주차와 같은 형식) |
| `p1_2_post_processing.py` | 14주차 발끝 보정 함수 (E1, E2가 이 함수를 그대로 가져다 쓴다) |
| `preprocess.py` | 불러오기, 30 Hz 보간, 후처리 모드 |
| `p2_create_dataset_ballet.py` | 30프레임 창 데이터셋 생성 |
| `p3_train_mlp_ballet.py` | MLP 학습, 매 epoch 검증, val loss가 가장 낮은 모델 저장 |
| `p4_predict_ballet.py` | test 평가: 혼동 행렬, 클래스별 P/R/F1, 영상 단위 정확도 |
| `p5_time_analysis.py` | 들린 발끝 높이의 시간 변화 분석 |
| `p6_summarize.py` | 실험 결과 표와 그래프 |
| `p7_demo.py` | 데모 영상 만들기 (최종 모델 E1) |
| `p8_failure_analysis.py` | 아라베스크 오류 분석 (다리가 안 들린 창) |

## 모델

14주차와 같은 MLP: 입력 30×99=2970 → 128 → ReLU → 64 → ReLU → 3.
CrossEntropy, Adam(lr 0.001), batch 16, 30 epoch.
14주차와 달라진 점: 클래스 3개, 매 epoch 검증, 검증 loss가 가장 낮은 epoch의 모델 저장.
각 실험은 seed 42–46으로 5번 학습해 평균 ± 표준편차를 보고한다.

## 최종 모델

**E1: 스무딩 + 바닥 정렬 + 베이스라인 MLP.** 체크포인트는 `checkpoints/E1_smooth_floor/seed42/best_mlp.pth`다.
선택 근거: 테스트 macro F1이 가장 높고(59.6 ± 2.9%), 영상 단위 결과가 seed에 따라 바뀌지 않는다(83.3 ± 0.0%).
단, E0와의 차이는 표준편차 안이고 검증 정확도는 E0가 더 높다. 그래서 "확실히 더 좋다"가 아니라 "성능은 비슷하고, 바닥 기준 높이라는 해석 가능한 좌표를 준다"는 근거로 골랐다.

## 실험 결과 (test 영상 6개, 202개 창)

| 실험 | 바꾼 것 하나 | val 정확도 | test 창 정확도 | test macro F1 | test 영상 정확도 | 아라베스크 recall |
|---|---|---|---|---|---|---|
| E0 | 원본 좌표 (baseline) | 74.4 ± 0.8 | 60.0 ± 0.7 | 56.9 ± 0.9 | 80.0 ± 6.7 | 0.20 |
| E1 | 스무딩 + 바닥 정렬 | 71.5 ± 5.5 | 61.0 ± 2.8 | 59.6 ± 2.9 | 83.3 ± 0.0 | 0.27 |
| E2 | 14주차 발끝 접지 보정 전체 | 71.9 ± 4.8 | 59.3 ± 3.9 | 56.6 ± 4.8 | 80.0 ± 6.7 | 0.24 |
| E3 | E1 + 속도 특징 | 72.1 ± 2.0 | 60.0 ± 2.0 | 58.2 ± 3.5 | 83.3 ± 0.0 | 0.28 |
| E4 | E1 + 2초 창(60프레임) | 65.1 ± 18.3 | 57.6 ± 11.1 | 54.9 ± 12.1 | 73.3 ± 13.3 | 0.30 |

(%, 5 seed 평균 ± 표준편차. 전체 수치: `results/experiments_summary.csv`, 실험별 `results/<실험>/`)

![summary](results/experiments_summary.png)

### 관찰

- **가장 큰 오류는 아라베스크 → 그랑 바트망 혼동이다.** E0에서 아라베스크 test 창 475개(5 seed 합) 중 308개를 그랑 바트망으로 예측했다. 드미 플리에는 거의 다 맞혔다(recall 1.00).
- **arabesque_01은 모든 실험, 모든 seed에서 영상 단위로 틀렸다.** 이 영상은 다리를 낮게 드는(à terre에 가까운) 아라베스크라서 발끝이 0.25 m 위로 올라간 시간이 2.8%뿐이다. 학습 데이터의 아라베스크와 모양이 다르다.
- **후처리 효과는 작고 불확실하다.** E1(스무딩 + 바닥 정렬)은 E0보다 test macro F1이 2.7%p 높았지만 표준편차(약 3%p) 안의 차이다. val 정확도는 오히려 E0가 더 높았다. 두 발을 모두 바닥에 붙이는 14주차 보정(E2)은 개선이 없었다. 이 보정은 원래 두 발이 바닥에 있는 드미 플리에를 위한 것이고, 다리를 드는 동작에서는 들린 발도 끌어내린다.
- **과적합:** 모든 실험에서 train 정확도가 100%에 도달했고, val loss는 대부분 1–5 epoch에서 가장 낮았다가 다시 올라갔다. 학습 영상이 클래스당 5개뿐이다.

### 시간 분석 (`results/time_analysis/`)

![raised toe](results/time_analysis/raised_toe_height.png)

- 들린 발끝의 높이를 시간에 따라 보면 그랑 바트망은 약 0.8초 동안 빠르게 올라갔다 내려오는 봉우리가 반복된다. 아라베스크는 올라간 뒤 몇 초 동안 거의 같은 높이를 유지한다.
- 클래스별 중앙값: 발이 들린 시간 중 거의 멈춰 있는 비율(hold ratio)은 바트망 0.09 / 아라베스크 0.68이고, 들린 동안 수직 속도(90번째 백분위)는 바트망 5.6 / 아라베스크 1.2 m/s다.
- 영상 단위로는 두 동작이 거의 분리된다(`hold_vs_speed.png`). 예외는 arabesque_02와, 다리를 거의 들지 않는 arabesque_01이다.
- 하지만 이 시간 정보를 MLP에 넣은 시도(E3 속도 특징, E4 2초 창)는 test 성능을 뚜렷하게 올리지 못했다.

### 실패 분석 (`results/failure_analysis/`)

- 테스트 아라베스크 창 95개 중 64개는 1초 내내 두 발끝이 0.25 m 아래에 있다. 다리를 들기 전 준비 자세나 전환 구간이다.
- 최종 모델은 이 창을 10.9%만 맞혔고, 대부분 그랑 바트망으로 예측했다. 다리가 실제로 들린 창 31개는 59.4%를 맞혔다.
- 학습 데이터에서 두 발이 바닥에 있는 창은 그랑 바트망 라벨이 72개로 가장 많다(드미 플리에 64, 아라베스크 32). 라벨을 클립 단위로 붙였기 때문에 서 있는 자세가 바트망으로 학습되었다.

## 한계

- 영상 24개, test 6개라 결과의 불확실성이 크다(test 영상 하나가 영상 정확도 16.7%p를 차지한다).
- 유튜브 영상이라 촬영 각도, 의상, 사람이 제각각이고, 같은 클래스 안에서도 동작 높이가 다르다(arabesque_01, 08).
- MediaPipe 3D 좌표는 단안 카메라 추정값이라 깊이 방향 오차가 있다.
