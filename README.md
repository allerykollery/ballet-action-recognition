# Ballet Action Recognition

## 프로젝트 개요

MediaPipe로 추출한 3D 관절 좌표를 이용한 발레 동작 분류 프로젝트.

- Demi-plié
- Arabesque
- Grand battement

14주차 실습에서는 드미 플리에 영상 2개를 사용하여 진행하였다.

## 개발 환경

- Python 3.10.22
- PyTorch 2.8.0
- MediaPipe 0.10.21

```bash
pip install -r requirements.txt
```

## 데이터셋

| | Train | Test |
|---|---|---|
| Video | ballet_01 | ballet_02 |
| Frames | 357 | 444 |
| Sequences | 22 | 28 |

- Landmarks: 33
- Sequence Length: 30
- Stride: 15
- Epochs: 30

## 실행 방법

후처리된 Keypoint 데이터를 이용하여 실행한다.

```bash
python scripts/p2_create_dataset_ballet.py
python scripts/p3_train_mlp_ballet.py
python scripts/p4_predict_ballet.py
```

## 실행 결과

- Train Accuracy: 100%
- Test Accuracy: 100%
- Train Loss: 0.0000

![Accuracy](results/accuracy.png)

![Confusion Matrix](results/confusion_matrix.png)

현재는 단일 클래스만 사용했기 때문에 정확도에 대한 유의미한 비교는 어렵다. 이번 실습에서는 데이터셋 생성부터 모델 실행 및 평가까지의 과정을 확인하였다.

## 향후 계획

아라베스크와 그랑 바트망 영상 데이터를 추가하여 3개 클래스의 동작을 분류하고 모델별 성능을 비교할 예정이다.

원본 영상은 개인정보 및 저작권 보호를 위해 업로드하지 않았다.