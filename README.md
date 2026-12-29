# Inception-ResNet-v2 with CutMix - Tiny ImageNet Classification

Inception-ResNet-v2 and CutMix implemented from scratch in PyTorch for Tiny ImageNet (200 classes).
This continues ADL Project 2 ([first part](https://github.com/ys05086/inception-resnet-v2-tiny-imagenet)). It was a team project for the Advanced Deep Learning Programming course, and I wrote all the code.

The repository name says Inception-v4, but the model trained here is Inception-ResNet-v2 (`InceptionResNetV2` in `inceptionv4_v2.py`).

[한국어 설명](#한국어-설명)


## Used Language / Frameworks / Library
- Python 3.9.18
- PyTorch (CUDA 12.8)
- NumPy, OpenCV, tqdm


## CutMix
- Takes two training images, cuts a random box out of one, and pastes it onto the other.
- The mixing ratio comes from Beta(1, 1). It is calculated again from the real box area, because the box can be cut off at the image border.
- The two one-hot labels are mixed with the same ratio, so I wrote a cross-entropy loss that takes soft labels (`CrossEntopyLoss` in `function.py`).
- CutMix is used for 70% of the mini-batches, and the other 30% use normal images.


## Training
| Setting | Value |
|---|---|
| Input | 128x128, normalized with the mean and std of the training set |
| Optimizer | RMSprop (alpha 0.9, momentum 0.9, eps 1.0, weight decay 4e-5) |
| Learning rate | 0.003, exponential decay after 20,000 iterations (x0.6 every 7,000 iterations) |
| Mini-batch size | 64 |
| Residual scaling | 0.15 |
| Augmentation | CutMix, random horizontal flip |


## Performance
| Model | Open test | Private test |
|---|---|---|
| Inception-ResNet-v2 | 57% | - |
| Inception-ResNet-v2 + CutMix | 60% | 60% |

- CutMix raised the open test accuracy from 57% to 60%, and the private test accuracy was also 60%.

<!-- TODO: open test / private test가 각각 어떤 데이터인지 한 줄 적기 -->


## How to Run
1. Prepare the data. Images are 128x128, and each label file has one label (1 to 200) per line, in the same order as the zip file.

   ```
   train.zip   train_gt.txt
   test.zip    test_gt.txt
   ```

2. Set `path` and `model_save_path` in `main_mod.py`, then run it. The model is tested and saved every 5,000 iterations.

   ```bash
   python main_mod.py
   ```


## References
- S. Yun, D. Han, S. J. Oh, S. Chun, J. Choe, and Y. Yoo, "CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features," ICCV, 2019.
- C. Szegedy, S. Ioffe, V. Vanhoucke, and A. Alemi, "Inception-v4, Inception-ResNet and the Impact of Residual Connections on Learning," AAAI, 2017.


---


# 한국어 설명

CutMix를 적용한 Inception-ResNet-v2 - Tiny ImageNet 분류

Inception-ResNet-v2와 CutMix를 PyTorch로 처음부터 직접 구현하고 Tiny ImageNet(200 클래스)으로 학습함.
고급 딥러닝 프로그래밍 프로젝트 2([앞부분](https://github.com/ys05086/inception-resnet-v2-tiny-imagenet))에서 이어지는 저장소임. 수업 팀 프로젝트였고, 코드는 전부 내가 작성함.

저장소 이름은 Inception-v4지만, 실제로 학습한 모델은 Inception-ResNet-v2임 (`inceptionv4_v2.py`의 `InceptionResNetV2`).


## 사용된 언어 / 프레임워크 / 라이브러리
- Python 3.9.18
- PyTorch (CUDA 12.8)
- NumPy, OpenCV, tqdm


## CutMix
- 학습 이미지 두 장을 골라, 한 장에서 임의의 박스를 잘라 다른 한 장에 붙임.
- 섞는 비율은 Beta(1, 1)에서 뽑음. 박스가 이미지 경계에서 잘릴 수 있어서, 실제 박스 넓이로 비율을 다시 계산함.
- 두 one-hot 라벨도 같은 비율로 섞이므로, soft label을 받는 Cross-entropy를 직접 구현함 (`function.py`의 `CrossEntopyLoss`).
- 미니배치의 70%에 CutMix를 적용하고, 나머지 30%는 일반 이미지로 학습함.


## 학습 설정
| 항목 | 값 |
|---|---|
| 입력 | 128x128, 학습 데이터의 평균과 표준편차로 정규화 |
| Optimizer | RMSprop (alpha 0.9, momentum 0.9, eps 1.0, weight decay 4e-5) |
| Learning rate | 0.003, 20,000 iteration 이후 지수 감소 (7,000 iteration마다 x0.6) |
| 미니배치 크기 | 64 |
| Residual scaling | 0.15 |
| 데이터 증강 | CutMix, 좌우 반전 |


## 성능
| 모델 | Open test | Private test |
|---|---|---|
| Inception-ResNet-v2 | 57% | - |
| Inception-ResNet-v2 + CutMix | 60% | 60% |

- CutMix를 적용하니 open test 정확도가 57%에서 60%로 올랐고, private test에서도 60%가 나옴.


## 실행 방법
1. 데이터를 준비함. 이미지는 128x128이고, 라벨 파일에는 zip 파일과 같은 순서로 한 줄에 라벨 하나(1~200)가 있음.

   ```
   train.zip   train_gt.txt
   test.zip    test_gt.txt
   ```

2. `main_mod.py`에서 `path`와 `model_save_path`를 정하고 실행함. 5,000 iteration마다 테스트하고 모델을 저장함.

   ```bash
   python main_mod.py
   ```
