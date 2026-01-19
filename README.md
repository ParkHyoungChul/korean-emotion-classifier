# 한국인 감정 분류기

EfficientNet-B0 기반의 딥러닝 얼굴 표정 감정 분류 시스템입니다. 한국인 얼굴 표정 데이터로 학습되었습니다.

## 🎯 주요 기능

- **4가지 감정 분류**: 화남, 행복, 무표정, 슬픔
- **얼굴 자동 감지**: cvlib를 사용한 자동 얼굴 검출 및 크롭
- **딥러닝 모델**: EfficientNet-B0 아키텍처
- **인터랙티브 웹 앱**: Streamlit 기반 사용자 인터페이스
- **실시간 추론**: 빠른 감정 예측 및 신뢰도 점수 제공

## 📊 모델 구조

- **기본 모델**: EfficientNet-B0 (ImageNet 사전학습)
- **입력 크기**: 224x224 RGB 이미지
- **출력**: 4개 클래스 감정 분류
- **학습**: 데이터 증강을 적용한 커스텀 데이터셋

## 🚀 빠른 시작

### 사전 요구사항

- Python 3.8 이상
- pip

### 설치 방법

1. 레포지토리 클론:
```bash
git clone https://github.com/ParkHyoungChul/korean-emotion-classifier.git
cd korean-emotion-classifier
```

2. 가상환경 생성:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux
```

3. 의존성 패키지 설치:
```bash
pip install -r requirements.txt
```

4. 학습된 모델 다운로드:
   - 레포지토리 소유자에게 `best_model.pth` 파일 요청
   - 프로젝트 루트 디렉토리에 배치

### 앱 실행

```bash
streamlit run app.py
```

브라우저에서 `http://localhost:8501` 접속

## 📁 프로젝트 구조

```
.
├── app.py                          # Streamlit 웹 애플리케이션
├── inference.py                    # 독립 실행형 추론 스크립트
├── train.py                        # 모델 학습 스크립트
├── colab_train.ipynb              # Google Colab 학습 노트북
├── image_prepro.ipynb             # 이미지 전처리 노트북
├── model_evaluation.ipynb         # 모델 평가 및 메트릭
├── data_split_and_verify.ipynb    # 데이터셋 분할 유틸리티
└── README.md                       # 이 파일
```

## 🔧 사용 방법

### 웹 애플리케이션

Streamlit 인터페이스를 통해 이미지를 업로드하면 감정 예측 결과와 신뢰도 점수를 확인할 수 있습니다.

### 커맨드라인 추론

```python
from inference import predict_emotion_from_path

result = predict_emotion_from_path('path/to/image.jpg')
print(f"감정: {result['emotion']}")
print(f"신뢰도: {result['confidence']:.2f}%")
```

## 📈 학습

자체 데이터셋으로 모델을 학습하려면:

1. 필요한 형식으로 데이터셋 준비
2. 학습 스크립트 실행:
```bash
python train.py
```

또는 GPU 가속을 위해 Google Colab 노트북 사용

## 🎨 데이터셋

모델은 다음과 같은 분포의 한국인 얼굴 표정 데이터셋으로 학습되었습니다:
- 화남 (Angry)
- 행복 (Happy)
- 무표정 (Neutral)
- 슬픔 (Sad)

**참고**: 데이터셋은 용량 문제로 이 레포지토리에 포함되어 있지 않습니다. 접근이 필요한 경우 레포지토리 소유자에게 문의하세요.

## 📝 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다.

## 🙏 감사의 말

- Google Research의 EfficientNet 아키텍처
- 얼굴 감지를 위한 cvlib
- 웹 인터페이스를 위한 Streamlit

## 📧 문의

질문이나 협업 제안은 GitHub 이슈를 통해 남겨주세요.
