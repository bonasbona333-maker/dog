# 🐶 강아지 품종 분류기

Orange3로 만든 Logistic Regression 모델을 Streamlit 웹앱으로 만든 프로젝트입니다.
사진을 올리면 10가지 품종(비글, 복서, 불독, 닥스훈트, 저먼 셰퍼드, 골든 리트리버, 래브라도 리트리버, 푸들, 로트와일러, 요크셔 테리어) 중 하나로 분류합니다.

## 폴더 구조
```
├── app.py            # Streamlit 앱
├── requirements.txt
└── model/dog.pkcls   # Orange 모델
```

## 실행
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 배포 (Streamlit Community Cloud)
1. 이 폴더를 GitHub에 올린다.
2. https://share.streamlit.io 에서 저장소 선택 → Main file path: `app.py` → Deploy

## 참고
- 사진은 Orange의 Image Embedding과 같은 방식(Inception v3, 299×299)으로 숫자 2048개로 변환된 뒤 모델에 들어갑니다. 변환은 Orange 임베딩 서버(api.garaza.io)에서 처리하므로 인터넷 연결이 필요합니다.
- Orange에서 Inception v3 외 다른 임베더를 썼다면 `app.py`의 `EMBEDDER`, `IMAGE_SIZE`를 바꿔야 합니다.
