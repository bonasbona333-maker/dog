"""강아지 품종 분류기 (Orange3 모델 + Streamlit)

동작 순서
1. 사용자가 강아지 사진을 올린다.
2. Orange의 'Image Embedding'(Inception v3)과 같은 방식으로 사진을 2048개 숫자로 바꾼다.
3. Orange에서 만든 Logistic Regression 모델(dog.pkcls)이 품종을 예측한다.
"""
import io
import json
import pickle
import random
import uuid
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageOps

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- 설정
def find_model_path() -> Path:
    """저장소 안 어디에 올렸든 .pkcls 모델 파일을 자동으로 찾는다."""
    base = Path(__file__).parent
    preferred = base / "model" / "dog.pkcls"
    if preferred.exists():
        return preferred
    found = sorted(base.rglob("*.pkcls"))
    if found:
        return found[0]
    st.error(
        "모델 파일(.pkcls)을 찾을 수 없습니다. GitHub 저장소에 `dog.pkcls` 파일이 "
        "올라가 있는지 확인해 주세요."
    )
    st.stop()


MODEL_PATH = find_model_path()

# Orange 'Image Embedding' 위젯에서 선택했던 임베더와 반드시 같아야 합니다.
# (입력값이 2048개면 inception-v3 가 기본값입니다.)
EMBEDDER = "inception-v3"
IMAGE_SIZE = (299, 299)
SERVER_URL = "https://api.garaza.io/image/" + EMBEDDER

LOW_CONFIDENCE = 0.5  # 이 값보다 확신도가 낮으면 경고 표시

KOREAN_NAMES = {
    "Beagle": "비글",
    "Boxer": "복서",
    "Bulldog": "불독",
    "Dachshund": "닥스훈트",
    "German_Shepherd": "저먼 셰퍼드",
    "Golden_Retriever": "골든 리트리버",
    "Labrador_Retriever": "래브라도 리트리버",
    "Poodle": "푸들",
    "Rottweiler": "로트와일러",
    "Yorkshire_Terrier": "요크셔 테리어",
}


# ---------------------------------------------------------------- 모델
@st.cache_resource(show_spinner="모델을 불러오는 중...")
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- 임베딩
class EmbeddingError(Exception):
    pass


def prepare_image(img: Image.Image) -> Image.Image:
    """Orange와 동일: RGB 변환 후 299x299 로 리사이즈(LANCZOS)."""
    img = ImageOps.exif_transpose(img)  # 휴대폰 사진 회전 보정
    img = img.convert("RGB")
    return img.resize(IMAGE_SIZE, Image.LANCZOS)


@st.cache_data(show_spinner=False, max_entries=64)
def embed_image(jpeg_bytes: bytes) -> list:
    """이미지를 Orange 임베딩 서버로 보내 2048차원 벡터를 받아온다."""
    params = {
        "machine": str(uuid.getnode()),
        "session": str(random.randint(1, 10**10)),
        "retry": 1,
    }
    last_err = None
    for _ in range(3):  # 서버가 가끔 실패하므로 3번까지 재시도
        try:
            res = requests.post(
                SERVER_URL,
                params=params,
                data=jpeg_bytes,
                headers={"Content-Type": "image/jpeg"},
                timeout=60,
            )
            emb = json.loads(res.content.decode("utf-8")).get("embedding")
            if emb:
                return emb
            last_err = "서버가 빈 응답을 보냈습니다."
        except (requests.RequestException, ValueError) as e:
            last_err = str(e)
    raise EmbeddingError(last_err or "알 수 없는 오류")


# ---------------------------------------------------------------- 예측
def predict(model, embedding):
    import Orange
    from Orange.data import Domain, Table

    x = np.asarray(embedding, dtype=float).reshape(1, -1)
    # 모델이 학습할 때 받은 원본 입력 형식(n0~n2047)을 사용
    domain = Domain(model.original_domain.attributes)
    probs = model(Table.from_numpy(domain, x), ret=Orange.classification.Model.Probs)[0]
    names = list(model.domain.class_var.values)
    return pd.Series(probs, index=names).sort_values(ascending=False)


# ---------------------------------------------------------------- 화면
st.set_page_config(page_title="강아지 품종 분류기", page_icon="🐶", layout="centered")
st.title("🐶 강아지 품종 분류기")
st.caption("강아지 사진을 올리면 10가지 품종 중 어떤 품종인지 AI가 맞춰봅니다.")

model = load_model()
classes = list(model.domain.class_var.values)

with st.sidebar:
    st.header("분류 가능한 품종")
    for c in classes:
        st.write(f"• {KOREAN_NAMES.get(c, c)}")
    st.divider()
    st.caption("Orange3로 만든 Logistic Regression 모델을 사용합니다.")

tab_upload, tab_camera = st.tabs(["📁 사진 업로드", "📷 카메라 촬영"])
with tab_upload:
    uploaded = st.file_uploader("강아지 사진", type=["jpg", "jpeg", "png", "webp"])
with tab_camera:
    shot = st.camera_input("강아지를 촬영하세요")

source = uploaded or shot
if source is None:
    st.info("사진을 올리면 결과가 여기에 표시됩니다.")
    st.stop()

try:
    original = Image.open(source)
    original.load()
except Exception:
    st.error("이미지를 읽을 수 없습니다. 다른 파일을 올려주세요.")
    st.stop()

st.image(original, caption="입력한 사진", use_container_width=True)

buf = io.BytesIO()
prepare_image(original).save(buf, format="JPEG")

try:
    with st.spinner("분석 중... (처음엔 몇 초 걸릴 수 있어요)"):
        embedding = embed_image(buf.getvalue())
        result = predict(model, embedding)
except EmbeddingError as e:
    st.error(
        "이미지 분석 서버(Orange 임베딩 서버)에 연결하지 못했습니다. "
        "잠시 후 다시 시도해 주세요."
    )
    st.caption(f"상세 오류: {e}")
    st.stop()
except Exception as e:
    st.error(f"예측 중 오류가 발생했습니다: {e}")
    st.stop()

top_name, top_prob = result.index[0], float(result.iloc[0])

st.subheader(f"결과: {KOREAN_NAMES.get(top_name, top_name)}")
st.metric("확신도", f"{top_prob * 100:.1f}%")
if top_prob < LOW_CONFIDENCE:
    st.warning("확신도가 낮아요. 강아지가 크게 나온 선명한 사진으로 다시 시도해 보세요.")

st.markdown("##### 품종별 확률")
chart = pd.DataFrame(
    {"확률(%)": (result * 100).round(1).values},
    index=[KOREAN_NAMES.get(n, n) for n in result.index],
)
st.bar_chart(chart, horizontal=True)
