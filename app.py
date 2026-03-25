import streamlit as st
from PIL import Image, ImageDraw
import face_recognition
import numpy as np
# 核心工具函数
def load_image(image_file):
    img = Image.open(image_file).convert("RGB")
    return np.array(img)
def detect_faces(img_array):
    return face_recognition.face_locations(img_array)
def get_face_encodings(img_array, face_locations=None):
    return face_recognition.face_encodings(img_array, known_face_locations=face_locations)
# Streamlit 主界面
st.set_page_config(page_title="人脸检测系统", layout="wide")
st.title("人脸检测与128维特征提取")
# 核心上传功能
uploaded_file = st.file_uploader("上传包含人脸的图片", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    # 加载并处理图片
    img_array = load_image(uploaded_file)
    face_locs = detect_faces(img_array)
    face_encodings = get_face_encodings(img_array, face_locs)
    # 双列展示原图与检测结果
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("原图")
        st.image(img_array, use_column_width=True)
    # 绘制人脸检测框
    img_pil = Image.fromarray(img_array)
    draw = ImageDraw.Draw(img_pil)
    for (top, right, bottom, left) in face_locs:
        draw.rectangle(((left, top), (right, bottom)), outline=(0, 255, 0), width=3)
    with col2:
        st.subheader("检测结果")
        st.image(img_pil, use_column_width=True)
    # 结果输出
    st.markdown(f"**检测到人脸数量：{len(face_locs)}**")
    if face_encodings:
        with st.expander("查看人脸128维特征编码"):
            for idx, encoding in enumerate(face_encodings):
                st.markdown(f"第 {idx+1} 张人脸编码")
                st.code(encoding)