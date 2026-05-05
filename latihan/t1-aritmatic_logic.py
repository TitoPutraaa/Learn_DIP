import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

#--- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="DIP Lab - Research Nexus", layout="wide")

def process_image_input(uploaded_file):
    #pastikan citra dalam format RGB 3-channel(mengabaikan alpha)
    img = Image.open(uploaded_file).convert('RGB')
    return np.array(img)

def apply_arithmetic(img1, op, alpha=0.5):
    # Sinkronisasi ukuran gambar kedua ke gambar pertama
    img2_res = cv2.resize(img2_res, (img1.shape[1], img1.shape[0]))

    if op == 'Add':
        return cv2.addWeighted(img1, img2_res)
    elif op == 'Subtract':
        return cv2.subtract(img1, img2_res)
    elif op == 'Multiply':
        res = cv2.multiply(img1. astype(np.float32), img2_res.astype(np.float32))
        return np.clip(res / 255.0, 0, 255).astype(np.uint8)
    elif op == 'Divide':
        img2_res[img2_res == 0] = 1
        res = cv2.divide(img1.astype(np.float32), img2_res.astype(np.float32))
        return np.clip(res * 255.0, 0, 255).astype(np.uint8)
    elif op == 'Blend(Linear)':
        return cv2.addWeighted(img1, alpha, img2_res, 1-alpha, 0)
    return img1

def apply_logic(img1, img2, op):
    #NOT hanya butuh img1, selain itu butuh resize img2
    if op !="NOT (image 1)":
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    if op == 'AND':
        return cv2.bitwise_and(img1, img2)
    elif op == 'OR':
        return cv2.bitwise_or(img1, img2)
    elif op == 'XOR':
        return cv2.bitwise_xor(img1, img2)
    elif op == 'NOT (image 1)':
        return cv2.bitwise_not(img1)
    return img1

#---UI  STREAMLIT---
st.title("Modul Praktikum: Operasi aritmatika & Logika Citra")
st.caption("Enviironment: Research-Nexus (Stable 2026)")
st.markdown("---")
#recall & apr
#Sidebar
st.sidebar.header("Input Citra")
category = st.sidebar.radio("Pilih kategori operasi", ("Aritmatika", "Logika"))

if category == "Aritmatika":
    operation = st.sidebar.selectbox("Pilih operasi aritmatika", ("Add", "Subtract", "Multiply", "Divide", "Blend(Linear)"))
    alpha = st.sidebar.slider("Alpha (untuk Blend)", 0.0, 1.0, 0.5) if "Blend" in operation else 0.5
else:
    operation = st.sidebar.selectbox("Pilih operasi logika", ("AND", "OR", "XOR", "NOT (image 1)"))

#Layout Kolom
col1, col2, = st.columns(2)
img1, img2 = None, None

with col1:
    file1 = st.file_uploader("Upload Citra 1", type=["jpg", "jpeg", "png", "webp"],key="u1")
    if file1:
        img1 = process_image_input(file1)
        st.image(img1, caption="Citra 1", width="stretch")

with col2:
    #upload 2 dinonaktifkan jika operasi adalah NOT
    disable_upload2  = (category == "Logika" and operation == "NOT (image 1)")
    file2 = st.file_uploader("Upload Citra 2", type=["jpg", "jpeg", "png", "webp"], key="u2", disabled=disable_upload2)
    if file2 and not disable_upload2:
        img2 = process_image_input(file2)
        st.image(img2, caption="Citra 2", width="stretch")
    elif disable_upload2:
        st.info("Operasi NOT hanya membutuhkan Citra 1. Upload Citra 2 dinonaktifkan.")

#--- Proses dan Hasil---
st.markdown("---")
st.header("Hasil Operasi")

#Logika eksekusi yang diperbaiki:
#Jalankan jika ada img1 DAN (ada img2 ATAU operasi adalah NOT)
can_process = img1 is not None and (img2 is not None or (category == "Logika" and operation == "NOT (image 1)"))

if can_process:
    with st.spinner("Memproses citra..."):
        if category == "Aritmatika":
            result = apply_arithmetic(img1, img2 if img2 is not None else None, operation, alpha)
        else:
            result = apply_logic(img1, img2 if img2 is not None else None, img1, operation)
    st.image(result, caption=f"Hasil {operation}", width="stretch")

    #Download Button yang Robuts
    result_pil1 = Image.fromarray(result)
    buf = io.BytesIO()
    result_pil1.save(buf, format="PNG")
    byte_im = buf.getvalue()

    st.download_button(
        label="Download Hasil",
        data=byte_im,
        file_name=f"hasil_{operation.lower()}.png",
        mime="image/png",
    )
else:
    st.warning("Silakan upload citra yang diperlukan untuk melihat hasil operasi.")