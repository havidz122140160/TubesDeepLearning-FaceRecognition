import streamlit as st
import torch
from PIL import Image
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1
import os
import time
import joblib # Library buat load otak SVM

# --- 1. SETUP PAGE ---
st.set_page_config(
    page_title="Presensi ITERA AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- 2. CSS STYLE ---
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #0E1117;
        color: white;
    }

    /* Judul */
    h1 {
        font-family: 'Segoe UI', sans-serif;
        font-weight: 800;
        background: linear-gradient(to right, #ffffff, #FFD700);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Tombol Mode (Kuning Emas) */
    .stButton > button {
        background-color: #FFD700 !important;
        color: #000000 !important;
        border-radius: 10px;
        font-weight: bold;
        border: none;
        transition: 0.3s;
        height: 50px;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #FFC107 !important;
        transform: scale(1.02);
    }

    /* Tombol Reset (Merah Transparan) */
    div[data-testid="column"] button:nth-of-type(1) { 
        /* Target tombol spesifik nanti via layout */
    }

    /* Container Box (Bento Style) */
    .css-1r6slb0 {
        padding: 0;
    }
    
    /* Upload Box Customization */
    div[data-testid="stFileUploader"] {
        background-color: #1c1c1c;
        padding: 20px;
        border-radius: 15px;
        border: 1px dashed #444;
        margin-top: 20px;
    }

    /* Preview Box Placeholder */
    .preview-box {
        border: 2px dashed #333;
        border-radius: 15px;
        height: 400px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #555;
        background-color: #161920;
    }
    
    /* Result Card */
    .result-card {
        background-color: #1c1c1c;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #FFD700;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# --- 3. LOAD RESOURCES (VERSI SVM) ---
# Pastikan file .pkl ada di folder yang sama dengan app.py
SVM_PATH = 'svm_face_classifier.pkl'
NAMES_PATH = 'class_names.pkl'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_resources():
    # 1. Load MTCNN (Detektor)
    mtcnn = MTCNN(image_size=160, margin=0, keep_all=False, min_face_size=40, device=DEVICE)
    
    # 2. Load FaceNet (Feature Extractor)
    # Kita pakai pretrained 'vggface2' asli, bukan yang kita training kemarin
    # classify=False artinya kita cuma mau ambil "Angka" (Embedding), bukan "Nama"
    resnet = InceptionResnetV1(pretrained='vggface2', classify=False).eval().to(DEVICE)
    
    # 3. Load Otak SVM & Nama Kelas
    if os.path.exists(SVM_PATH) and os.path.exists(NAMES_PATH):
        svm_model = joblib.load(SVM_PATH)
        class_names = joblib.load(NAMES_PATH)
    else:
        return None, None, None, None # Error handling nanti di UI

    return mtcnn, resnet, svm_model, class_names

mtcnn, resnet, svm_model, class_names = load_resources()

# --- 4. SESSION STATE ---
if 'input_mode' not in st.session_state: st.session_state.input_mode = 'camera'
if 'captured_image' not in st.session_state: st.session_state.captured_image = None
if 'scan_result' not in st.session_state: st.session_state.scan_result = None

def set_mode(mode):
    st.session_state.input_mode = mode
    st.session_state.scan_result = None

def reset_app():
    st.session_state.captured_image = None
    st.session_state.scan_result = None

# --- 5. LOGIKA PREDIKSI (SVM VERSION) ---
def process_scan():
    if st.session_state.captured_image is None:
        st.warning("⚠️ Belum ada gambar!")
        return

    if svm_model is None:
        st.error("❌ File model SVM (.pkl) tidak ditemukan! Jalankan 'train_svm.py' dulu.")
        return

    with st.spinner("Menganalisis Biometrik (SVM Engine)..."):
        time.sleep(0.5)
        try:
            # 1. Deteksi Wajah
            face_tensor = mtcnn(st.session_state.captured_image)
            
            if face_tensor is not None:
                # 2. Ekstrak Fitur (Embedding) pakai FaceNet
                face_input = face_tensor.to(DEVICE).unsqueeze(0)
                with torch.no_grad():
                    embedding = resnet(face_input).cpu().numpy() # Pindah ke CPU buat SVM
                
                # 3. Prediksi pakai SVM
                # predict_proba ngasih probabilitas untuk semua kelas
                probs = svm_model.predict_proba(embedding)[0]
                max_prob = np.max(probs)
                idx = np.argmax(probs)
                
                st.session_state.scan_result = {
                    "name": class_names[idx],
                    "conf": max_prob * 100
                }
            else:
                st.session_state.scan_result = "No Face"
        except Exception as e:
            st.error(f"Error: {e}")

# --- 6. LAYOUT UTAMA ---
st.markdown("# 🛡️ Presensi ITERA AI (SVM)")
st.markdown("<div style='height: 20px'></div>", unsafe_allow_html=True)

col_left, col_right = st.columns([2.5, 1], gap="large")

# === KOLOM KANAN (KONTROL) ===
with col_right:
    st.markdown("### ⚙️ Kontrol")
    
    st.button("📷 Mode Kamera", use_container_width=True, on_click=set_mode, args=('camera',))
    st.button("📤 Mode Upload", use_container_width=True, on_click=set_mode, args=('upload',))
    
    st.markdown("###")
    
    if st.button("🔍 SCAN WAJAH", use_container_width=True):
        process_scan()

# === KOLOM KIRI (DISPLAY) ===
with col_left:
    
    if st.session_state.input_mode == 'camera':
        cam_image = st.camera_input("Bidik Wajah", label_visibility="collapsed")
        if cam_image:
            img = Image.open(cam_image).convert('RGB')
            st.session_state.captured_image = img
    
    else:
        uploaded_file = st.file_uploader("Pilih Foto Wajah", type=['jpg', 'png', 'jpeg'])
        
        if uploaded_file is not None:
            img = Image.open(uploaded_file).convert('RGB')
            st.session_state.captured_image = img
        
        if st.session_state.captured_image:
            st.image(st.session_state.captured_image, caption="Preview Foto", use_container_width=True)
        else:
            st.markdown("""
            <div class="preview-box">
                <div style="text-align:center;">
                    <h2>📷</h2>
                    <p>Preview gambar akan muncul di sini</p>
                </div>
            </div>
            """, unsafe_allow_html=True)

# --- TAMPILKAN HASIL ---
if st.session_state.scan_result:
    res = st.session_state.scan_result
    if res == "No Face":
        st.error("🚫 Wajah tidak terdeteksi")
    else:
        name = res['name']
        conf = res['conf']
        
        # Logic Warna SVM (Biasanya SVM lebih tegas, jadi threshold bisa dinaikin dikit)
        if conf > 80:
            border, icon, status = "#4caf50", "✅", "Terverifikasi"
            st.balloons()
        elif conf > 50:
            border, icon, status = "#ffd700", "⚠️", "Perlu Cek"
        else:
            border, icon, status = "#f4f136", "❌", "Tidak Dikenal"

        st.markdown(f"""
        <div style="background-color: #292929; padding: 20px; border-radius: 15px; border-bottom: 8px solid {border}; margin-top: 10px; box-shadow: 0 4px 15px rgba(0,0,0,0.5);">
            <h2 style="margin:5px 0; color:white;">{name}</h2>
            <p style="margin:0; color:{border};">Confidence: <b>{conf:.2f}%</b> {icon}</p>
        </div>
        """, unsafe_allow_html=True)