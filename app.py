import streamlit as st
import torch
from PIL import Image
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1
import os
import time

# --- SETUP PAGE ---
st.set_page_config(
    page_title="Face Recognition App",
    page_icon=":)",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- STYLE ---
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

# --- LOAD RESOURCES ---
DATA_DIR = "./Dataset_Tubes_DL/Train_Cropped"
MODEL_PATH = 'best_facenet_validity_96%.pth'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_resources():
    if not os.path.exists(DATA_DIR): return None, None, None
    class_names = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
    num_classes = len(class_names)
    
    mtcnn = MTCNN(image_size=160, margin=0, keep_all=False, min_face_size=40, device=DEVICE)
    model = InceptionResnetV1(classify=True, num_classes=num_classes)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return class_names, mtcnn, model

class_names, mtcnn, model = load_resources()

# --- SESSION STATE MANAGEMENT ---
if 'input_mode' not in st.session_state:
    st.session_state.input_mode = 'camera' # Default camera
if 'captured_image' not in st.session_state:
    st.session_state.captured_image = None
if 'scan_result' not in st.session_state:
    st.session_state.scan_result = None

# Mode
def set_mode(mode):
    st.session_state.input_mode = mode
    st.session_state.captured_image = None
    st.session_state.scan_result = None

# --- MAIN LAYOUT ---
st.markdown("# Face Recognition App")
st.markdown("<div style='height: 20px'></div>", unsafe_allow_html=True)

col_left, col_right = st.columns([2.25, 1], gap="large")

with col_right:
    st.markdown("<h3 style='text-align: center;'>Unggah Gambar</h3>", unsafe_allow_html=True)
    
    # Buttons Mode Input
    mode_btn1 = st.button("Buka Kamera", use_container_width=True, on_click=set_mode, args=('camera',))
    mode_btn2 = st.button("Upload File", use_container_width=True, on_click=set_mode, args=('upload',))
    
    # Deskripsi & Instruksi
    if st.session_state.input_mode == 'camera':
        st.markdown("<p style='text-align: center; color:#069fff;'>ⓘ Pastikan wajah terlihat jelas di kamera.</p>", unsafe_allow_html=True)
    else:
        st.markdown("<p style='text-align: center; color:#069fff;'>ⓘ Upload foto wajah.</p>", unsafe_allow_html=True)

    st.markdown("")

    col = st.columns(1, gap="small")
    with col[0]:
        scan_pressed = st.button("SCAN", use_container_width=True)

    # Scan Logic
    if scan_pressed:
        if st.session_state.captured_image is None:
            if st.session_state.input_mode == 'camera':
                st.warning("Silahkan ambil gambar dari kamera terlebih dahulu.")
            else:
                st.warning("Silahkan upload foto wajah terlebih dahulu.")
        elif class_names is None:
            st.error("Model error.")
        else:
            with st.spinner("Menganalisis..."):
                time.sleep(0.5)
                try:
                    # Deteksi & Crop
                    face_tensor = mtcnn(st.session_state.captured_image)
                    
                    if face_tensor is not None:
                        face_input = face_tensor.to(DEVICE).unsqueeze(0)
                        with torch.no_grad():
                            logits = model(face_input)
                            probs = torch.nn.functional.softmax(logits, dim=1)
                            max_prob, idx = torch.max(probs, 1)
                        
                        st.session_state.scan_result = {
                            "name": class_names[idx.item()],
                            "conf": max_prob.item() * 100
                        }
                    else:
                        st.session_state.scan_result = "No Face"
                except Exception as e:
                    st.error(f"Error: {e}")
            
with col_left:
    
    # Camera Mode
    if st.session_state.input_mode == 'camera':
        cam_image = st.camera_input("Bidik Wajah", label_visibility="collapsed")
        
        if cam_image:
            img = Image.open(cam_image).convert('RGB')
            st.session_state.captured_image = img
    
    # Upload Mode
    else:
        uploaded_file = st.file_uploader("Pilih Foto Wajah", type=['jpg', 'png', 'jpeg'])
        
        if uploaded_file is not None:
            img = Image.open(uploaded_file).convert('RGB')
            st.session_state.captured_image = img
        
    # Preview Box
        if st.session_state.captured_image:
            st.image(st.session_state.captured_image, caption="Preview Foto", use_container_width=True)
        else:
            st.markdown("""
            <div class="preview-box">
                <div style="text-align:center;">
                    <img src="https://cdn-icons-png.flaticon.com/512/3342/3342137.png" alt="Upload" width="100" style="margin-bottom: 15px;">
                    <p>Preview gambar akan muncul di sini</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    # --- RESULT CARD ---
    if st.session_state.scan_result:
        res = st.session_state.scan_result
        if res == "No Face":
            st.error("Wajah tidak terdeteksi")
        else:
            name = res['name']
            conf = res['conf']
            
            # Logic Warna
            if conf > 70:
                border_color = "#4caf50" # Hijau
                status = "Terverifikasi"
            elif conf > 40:
                border_color = "#ffd700" # Kuning
                status = "Perlu Verifikasi"
            else:
                border_color = "#f44336" # Merah
                status = "Perlu Verifikasi Lebih Lanjut"

            st.markdown(f"""
            <div style="background-color: #222; padding: 15px; border-radius: 10px; border-top: 5px solid {border_color}; margin-top: 15px;">
                <h3 style="margin:5px 0; color:white;">{name}</h3>
                <h4 style="margin:0; color:{border_color}"><b>Validity: {conf:.2f}%</b></h4>
                <p style="margin:0; color:white">{status}</p>
            </div>
            """, unsafe_allow_html=True)
            
            if conf > 70: st.balloons()