import time
import cv2
import numpy as np
import streamlit as st
import mediapipe as mp
import streamlit.components.v1 as components
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tensorflow.keras.models import load_model
from PIL import Image

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Deteksi Kantuk Pengemudi",
    page_icon="🚗",
    layout="wide"
)

# Indeks landmark mata MediaPipe
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

# Cache model agar tidak dimuat ulang setiap kali frame berubah
@st.cache_resource
def load_models():
    cnn_model = load_model("model_kantuk_cnn.h5")
    base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    return cnn_model, detector

def play_alarm():
    components.html(
        """
        <script>
            var audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            var osc = audioCtx.createOscillator();
            var gain = audioCtx.createGain();
            osc.type = 'sawtooth';
            osc.frequency.value = 880; // Frekuensi nada alarm (Hz)
            gain.gain.setValueAtTime(0.3, audioCtx.currentTime);
            osc.connect(gain);
            gain.connect(audioCtx.destination);
            osc.start();
            osc.stop(audioCtx.currentTime + 0.35);
        </script>
        """,
        height=0,
    )

def calculate_ear(landmarks, eye_indices, img_w, img_h):
    pts = [(landmarks[i].x * img_w, landmarks[i].y * img_h) for i in eye_indices]
    p1, p2, p3, p4, p5, p6 = [np.array(pt) for pt in pts]
    v1 = np.linalg.norm(p2 - p6)
    v2 = np.linalg.norm(p3 - p5)
    h = np.linalg.norm(p1 - p4)
    return (v1 + v2) / (2.0 * h) if h != 0 else 0.0

def crop_face(frame_gray, landmarks, img_w, img_h):
    xs = [int(lm.x * img_w) for lm in landmarks]
    ys = [int(lm.y * img_h) for lm in landmarks]
    pad = 20
    x_min, x_max = max(0, min(xs) - pad), min(img_w, max(xs) + pad)
    y_min, y_max = max(0, min(ys) - pad), min(img_h, max(ys) + pad)
    face_roi = frame_gray[y_min:y_max, x_min:x_max]
    if face_roi.size == 0:
        return None, None
    face_resized = cv2.resize(face_roi, (128, 128))
    face_norm = face_resized.astype("float32") / 255.0
    return np.expand_dims(face_norm, axis=(0, -1)), (x_min, y_min, x_max, y_max)

def process_frame(frame_bgr, cnn_model, detector, ear_threshold):
    h, w, _ = frame_bgr.shape
    rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    gray_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect(mp_image)

    status = "Wajah Tidak Terdeteksi"
    ear_val = 0.0
    conf_val = 0.0
    is_drowsy = False

    if detection_result.face_landmarks:
        landmarks = detection_result.face_landmarks[0]
        face_input, face_box = crop_face(gray_frame, landmarks, w, h)

        left_ear = calculate_ear(landmarks, LEFT_EYE_IDX, w, h)
        right_ear = calculate_ear(landmarks, RIGHT_EYE_IDX, w, h)
        ear_val = (left_ear + right_ear) / 2.0

        if face_input is not None:
            # Mapping kelas: {'Drowsy': 0, 'Non Drowsy': 1}
            pred = cnn_model.predict(face_input, verbose=0)[0][0]
            cnn_drowsy = pred < 0.5
            conf_val = (1 - pred) * 100 if cnn_drowsy else pred * 100

            ear_drowsy = ear_val < ear_threshold
            is_drowsy = cnn_drowsy or ear_drowsy

            box_color = (0, 0, 255) if is_drowsy else (0, 255, 0)
            x1, y1, x2, y2 = face_box
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), box_color, 2)

            for idx in LEFT_EYE_IDX + RIGHT_EYE_IDX:
                ex, ey = int(landmarks[idx].x * w), int(landmarks[idx].y * h)
                cv2.circle(frame_bgr, (ex, ey), 2, (0, 255, 255), -1)

            status = "MENGANTUK" if is_drowsy else "NORMAL"
            label_text = f"{status} ({conf_val:.1f}%) | EAR: {ear_val:.2f}"
            cv2.putText(frame_bgr, label_text, (x1, max(30, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

    return frame_bgr, status, ear_val, conf_val, is_drowsy

# --- Antarmuka Utama Streamlit ---
st.title("🚗 Sistem Deteksi Kantuk Pengemudi Real-Time")
st.markdown("Menggunakan metode **Hybrid MediaPipe Face Landmarker (EAR) + CNN**.")

# Sidebar pengaturan
st.sidebar.header("⚙️ Pengaturan Sistem")
mode = st.sidebar.radio("Pilih Mode Input:", ["Kamera Real-Time (Webcam)", "Unggah Gambar"])
ear_threshold = st.sidebar.slider("Ambang Batas EAR (Mata Menyipit)", 0.15, 0.30, 0.22, 0.01)
alarm_limit = st.sidebar.slider("Jumlah Frame Berturut-turut untuk Alarm", 3, 20, 6, 1)

# Muat model
with st.spinner("Memuat model CNN & MediaPipe..."):
    cnn_model, detector = load_models()

# Mode 1: Kamera Real-Time
if mode == "Kamera Real-Time (Webcam)":
    col_cam, col_info = st.columns([2, 1])
    with col_cam:
        run_cam = st.checkbox("▶️ Aktifkan Kamera")
        frame_placeholder = st.empty()
    with col_info:
        st.subheader("Panel Status")
        status_box = st.empty()
        metric_fps = st.empty()
        metric_ear = st.empty()
        metric_conf = st.empty()
        alert_box = st.empty()

    if run_cam:
        cap = cv2.VideoCapture(0)
        drowsy_counter = 0
        prev_time = time.time()

        while run_cam and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.error("Gagal mengakses kamera. Pastikan webcam terhubung dan tidak dipakai aplikasi lain.")
                break

            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            prev_time = curr_time

            processed_frame, status, ear_val, conf_val, is_drowsy = process_frame(
                frame, cnn_model, detector, ear_threshold
            )

            # Tampilkan FPS pada video
            cv2.putText(processed_frame, f"FPS: {fps:.1f}", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

            # Update metrik panel kanan
            metric_fps.metric("Kecepatan Inferensi", f"{fps:.1f} FPS")
            metric_ear.metric("Eye Aspect Ratio (EAR)", f"{ear_val:.2f}")
            metric_conf.metric("Confidence Score (CNN)", f"{conf_val:.1f}%")

            if is_drowsy:
                drowsy_counter += 1
                status_box.error(f"Status: **{status}** ({drowsy_counter}/{alarm_limit})")
                if drowsy_counter >= alarm_limit:
                    alert_box.error("🚨 **PERINGATAN: PENGEMUDI TERDETEKSI MENGANTUK!**")
                    play_alarm()
            elif status == "NORMAL":
                drowsy_counter = 0
                status_box.success(f"Status: **{status}**")
                alert_box.empty()
            else:
                drowsy_counter = 0
                status_box.warning(f"Status: **{status}**")
                alert_box.empty()

        cap.release()
    else:
        st.info("Centang **Aktifkan Kamera** di atas untuk mulai mendeteksi.")

# Mode 2: Unggah Gambar
else:
    uploaded_file = st.file_uploader("Unggah foto wajah pengemudi (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        frame_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        processed_frame, status, ear_val, conf_val, is_drowsy = process_frame(
            frame_bgr, cnn_model, detector, ear_threshold
        )
        result_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(result_rgb, caption="Hasil Deteksi", use_container_width=True)
        with col2:
            st.subheader("Hasil Analisis")
            if is_drowsy:
                st.error(f"Status: **{status}**")
            elif status == "NORMAL":
                st.success(f"Status: **{status}**")
            else:
                st.warning(f"Status: **{status}**")
            st.metric("Eye Aspect Ratio (EAR)", f"{ear_val:.2f}")
            st.metric("Confidence Score (CNN)", f"{conf_val:.1f}%")