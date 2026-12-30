import time
from collections import deque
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
    cnn_model = load_model("model_kantuk_cnn.h5", compile=False)
    base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    return cnn_model, detector

def play_alarm(placeholder):
    with placeholder:
        components.html(
            f"""
            <script>
                (function() {{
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
                    osc.onended = function() {{ audioCtx.close(); }};
                }})();
                // token: {time.time()}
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

def get_eye_blink_scores(detection_result):
    if not getattr(detection_result, "face_blendshapes", None):
        return None, None
    blendshapes = detection_result.face_blendshapes[0]
    scores = {bs.category_name: bs.score for bs in blendshapes}
    left_blink = scores.get("eyeBlinkLeft")
    right_blink = scores.get("eyeBlinkRight")
    return left_blink, right_blink

def crop_face(frame_gray, landmarks, img_w, img_h):
    xs = [lm.x * img_w for lm in landmarks]
    ys = [lm.y * img_h for lm in landmarks]
    x_min_raw, x_max_raw = min(xs), max(xs)
    y_min_raw, y_max_raw = min(ys), max(ys)

    # Buat crop persegi dengan padding proporsional agar rasio aspek mata tidak terdistorsi
    box_w = x_max_raw - x_min_raw
    box_h = y_max_raw - y_min_raw
    side = int(max(box_w, box_h) * 1.25)
    if side <= 0:
        return None, None

    cx = int((x_min_raw + x_max_raw) / 2.0)
    cy = int((y_min_raw + y_max_raw) / 2.0)
    half = side // 2

    x1, y1 = cx - half, cy - half
    x2, y2 = x1 + side, y1 + side

    # Padding jika kotak melewati tepi frame
    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - img_w)
    pad_bottom = max(0, y2 - img_h)

    crop_x1, crop_y1 = max(0, x1), max(0, y1)
    crop_x2, crop_y2 = min(img_w, x2), min(img_h, y2)

    face_roi = frame_gray[crop_y1:crop_y2, crop_x1:crop_x2]
    if face_roi.size == 0:
        return None, None

    if pad_left or pad_top or pad_right or pad_bottom:
        face_roi = cv2.copyMakeBorder(
            face_roi, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE
        )

    face_resized = cv2.resize(face_roi, (128, 128), interpolation=cv2.INTER_AREA)
    face_norm = face_resized.astype("float32") / 255.0
    return np.expand_dims(face_norm, axis=(0, -1)), (crop_x1, crop_y1, crop_x2, crop_y2)

def evaluate_drowsiness(ear_val, cnn_drowsy_prob, blink_left, blink_right,
                        ear_threshold, cnn_threshold, decision_mode):
    ear_drowsy = ear_val < ear_threshold
    cnn_drowsy = cnn_drowsy_prob >= cnn_threshold

    has_blink = blink_left is not None and blink_right is not None
    min_blink = min(blink_left, blink_right) if has_blink else None

    # Guard anti-false-positive: jika kedua mata masih terbuka lebar menurut MediaPipe blendshape
    eyes_clearly_open = has_blink and (min_blink < 0.30)
    # Kondisi mata benar-benar terpejam rapat (menjaga deteksi saat CNN ragu/meleset)
    severe_ear_threshold = max(0.10, ear_threshold - 0.04)
    eyes_strongly_closed = (ear_val < severe_ear_threshold) and (not has_blink or min_blink >= 0.45)

    if decision_mode == "Hybrid Cerdas (Rekomendasi)":
        if eyes_strongly_closed:
            return True, "Mata terpejam rapat"
        if ear_drowsy and cnn_drowsy:
            if eyes_clearly_open:
                return False, "Mata masih terbuka (dicegah filter kedip)"
            return True, "EAR + CNN sepakat"
        if cnn_drowsy:
            return False, "Hanya CNN (mata masih terbuka)"
        if ear_drowsy:
            return False, "Hanya EAR rendah (belum terkonfirmasi)"
        return False, "Mata terbuka normal"

    if decision_mode == "AND Ketat (EAR & CNN)":
        if ear_drowsy and cnn_drowsy:
            return True, "EAR + CNN sepakat"
        if cnn_drowsy:
            return False, "Hanya CNN (menunggu EAR)"
        if ear_drowsy:
            return False, "Hanya EAR (menunggu CNN)"
        return False, "Mata terbuka normal"

    if decision_mode == "Hanya EAR + Blink":
        if eyes_strongly_closed or (ear_drowsy and (not has_blink or min_blink >= 0.40)):
            return True, "Mata tertutup (EAR + Blink)"
        if ear_drowsy and has_blink:
            return False, "EAR rendah tapi mata masih terbuka"
        return False, "Mata terbuka normal"

    # Mode lama: OR (Sensitif)
    if ear_drowsy and cnn_drowsy:
        return True, "EAR + CNN sepakat"
    if cnn_drowsy:
        return True, "Hanya CNN (mode OR)"
    if ear_drowsy:
        return True, "Hanya EAR (mode OR)"
    return False, "Mata terbuka normal"

def process_frame(frame_bgr, cnn_model, detector, ear_threshold, cnn_threshold,
                  decision_mode, smoothers=None):
    h, w, _ = frame_bgr.shape
    rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    gray_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect(mp_image)

    result = {
        "status": "Wajah Tidak Terdeteksi",
        "reason": "Arahkan wajah ke kamera",
        "ear_val": 0.0,
        "blink_val": None,
        "cnn_drowsy_prob": 0.0,
        "cnn_label": "-",
        "is_drowsy": False,
    }

    if detection_result.face_landmarks:
        landmarks = detection_result.face_landmarks[0]
        face_input, face_box = crop_face(gray_frame, landmarks, w, h)

        left_ear = calculate_ear(landmarks, LEFT_EYE_IDX, w, h)
        right_ear = calculate_ear(landmarks, RIGHT_EYE_IDX, w, h)
        raw_ear = (left_ear + right_ear) / 2.0

        blink_left, blink_right = get_eye_blink_scores(detection_result)

        if face_input is not None:
            # Mapping kelas: {'Drowsy': 0, 'Non Drowsy': 1}
            pred_non_drowsy = float(cnn_model.predict(face_input, verbose=0)[0][0])
            raw_cnn_drowsy_prob = 1.0 - pred_non_drowsy

            # Smoothing singkat khusus mode kamera agar nilai tidak melompat karena 1 frame blur
            if smoothers is not None:
                smoothers["ear"].append(raw_ear)
                smoothers["cnn"].append(raw_cnn_drowsy_prob)
                ear_val = float(np.mean(smoothers["ear"]))
                cnn_drowsy_prob = float(np.mean(smoothers["cnn"]))
                if blink_left is not None and blink_right is not None:
                    smoothers["blink_l"].append(blink_left)
                    smoothers["blink_r"].append(blink_right)
                    blink_left = float(np.mean(smoothers["blink_l"]))
                    blink_right = float(np.mean(smoothers["blink_r"]))
            else:
                ear_val = raw_ear
                cnn_drowsy_prob = raw_cnn_drowsy_prob

            is_drowsy, reason = evaluate_drowsiness(
                ear_val, cnn_drowsy_prob, blink_left, blink_right,
                ear_threshold, cnn_threshold, decision_mode
            )
            cnn_label = "Drowsy" if cnn_drowsy_prob >= cnn_threshold else "Non Drowsy"
            blink_val = (blink_left + blink_right) / 2.0 if (
                blink_left is not None and blink_right is not None
            ) else None

            box_color = (0, 0, 255) if is_drowsy else (0, 255, 0)
            x1, y1, x2, y2 = face_box
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), box_color, 2)

            for idx in LEFT_EYE_IDX + RIGHT_EYE_IDX:
                ex, ey = int(landmarks[idx].x * w), int(landmarks[idx].y * h)
                cv2.circle(frame_bgr, (ex, ey), 2, (0, 255, 255), -1)

            status = "MENGANTUK" if is_drowsy else "NORMAL"
            blink_text = f" | Blink: {blink_val * 100:.0f}%" if blink_val is not None else ""
            label_text = f"{status} | EAR: {ear_val:.2f} | CNN-D: {cnn_drowsy_prob * 100:.0f}%{blink_text}"
            cv2.putText(frame_bgr, label_text, (x1, max(30, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, box_color, 2)

            result = {
                "status": status,
                "reason": reason,
                "ear_val": ear_val,
                "blink_val": blink_val,
                "cnn_drowsy_prob": cnn_drowsy_prob,
                "cnn_label": cnn_label,
                "is_drowsy": is_drowsy,
            }
    elif smoothers is not None:
        for buf in smoothers.values():
            buf.clear()

    return frame_bgr, result

# --- Antarmuka Utama Streamlit ---
st.title("🚗 Sistem Deteksi Kantuk Pengemudi Real-Time")
st.markdown("Menggunakan metode **Hybrid MediaPipe Face Landmarker (EAR + Blink Blendshape) + CNN**.")

# Sidebar pengaturan
st.sidebar.header("⚙️ Pengaturan Sistem")
mode = st.sidebar.radio("Pilih Mode Input:", ["Kamera Real-Time (Webcam)", "Unggah Gambar"])
decision_mode = st.sidebar.selectbox(
    "Logika Keputusan Hybrid:",
    [
        "Hybrid Cerdas (Rekomendasi)",
        "AND Ketat (EAR & CNN)",
        "Hanya EAR + Blink",
        "OR Sensitif (Lama)",
    ],
    help="Mode lama (OR) sering memicu false positive saat mata sebenarnya terbuka. "
         "Hybrid Cerdas memvalidasi prediksi CNN dengan EAR dan skor kedip mata MediaPipe."
)
ear_threshold = st.sidebar.slider("Ambang Batas EAR (Mata Menyipit)", 0.10, 0.35, 0.20, 0.01)
cnn_threshold = st.sidebar.slider("Ambang Batas Prob. Kantuk CNN (%)", 50, 95, 65, 5) / 100.0
alarm_limit = st.sidebar.slider("Jumlah Frame Berturut-turut untuk Alarm", 3, 30, 10, 1)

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
        reason_box = st.empty()
        metric_fps = st.empty()
        metric_ear = st.empty()
        metric_blink = st.empty()
        metric_cnn = st.empty()
        alert_box = st.empty()
        alarm_placeholder = st.empty()

    if run_cam:
        cap = cv2.VideoCapture(0)
        drowsy_counter = 0
        last_alarm_time = 0.0
        alarm_cooldown = 1.5
        prev_time = time.time()
        smoothers = {
            "ear": deque(maxlen=3),
            "cnn": deque(maxlen=3),
            "blink_l": deque(maxlen=3),
            "blink_r": deque(maxlen=3),
        }

        try:
            while run_cam and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.error("Gagal mengakses kamera. Pastikan webcam terhubung dan tidak dipakai aplikasi lain.")
                    break

                curr_time = time.time()
                fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
                prev_time = curr_time

                processed_frame, res = process_frame(
                    frame, cnn_model, detector, ear_threshold, cnn_threshold, decision_mode, smoothers
                )

                # Tampilkan FPS pada video
                cv2.putText(processed_frame, f"FPS: {fps:.1f}", (15, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

                # Update metrik panel kanan
                metric_fps.metric("Kecepatan Inferensi", f"{fps:.1f} FPS")
                metric_ear.metric("Eye Aspect Ratio (EAR)", f"{res['ear_val']:.2f}")
                blink_display = f"{res['blink_val'] * 100:.0f}%" if res["blink_val"] is not None else "-"
                metric_blink.metric("Skor Kedip Mata (MediaPipe)", blink_display)
                metric_cnn.metric(
                    f"Prob. Kantuk CNN ({res['cnn_label']})",
                    f"{res['cnn_drowsy_prob'] * 100:.1f}%"
                )
                reason_box.caption(f"Detail: {res['reason']}")

                if res["is_drowsy"]:
                    drowsy_counter += 1
                    status_box.error(f"Status: **{res['status']}** ({drowsy_counter}/{alarm_limit})")
                    if drowsy_counter >= alarm_limit:
                        alert_box.error("🚨 **PERINGATAN: PENGEMUDI TERDETEKSI MENGANTUK!**")
                        if curr_time - last_alarm_time >= alarm_cooldown:
                            play_alarm(alarm_placeholder)
                            last_alarm_time = curr_time
                elif res["status"] == "NORMAL":
                    drowsy_counter = 0
                    status_box.success(f"Status: **{res['status']}**")
                    alert_box.empty()
                    alarm_placeholder.empty()
                else:
                    drowsy_counter = 0
                    status_box.warning(f"Status: **{res['status']}**")
                    alert_box.empty()
                    alarm_placeholder.empty()
        finally:
            cap.release()
    else:
        st.info("Centang **Aktifkan Kamera** di atas untuk mulai mendeteksi.")

# Mode 2: Unggah Gambar
else:
    uploaded_file = st.file_uploader("Unggah foto wajah pengemudi (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        frame_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        processed_frame, res = process_frame(
            frame_bgr, cnn_model, detector, ear_threshold, cnn_threshold, decision_mode
        )
        result_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(result_rgb, caption="Hasil Deteksi", use_container_width=True)
        with col2:
            st.subheader("Hasil Analisis")
            if res["is_drowsy"]:
                st.error(f"Status: **{res['status']}**")
            elif res["status"] == "NORMAL":
                st.success(f"Status: **{res['status']}**")
            else:
                st.warning(f"Status: **{res['status']}**")
            st.caption(f"Detail: {res['reason']}")
            st.metric("Eye Aspect Ratio (EAR)", f"{res['ear_val']:.2f}")
            blink_display = f"{res['blink_val'] * 100:.0f}%" if res["blink_val"] is not None else "-"
            st.metric("Skor Kedip Mata (MediaPipe)", blink_display)
            st.metric(
                f"Prob. Kantuk CNN ({res['cnn_label']})",
                f"{res['cnn_drowsy_prob'] * 100:.1f}%"
            )