\# Sistem Deteksi Kantuk Pengemudi Secara Real-Time



Proyek ini dikembangkan untuk memenuhi Ujian Akhir Semester (UAS) Mata Kuliah \*\*Kecerdasan Buatan (Kelas I236A)\*\*, Program Studi Teknik Informatika, Universitas Pelita Bangsa (Semester Ganjil TA 2026/2027)\[cite: 1].



Aplikasi ini mendeteksi kondisi kantuk pengemudi secara \*real-time\* menggunakan pendekatan \*\*Hybrid Computer Vision\*\*, yaitu menggabungkan \*\*MediaPipe Face Landmarker\*\* (untuk menghitung \*Eye Aspect Ratio\* / EAR) dan \*\*Convolutional Neural Network (CNN)\*\* untuk klasifikasi kondisi wajah (\*Drowsy\* vs \*Non Drowsy\*).



\---



\## Anggota Kelompok

\*\*Kelompok 5\*\*

1\. LOUIS PANDAME SIREGAR - 312310679

2\. NOVI SALSYA ELINA - 312310326

3\. LUTHVI HAKIM - 312310057

4\. AHMAD DHANI - 312310750

5\. EDIN SARIPUDIN - 312310556



\---



\## Fitur Utama

\* \*\*Mode Kamera Real-Time (Webcam):\*\* Deteksi langsung kondisi mata dan wajah pengemudi dengan indikator \*bounding box\*, titik \*landmark\* mata, nilai \*\*EAR\*\*, \*\*Confidence Score (%)\*\*, dan \*\*FPS (Frames Per Second)\*\*.

\* \*\*Mode Unggah Gambar:\*\* Memungkinkan pengujian klasifikasi menggunakan file foto wajah (`.jpg`, `.jpeg`, `.png`).

\* \*\*Peringatan Suara (Alarm):\*\* Mengaktifkan alarm peringatan otomatis menggunakan Web Audio API apabila mata terdeteksi tertutup/mengantuk melebihi ambang batas \*frame\* berturut-turut.

\* \*\*Pengaturan Dinamis:\*\* \*Slider\* pada \*sidebar\* untuk menyesuaikan nilai ambang batas \*Eye Aspect Ratio\* (EAR) dan batas \*frame\* pemicu alarm.



\---



\## Struktur Repositori

```text

deteksi\_kantuk\_uas/

├── app.py                   # Kode utama aplikasi web Streamlit

├── model\_kantuk\_cnn.h5      # Bobot model CNN terbaik hasil pelatihan

├── face\_landmarker.task     # Model MediaPipe Face Landmarker

├── requirements.txt         # Daftar pustaka/library Python

├── Tugas\_Kecerdasan\_Buatan.ipynb  # Notebook pelatihan \& evaluasi model

└── README.md                # Dokumentasi proyek

