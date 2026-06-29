# Keyboard Virtual Berbasis Gestur Tangan (Computer Vision + CNN)

Keyboard virtual yang dikontrol pakai gestur tangan lewat webcam biasa —
nggak perlu sentuh apa-apa. Sistem ini mengimplementasikan pipeline
Computer Vision lengkap: **Image Enhancement → Edge Detection → Deep
Learning (CNN) → Aplikasi Interaktif**, dibuat untuk tugas UAS mata
kuliah Pengolahan Citra Digital.

> Laporan lengkap (metodologi, hasil, evaluasi model) ada di file
> `Laporan_UAS.docx` pada repo ini.

## Demo

Tekan `v` saat aplikasi berjalan untuk melihat jendela *Pipeline
Visualization* yang menampilkan seluruh tahapan secara real-time:

```
Citra Asli (+ landmark) -> Histogram Equalization -> Canny Edge Detection -> Prediksi CNN
```

## Fitur

- Deteksi tangan real-time (mendukung 2 tangan sekaligus) via MediaPipe Hands
- Pipeline pengolahan citra: histogram equalization (enhancement) + Canny (edge detection)
- Klasifikasi gestur (`fist` / `open` / `pinch`) pakai CNN yang dilatih sendiri dari awal — akurasi 99% pada data uji
- Smoothing temporal + hold-to-click untuk mengurangi salah deteksi
- Keyboard virtual lengkap: huruf, angka, SHIFT (huruf besar & simbol), SPACE, BACKSPACE, ENTER
- Mengetik langsung ke aplikasi lain (Notepad, browser, dst) lewat simulasi keystroke (`pynput`)
- Kalibrasi otomatis sensitivitas pinch (mode fallback)
- Font custom (opsional, JetBrains Mono) lewat Pillow
- Fallback otomatis ke deteksi berbasis jarak kalau model CNN belum/tidak tersedia (aplikasi tetap bisa jalan)

## Instalasi

Dibutuhkan Python 3.10–3.11 dan webcam.

```bash
git clone <URL_REPO_INI>
cd project_cd
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

> **Penting:** `requirements.txt` sudah mem-pin `numpy<2` karena versi
> TensorFlow/MediaPipe yang umum dipakai belum kompatibel dengan NumPy 2.x.

## Cara Pakai

Jalankan dalam urutan ini kalau mau training model dari awal:

### 1. Kumpulkan dataset gestur (opsional jika sudah ada model terlatih)

```bash
python collect_gesture_data.py
```

Tekan `1`/`2`/`3` untuk pilih kelas (`fist`/`open`/`pinch`), `r` untuk
mulai/stop rekam otomatis, `q` untuk keluar. Detail lengkap ada di
`PANDUAN_GESTURE_CNN.md`.

### 2. Latih model CNN

```bash
python train_gesture_cnn.py
```

Menghasilkan `models/gesture_cnn.h5` beserta laporan evaluasi
(`classification_report.txt`, `confusion_matrix.png`, `training_history.png`).

### 3. Jalankan aplikasi

```bash
python main.py
```

| Tombol | Fungsi |
|---|---|
| Pinch (jempol+telunjuk) di atas tombol | Klik tombol keyboard |
| `t` | Toggle kirim keystroke ke OS on/off |
| `c` | Bersihkan panel teks |
| `k` | Kalibrasi ulang sensitivitas pinch (mode fallback) |
| `v` | Tampilkan/sembunyikan jendela Pipeline Visualization |
| `q` | Keluar |

## Dataset

Dataset gestur (1.145 citra, 3 kelas: `fist`/`open`/`pinch`) tidak
disertakan langsung di repo ini (ukuran/jumlah file). Dataset lengkap
bisa diakses di:

[https://drive.google.com/drive/folders/16TWhrMEoBnBhEsH3k93TNW4Qytip6ItK?usp=sharing]

## Hasil Evaluasi Model

| Kelas | Precision | Recall | F1-Score |
|---|---|---|---|
| Fist | 1.00 | 0.98 | 0.99 |
| Open | 0.98 | 0.98 | 0.98 |
| Pinch | 0.98 | 1.00 | 0.99 |

**Akurasi keseluruhan (data uji): 99%** (172 sampel uji)

Catatan: Angka 99% tersebut adalah akurasi pada data uji (test set)
saat training, bukan hasil pengujian langsung di kondisi pakai
sebenarnya. Berdasarkan pengujian langsung menggunakan aplikasi,
akurasi deteksi gestur — terutama pinch saat tangan menunjuk ke tombol
keyboard — masih belum cukup konsisten dan belum sepenuhnya bisa
diandalkan untuk pemakaian sehari-hari. Kemungkinan penyebabnya adalah
dataset latih belum mencakup variasi pose, jarak, dan sudut tangan
yang representatif untuk kondisi penggunaan sebenarnya.

## Struktur Project

```
project_cd/
├── main.py                   # Aplikasi utama (jalankan ini)
├── config.py                 # Semua konfigurasi (layout, warna, threshold, dll)
├── hand_tracker.py           # Wrapper MediaPipe Hands
├── keyboard_ui.py            # Render keyboard virtual
├── desktop_typing.py         # Kirim keystroke ke OS (pynput)
├── sound_feedback.py         # Suara klik
├── text_renderer.py          # Render teks (mendukung font custom)
├── preprocessing.py          # Enhancement + edge detection (dipakai training & inference)
├── gesture_classifier.py     # Wrapper inference model CNN
├── collect_gesture_data.py   # Tool kumpulkan dataset gestur
├── train_gesture_cnn.py      # Script training CNN
├── requirements.txt
├── PANDUAN_GESTURE_CNN.md    # Panduan detail workflow gesture CNN
├── models/                   # Model terlatih + hasil evaluasi
├── gesture_dataset/          # Dataset (lihat tautan Drive di atas)
└── fonts/                    # Font custom opsional
```
