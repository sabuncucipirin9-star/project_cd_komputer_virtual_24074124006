# Panduan Gesture CNN (Tahap 1-3 UAS)

Dokumen ini menjelaskan urutan kerja untuk bagian Computer Vision pipeline: 
**Image Enhancement -> Edge Detection -> Deep Learning**, yang sudah diintegrasikan ke project virtual keyboard ini.

## 1. Kumpulkan dataset gesture

```
python collect_gesture_data.py
```

- Tekan `1` / `2` / `3` untuk pilih kelas aktif (`fist` / `open` / `pinch`).
- Posisikan tangan di depan kamera sampai muncul kotak di sekitar tangan.
- Tekan `r` untuk mulai/berhenti merekam otomatis kelas yang aktif.
- **Selagi merekam, GERAKKAN tangan** -- ubah jarak ke kamera, sudut,
  posisi di frame, sedikit rotasi. Jangan diam di posisi yang sama terus,
  karena CNN bisa "menghafal" posisi itu saja (overfit) bukan belajar
  membedakan gesture-nya.
- Target: **minimal 150-300 gambar per kelas** (semakin banyak & variatif,
  semakin bagus). Skrip menampilkan jumlah gambar per kelas secara live.
- Ulangi untuk ketiga kelas. Tekan `q` untuk keluar kapan saja (progress
  tersimpan otomatis, bisa dilanjut kapan saja dengan menjalankan ulang
  skrip ini -- hitungan gambar akan lanjut dari yang sudah ada).

**Tips supaya model lebih robust:**
- Variasikan pencahayaan kalau bisa (dekat jendela, lampu kamar, dll).
- Coba dengan tangan kiri & kanan.
- Untuk kelas "pinch", variasikan jari mana yang dipakai pinch (kadang
  cuma telunjuk+jempol, dataset boleh fokus situasi yang sama dengan
  yang dipakai aplikasi sebenarnya).

---

## 2. Latih model CNN

```
python train_gesture_cnn.py
```

Proses ini akan:
1. Memuat semua gambar dari `gesture_dataset/`
2. Menerapkan preprocessing yang SAMA dengan yang dipakai aplikasi nanti
   (histogram equalization + Canny edge detection -- lihat `preprocessing.py`)
3. Split data jadi train/val/test (70/15/15, stratified)
4. Augmentasi flip horizontal pada data training
5. Melatih CNN kecil (dari awal, bukan transfer learning -- jadi tidak
   perlu download bobot apapun dari internet)
6. Mengevaluasi di test set dan menyimpan:
   - `models/gesture_cnn.h5` -- model terlatih
   - `models/class_names.json` -- mapping label
   - `models/training_history.png` -- grafik akurasi & loss (cek overfitting di sini)
   - `models/confusion_matrix.png` -- confusion matrix di test set
   - `models/classification_report.txt` -- precision/recall/F1 per kelas

**Cara cek hasilnya bagus atau tidak:**
- Buka `models/training_history.png` -- kalau garis "val" jauh di bawah
  garis "train" dan terus melebar, itu tanda overfitting. Solusinya:
  tambah data, atau kurangi epoch, atau tambah augmentasi.
- Target akurasi test set yang wajar untuk tugas ini: **>80%** sudah
  cukup baik untuk dataset self-collect skala kecil. Kalau di bawah 70%,
  coba tambah jumlah & variasi data dulu sebelum coba arsitektur lain.

Bisa dijalankan ulang berkali-kali (misal setelah menambah data lagi di
langkah 1) -- model lama akan ditimpa dengan yang baru.

---

## 3. Jalankan aplikasi

```
python main.py
```

- Begitu `models/gesture_cnn.h5` terdeteksi ada, aplikasi **otomatis**
  pakai CNN untuk mendeteksi gesture "pinch" (bukan lagi threshold jarak
  manual). Lihat indikator "Mode: CNN Gesture" di pojok kiri atas.
- Kalau model belum ada / gagal dimuat, aplikasi otomatis fallback ke
  deteksi jarak seperti sebelumnya ("Mode: Fallback (jarak pinch)") --
  jadi project tetap bisa dipakai/didemokan walau training belum selesai.
- Tekan `v` untuk membuka/menutup jendela **Pipeline Visualization**:
  menampilkan Original -> Enhancement -> Edge Detection -> Prediksi CNN
  secara live.
