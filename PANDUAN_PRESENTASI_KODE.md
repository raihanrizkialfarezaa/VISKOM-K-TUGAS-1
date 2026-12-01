# Panduan Presentasi HP: Deteksi Objek Klasik BDD100K
**Notebook:** `VISKOM_K5_SelectiveSearch_HOG_SVM_BDD100K.ipynb` | **Kelompok 5 (VISKOM 23K)**  
*Disusun ringkas untuk dibaca cepat dari layar HP saat presentasi (`Bagian 0`–`Bagian 12`).*

---

## Navigasi Cepat (Tap di HP)
- [Kamus & Alur 4 Tahap](#kamus--alur-30-detik)
- [0. Peta CPU vs GPU (`Cell 0`)](#bagian-0-peta-konsep--cpu-vs-gpu-cell-0)
- [1. Paket & OpenCV (`Cell 1–2`)](#bagian-1-cek-alat--opencv-cell-12)
- [2. Aturan `CFG` & GPU (`Cell 3–4`)](#bagian-2-buku-aturan-cfg--cek-gpu-cell-34)
- [3. Unduh BDD100K (`Cell 5–6`)](#bagian-3-unduh-dataset-bdd100k-cell-56)
- [4. Bersih Data & Anti-Nyontek (`Cell 7–8`)](#bagian-4-bersih-data--anti-nyontek-cell-78)
- [5. Cek Isi Data / EDA (`Cell 9–10`)](#bagian-5-cek-isi-data--eda-cell-910)
- [6. Selective Search (`Cell 11–12`)](#bagian-6-selective-search-cell-1112)
- [7. Ekstraksi HOG (`Cell 13–14`)](#bagian-7-ekstraksi-fitur-hog-cell-1314)
- [8. Latih SVM + Hard Mining (`Cell 15–16`)](#bagian-8-latih-svm--hard-negative-mining-cell-1516)
- [9. NMS & Kunci Threshold (`Cell 17–18`)](#bagian-9-nms--kunci-threshold-val-cell-1718)
- [10. Ujian Akhir Test Set (`Cell 19–20`)](#bagian-10-ujian-akhir-test-set-cell-1920)
- [11. Analisis Siang/Malam (`Cell 21–22`)](#bagian-11-analisis-siangmalam--visual-error-cell-2122)
- [12. Kecepatan & Uji Anti-Bug (`Cell 23–24`)](#bagian-12-benchmark-kecepatan--uji-anti-bug-cell-2324)
- [5 Jawaban Cepat Penguji](#5-jawaban-cepat-pertanyaan-penguji)

---

## Kamus & Alur 30 Detik

**7 Istilah Wajib Tahu:**
1. **GT (*Ground Truth*):** Kotak kunci jawaban buatan manusia.
2. **Proposal:** Kotak tebakan awal lokasi benda.
3. **IoU:** Persentase tumpang-tindih dua kotak (`0` = pisah, `1` = persis sama).
4. **HOG:** Ubah potongan gambar jadi daftar angka pola garis tepi.
5. **Linear SVM:** "Juri" pembaca angka HOG untuk menebak jenis benda.
6. **NMS:** Perapi yang membuang kotak ganda di benda yang sama.
7. **Threshold (`T*`):** Batas minimal skor keyakinan (`+0,701`) agar tebakan ditampilkan.

**Cara Kerja Tim 4 Spesialis (6 Kelas + Background):**
1. **Selective Search:** Tandai maks. **`650`** kotak kandidat/foto.
2. **HOG:** Potong & seragamkan ke **`64×64`** px → **`1.764`** angka pola tepi.
3. **Linear SVM:** Nilai tiap kotak ke `6` kelas (`car`, `pedestrian`, `traffic sign`, `traffic light`, `truck`, `bus`) vs `background (0)`.
4. **NMS & Threshold:** Buang kotak bertumpuk, tampilkan yang skornya `>= +0,701`.

---

## Bagian 0: Peta Konsep & CPU vs GPU (`Cell 0`)
- **Inti:** Mengenali **6 objek jalan raya + 1 kelas `background`**. Tugas dibagi sesuai kekuatan perangkat:
  - **CPU:** Selective Search, potong kotak `64×64`, latih/skor `LinearSVC`, NMS, & hitung mAP.
  - **GPU (CUDA):** Khusus menghitung **HOG** secara paralel (otomatis pindah ke CPU jika tidak ada GPU).
> **Bicara:** *"Kami membangun detektor klasik 4 tahap di BDD100K, dengan GPU CUDA difokuskan khusus mempercepat perhitungan fitur HOG."*

---

## Bagian 1: Cek Alat & OpenCV (`Cell 1–2`)
- **Bedah Kode (`Cell 2`):**
  - `ensure_packages()` → Cek & instal paket inti (`numpy`, `pandas`, `matplotlib`, `seaborn`, `pillow`, `scikit-image`, `scikit-learn`, `joblib`, `kagglehub`).
  - Cek khusus **`opencv-contrib-python-headless`** lalu tes `createSelectiveSearchSegmentation()`, karena OpenCV standar tidak punya Selective Search.
- **Hasil:** Semua paket siap; **OpenCV `5.1.0` + Selective Search `OK`**.
> **Bicara:** *"Cell 2 memastikan semua pustaka siap, terutama OpenCV varian contrib untuk Selective Search."*

---

## Bagian 2: Buku Aturan (`CFG`) & Cek GPU (`Cell 3–4`)
- **Bedah Kode (`Cell 4`):**
  - `detect_environment()` → Deteksi Colab/Lokal & buat 5 folder hasil di `outputs/classic_hog_svm/` (`cache`, `models`, `figures`, `predictions`, `metrics`).
  - `class CFG` → Pusatkan semua aturan: profil **`standard`** (`350` train / `80` val / `160` test), ukuran kerja **`640×360`**, buang objek asli `< 16 px`, Selective Search di `480×270` (maks `650` kotak), HOG `64×64` (`1.764` angka), `POS_IOU=0,50`, `NEG_IOU=0,30`, `NMS_IOU=0,45`.
  - `set_seed(42)` → Kunci acakan agar hasil ulang selalu identik.
  - `probe_gpu_hog()` → Tes VRAM GPU dengan tensor mini; aman fallback ke CPU jika gagal.
```python
# Cell 4: Aturan inti CFG
CLASSES = ["car", "pedestrian", "traffic sign", "traffic light", "truck", "bus"]
IMG_W, IMG_H = 640, 360
SS_W, SS_H = 480, 270
HOG_PATCH_SIZE = 64
```
- **Hasil:** Lokal Windows | Profil **`standard` (`350/80/160`)** | GPU **GTX 1650 Max-Q (`4,0 GB VRAM`) aktif**.
> **Bicara:** *"Semua aturan dikunci di `CFG` dengan `seed=42` agar bisa diulang identik, dan GPU dicek otomatis dengan cadangan CPU."*

---

## Bagian 3: Unduh Dataset BDD100K (`Cell 5–6`)
- **Bedah Kode (`Cell 6`):**
  - `download_bdd100k()` → Unduh BDD100K lewat `kagglehub` (otomatis pakai cache jika sudah ada).
  - `find_bdd_paths()` → Cari folder foto `train` & `val` beserta file label JSON-nya *(folder `test` Kaggle dilewati karena tidak punya label publik)*.
- **Hasil:** `train_img` = **`1.160` foto** (`train_json` `1.451,2 MB`) | `val_img` = **`10.000` foto** (`val_json` `208,3 MB`).
> **Bicara:** *"Bagian 3 mengunduh BDD100K dan otomatis memetakan folder foto serta file label JSON train dan val."*

---

## Bagian 4: Bersih Data & Anti-Nyontek (`Cell 7–8`)
- **Bedah Kode (`Cell 8`):**
  - `load_records()` → Ubah `"person"` → `"pedestrian"`, rapikan koordinat terbalik/keluar foto, **buang objek `< 16 px`**, ubah skala ke `640×360`, dan pertahankan foto kosong + info waktu/cuaca.
  - `build_splits()` → Ambil **`350` train**, lalu dari `10.000` pool val ambil **`80` val** dan **`160` test** terpisah.
  - **Kunci Anti-Leakage:** 3 baris `assert` memastikan **0 foto kembar** antar split.
```python
# Cell 8: Cek anti-kebocoran data
assert tr_names.isdisjoint(va_names)
assert tr_names.isdisjoint(te_names)
assert va_names.isdisjoint(te_names)
```
- **Hasil:** Pool valid `1.154` train (`6.366` kotak mini dibuang) & `10.000` val/test (`59.504` kotak mini dibuang) → Split bersih **`350 / 80 / 160`**.
> **Bicara:** *"Kami membuang objek buram di bawah 16 piksel dan mengunci pemisahan 350 train, 80 val, 160 test dengan assert anti-kebocoran."*

---

## Bagian 5: Cek Isi Data / EDA (`Cell 9–10`)
- **Bedah Kode (`Cell 10`):**
  - `count_instances()` → Hitung jumlah objek per kelas di `train`, `val`, `test`.
  - `read_resized_rgb()` & `draw_boxes()` → Cek visual kotak GT di skala `640×360` → simpan **`eda_distributions.png`** & **`sample_ground_truth.png`**.
- **Temuan Kunci (Wajib Ingat!):**
  - **Ketimpangan Kelas `45,6×` (`train`):** `car = 2.736`, `traffic sign = 686`, `traffic light = 462`, `pedestrian = 451`, `truck = 88`, `bus = 60`.
  - **Ketimpangan Waktu (`train` vs `test`):** Di `train`, **`night` = `196` (`56%`)**, `daytime` = `80` (`23%`), `dawn/dusk` = `74` (`21%`). Di `test`, `daytime` = `83`, `night` = `63`, `dawn/dusk` = `14`.
> **Bicara:** *"EDA menemukan ketimpangan kelas 45,6 kali lipat antara mobil dan bus, serta 56% data latih justru foto malam hari."*

---

## Bagian 6: Selective Search (`Cell 11–12`)
- **Hitung Manual (`Cell 11`):**
  - Kotak `(120, 90, w=90, h=60)` di `480×270` → dikali `4/3` ke `640×360` menjadi **`(160, 120, 280, 200)`**.
  - **IoU:** `[100,100,200,200]` vs `[150,100,250,200]` → irisan `5.000` / gabungan `15.000` = **`0,333`** *(zona tanggung `0,30–0,50`, diabaikan saat latih)*.
- **Bedah Kode (`Cell 12`):**
  - `compute_iou_matrix()` → Hitung IoU ratusan kotak sekaligus.
  - `_extract_ss_single()` → Perkecil foto ke `480×270`, jalankan Selective Search `"fast"`, kembalikan ke `640×360`, buang `< 12 px` & duplikat, ambil maks. **`650` kotak**.
  - `load_or_extract_proposals()` → Simpan ke cache `.npz` (kunci SHA256). **`inject_gt=True` hanya untuk `train`**; `val` & `test` **`False` (100% murni)**.
  - `proposal_recall_at_iou()` → Cek berapa persen GT `val` yang tertangkap 650 kandidat.
```python
# Cell 12: Ekstraksi proposal jujur (GT hanya di train)
train_props, _ = load_or_extract_proposals("train", train_recs, CFG.SS_MAX_PROPOSALS_TRAIN, inject_gt=True)
val_props, _   = load_or_extract_proposals("val",   val_recs,   CFG.SS_MAX_PROPOSALS_EVAL,  inject_gt=False)
test_props, _  = load_or_extract_proposals("test",  test_recs,  CFG.SS_MAX_PROPOSALS_EVAL,  inject_gt=False)
```
- **Hasil:** Rata-rata proposal `648,7` (train) / `650,0` (val) / `646,4` (test). **Recall Proposal `val` = `35,3%`** → **`64,7%` objek sudah hilang di tahap ini!**
> **Bicara:** *"Selective Search membatasi 650 kandidat per foto tanpa menyuntik GT di val/test. Recall proposal di val hanya 35,3%, jadi ini bottleneck utama sistem."*

---

## Bagian 7: Ekstraksi Fitur HOG (`Cell 13–14`)
- **Hitung Manual (`Cell 13` — Asal `1.764` Angka):**
  - Potongan **`64×64`** px → dibagi sel **`8×8`** px (`8×8` grid) → **`9`** arah garis → blok **`2×2`** sel digeser `7×7 = 49` posisi.
  - Total = `49 blok × 4 sel × 9 arah` = **`1.764` angka**.
- **Bedah Kode (`Cell 14`):**
  - `crop_patches_from_bgr()` → Potong tiap kotak + margin **`8%`**, ubah ke **`64×64`** RGB.
  - `extract_hog_gpu()` / `extract_hog_cpu()` → Hitung HOG sama persis (GPU proses batch `512` kotak; otomatis kecilkan batch / pindah CPU jika VRAM penuh).
  - `extract_hog_batch()` → Pilih GPU/CPU otomatis dan cek ukuran `(N, 1764)` bebas error.
```python
# Cell 14: Pilih GPU/CPU + cek dimensi
feats = extract_hog_gpu(patches_rgb) if (DEVICE_STATE["gpu_hog_active"] and not force_cpu) else extract_hog_cpu(patches_rgb)
assert feats.ndim == 2 and feats.shape[1] == CFG.HOG_FEATURE_DIM
```
- **Hasil (Uji Kemiripan vs `skimage`):** CPU `min_cos = 1.000000` | GPU `min_cos = 1.000000` | Visual disimpan di `hog_feature_examples.png`.
> **Bicara:** *"Setiap kotak jadi 1.764 angka arah tepi lewat HOG. Implementasi GPU CUDA kami identik dengan `skimage` (kemiripan kosinus 1,000000)."*

---

## Bagian 8: Latih SVM & *Hard Negative Mining* (`Cell 15–16`)
- **Cara Hitung Skor (`Cell 15`):**
  - Skor deteksi = **`margin_kelas - margin_background`**. Contoh tiang pengecoh: `0,62 - (-0,10) = +0,72` (*hard negative*).
- **Bedah Kode (`Cell 16`):**
  - `assign_proposal_labels()` & `build_round1_dataset()` → Label `IoU >= 0,50` (objek), `<= 0,30` (background). Ambil maks `1.400`/kelas + `3.500` background.
  - `fit_linear_svm()` → Latih `LinearSVC(C=0.05, class_weight="balanced")` agar kelas langka (`bus`/`truck`) tetap dibobot adil.
  - `score_image_proposals()` & `compute_map50()` → Hitung selisih margin, rapikan via `nms_per_class()`, nilai AP dengan aturan 1 GT hanya boleh diklaim 1 prediksi.
  - `mine_hard_negatives()` → Ambil hingga `3.500` kotak background tersulit yang menipu model Putaran 1 (`skor > -0,10`), gabung & latih **Putaran 2**, lalu pilih pemenang di `val`.
```python
# Cell 16: Latih & skor selisih margin
svm = LinearSVC(C=CFG.SVM_C, class_weight="balanced", dual=False, tol=1e-3, max_iter=CFG.SVM_MAX_ITER, random_state=CFG.SEED)
fg_diffs = dec[:, fg_cols] - bg_score[:, None]
nms_b, nms_s, nms_l = nms_per_class(raw_boxes, raw_scores, raw_labels, CFG.NMS_IOU, CFG.MAX_DETS_PER_IMAGE)
```
- **Hasil:**
  - **Putaran 1:** `7.956` sampel (`17,2 dtk`) → `Val mAP@0.5 = 0,0164`.
  - **Hard Negative Mining:** Menjaring **`2.992` pengecoh baru**.
  - **Putaran 2:** `10.948` sampel (`28,8 dtk`) → **`Val mAP@0.5 = 0,0202`** (**naik +23%** relatif, otomatis terpilih; grafik `svm_training_hard_mining.png`).
> **Bicara:** *"Hard Negative Mining menjaring 2.992 pengecoh tersulit dari Putaran 1 untuk melatih ulang Putaran 2, menaikkan mAP validasi dari 0,0164 jadi 0,0202."*

---

## Bagian 9: NMS & Kunci Threshold `Val` (`Cell 17–18`)
- **Contoh Manual (`Cell 17`):**
  - 2 kotak `car` tumpang-tindih `IoU = 0,74 >= 0,45` → skor `+1,40` disimpan, `+0,95` dibuang. Kotak `pedestrian` di dekatnya tetap aman (*class-wise NMS*).
- **Bedah Kode (`Cell 18`):**
  - `precision_recall_f1()` → Hitung `TP, FP, FN, Precision, Recall, F1` untuk skor `>= score_thr`.
  - `thr_grid` → Uji **35 kandidat threshold** pada `VAL_DETS`, pilih skor dengan **micro-F1 tertinggi**.
  - Simpan **`BEST_SVM` + `BEST_THR`** ke **`models/classic_hog_svm_bundle.joblib`** sebelum menyentuh `test`.
```python
# Cell 18: Cari T* terbaik di validasi
thr_grid = np.unique(np.round(np.linspace(min(-0.5, q_low), max(1.5, q_high), 35), 3))
best_idx = int(sweep_df["F1"].idxmax())
```
- **Hasil:** Threshold terkunci **`T* = +0,701`** (`Val`: `P = 0,062 | R = 0,097 | F1 = 0,075`; grafik `validation_threshold_sweep.png`).
> **Bicara:** *"Kami menyapu 35 kandidat threshold pada 80 foto val dan mengunci T* = +0,701 ke file `.joblib` sebelum menyentuh test set."*

---

## Bagian 10: Ujian Akhir Test Set (`Cell 19–20`)
- **Beda Metrik (`Cell 19`):** **`mAP@0.5`** menilai peringkat seluruh skor tanpa dipotong `T*`; **`Precision / Recall / F1`** menilai hasil nyata yang lolos `skor >= +0,701`.
- **Bedah Kode (`Cell 20`):**
  - Muat `classic_hog_svm_bundle.joblib` (`LOCKED_SVM`, `LOCKED_THR = +0,701`).
  - Jalankan `predict_split()` pada `160` foto `test`, hitung `compute_map50()` & `precision_recall_f1()`.
  - Simpan **`metrics/test_metrics_per_class.csv`** & **`predictions/sample_test_predictions.json`**.
```python
# Cell 20: Uji murni dengan model & threshold terkunci
loaded_bundle = joblib.load(MODEL_BUNDLE_PATH)
LOCKED_SVM, LOCKED_THR = loaded_bundle["svm"], float(loaded_bundle["best_thr"])
test_dets = predict_split(test_recs, test_props, LOCKED_SVM)
```
- **Hasil Resmi (`160` foto test, `1.876` objek asli):**
  - **mAP@0.5 Macro:** **`0,0150` (`1,5%`)** | **Weighted:** **`0,0271` (`2,7%`)**
  - **Operasional (`T* = +0,701`):** `TP = 152` | `FP = 2.777` | `FN = 1.724` → **`P = 0,052 | R = 0,081 | F1 = 0,063`**
  - **Per Kelas (`AP@0.5` | `TP / n_GT` | `F1`):**
    - **`traffic sign`:** **`AP = 0,053`** | `43 / 279` | **`F1 = 0,102`** *(tertinggi!)*
    - **`car`:** `AP = 0,028` | **`93 / 1.231`** *(TP terbanyak)* | `F1 = 0,100`
    - `traffic light`: `0,005` (`6 / 158`, `F1 = 0,030`) | `truck`: `0,002` (`4 / 63`, `F1 = 0,013`)
    - `pedestrian`: `0,001` (`5 / 119`, `F1 = 0,017`) | `bus`: `0,000` (`1 / 26`, `F1 = 0,004`)
> **Bicara:** *"Di 160 foto test, mAP@0.5 macro mencapai 0,0150. `traffic sign` paling unggul (AP 0,053; F1 0,102) karena bentuknya konsisten saat di-resize ke 64×64."*

---

## Bagian 11: Analisis Siang/Malam & Visual Error (`Cell 21–22`)
- **Bedah Kode (`Cell 22`):**
  - `evaluate_by_attribute()` → Hitung mAP/P/R/F1 per waktu & cuaca (kelompok `< 20` foto ditandai sampel kecil) → **`test_metrics_by_condition.csv`** & **`condition_map50.png`**.
  - `score_image_proposals(..., return_raw=True)` → Buat visual **`before_after_nms.png`**.
  - `classify_image_tp_fp()` → Galeri **`prediction_examples_tp_fp_fn.png`** (**Hijau = TP benar**, **Oranye = FP salah**).
```python
# Cell 22: Evaluasi per kondisi jalan
cond_tod = evaluate_by_attribute(test_dets, test_recs, "timeofday", ["daytime", "night", "dawn/dusk"])
cond_wea = evaluate_by_attribute(test_dets, test_recs, "weather", ["clear", "overcast", "partly cloudy", "rainy", "snowy"])
```
- **Hasil Kondisi (`test_metrics_by_condition.csv`):**
  - **`night` (`63` foto):** **`mAP = 0,031`** | `F1 = 0,070` *(lebih tinggi!)*
  - **`daytime` (`83` foto):** **`mAP = 0,013`** | `F1 = 0,063`
  - `dawn/dusk` (`14` foto, sampel kecil): `mAP = 0,011` | `clear` (`80` foto): `mAP = 0,019`
  - **Kenapa malam unggul?** (`1`) **`56%` data latih (`196/350`) adalah malam**; (`2`) Latar gelap malam mengurangi gangguan garis tepi bangunan/pohon untuk HOG.
> **Bicara:** *"Uniknya, mAP malam (0,031) lebih tinggi daripada siang (0,013) karena 56% data latih kami malam hari dan gelap malam meredam gangguan garis tepi HOG."*

---

## Bagian 12: Benchmark Kecepatan & Uji Anti-Bug (`Cell 23–24`)
- **Bedah Kode (`Cell 24`):**
  - `run_stage_benchmark()` → Ukur waktu tiap tahap pada **`20` foto test** (`650` proposal/foto).
  - `run_unit_self_tests()` → Tes otomatis rumus **IoU** (`50/150`), **NMS** (pisah kelas), **AP 1-to-1 GT**, dan **kunci threshold** (`SEMUA LULUS`).
  - `collect_hardware_info()` → Simpan **`summary.json`**, **`benchmark_stages.png`**, dan zip **`hasil_classic_hog_svm_bdd100k.zip`**.
```python
# Cell 24: Benchmark 20 gambar & self-test
bench = run_stage_benchmark(test_recs, test_props, LOCKED_SVM)
run_unit_self_tests()
```
- **Hasil Waktu per Gambar (Total `1.493,53 ms` = `0,67 FPS`):**
  - **Selective Search (CPU):** **`1.200,34 ms` (`80,4%`)** ← *paling lambat*
  - **Potong & Resize `64×64` (CPU):** `33,61 ms` (`2,3%`)
  - **HOG (GPU GTX 1650 Max-Q):** **`201,82 ms` (`13,5%`)** *(CPU-only: `586,72 ms` → GPU **`2,9×` lebih cepat**)*
  - **Skoring `LinearSVC` (CPU):** **`5,88 ms` (`0,4%`)** ← *paling cepat*
  - **NMS (CPU):** `51,88 ms` (`3,5%`)
  - *(Sebagai pembanding di proyek ini, `SSDLite320 MobileNetV3-Large` mencapai `23,87 FPS` dengan `mAP@0.5 = 0,0974`.)*
> **Bicara:** *"GPU mempercepat HOG 2,9 kali lipat, tetapi kecepatan total tertahan di 0,67 FPS karena 80,4% waktu habis di Selective Search CPU."*

---

## 5 Jawaban Cepat Pertanyaan Penguji

1. **Kenapa `mAP@0.5` cuma `0,015`?**  
   (a) **Selective Search** cuma menangkap **`35,3%`** objek di `val` (`64,7%` hilang di awal); (b) Semua benda dipaksa kotak **`64×64`** (bentuk asli bus/orang gepeng); (c) Ketimpangan data `45,6×` & HOG tidak paham konteks gambar.
2. **Kenapa `traffic sign` tertinggi (`0,053`), sedangkan `bus` (`0,000`) & `truck` (`0,002`) nyaris nol?**  
   Rambu (`279` di test) bentuknya simpel dan tetap utuh saat dijadikan `64×64`. `bus` & `truck` sangat langka (`60` & `88` di train; `26` & `63` di test) dan tepinya mudah tertukar dengan `car` setelah jadi persegi.
3. **Apa bukti *Hard Negative Mining* berhasil?**  
   HNM menjaring **`2.992` pengecoh tersulit**, membuat **`Val mAP@0.5` naik dari `0,0164` → `0,0202`** (`+23%` relatif).
4. **Kenapa malam (`0,031`) lebih bagus dari siang (`0,013`)?**  
   **`56%` foto latih (`196/350`) malam hari** (siang cuma `23%`), dan latar belakang gelap malam mengurangi garis tepi pengganggu bagi HOG.
5. **Mana yang paling lambat & dampak GPU?**  
   Paling lambat **Selective Search CPU (`1.200,3 ms`, `80,4%`)**; paling cepat **LinearSVC (`5,9 ms`)**. GPU **GTX 1650 Max-Q** mempercepat HOG **`2,9×`** (`586,7 ms` → `201,8 ms`), total akhir **`0,67 FPS`**.
