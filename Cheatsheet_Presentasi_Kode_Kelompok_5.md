# Cheatsheet Presentasi & Pertahanan Sidang: Deteksi Objek Klasik BDD100K (Kelompok 5)
> Urut mengikuti layar `VISKOM_K5_SelectiveSearch_HOG_SVM_BDD100K.ipynb`. Urutan baca: **Gambaran Besar → Peta 4 Tahap → Kamus → Bagian 1–12 → Q&A Penguji → Ringkasan**.

### Cara Pakai (4 Penanda)
- **`🎙️ UCAPKAN`** — kalimat yang dibacakan saat layar menampilkan bagian tersebut.
- **`🧠 TEORI & KODE`** — konsepnya apa dan kenapa dibutuhkan, lalu elemen kode mana yang menjalankannya.
- **`📊 OUTPUT`** — **Baca** (angka di layar) → **Makna** (artinya apa) → **Dampak** (pengaruhnya ke tahap berikutnya).
- **`🛡️ ANTI-SKAKMAT`** — jawaban 1–2 kalimat untuk pertanyaan penguji.

---

## 0. Gambaran Besar dalam 1 Menit

> **🎙️ UCAPKAN (Pembuka 20 detik):** *"Kami membangun detektor **6 `object class`** jalan raya (`car`, `pedestrian`, `traffic sign`, `traffic light`, `truck`, `bus`) pada citra dashcam **BDD100K** tanpa Deep Learning. Deteksi objek menjawab dua pertanyaan: **di mana** objeknya (lokasi `bounding box`) dan **objek apa** (`class`). Pipeline kami menjawabnya dalam 4 tahap: **Selective Search** mengusulkan lokasi, **HOG** mengubah isi tiap lokasi menjadi angka, **Linear SVM** menentukan `class`-nya, dan **NMS + threshold `T*`** membersihkan hasil akhir."*

### Kenapa Harus 4 Tahap? (Logika Masalah → Solusi)
| # | Masalah | Solusi | Tahap |
|---|---|---|---|
| 1 | Objek bisa berada di posisi dan ukuran mana pun. Memeriksa semua kemungkinan kotak (*sliding window*) berarti ratusan ribu kotak per citra | Periksa hanya ±650 lokasi yang berpotensi berisi objek | **Selective Search** (Bag. 6) |
| 2 | Komputer hanya melihat nilai piksel, dan nilai piksel berubah drastis karena warna cat dan pencahayaan | Ubah isi tiap lokasi menjadi deskripsi **bentuk tepi** sepanjang 1.764 angka yang lebih stabil | **HOG** (Bag. 7) |
| 3 | Deretan angka itu harus diputuskan: `car`? `bus`? atau bukan objek (`background`)? | Model belajar garis pemisah antar-`class` dari contoh berlabel | **Linear SVM + Hard Negative Mining** (Bag. 8) |
| 4 | Banyak proposal menumpuk pada objek yang sama (1 mobil terdeteksi berkali-kali), dan skor SVM bukan probabilitas | Hapus duplikat dalam `class` yang sama; tentukan skor minimum dari data Validation | **Class-wise NMS + `T*`** (Bag. 9) |
| 5 | Butuh bukti objektif seberapa akurat dan cepat sistemnya | Uji pada data yang tidak pernah dipakai untuk melatih atau menyetel | **Evaluasi Test, analisis, benchmark** (Bag. 10–12) |

### Perjalanan 1 Citra di Dalam Kode (Bentuk Data per Tahap)
```text
Citra .jpg 1280×720 ──resize 0,5×──► 640×360 (resolusi kerja)
   │  Selective Search (dijalankan pada 480×270, koordinat dikali 4/3)
   ▼
≤650 region proposal       → array (650, 4), tiap baris [x1, y1, x2, y2]
   │  crop + padding 8% + resize
   ▼
650 patch 64×64 piksel RGB
   │  HOG
   ▼
matriks fitur (650, 1764)  → 1 baris = feature vector 1 proposal
   │  LinearSVC.decision_function
   ▼
skor (650, 7) → skor_c = margin_c − margin_background → argmax → 1 class + 1 skor per proposal
   │  Class-wise NMS (IoU ≥ 0,45 dalam class sama, maks. 100 deteksi/citra)
   ▼
deteksi bersih → tampilkan hanya skor ≥ T* (+0,701) → bounding box + class + skor final
```

---

## Peta Teori ↔ Kode: 4 Tahap Inti

### Tahap 1 — Selective Search (Uijlings dkk., 2013): *"Di mana kemungkinan ada objek?"*
- **Ide dasar:** objek umumnya berupa wilayah yang warna/teksturnya relatif seragam dan berbeda dari sekitarnya.
- **Cara kerja:** (1) citra dipecah menjadi ratusan wilayah kecil berisi piksel yang mirip (*superpixel*, memakai segmentasi graf Felzenszwalb); (2) dua wilayah bertetangga yang paling mirip digabung. Kemiripan diukur dari **warna**, **tekstur**, **ukuran** (wilayah kecil digabung lebih dulu agar tidak langsung ditelan wilayah besar), dan **fill** (gabungan yang membentuk bentuk padat tanpa celah diprioritaskan); (3) penggabungan diulang sampai tersisa 1 wilayah. Setiap wilayah yang pernah terbentuk dicatat `bounding box`-nya sebagai **`region proposal`**.
- **Contoh angka (notebook):** proposal OpenCV `(x, y, w, h) = (120, 90, 90, 60)` di 480×270 → `[x1, y1, x2, y2] = [120, 90, 210, 150]` → dikali 4/3 → `[160, 120, 280, 200]` di 640×360.
- **Di kode:** fungsi `_extract_ss_single()` (maks. `650` proposal, buang sisi `< 12 px`).

### Tahap 2 — HOG / *Histogram of Oriented Gradients* (Dalal & Triggs, 2005): *"Seperti apa bentuk isi lokasi ini?"*
- **Ide dasar:** objek lebih andal dikenali dari **garis tepinya** daripada warnanya. Tepi = tempat nilai terang-gelap berubah tajam antar piksel bertetangga. Mobil merah dan mobil putih punya warna berbeda, tetapi garis tepinya mirip.
- **Cara kerja pada 1 patch 64×64:**
  1. **`sqrt(piksel/255)` (*gamma compression*):** nilai piksel diakarkan sehingga selisih antara area sangat terang dan sangat gelap mengecil; efeknya, perbedaan pencahayaan tidak terlalu membesar-besarkan gradien.
  2. **Gradien tiap piksel:** `Gx` = piksel kanan − kiri, `Gy` = piksel bawah − atas. Contoh notebook: `Gx = 0,40`, `Gy = 0,30` → **`magnitude` `M = √(0,40² + 0,30²) = 0,50`** (seberapa tajam tepinya) dan **`orientation` `θ = 36,87°`** (ke arah mana tepinya).
  3. **`cell`:** patch dibagi `8×8 = 64` `cell` (tiap `cell` 8×8 piksel). Tiap `cell` meringkas arah tepinya dalam **histogram 9 bin** (rentang 0°–180°, lebar 20°/bin). Contoh: `θ = 36,87°` masuk bin `20°–40°` dengan bobot `M = 0,50`.
  4. **`block` + `L2-Hys`:** tiap `2×2` `cell` bertetangga = 1 `block` (`4 × 9 = 36` angka). Vektor 36 angka itu dibagi panjangnya (normalisasi L2), nilai di atas `0,2` dipangkas menjadi `0,2`, lalu dinormalisasi lagi. Tujuannya: area kontras rendah dan tinggi menjadi setara, dan satu tepi yang ekstrem tidak mendominasi.
  5. **Total:** `block` bergeser 1 `cell` → `7 × 7 = 49` `block` × `36` = **`1.764` angka = `feature vector`**.
- **Di kode:** fungsi `crop_patches_from_bgr()` → `extract_hog_cpu()` (NumPy) atau `_hog_gpu_chunk()` (PyTorch CUDA).

### Tahap 3 — Linear SVM + Hard Negative Mining: *"Ini objek apa?"*
- **Ide dasar:** setiap `feature vector` (1.764 angka) dianggap **1 titik di ruang 1.764 dimensi**. Patch `car` cenderung berkumpul di satu area, patch `background` di area lain. **Linear SVM** mencari **`hyperplane`** (bidang datar pemisah, persamaan `w·x + b = 0`) dengan **`margin`** (jarak bidang ke sampel terdekat) **selebar mungkin**; `margin` lebar membuat model lebih tahan terhadap data baru.
- **Banyak `class` → *One-vs-Rest*:** dibuat 7 pemisah biner (`car` vs selain `car`, …, `background` vs selain `background`). Tiap pemisah menghasilkan **`margin_c(x) = w_c·x + b_c`**: makin positif = makin yakin `x` termasuk `class c`.
- **Skor deteksi:** `skor = margin_class − margin_background`; `class` terpilih = yang selisihnya terbesar (`argmax`). Contoh notebook (tiang lampu, sebenarnya `background`): `margin_traffic sign = +0,62`, `margin_background = −0,10` → `skor = +0,72` → **salah deteksi berskor tinggi**.
- **Hard Negative Mining (HNM):** Putaran 1 dilatih dengan `background` acak → model Putaran 1 menilai proposal `background` di data Train → `background` yang keliru berskor tinggi (**`hard negative`**, seperti tiang lampu tadi) ditambahkan sebagai label `0` → Putaran 2 dilatih ulang dengan kesalahan tersebut.
- **Di kode:** `assign_proposal_labels()`, `build_round1_dataset()`, `fit_linear_svm()` (model `LinearSVC`), `mine_hard_negatives()`, `score_image_proposals()`.

### Tahap 4 — Class-wise NMS + Threshold `T*` + Evaluasi: *"Mana deteksi finalnya, dan seberapa benar?"*
- **NMS (*Non-Maximum Suppression*):** urutkan deteksi satu `class` dari skor tertinggi → simpan yang teratas → hapus deteksi `class` sama yang `IoU`-nya `≥ 0,45` dengan yang disimpan → ulangi. Contoh notebook: `K1 car +1,40` vs `K2 car +0,95`, `IoU = 0,74` → `K2` dihapus; `K4 pedestrian` di dekatnya tetap ada karena beda `class`.
- **Threshold `T*`:** skor SVM bukan probabilitas, jadi tidak ada batas alami seperti `0,5`. Batas dicari di Validation: dicoba 35 nilai, dipilih yang menghasilkan **F1 tertinggi** → **`T* = +0,701`**.
- **Evaluasi:** deteksi dihitung **benar (`TP`)** jika `class`-nya sama dan `IoU ≥ 0,50` dengan GT yang belum dipasangkan. Satu GT hanya boleh dipasangkan dengan satu deteksi (deteksi berskor tertinggi didahulukan).
- **Di kode:** `nms_per_class()`, `precision_recall_f1()`, `compute_map50()`, `compute_ap_from_pr()`.

---

## Kamus Istilah (Definisi + Contoh dari Proyek)

> **⚠️ 3 nilai `IoU` yang berbeda fungsi (jangan tertukar):** **Pelabelan latih** `≥ 0,50` = positif, `≤ 0,30` = `background`, di antaranya dibuang | **NMS** `≥ 0,45` = duplikat dalam `class` sama | **Evaluasi** `≥ 0,50` = `TP`.

| Istilah | Artinya | Contoh di Proyek |
|---|---|---|
| **`class`** | Kategori objek yang dideteksi; ditambah `class 0` = `background` (bukan objek). **Berbeda** dengan `Python class` seperti `CFG` (wadah konfigurasi di kode) | 6 `object class` + `background` |
| **Ground Truth (GT)** | `bounding box` + `class` hasil anotasi manusia; acuan benar/salah | 1.876 GT pada 160 citra Test |
| **`bounding box`** | Persegi `[x1, y1, x2, y2]` = titik kiri-atas dan kanan-bawah | `[100, 100, 200, 200]` |
| **`region proposal`** | `bounding box` kandidat dari Selective Search; `class`-nya belum diketahui | ≤650 per citra |
| **IoU** | Luas irisan ÷ luas gabungan dua `bounding box`. `0` = tidak bersentuhan, `1` = identik | Contoh notebook: `5.000 / 15.000 = 0,333` |
| **`crop` / `patch`** | Area citra di dalam `bounding box` yang dipotong lalu diseragamkan ukurannya | 64×64 piksel |
| **`gradient`** (`magnitude`, `orientation`) | Perubahan nilai piksel ke piksel tetangganya: seberapa tajam (`magnitude`) dan ke arah mana (`orientation`) | `M = 0,50`, `θ = 36,87°` |
| **`cell` / `block`** | Grid 8×8 piksel tempat histogram arah dihitung / kelompok 2×2 `cell` untuk normalisasi | 64 `cell`, 49 `block` |
| **`feature vector`** | Deretan angka yang mewakili satu patch; input untuk SVM | 1.764 angka |
| **`hyperplane` / `margin`** | Bidang datar pemisah dua kelompok titik / jarak bidang itu ke titik terdekat | `w·x + b = 0` |
| **Skor deteksi (`margin score`)** | `margin_class − margin_background`. **Bukan probabilitas**: bisa negatif atau lebih dari 1 | `+0,72` (tiang lampu) |
| **`hard negative`** | `background` yang keliru diberi skor tinggi oleh model | 2.992 sampel ditambahkan |
| ***Class imbalance*** | Jumlah contoh antar-`class` sangat timpang | `car` 2.736 vs `bus` 60 (45,6×) |
| ***Overfitting*** | Model hafal data latih tetapi gagal pada data baru; ditekan dengan regularisasi | `C = 0,05` |
| **`TP` / `FP` / `FN`** | Deteksi benar / deteksi salah (`class` salah, meleset `IoU < 0,5`, atau duplikat) / GT yang tidak terdeteksi | 152 / 2.777 / 1.724 |
| **Precision / Recall / F1** | Dari semua deteksi, berapa % benar / dari semua GT, berapa % ditemukan / rata-rata harmonik keduanya | 0,052 / 0,081 / 0,063 |
| **AP / mAP@0.5** | Luas di bawah kurva Precision–Recall satu `class`, dihitung dari **semua** skor (tanpa `T*`) / rata-rata AP 6 `class` | macro 0,0150; weighted 0,0271 |
| ***Data leakage*** | Data uji ikut memengaruhi pelatihan atau penyetelan → skor uji terlalu optimis | Dicegah: Test disegel sampai Bag. 10 |
| ***Domain shift*** | Kondisi data latih berbeda dari data uji | Train 56% malam vs Test 52% siang |

---

## Alur Presentasi per Bagian (Sesuai Urutan Layar)

### Pembuka · Gambaran Umum & Peran CPU vs GPU (`Cell 0`)
- **🎙️ UCAPKAN:** *"Bagian pembuka merangkum 4 tahap pipeline dan pembagian perangkatnya: Selective Search, crop, pelatihan SVM, dan NMS berjalan di CPU; GPU CUDA hanya dipakai untuk mempercepat ekstraksi HOG, dan otomatis kembali ke CPU bila GPU tidak tersedia."*

### 1. Persiapan dan Instalasi Dependensi (`Cell 1–2`)
- **🎙️ UCAPKAN:** *"Sel ini memastikan semua library tersedia—hanya yang belum terpasang yang diinstal—lalu menguji modul Selective Search."*
- **🧠 TEORI & KODE:** Selective Search tidak ada di OpenCV standar; ia ada di modul tambahan `ximgproc` dalam paket `opencv-contrib`. Fungsi `ensure_packages()` mengecek tiap paket dengan `importlib.util.find_spec` (cek keberadaan tanpa menginstal), menginstal yang kurang lewat pip, lalu membuat objek uji `createSelectiveSearchSegmentation()`.
- **📊 OUTPUT:** **Baca:** `Semua paket inti klasik sudah terpasang` + `Verifikasi OpenCV 5.1.0 + Selective Search: OK`. **Makna:** tidak ada instalasi ulang, dan modul `ximgproc` aktif. **Dampak:** tahap proposal di Bagian 6 dijamin bisa berjalan.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa `-headless`, dan kenapa PyTorch tidak diinstal?"* → `-headless` = OpenCV tanpa komponen jendela GUI, aman di server/Colab. PyTorch bersifat opsional: hanya dipakai mempercepat HOG bila sudah terpasang bersama GPU; tanpa PyTorch semua berjalan di CPU dengan hasil identik.

### 2. Konfigurasi Terpusat (`CFG`), Portabilitas Path, dan Deteksi Perangkat (`Cell 3–4`)
- **🎙️ UCAPKAN:** *"Semua parameter eksperimen dikumpulkan di satu tempat, `Python class CFG`, dengan profil `standard`: 350/80/160 citra, resolusi kerja 640×360, dan `SEED=42`. Sel ini juga mendeteksi lingkungan dan menguji GPU."*
- **🧠 TEORI & KODE:** *Reprodusibilitas* = eksperimen yang diulang memberi hasil yang sama. `Python class` `CFG` menyimpan semua parameter (ukuran citra, parameter HOG, nilai IoU, `C`, dll.) beserta 3 profil (`smoke` / `standard` / `full`). Fungsi `set_seed(42)` mengunci pengacakan `random` & `numpy` sehingga sampel yang terpilih selalu sama. Fungsi `detect_environment()` menentukan folder output (Colab atau lokal). Fungsi `probe_gpu_hog()` mencoba membuat tensor kecil di GPU; bila gagal, otomatis memakai CPU.
- **📊 OUTPUT:** **Baca:** `Profil aktif: standard | train=350, val=80, test=160`, `Status HOG: GPU (CUDA Vectorized HOG)`, GTX 1650 4 GB, dan tabel `stage_df`. **Makna:** dari 5 tahap pada tabel, hanya HOG yang berjalan di GPU. **Dampak:** GPU hanya mempercepat 1 dari 5 tahap, jadi sistem tidak otomatis menjadi *real-time* (dibuktikan di Bagian 12).
- **🛡️ ANTI-SKAKMAT:** *"Kenapa 640×360 dan kenapa `SEED=42`?"* → 640×360 tepat setengah 1280×720: rasio 16:9 tetap, jumlah piksel 4× lebih sedikit (921.600 → 230.400) sehingga semua tahap lebih cepat. Angka 42 hanya konvensi; yang penting nilainya dikunci. *"Kenapa tidak semua di GPU?"* → Selective Search (OpenCV) dan `LinearSVC` (scikit-learn) hanya tersedia versi CPU; HOG cocok di GPU karena ratusan patch berukuran sama bisa dihitung serentak dalam satu tensor.

### 3. Pengunduhan dan Penelusuran Dataset BDD100K (`Cell 5–6`)
- **🎙️ UCAPKAN:** *"Dataset BDD100K diambil lewat `kagglehub` dengan memakai cache lokal, lalu lokasi folder citra dan file anotasi JSON dicari otomatis."*
- **🧠 TEORI & KODE:** Fungsi `download_bdd100k()` memanggil library `kagglehub` (mengunduh sekali, berikutnya memakai cache). Fungsi `find_bdd_paths()` memakai fungsi bawaan Python `os.walk` (menelusuri setiap folder dan subfolder satu per satu) untuk menemukan 4 lokasi: folder citra train, folder citra val, file train JSON, dan file val JSON. Folder `test` sengaja dilewati.
- **📊 OUTPUT:** **Baca:** `train_img 1,160 file` | `val_img 10,000 file` | `train_json 1451.2 MB` | `val_json 208.3 MB`.
  - **Makna — peran tiap folder di BDD100K resmi:** **`train`** (±70 ribu citra) untuk melatih model; **`val`** (10 ribu citra, label tersedia) untuk validasi; **`test`** (20 ribu citra) **labelnya tidak dipublikasikan** (dipegang penyelenggara benchmark), sehingga tidak bisa dievaluasi dan dilewati.
  - **Kenapa angkanya beda:** file `train_json` berisi label untuk seluruh ±70 ribu citra train (itulah sebabnya 1,45 GB), tetapi salinan Kaggle ini hanya menyertakan **1.160 file citra train**. Folder `val` lengkap: 10.000 citra + label.
  - **Dampak (keputusan desain):** Train diambil dari 1.160 citra train; Validation dan Test diambil dari 10.000 citra val yang dipecah dua tanpa irisan, sehingga Test tetap memiliki GT.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa di Bagian 4 jumlahnya menjadi 1.154, bukan 1.160?"* → Fungsi `load_records()` hanya memakai citra yang namanya tercatat di `train_json` dan bisa dibuka; 6 file tidak memenuhi syarat tersebut.

### 4. Pembersihan Anotasi dan Pembagian Data — Anti Data Leakage (`Cell 7–8`)
- **🎙️ UCAPKAN:** *"Anotasi JSON dibersihkan: hanya `box2d` dari 6 `class` target yang diambil, `'person'` digabung ke `'pedestrian'`, koordinat diperbaiki, `bounding box` di bawah 16 piksel dibuang, lalu semuanya diskalakan ke 640×360. Data dibagi menjadi 350 Train, 80 Validation, dan 160 Test tanpa ada citra yang sama di dua bagian."*
- **🧠 TEORI & KODE:** *Data leakage* terjadi bila citra Test ikut dipakai melatih atau memilih parameter, sehingga skor Test terlalu optimis.
  - Kamus (`dict`) `ALIAS = {"person": "pedestrian"}` menyamakan nama `class`.
  - Fungsi `load_records()`: ambil `box2d` → tukar koordinat yang terbalik (`x2 < x1`) → potong koordinat agar tetap di dalam citra → buang `bounding box` bersisi `< MIN_BOX_PX = 16` → skala ke 640×360. Citra tanpa objek target tetap disimpan (`allow_empty=True`).
  - Fungsi `build_splits()`: Train = 350 citra acak dari pool train; pool val diacak lalu 80 pertama = Validation, 160 berikutnya = Test. Tiga perintah `assert ...isdisjoint(...)` menghentikan program bila ada nama file yang sama di dua split.
- **📊 OUTPUT:** **Baca:** `Pool train 1,154 (0 kosong) | val 10,000` • `Dipakai 350 / 80 / 160` • `train boxes valid=14,372 (dibuang kecil=6,366)` • `val/test valid=123,899 (dibuang kecil=59,504)`. **Makna:** sekitar **31%** `bounding box` dibuang (30,7% di train; 32,4% di val). Alasannya: sisi 16 piksel di 1280×720 menjadi 8 piksel di 640×360, setara **1 `cell` HOG**; objek yang lebih kecil tidak memiliki pola tepi yang bisa dibaca HOG. **Dampak:** sistem dilatih dan dinilai hanya untuk objek ≥16 piksel (batasan yang dinyatakan terbuka), dan ketiga split terjamin steril.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa hanya 590 citra?"* → Selective Search ±1,25 detik/citra; 11.000 citra ≈ 4 jam hanya untuk proposal, sedangkan profil `standard` selesai dalam hitungan menit. *"Kenapa Validation dan Test dipisah?"* → Validation boleh dipakai berulang untuk memilih model dan `T*`; Test hanya dipakai sekali di akhir. Bila disatukan, Test ikut tersetel (*leakage*). Test dibuat 2× Validation agar statistik per `class` dan kondisi lebih stabil. *"Train 0 citra kosong, Test 1?"* → Semua 1.154 citra train kebetulan memuat objek target; Test memuat 1 citra tanpa objek target untuk menguji `FP` pada jalan kosong.

### 5. Eksplorasi Data (EDA) dan Verifikasi Visual Ground Truth (`Cell 9–10`)
- **🎙️ UCAPKAN:** *"EDA memeriksa isi data sebelum pelatihan. Ditemukan ketimpangan jumlah objek antar-`class` hingga 45,6 kali, serta perbedaan komposisi siang–malam antara Train dan Test. Tiga contoh citra memastikan posisi `bounding box` GT sudah tepat."*
- **🧠 TEORI & KODE:** EDA (*Exploratory Data Analysis*) = memeriksa sebaran data agar keputusan pelatihan berdasarkan fakta. Fungsi `count_instances()` menghasilkan tabel `DataFrame` `stats_df` (jumlah objek per `class`) dan `tod_df` (jumlah citra per waktu); fungsi `draw_boxes()` menggambar GT di atas citra.
- **📊 OUTPUT:**
  - **`stats_df`:** Train berisi 4.483 objek dari 350 citra (±12,8 objek/citra); `car` 2.736 vs `bus` 60 → **45,6×**. **Makna:** *class imbalance*. **Dampak:** tanpa penanganan, SVM akan cenderung memilih `car`; di Bagian 8 ditangani dengan batas 1.400 sampel/`class` dan `class_weight="balanced"`.
  - **`tod_df`:** Train `night` 196 (56%) vs Test `daytime` 83 (51,9%). **Makna:** *domain shift*—Train berasal dari folder train Kaggle (banyak malam), Test dari folder val (lebih banyak siang). **Dampak:** menjelaskan hasil `night > daytime` di Bagian 11.
  - **`sample_ground_truth.png`:** GT menempel tepat pada objek → skala 0,5× dan konversi warna BGR→RGB sudah benar.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa objek 4.483 lebih banyak dari citra 350?"* → Satu citra jalan kota memuat banyak objek sekaligus (±12,8). *"Apa itu `class_weight="balanced"`?"* → Kesalahan pada `class` bersampel sedikit diberi bobot lebih besar: `bobot = n_sampel ÷ (7 × n_sampel_class)`.

### 6. Selective Search: Pembangkitan Kandidat Objek & Hitung Manual (`Cell 11–12`)
- **🎙️ UCAPKAN:** *"Selective Search dijalankan pada 480×270 mode `fast`, menghasilkan maksimal 650 `region proposal` per citra, lalu koordinatnya dikali 4/3 ke 640×360 dan disimpan ke cache. Temuan terpenting: `proposal recall` Validation hanya 35,3%."*
- **🧠 TEORI & KODE:** Konsep: lihat Peta Tahap 1. Untuk pelatihan, tiap proposal diberi label berdasarkan `IoU`-nya dengan GT: `≥ 0,50` = positif, `≤ 0,30` = `background`, di antaranya dibuang. Contoh notebook `IoU = 0,333` dibuang karena objek hanya tertutup sebagian sehingga labelnya ambigu.
  - Fungsi `_extract_ss_single()`: resize ke 480×270 → Selective Search mode `fast` → ubah `(x, y, w, h)` menjadi `(x1, y1, x2, y2)` dan kalikan 4/3 → buang sisi `< 12 px` → hapus koordinat duplikat → ambil 650 teratas → khusus Train, tambahkan GT (`inject_gt=True`).
  - `ThreadPoolExecutor(8)` (`Python class` untuk paralelisme): 8 citra diproses bersamaan.
  - Fungsi `split_cache_key()`: hash `sha256` dari parameter + daftar file menjadi nama file cache; parameter berubah = cache baru, sehingga cache lama tidak tercampur.
  - Fungsi `compute_iou_matrix()` menghitung `IoU` semua pasangan sekaligus; fungsi `proposal_recall_at_iou()` menghitung % GT yang memiliki minimal 1 proposal dengan `IoU ≥ 0,50`.
- **📊 OUTPUT:** **Baca:** `[Cache HIT] train 648,7 | val 650,0 | test 646,4 proposal/citra` (*Cache HIT* = diambil dari file cache, tidak dihitung ulang), `Recall Proposal Validation = 35,3%`, dan `selective_search_examples.png`. **Makna:** dari semua GT Validation, hanya 35,3% yang tertutup proposal dengan `IoU ≥ 0,50`; **64,7% sudah hilang sebelum HOG dan SVM bekerja**. Di gambar baris 2, 0 dari 40 proposal teratas berwarna hijau: proposal pada badan `bus` hanya menutup sebagian (area tulisan), sehingga `IoU < 0,5`. **Dampak:** 35,3% adalah **batas atas Recall seluruh sistem**—SVM tidak bisa menemukan objek yang tidak memiliki proposal.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa 480×270 lalu dikali 4/3?"* → 480×270 tetap 16:9 dengan ±56% piksel 640×360, sehingga Selective Search lebih cepat; `640/480 = 360/270 = 4/3` mengembalikan koordinat ke resolusi kerja. *"Kenapa rata-rata di bawah 650?"* → 650 adalah batas maksimum; pada sebagian citra jumlah proposal unik ≥12 px kurang dari itu. *"`inject_gt` di Train curang?"* → Tidak; hanya di Train agar `class` langka punya contoh positif utuh, sedangkan Validation/Test memakai `inject_gt=False`. *"`ThreadPoolExecutor` terhambat GIL?"* → Fungsi Selective Search berjalan di kode C++ OpenCV yang melepas GIL, sehingga thread benar-benar paralel.

### 7. Ekstraksi Fitur HOG: Konsep Dasar & Hitung Manual (`Cell 13–14`)
- **🎙️ UCAPKAN:** *"Setiap proposal dipotong dengan tambahan 8% di sekelilingnya, diubah ke 64×64, lalu diekstraksi HOG menjadi 1.764 angka. Uji paritas membuktikan versi GPU memberi hasil yang sama dengan `skimage`."*
- **🧠 TEORI & KODE:** Konsep dan contoh hitungan: lihat Peta Tahap 2.
  - Fungsi `crop_patches_from_bgr()`: potong area proposal + `padding` 8% (`HOG_PAD_FRAC = 0.08`) agar garis tepi terluar objek ikut terbaca → resize 64×64 → BGR ke RGB.
  - Fungsi `extract_hog_cpu()` (NumPy) dan `_hog_gpu_chunk()` (PyTorch CUDA): rumus HOG sama persis, diproses per batch (ratusan patch sekaligus), bukan satu per satu.
  - Fungsi `extract_hog_gpu()`: bila memori GPU penuh (*out of memory*), ukuran batch dibagi 2; bila tetap gagal, batch tersebut dialihkan ke CPU.
  - `skimage.feature.hog` dipakai sebagai implementasi rujukan untuk uji paritas.
- **📊 OUTPUT:** **Baca:** `Parity CPU NumPy vs skimage: min_cos=1.000000 | max_diff=0.000000` dan `Parity GPU CUDA vs skimage: min_cos=1.000000 | max_diff=0.000001`. **Makna:** *cosine similarity* 1 = arah vektor identik; selisih maksimum 0,000001 hanya pembulatan *float32*, jadi GPU tidak mengubah akurasi. Pada `hog_feature_examples.png`, `traffic sign "25"` menghasilkan pola tepi persegi yang tegas di sepanjang bingkainya, sedangkan 3 `traffic light` (buram/terlalu terang) hanya menghasilkan pola melingkar yang samar. **Dampak:** menjelaskan kenapa `traffic sign` mendapat AP tertinggi di Bagian 10.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa semua dijadikan 64×64?"* → `LinearSVC` membutuhkan panjang fitur yang sama untuk semua sampel; 64×64 selalu menghasilkan 1.764 angka. *"Kenapa 0°–180°, bukan 360°?"* → Dengan rentang 0°–180° (*unsigned*), tepi gelap→terang dan terang→gelap pada arah yang sama masuk bin yang sama; mobil gelap di jalan terang dan mobil terang di jalan gelap menghasilkan pola mirip. *"Kelemahannya?"* → Resize paksa ke persegi mengubah proporsi `bus`/`pedestrian`, objek kecil menjadi buram saat diperbesar, dan informasi warna (merah/hijau lampu) hilang.

### 8. Pelatihan Linear SVM dan Hard Negative Mining (`Cell 15–16`)
- **🎙️ UCAPKAN:** *"Linear SVM dilatih membedakan 6 `object class` dan `background` dari `feature vector` HOG. Putaran 1 memakai 7.956 patch; Hard Negative Mining menambahkan 2.992 `background` yang paling sering keliru, sehingga Putaran 2 memakai 10.948 patch dan mAP Validation naik 23% relatif."*
- **🧠 TEORI & KODE:** Konsep: lihat Peta Tahap 3.
  - Fungsi `assign_proposal_labels()`: `IoU ≥ 0,50` → `class` GT; `≤ 0,30` → `0` (`background`); di antaranya → `-1` (dibuang).
  - Fungsi `build_round1_dataset()`: positif maks. 1.400/`class` (`POS_PER_CLASS_CAP`), `background` acak maks. 3.500, lalu ekstraksi HOG.
  - Fungsi `fit_linear_svm()`: melatih `LinearSVC(C=0.05, class_weight="balanced", dual=False)`.
  - Fungsi `mine_hard_negatives()`: model Putaran 1 menilai proposal `background` di 150 citra Train; diambil hingga 20 `background` berskor tertinggi per citra (umumnya skor `> −0,10`).
  - Fungsi `score_image_proposals()`: `decision_function()` → selisih terhadap `margin_background` → `argmax` → 1 `class` + 1 skor per proposal.
  - Model terbaik dipilih berdasarkan mAP **Validation**, bukan Test.
- **📊 OUTPUT:** **Baca:** `Distribusi Putaran 1: bg 3500, car 1400, pedestrian 560, traffic sign 1400, traffic light 644, truck 263, bus 189` • `Putaran 1: 7.956 sampel, iter=12 → Val mAP 0,0164` • `HNM +2.992` • `Putaran 2: 10.948 sampel, iter=13 → Val mAP 0,0202` • `svm_training_hard_mining.png`.
  - **Makna:** hanya `car` dan `traffic sign` yang mencapai batas 1.400; `class` lain memang tidak punya patch positif lebih banyak (`bus` hanya 189). HNM menaikkan mAP Validation 0,0164 → 0,0202 (**+23%**), sehingga Putaran 2 dipilih. *"Konvergen"* = optimasi berhenti karena solusinya sudah stabil, bukan karena batas iterasi.
  - **Dampak (efek samping):** dengan `balanced`, bobot `bus` naik dari **6,0 → 8,3** dan bobot `background` turun dari **0,33 → 0,24** karena `background` bertambah hampir 2×. Model menjadi lebih sering menebak `bus` → **486 `FP` `bus`** di Bagian 10.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa tidak memakai semua 350×650 ≈ 227 ribu patch?"* → Sekitar 98% proposal adalah `background`; jumlahnya dibatasi agar seimbang dan cepat. *"Kenapa HNM 2.992, bukan 3.500?"* → Batas efektifnya 150 citra × 20 = 3.000, dan beberapa citra tidak punya 20 kandidat. *"Arti `C=0,05` dan `dual=False`?"* → `C` kecil = regularisasi kuat: model boleh salah pada sebagian sampel latih demi `margin` yang lebih lebar, sehingga *overfitting* pada 1.764 fitur tertekan. `dual=False` menyelesaikan formulasi primal, lebih cepat saat jumlah sampel (±8–11 ribu) lebih besar dari jumlah fitur (1.764). *"Kenapa tidak ada kurva loss per epoch?"* → `LinearSVC` menyelesaikan optimasi konveks (hanya ada satu solusi optimum) dengan solver LIBLINEAR sampai konvergen; tidak ada konsep epoch seperti pada *neural network*.

### 9. Non-Maximum Suppression (NMS) dan Penentuan Threshold pada Validation (`Cell 17–18`)
- **🎙️ UCAPKAN:** *"Deteksi duplikat dihapus per `class` dengan NMS. Lalu pada Validation kami mencoba 35 nilai threshold dan memilih yang memberi F1 tertinggi, yaitu `T* = +0,701`. Model dan `T*` disimpan ke file sebelum Test disentuh."*
- **🧠 TEORI & KODE:** Konsep dan contoh `K1`–`K4`: lihat Peta Tahap 4. Fungsi `nms_per_class()` menghapus deteksi `class` sama dengan `IoU ≥ NMS_IOU = 0.45` dan menyimpan maks. 100 deteksi/citra. Penyapuan threshold memakai fungsi `precision_recall_f1()` pada Validation. Fungsi `joblib.dump()` menyimpan model + `T*` ke `classic_hog_svm_bundle.joblib`.
- **📊 OUTPUT:** **Baca:** `T* = +0.701 | P=0.062 | R=0.097 | F1=0.075` dan `validation_threshold_sweep.png`. **Makna:** saat threshold dinaikkan, Recall turun (lebih sedikit deteksi yang lolos) dan Precision naik dari ±0,024 menjadi ±0,268 (**±11×**). Precision yang naik seiring skor membuktikan skor SVM **bermakna**: deteksi berskor tinggi memang lebih sering benar. Titik keseimbangan terbaik (F1 tertinggi) ada di +0,701. **Dampak:** satu nilai `T*` dikunci, dan Test dinilai tanpa penyetelan ulang.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa NMS per `class`?"* → Objek berbeda `class` yang berdekatan (`pedestrian` di samping `car`) tidak boleh saling menghapus. *"Kenapa satu threshold global?"* → GT `bus` (16) dan `truck` (27) di Validation terlalu sedikit untuk menyetel threshold per `class` tanpa *overfitting*. *"Kenapa F1 Validation 0,075 tetapi Test 0,063?"* → `T*` disetel di Validation lalu dipakai apa adanya pada data baru; penurunan kecil ini wajar (*generalization gap*) dan menunjukkan Test tidak ikut disetel.

### 10. Evaluasi Akhir pada Test Set & Hitung Manual (`Cell 19–20`)
- **🎙️ UCAPKAN:** *"Model dan `T*` dimuat ulang dari file, lalu diuji sekali pada 160 citra Test berisi 1.876 objek GT. Satu GT hanya boleh dipasangkan dengan satu deteksi—contoh manual di layar menghasilkan P=0,333, R=0,500, dan F1=0,400."*
- **🧠 TEORI & KODE:** Fungsi `joblib.load()` memuat bundel yang dikunci di Bagian 9 → fungsi `predict_split()` menjalankan pipeline lengkap pada 160 citra → fungsi `compute_map50()` + `compute_ap_from_pr()` menghitung AP per `class` dari **semua** deteksi yang diurutkan menurut skor (tanpa `T*`) → fungsi `precision_recall_f1()` menghitung `TP`/`FP`/`FN` **hanya untuk deteksi ≥ `T*`**. Aturan pencocokan: deteksi diurutkan dari skor tertinggi; masing-masing dipasangkan ke GT `class` sama dengan `IoU` tertinggi yang belum terpakai; `IoU ≥ 0,50` → `TP`, selain itu `FP`; GT yang tersisa → `FN`.
- **📊 OUTPUT:**
  - **Baca (total):** `macro mAP@0.5 = 0,0150 | weighted = 0,0271 | TP=152 | FP=2.777 | FN=1.724 | P=0,052 | R=0,081 | F1=0,063`. **Makna:** per citra, rata-rata **0,95 deteksi benar dan 17,4 deteksi salah** dari ±11,7 objek GT. Penyebabnya berantai (Validation): **35,3%** GT tertutup proposal → **±18,6%** terdeteksi setelah SVM + NMS (pada threshold terendah) → **9,7%** pada `T*` (di Test: 8,1%).
  - **Baca (per `class`):** `traffic sign` AP 0,053, F1 0,102 (43 dari 279 GT); `car` AP 0,028 (93 dari 1.231 GT); `bus` AP ≈0,000, hanya 1 dari 26 GT, tetapi **486 `FP`**. **Makna:** `traffic sign` unggul karena bentuk tepinya konsisten (bingkai kaku); `bus` gagal karena sampelnya sedikit dan bobot `balanced`-nya tinggi sehingga terlalu sering ditebak.
- **🛡️ ANTI-SKAKMAT:** *"mAP cuma 1,5%—bug?"* → Bukan: 4 *unit self-test* lulus (Bagian 12). Angka rendah berasal dari rantai kehilangan di atas dan tidak adanya `bounding box regression` (koreksi posisi kotak setelah klasifikasi). *"Kenapa macro ≠ weighted?"* → macro = rata-rata 6 AP dengan bobot sama (4 `class` dengan AP < 0,006 menarik nilainya turun); weighted = AP diboboti jumlah GT (`car` dengan 1.231 GT mendominasi). *"Kenapa mAP jauh lebih kecil dari F1?"* → AP adalah luas di bawah kurva Precision–Recall; karena Recall maksimum hanya ±19% (Validation), luasnya pasti kecil. Selain itu, macro mAP memberi bobot sama pada `class` yang lemah, sedangkan micro-F1 menggabungkan semua deteksi (didominasi `car`). *"Kenapa `IoU 0,50`, bukan 0,75?"* → Standar PASCAL VOC; tanpa `bounding box regression`, posisi proposal jarang cukup presisi untuk `IoU 0,75`.

### 11. Analisis Kondisi Pencahayaan/Cuaca dan Diagnosis Kesalahan (`Cell 21–22`)
- **🎙️ UCAPKAN:** *"Bagian ini membedah hasil Test per kondisi waktu dan cuaca, membandingkan hasil sebelum dan sesudah NMS, serta menampilkan 3 contoh kesalahan."*
- **🧠 TEORI & KODE:** Fungsi `evaluate_by_attribute()` memecah Test berdasarkan `timeofday`/`weather`; grup berisi < 5 citra dilewati dan grup < 20 citra diberi catatan *"sampel kecil"*. Fungsi `classify_image_tp_fp()` mewarnai deteksi: hijau = `TP`, oranye = `FP`.
- **📊 OUTPUT:**
  - **`condition_map50.png`:** `night` mAP 0,031 (63 citra) > `daytime` 0,013 (83 citra). **Makna:** ini **tidak** berarti malam lebih mudah. Penyebabnya: 56% Train adalah malam (model lebih terbiasa), latar malam yang gelap memunculkan lebih sedikit tepi gedung/pohon yang bisa memicu `FP`, selisih absolutnya sangat kecil, dan metadata BDD100K tidak selalu akurat (Foto 1 tampak malam tetapi berlabel `"daytime"`). Data cuaca hanya 144 citra karena 16 citra memiliki nilai `weather` di luar 5 kategori yang dianalisis (mis. `"undefined"`).
  - **`before_after_nms.png`:** kiri 11 vs kanan 11 deteksi. **Makna:** pada citra ini tidak ada pasangan `class` sama dengan `IoU ≥ 0,45`; deteksi yang tumpang-tindih berbeda `class`, sehingga semuanya dipertahankan.
  - **`prediction_examples_tp_fp_fn.png`:** Foto 2 (`TP` 0, `FP` 9): papan toko *"FLIGHT 23"* diprediksi `bus`/`truck`/`traffic light`, karena HOG hanya membaca pola tepi dan papan persegi berkontras tinggi menghasilkan pola mirip objek. Foto 3 (`TP` 1, `FP` 6): rambu *"DO NOT BLOCK"* terdeteksi tepat dengan skor +1,37 (hijau), tetapi deteksi kedua +1,11 yang sedikit bergeser (`IoU < 0,5` dengan GT) tetap lolos NMS (`IoU` keduanya `< 0,45`) dan dihitung `FP`.
- **🛡️ ANTI-SKAKMAT:** *"11 vs 11 dan label `bus (+0,79)` baru terlihat di kanan—NMS-nya jalan?"* → Isinya sama 11 deteksi; gambar kiri digambar menurut urutan proposal, gambar kanan menurut urutan skor, sehingga label yang tertimpa berbeda. Bukti NMS menghapus duplikat ada di *unit self-test* #2 Bagian 12.

### 12. Pengukuran Kecepatan, Uji Mandiri, dan Ekspor Hasil (`Cell 23–24`)
- **🎙️ UCAPKAN:** *"Sel terakhir mengukur waktu tiap tahap pada 20 citra Test, menjalankan 4 *unit self-test*, lalu menyimpan semua hasil ke `summary.json` dan file zip."*
- **🧠 TEORI & KODE:** Fungsi `run_stage_benchmark()` mengukur 5 tahap secara terpisah. GPU dipanaskan dulu (*warmup*), dan `torch.cuda.synchronize()` dipanggil agar waktu dicatat setelah komputasi GPU benar-benar selesai (GPU bekerja asinkron). HOG versi CPU juga diukur pada patch yang sama sebagai pembanding. Fungsi `run_unit_self_tests()` menjalankan 4 uji: (1) `IoU` pada kasus beririsan/terpisah/bersentuhan, (2) NMS menghapus duplikat tetapi mempertahankan `class` berbeda, (3) AP dan pencocokan 1 GT–1 deteksi, (4) `T*` yang dipakai Test sama dengan `T*` dari Validation. Fungsi `shutil.make_archive()` membungkus folder output ke `.zip`.
- **📊 OUTPUT:** **Baca:** `Self-Test: SEMUA LULUS` • Selective Search 1.246,2 ms (**79,4%**) | crop 34,9 ms | HOG GPU 225,2 ms (14,3%) | SVM 6,1 ms (0,4%) | NMS 57,8 ms | **total 1.570,1 ms = 0,64 FPS** • HOG CPU 606,6 ms (2,7× lebih lambat dari GPU). **Makna:** (1) implementasi metrik terbukti benar, sehingga skor rendah adalah batas metode, bukan kesalahan kode; (2) hampir 4/5 waktu dipakai Selective Search, sedangkan klasifikasi SVM hanya 6 ms. **Dampak:** untuk mencapai *real-time*, tahap yang harus diganti adalah tahap proposal (mis. RPN pada Faster R-CNN) atau seluruh pipeline (YOLO).
- **🛡️ ANTI-SKAKMAT:** *"Kenapa hanya 20 citra?"* → Sudah cukup stabil untuk rata-rata waktu, karena Selective Search harus dijalankan ulang (±1,25 detik/citra). *"Sudah pakai GPU kok tetap 0,64 FPS?"* → *Amdahl's Law*: percepatan total dibatasi bagian yang tidak dipercepat. HOG memang 2,7× lebih cepat, tetapi 79,4% waktu ada di Selective Search (CPU), sehingga total hanya naik 1,24× (0,51 → 0,64 FPS).

---

## Amunisi Penguji: 10 Pertanyaan *Out-of-the-Box*

| Pertanyaan | Jawaban (1–2 Kalimat) |
|---|---|
| **1. Apa beda metode ini dengan R-CNN, Faster R-CNN, dan YOLO?** | Pipeline ini murni klasik: Selective Search + HOG (fitur dirancang manual) + Linear SVM, tanpa `bounding box regression`. **R-CNN** (2014) mengganti HOG dengan fitur CNN dan menambah `bbox regression`; **Faster R-CNN** mengganti Selective Search (79,4% waktu kami) dengan RPN di GPU; **YOLO** menghapus tahap proposal dan memprediksi lokasi + `class` sekaligus dalam satu kali proses. |
| **2. Bisakah HOG dulu, baru Selective Search?** | Tidak. Selective Search bekerja pada piksel citra utuh untuk mencari lokasi, sedangkan HOG membutuhkan patch yang sudah dipotong dan diseragamkan dari lokasi tersebut. |
| **3. Kenapa HOG + SVM, bukan Haar Cascade atau SIFT + BoVW?** | Haar Cascade efektif untuk objek berpose seragam (mis. wajah frontal) tetapi rapuh terhadap variasi sudut kendaraan; SIFT + BoVW membuang informasi posisi fitur, sedangkan HOG menyimpan susunan spasial tepi per `cell`. |
| **4. Kenapa patch 64×64, bukan 128×128 atau 64×128?** | Dalal & Triggs memakai 64×128 khusus `pedestrian` yang tegak; proyek ini memuat 6 `class` dengan proporsi berbeda, sehingga 64×64 dipilih sebagai kompromi. Pada 128×128 fitur menjadi 8.100 angka (4,6×) dan objek kecil semakin buram saat diperbesar. |
| **5. Kalau SVM diganti kernel RBF (non-linear), apakah mAP melonjak?** | Tidak signifikan, dan pelatihan/inferensi jauh lebih lambat. Hambatan utamanya bukan pada linearitas SVM, melainkan 64,7% objek yang hilang di tahap proposal, hilangnya informasi warna, dan tidak adanya `bounding box regression`. |
| **6. Tanpa Deep Learning, bagaimana menaikkan mAP?** | (1) Template multi-rasio atau DPM (*Deformable Part Models*) agar `bus`/`pedestrian` tidak terdistorsi; (2) tambah fitur warna (mis. HSV) untuk lampu dan rambu; (3) naikkan `proposal recall` (mode `quality` atau EdgeBoxes); (4) threshold per `class` dan `bounding box regression` linear. |
| **7. Apakah `inject_gt=True` termasuk *data leakage*?** | Tidak. GT hanya ditambahkan pada Train agar `class` langka memiliki contoh positif utuh; Validation dan Test memakai `inject_gt=False`, murni hasil Selective Search. |
| **8. Kenapa tidak memakai K-Fold Cross Validation?** | Pemisahan Train/Validation/Test menjaga Test benar-benar terpisah untuk satu kali evaluasi akhir, sekaligus menghindari biaya Selective Search + HOG yang berulang K kali. |
| **9. mAP hanya 1,5%—apa nilai ilmiahnya?** | Eksperimen ini mengukur secara kuantitatif di tahap mana metode klasik gagal pada citra dashcam padat (64,7% objek hilang di proposal; 79,4% waktu di Selective Search), dan itulah alasan empiris munculnya arsitektur modern seperti Faster R-CNN dan YOLO. |
| **10. Satu kalimat: apa akar masalah akurasi dan kecepatan?** | **Akurasi** dibatasi oleh `proposal recall` 35,3%, distorsi 64×64 tanpa warna dan tanpa `bounding box regression`, serta tingginya `FP`; **kecepatan** (0,64 FPS) dibatasi oleh Selective Search di CPU yang memakan 79,4% waktu. |

---

## Ringkasan *End-to-End* (30 Detik)

1. **Persiapan data (Bag. 1–5):** cek library dan GPU → bersihkan anotasi (`person` → `pedestrian`, buang ±31% `bounding box` < 16 px karena terlalu kecil untuk HOG) → bagi data tanpa irisan: **350 Train / 80 Validation / 160 Test**.
2. **Lokasi kandidat (Bag. 6):** Selective Search menggabungkan wilayah piksel yang mirip menjadi **≤650 `region proposal`/citra**. Temuan #1: hanya **35,3%** GT yang tertutup proposal.
3. **Fitur bentuk (Bag. 7):** tiap proposal → patch 64×64 → gradien → histogram arah 9 bin per `cell` → normalisasi per `block` → **1.764 angka**. GPU 2,7× lebih cepat dengan hasil identik.
4. **Klasifikasi (Bag. 8):** `LinearSVC` One-vs-Rest 7 `class`; skor = `margin_class − margin_background`. HNM menambah 2.992 `hard negative` → mAP Validation **+23%** (0,0164 → 0,0202).
5. **Pembersihan (Bag. 9):** Class-wise NMS menghapus duplikat (`IoU ≥ 0,45`); Validation memilih **`T* = +0,701`** (F1 tertinggi), lalu dikunci ke file.
6. **Hasil (Bag. 10–12):** Test: **macro mAP 0,0150** (weighted 0,0271), **P 5,2% / R 8,1% / F1 6,3%**; terbaik `traffic sign`, terburuk `bus` (486 `FP`). Kecepatan **0,64 FPS**, 79,4% waktu di Selective Search. **4 unit self-test lulus.**

### 3 Kalimat Kesimpulan (Penutup)
- **Cara kerja:** *Selective Search mengusulkan ≤650 lokasi, HOG mengubah tiap lokasi menjadi 1.764 angka bentuk tepi, Linear SVM (diperkuat Hard Negative Mining) menentukan `class`-nya, lalu Class-wise NMS dan `T* = +0,701` menyaring hasil akhir.*
- **Kenapa akurasi rendah:** *64,7% objek sudah hilang di tahap proposal, resize 64×64 mengubah proporsi dan menghapus warna tanpa ada `bounding box regression`, dan bobot `balanced` memicu banyak `FP` pada `class` langka.*
- **Kenapa lambat & arah perbaikan:** *Sesuai Amdahl's Law, 79,4% waktu habis di Selective Search CPU—inilah alasan empiris detektor modern menggantinya dengan RPN (Faster R-CNN) atau pendekatan satu tahap di GPU (YOLO).*
