# Panduan Lengkap & Mudah Dipahami: Deteksi Objek Klasik pada BDD100K (`Selective Search + HOG + Linear SVM`)

Dokumen ini adalah **dokumentasi pendamping resmi** untuk notebook `VISKOM_K5_SelectiveSearch_HOG_SVM_BDD100K.ipynb` (**Mata Kuliah Visi Komputer / VISKOM 23K — Kelompok 5**).  
Seluruh isi disusun **urut persis dari `Bagian 0` sampai `Bagian 12` (`Cell 0` sampai `Cell 24`)** agar:
- **Orang awam** langsung paham logika, analogi, dan alasan di balik setiap langkah tanpa harus hafal rumus rumit.
- **Mahasiswa/Presenter** bisa menjelaskan setiap fungsi kode secara runtut, teliti, dan siap menjawab pertanyaan penguji berbasis angka nyata.

---

## Kamus Mini Istilah (Untuk Pembaca Awam)

Sebelum masuk ke bagian kode, cukup pahami **7 istilah singkat** ini:

1. **Ground Truth (GT):** Kotak "kunci jawaban" yang digambar manusia pada foto (di mana posisi mobil/orang sebenarnya).
2. **Proposal / Kandidat Kotak:** Kotak tebakan awal lokasi benda yang berpotensi berisi objek.
3. **IoU (*Intersection over Union*):** Ukuran seberapa besar **dua kotak saling tumpang-tindih**, nilainya `0` (tidak bersentuhan) sampai `1` (persis menempel sama besar).
4. **HOG (*Histogram of Oriented Gradients*):** Cara mengubah potongan gambar menjadi **daftar angka pola garis tepi** (bukan warna catnya).
5. **Linear SVM (`LinearSVC`):** Model matematika "juri pemisah" yang membaca angka-angka HOG lalu menilai seberapa yakin kotak itu adalah suatu objek.
6. **NMS (*Non-Maximum Suppression*):** Alat "perapi" untuk membuang kotak ganda yang menumpuk di objek yang sama.
7. **Threshold (`T*`):** Nilai batas minimal keyakinan. Skor di atas `T*` ditampilkan sebagai hasil deteksi; di bawah `T*` dibuang.

---

## Gambaran Besar dalam 30 Detik (Alur Kerja Sistem)

Bayangkan Anda meminta komputer mencari **6 jenis objek di jalan raya** (`car`, `pedestrian`, `traffic sign`, `traffic light`, `truck`, `bus`) dari foto kamera dasbor mobil (*dashcam*):

1. **Pendekatan modern (*Deep Learning* seperti YOLO/SSD)** ibarat detektif super cepat yang melihat seluruh foto sekali pandang lalu langsung menebak posisi dan jenis semua benda sekaligus.
2. **Pendekatan klasik (yang kita bangun di notebook ini)** ibarat kerja **tim 4 spesialis secara berurutan**:
   - **Spesialis 1 — Si Penandai Area (*Selective Search*):** Mengamati foto lalu menandai hingga **650 kotak kandidat** yang bentuk/warnanya terlihat seperti "sesuatu".
   - **Spesialis 2 — Si Pembaca Bentuk (*HOG*):** Memotong tiap kotak, menyeragamkannya ke ukuran mini **`64×64` piksel**, lalu menerjemahkan arah garis & tepinya menjadi **1.764 angka**.
   - **Spesialis 3 — Si Juri (*Linear SVM*):** Membaca 1.764 angka itu, lalu memberi skor keyakinan: *"Apakah ini mobil, pejalan kaki, rambu, atau cuma aspal/gedung (background)?"*
   - **Spesialis 4 — Si Perapi (*NMS & Threshold*):** Membuang kotak ganda pada objek yang sama dan menyaring hanya tebakan yang cukup yakin (`skor >= +0,701`).

```text
Foto Dashcam Jalan Raya (640×360)
   │
   ▼
[Bagian 1–5]  Siapkan Alat, Buku Aturan (CFG), Unduh Data, & Pisahkan Train / Val / Test (Anti-Nyontek)
   │
   ▼
[Bagian 6]    Selective Search (diperkecil 480×270) ──► Maks. 650 kotak kandidat / foto
   │
   ▼
[Bagian 7]    Potong & Resize ke 64×64 ──► HOG      ──► 1.764 angka pola tepi per kotak (GPU CUDA / CPU)
   │
   ▼
[Bagian 8]    Linear SVM (2 Putaran)                ──► Putaran 1 + Hard Negative Mining ──► Putaran 2
   │
   ▼
[Bagian 9]    NMS & Kunci Ambang (Data Val)         ──► Buang kotak bertumpuk & kunci batas T* = +0,701
   │
   ▼
[Bagian 10–12] Ujian Akhir (160 Foto Test) + Analisis Siang/Malam + Uji Kecepatan & Uji Integritas Kode
```

---

## Bagian 0: Peta Konsep & Pembagian Tugas CPU vs GPU (`Cell 0`)

### Penjelasan Sederhana
`Cell 0` adalah halaman sampul sekaligus peta jalan proyek. Di sini dijelaskan bahwa sistem kita bertugas mengenali **6 kelas objek jalan raya** (`car`, `pedestrian`, `traffic sign`, `traffic light`, `truck`, `bus`), ditambah **1 kelas khusus bernama `background` (kode `0`)** untuk menandai kotak kosong atau salah sasaran (seperti aspal, langit, tiang, atau tembok).

### Kenapa Pekerjaan Dibagi antara CPU dan GPU?
Tidak semua bagian program cocok dijalankan di kartu grafis (GPU). Pembagiannya sengaja dibuat sesuai keahlian masing-masing:
- **CPU (Otak serba bisa):** Mengerjakan alur logika bercabang dan berurutan:
  1. **Selective Search** (algoritma penggabungan wilayah OpenCV C++).
  2. **Potong & Resize kotak ke `64×64`** (OpenCV).
  3. **Pelatihan & Skoring `LinearSVC`** (`scikit-learn`).
  4. **Class-wise NMS & Evaluasi mAP** (NumPy).
- **GPU NVIDIA / CUDA (Pekerja massal paralel):** Dipakai **khusus untuk menghitung fitur HOG secara berkelompok (*batch*)**, karena menghitung kemiringan garis pada ratusan kotak `64×64` sekaligus adalah operasi matriks yang identik dan berulang. Jika komputer tidak punya GPU NVIDIA, program otomatis berjalan memakai **CPU** tanpa error.

> **Kalimat Siap Presentasi:**  
> *"Di proyek ini kami membangun detektor objek klasik 4 tahap—Selective Search, HOG, Linear SVM, dan Class-wise NMS—untuk 6 kelas jalan raya di BDD100K, dengan GPU CUDA difokuskan khusus mempercepat perhitungan fitur HOG."*

---

## Bagian 1: Persiapan & Instalasi Pustaka (`Cell 1–2`)

### Penjelasan Sederhana
Ibarat sebelum memasak kita mengecek apakah kompor, pisau, dan wajan sudah lengkap. `Cell 2` mengecek seluruh pustaka (*library*) Python yang dibutuhkan. Jika sudah ada, langsung lanjut; jika ada yang kurang, otomatis diinstal.

### Bedah Kode (`Cell 2`: `ensure_packages()`)
1. **Daftar Paket Wajib (`required`):**
   - `numpy`, `pandas`, `matplotlib`, `seaborn`, `PIL` (`pillow`): untuk olah angka matriks, tabel data, grafik, dan membaca gambar.
   - `scikit-image` (`skimage`): dipakai sebagai **acuan standar teori** untuk menghitung dan memvisualisasikan HOG.
   - `scikit-learn` (`sklearn`) & `joblib`: tempat algoritma **Linear SVM (`LinearSVC`)** berada dan alat untuk menyimpan model ke disk.
   - `kagglehub`: untuk mengunduh dataset BDD100K dari Kaggle secara otomatis.
2. **Pengecekan Khusus OpenCV (`opencv-contrib-python-headless`):**
   - OpenCV versi biasa (`opencv-python`) **tidak memiliki modul Selective Search**.
   - Kode mengecek secara eksplisit apakah `cv2.ximgproc.segmentation` tersedia, lalu mengetes langsung pembuatan objek `cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()` agar yakin fitur berjalan.

### Hasil Eksekusi Nyata
Semua paket inti sudah terpasang, dan **OpenCV `5.1.0` + modul Selective Search terverifikasi `OK`**.

> **Kalimat Siap Presentasi:**  
> *"Bagian 1 memastikan lingkungan Python siap, terutama memastikan OpenCV varian `contrib` terpasang karena modul Selective Search tidak ada di OpenCV standar."*

---

## Bagian 2: Buku Aturan Terpusat (`CFG`), Folder Kerja, & Cek GPU (`Cell 3–4`)

### Penjelasan Sederhana
Bayangkan jika angka ukuran foto, batas skor, dan jumlah gambar tersebar di 20 tempat berbeda—jika ingin mengubah percobaan, kita pasti pusing mencarinya satu per satu. Karena itu, semua aturan dikumpulkan rapi ke **satu tempat bernama kelas `CFG`**.

### Bedah Kode (`Cell 4`)

#### 1. `detect_environment()` — Penyesuai Lingkungan Otomatis
- Mengecek apakah notebook sedang dibuka di **Google Colab** atau di **Komputer Lokal** (Windows/Linux/macOS).
- Membuat struktur folder hasil di `outputs/classic_hog_svm/` dengan 5 subfolder rapi:
  - `cache/`: menyimpan hasil Selective Search agar tidak perlu dihitung ulang.
  - `models/`: menyimpan model SVM & ambang batas terkunci.
  - `figures/`: menyimpan 10 gambar grafik & visualisasi hasil.
  - `predictions/`: menyimpan sampel hasil tebakan dalam format JSON.
  - `metrics/`: menyimpan tabel rapor CSV.
- Mengarahkan cache `kagglehub` ke `.cache/kagglehub` di folder proyek jika berjalan lokal agar tidak mengotori folder sistem pengguna.

#### 2. `class CFG` — Seluruh Aturan Eksperimen
- **3 Profil Skala (`CFG.PROFILE`, default `"standard"`):**
  - `"smoke"` (`16` train / `8` val / `8` test): uji coba kilat memastikan kode bebas bug.
  - **`"standard"` (`350` train / `80` val / `160` test):** profil utama eksperimen ini (maks. `650` proposal/gambar, maks. `1.400` sampel positif/kelas, `3.500` sampel negatif awal, maks. `3.500` *hard negatives*, benchmark `20` gambar).
  - `"full"` (`4.000` train / `500` val / `1.000` test): eksperimen skala besar.
- **Aturan Gambar & Kotak:**
  - Semua gambar diseragamkan ke resolusi kerja **`640×360`** (`IMG_W=640, IMG_H=360`).
  - Objek asli di bawah **`16 px`** (`MIN_BOX_PX=16` pada gambar asli `1280×720`) dibuang karena setelah diperkecil ke `640×360` ukurannya di bawah `8 px`—terlalu buram untuk dikenali.
- **Aturan Selective Search:**
  - Dijalankan pada gambar lebih ringkas **`480×270`** (`SS_W=480, SS_H=270`), mode `"fast"`, minimal ukuran kotak `12 px` (`MIN_PROP_PX=12`), diproses paralel menggunakan `SS_WORKERS` (hingga `8` *thread* CPU).
- **Aturan HOG:**
  - Kotak dipotong dengan sedikit ruang pinggir **`8%`** (`HOG_PAD_FRAC=0.08`) lalu diseragamkan ke **`64×64` px** (`HOG_PATCH_SIZE=64`).
  - Sel `8×8` px, blok `2×2` sel, `9` arah sudut, normalisasi `L2-Hys` + akar kuadrat (`HOG_TRANSFORM_SQRT=True`) → menghasilkan **`1.764` fitur**.
- **Aturan SVM & NMS:**
  - `POS_IOU = 0.50` (cocok objek), `NEG_IOU = 0.30` (background), `SVM_C = 0.05`, `SVM_MAX_ITER = 2500`.
  - `NMS_IOU = 0.45`, maksimal `100` deteksi per foto (`MAX_DETS_PER_IMAGE`), maksimal `25` kotak digambar saat visualisasi (`VIS_MAX_BOXES`).

#### 3. `set_seed(42)` & `probe_gpu_hog()`
- **`set_seed(42)`:** Mengunci acakan Python dan NumPy sehingga jika notebook dijalankan ulang, foto yang terpilih dan hasil latihnya **selalu persis sama**.
- **`probe_gpu_hog()`:** Mengetes apakah PyTorch & GPU CUDA tersedia dengan membuat tensor uji kecil `(2, 3, 64, 64)` di VRAM GPU. Jika gagal atau tidak ada GPU, otomatis fallback aman ke CPU.

### Hasil Eksekusi Nyata
- Lingkungan: **Lokal (Windows)**, profil aktif **`standard` (`350 / 80 / 160`)**.
- GPU aktif: **NVIDIA GeForce GTX 1650 with Max-Q Design (`4,0 GB VRAM`)** siap dipakai untuk HOG.

> **Kalimat Siap Presentasi:**  
> *"Semua parameter dikunci di kelas `CFG` dengan seed 42 agar eksperimen bisa diulang identik. Program juga mengecek GPU CUDA otomatis dan punya jalur cadangan CPU yang aman."*

---

## Bagian 3: Mengunduh & Menelusuri Dataset BDD100K (`Cell 5–6`)

### Penjelasan Sederhana
Dataset **BDD100K** berisi ribuan foto kamera dasbor mobil dalam kondisi nyata (siang, malam, fajar/senja, cerah, hujan, bersalju). Karena struktur folder hasil unduhan bisa berbeda-beda antar komputer, kode dibuat pintar mencari sendiri lokasi gambar dan file daftar jawabannya (JSON).

### Bedah Kode (`Cell 6`)
- **`download_bdd100k(handle="solesensei/solesensei_bdd100k")`:** Memanggil `kagglehub.dataset_download(...)`. Jika dataset sudah pernah diunduh sebelumnya ke folder `.cache/kagglehub`, tidak perlu mengunduh ulang.
- **`find_bdd_paths(root)`:** Berjalan menelusuri seluruh subfolder (`os.walk`) untuk menemukan 4 komponen wajib:
  1. `train_img` (folder gambar `images/100k/train`)
  2. `val_img` (folder gambar `images/100k/val`)
  3. `train_json` (`bdd100k_labels_images_train.json`)
  4. `val_json` (`bdd100k_labels_images_val.json`)
  - *Catatan:* Folder `images/100k/test` resmi BDD100K sengaja dilewati karena tidak memiliki file label publik untuk dinilai.

### Hasil Eksekusi Nyata
- `train_img`: **`1.160` file gambar** + `train_json` (`1.451,2 MB`).
- `val_img`: **`10.000` file gambar** + `val_json` (`208,3 MB`).

> **Kalimat Siap Presentasi:**  
> *"Bagian 3 mengunduh BDD100K via `kagglehub` dan otomatis memetakan folder gambar train dan val beserta label JSON-nya."*

---

## Bagian 4: Membersihkan Data & Mencegah Kebocoran Soal (`Cell 7–8`)

### Penjelasan Sederhana
Jika seorang murid menghafal soal ujian sebelum ujian dimulai, nilainya palsu. Begitu pula di *Machine Learning*:
- Data **`train`** (latihan), **`val`** (latihan ujian untuk mencari pengaturan terbaik), dan **`test`** (ujian akhir sesungguhnya) **wajib terpisah total tanpa satu pun foto kembar**.
- Selain itu, objek yang ukurannya seperti "titik nyamuk" dibersihkan supaya model tidak belajar dari gambar yang hanya berupa 2–3 piksel buram.

### Bedah Kode (`Cell 8`)
1. **`load_records(json_path, img_dir, classes, min_px=16, allow_empty=True)`:**
   - Membaca daftar gambar dan label dari JSON, lalu mencocokkannya dengan file foto yang benar-benar ada di folder.
   - Membaca ukuran asli foto (`ow × oh`, umumnya `1280×720`) dari header gambar (cepat tanpa membuka seluruh piksel).
   - **Menyamakan nama kelas (`ALIAS`):** Label `"person"` di file JSON diubah menjadi `"pedestrian"` agar cocok dengan 6 kelas target. Hanya anotasi kotak (`box2d`) yang diambil; marka jalan/area jalan diabaikan.
   - **Membersihkan koordinat kotak:**
     - Jika ada koordinat terbalik (`x2 < x1` atau `y2 < y1`), nilainya ditukar ke urutan yang benar.
     - Kotak dipotong (*clamp*) agar tidak keluar batas foto.
     - **Saringan ukuran minimal:** Kotak dengan lebar atau tinggi **`< 16 px`** di ukuran asli (`1280×720`) dibuang.
   - **Penyeragaman skala:** Koordinat asli dikalikan rasio `640 / ow` dan `360 / oh` agar langsung berada di skala kerja `640×360`.
   - **Mempertahankan foto kosong & metadata:** Foto yang tidak memiliki objek target (`empty_images`) tetap ikut dihitung supaya evaluasi realistis, dan atribut `timeofday` (waktu) serta `weather` (cuaca) ikut dicatat.
2. **`build_splits(paths, cfg)`:**
   - Mengambil **`350` gambar `train`** secara acak (terkunci `seed=42`) dari pool `train` (`1.154` rekaman valid yang terhubung dengan JSON).
   - Mengacak pool `val` (`10.000` gambar) lalu mengambil **`80` gambar pertama untuk `val`** dan **`160` gambar berikutnya untuk `test`**.
   - **Kunci Anti-Nyontek (`assert isdisjoint`):** Program memeriksa keras bahwa himpunan nama file `train`, `val`, dan `test` **0% beririsan**. Jika ada satu saja nama yang sama, program langsung berhenti error.

### Hasil Eksekusi Nyata
- Pool `train`: `1.154` gambar valid (`14.372` kotak lolos, `6.366` kotak mini dibuang).
- Pool `val/test`: `10.000` gambar valid (`123.899` kotak lolos, `59.504` kotak mini dibuang).
- Split akhir terkunci bersih: **`350` train | `80` val | `160` test**.

> **Kalimat Siap Presentasi:**  
> *"Pada Bagian 4 kami membersihkan koordinat kotak, membuang objek di bawah 16 piksel, dan mengunci pembagian 350 train, 80 val, dan 160 test dengan assertion anti-kebocoran data."*

---

## Bagian 5: Melihat Isi Data (EDA) & Verifikasi Kotak Asli (`Cell 9–10`)

### Penjelasan Sederhana
Sebelum melatih model, kita "mengintip" dulu isi data kita: ada berapa banyak mobil dibanding bus? Lebih banyak foto siang atau malam? Dan apakah kotak kunci jawaban sudah menempel pas di gambar ukuran `640×360`?

### Bedah Kode (`Cell 10`)
- **`count_instances(records)`:** Menghitung total jumlah kotak objek per kelas pada masing-masing split (`train`, `val`, `test`).
- **`read_resized_rgb(path, w=640, h=360)`:** Membaca foto dengan OpenCV lalu mengubah urutan warnanya dari BGR (bawaan OpenCV) menjadi RGB agar warnanya normal saat ditampilkan Matplotlib, sekaligus mengubah ukurannya ke `640×360`.
- **`draw_boxes(...)`:** Fungsi utilitas untuk menggambar kotak berwarna, nama kelas, dan skor (jika ada) di atas foto.
- Menghasilkan 2 gambar penting di `outputs/classic_hog_svm/figures/`: **`eda_distributions.png`** dan **`sample_ground_truth.png`**.

### Temuan Kritis Data (Sangat Penting untuk Menjelaskan Hasil Akhir!)
1. **Ketimpangan Jumlah Kelas Ekstrem (`45,6×` lipat):**
   | Kelas | `train` (350 foto) | `val` (80 foto) | `test` (160 foto) |
   | :--- | :---: | :---: | :---: |
   | `car` | **2.736** | 636 | 1.231 |
   | `traffic sign` | **686** | 185 | 279 |
   | `traffic light` | **462** | 61 | 158 |
   | `pedestrian` | **451** | 59 | 119 |
   | `truck` | **88** | 27 | 63 |
   | `bus` | **60** | 16 | 26 |
   Artinya, selama latihan model melihat contoh **`car` 45,6 kali lebih banyak daripada `bus`**. Ini alasan mengapa di kode dipakai `class_weight="balanced"` dan pembatasan sampel per kelas (`POS_PER_CLASS_CAP = 1400`).
2. **Ketimpangan Waktu (Didominasi Malam di `train`):**
   | Waktu (`timeofday`) | `train` | `val` | `test` |
   | :--- | :---: | :---: | :---: |
   | `night` (malam) | **196 (`56%`)** | 27 | 63 |
   | `daytime` (siang) | **80 (`23%`)** | 46 | **83** |
   | `dawn/dusk` (fajar/senja) | 74 (`21%`) | 7 | 14 |
   Lebih dari separuh data latih (`56%`) adalah malam hari, sedangkan data ujian (`test`) justru lebih banyak siang hari (`83` siang vs `63` malam). *(Fakta ini nanti menjelaskan temuan di Bagian 11!)*

> **Kalimat Siap Presentasi:**  
> *"EDA mengungkap dua tantangan besar dataset: ketimpangan kelas 45,6 kali lipat antara mobil (2.736) dan bus (60), serta 56% data latih ternyata diambil pada malam hari."*

---

## Bagian 6: Selective Search — Mencari Kotak Kandidat (`Cell 11–12`)

### Penjelasan Sederhana
Bayangkan Anda mencari kunci yang jatuh di kamar. Daripada meraba setiap sentimeter lantai satu per satu (*sliding window* — sangat lambat), mata Anda langsung melirik area yang bentuk atau warnanya menonjol.  
Itulah **Selective Search**: ia memecah gambar menjadi petak-petak warna/tekstur serupa (*superpixel*), lalu menggabungkannya bertahap menjadi **maksimal `650` kotak kandidat** yang paling masuk akal sebagai lokasi objek.

### Contoh Hitungan Manual di Notebook (`Cell 11`)
1. **Mengubah format & skala kotak:**  
   OpenCV Selective Search bekerja pada gambar **`480×270`** dan mengeluarkan format `(x, y, lebar, tinggi)`, misal `(120, 90, 90, 60)`.  
   - Ubah ke sudut kiri-atas & kanan-bawah: `(120, 90, 210, 150)`.  
   - Kembalikan ke skala kerja **`640×360`** (dikali `640/480 = 4/3`): **`(160, 120, 280, 200)`**.
2. **Menghitung IoU (seberapa tumpang-tindih dua kotak):**  
   $$\text{IoU} = \frac{\text{Luas Irisan}}{\text{Luas Gabungan}}$$
   Misal Proposal $A = [100,100,200,200]$ (luas `10.000`) dan GT $B = [150,100,250,200]$ (luas `10.000`).  
   Irisannya selebar `50 × 100` = `5.000`. Gabungannya `10.000 + 10.000 - 5.000` = `15.000`.  
   Maka $\text{IoU} = 5.000 / 15.000 = \mathbf{0{,}333}$.  
   *(Karena `0,333` ada di zona tanggung `0,30 < IoU < 0,50`, kotak seperti ini diabaikan saat melatih SVM agar model tidak bingung.)*

### Bedah Kode (`Cell 12`)
- **`compute_iou_matrix(boxes_a, boxes_b)`:** Menghitung nilai IoU antara ratusan kotak $A$ dan ratusan kotak $B$ secara serentak dalam satu matriks NumPy cepat.
- **`_extract_ss_single(args)`:**
  1. Mengecilkan foto ke `480×270` agar OpenCV Selective Search cepat.
  2. Menjalankan `createSelectiveSearchSegmentation()` mode `"fast"`.
  3. Mengubah koordinat kotak kembali ke skala `640×360`, membuang kotak berukuran `< 12 px`, dan membuang kotak duplikat yang persis sama sambil menjaga urutan ranking asli Selective Search.
  4. Membatasi maksimal **`650` proposal** per foto.
  5. **Aturan Kejujuran (`inject_gt`):** Hanya pada **`train` (`inject_gt=True`)**, kotak kunci jawaban (GT) boleh diselipkan ke daftar proposal agar SVM punya contoh objek yang pas untuk dipelajari. Pada **`val` dan `test` (`inject_gt=False`)**, daftar kandidat adalah **100% murni keluaran Selective Search tanpa kunci jawaban**.
- **`split_cache_key(...)` & `load_or_extract_proposals(...)`:** Karena Selective Search berat di CPU, hasilnya disimpan ke disk (`.npz` terkompresi + manifest `.json` dengan sidik jari **SHA256** dari seluruh pengaturan dan daftar file). Jika pengaturan sama persis, notebook tinggal memuat ulang dari cache dalam sekejap; jika pengaturan berubah, otomatis dihitung ulang.
- **`proposal_recall_at_iou(records, props, iou_thr=0.50)`:** Menghitung: *"Dari seluruh objek asli di `val`, berapa persen yang berhasil masuk ke dalam 650 kotak kandidat Selective Search dengan `IoU >= 0,50`?"*

### Hasil Eksekusi Nyata (Penyumbat / Bottleneck Utama!)
- Rata-rata proposal per gambar: `train = 648,7` (SS murni sebelum tambah GT), `val = 650,0`, `test = 646,4` (tersimpan di cache `proposals_*.npz`, contoh visual di `selective_search_examples.png`).
- **Recall Proposal di `val` (murni tanpa GT, `IoU >= 0,5`) = `35,3%`**.
  - **Maknanya sangat besar:** Sebanyak **`64,7%` objek sudah gagal tertangkap sejak tahap pencarian kotak** sebelum HOG dan SVM sempat melihatnya! Artinya, secara teori maksimal objek yang bisa ditemukan sistem ini tidak mungkin lebih dari batas atas ini pada kandidat `val` tersebut.

> **Kalimat Siap Presentasi:**  
> *"Selective Search memangkas jutaan kemungkinan kotak menjadi 650 kandidat per foto, dan pada val/test kami menjaga kejujuran dengan `inject_gt=False`. Namun Recall Proposal di val hanya 35,3%—artinya hampir dua pertiga objek sudah terlewat sejak tahap pencarian kotak."*

---

## Bagian 7: Ekstraksi Fitur HOG — Mengubah Gambar Menjadi Angka (`Cell 13–14`)

### Penjelasan Sederhana
Model klasik `LinearSVC` tidak bisa "melihat" foto seperti manusia; ia hanya bisa menghitung daftar angka.  
Lagipula, kalau kita memberi warna piksel mentah, mobil hitam dan mobil putih punya angka yang sangat berbeda meskipun bentuknya sama!  
**HOG (*Histogram of Oriented Gradients*)** membuang informasi warna cat dan kondisi terang-gelap berlebih, lalu **meringkas arah garis dan lengkungan tepi** di dalam sebuah kotak menjadi tepat **1.764 angka**.

### Contoh Hitungan Manual di Notebook — Kenapa Tepat `1.764` Angka? (`Cell 13`)
1. Potongan gambar diseragamkan menjadi **`64×64` piksel**, lalu diakarkan (`sqrt(pixel / 255)`) untuk meredam silau cahaya.
2. Untuk setiap piksel dihitung perubahan terang-gelap mendatar ($G_x$, kanan kurangi kiri) dan tegak ($G_y$, bawah kurangi atas). Dari sini didapat **kekuatan tepi** $M = \sqrt{G_x^2 + G_y^2}$ dan **sudut kemiringan garis** $\theta = \arctan2(G_y, G_x)$ (`0°`–`180°`). Misal $G_x=0{,}40$, $G_y=0{,}30$ → $M=0{,}50$ dan $\theta \approx 36{,}87^\circ$.
3. Gambar `64×64` dibagi menjadi petak-petak sel berukuran **`8×8` piksel** → terbentuk grid **`8×8 = 64` sel**. Di tiap sel, kekuatan tepi dikumpulkan ke **`9` keranjang arah (*bin*)** (`0–20°`, `20–40°`, ..., `160–180°`). Sudut $36{,}87^\circ$ masuk ke *bin* `20°–40°`.
4. Setiap **`2×2` sel** (`4` sel = `36` angka) digabung menjadi 1 **blok** dan dinormalisasi (**L2-Hys**: dibagi panjang vektornya, dipangkas maks. `0,2`, lalu dinormalisasi ulang) supaya tahan perubahan terang-gelap.
5. Pada grid `8×8` sel, blok `2×2` bisa bergeser sebanyak `7` langkah ke samping × `7` langkah ke bawah = **`49` blok**.  
   **Total fitur:** `49 blok × 4 sel × 9 arah` = **`1.764 angka`**!

### Bedah Kode (`Cell 14`)
- **`crop_patches_from_bgr(...)`:** Memotong semua kotak dari gambar BGR dengan tambahan margin luar **`8%`** (agar tepi bodi mobil/orang tidak terpotong mepet), mengubah ukurannya ke `64×64`, lalu mengonversinya ke RGB.
- **`extract_hog_cpu(patches_rgb)`:** Menghitung rumus HOG secara serentak (*vectorized*) di NumPy (gradien X/Y → pilih kanal warna terkuat per piksel → rata-rata histogram per sel `8×8` → penggabungan blok `2×2` → normalisasi `L2-Hys`).
- **`_hog_gpu_chunk(...)` & `extract_hog_gpu(...)`:** Menjalankan rumus matematika yang **100% sama persis** di PyTorch CUDA (GPU) dalam batch `512` patch. Jika VRAM GPU penuh (*OutOfMemoryError*), kode otomatis mengecilkan batch (`512 → 256 → ... → 32`) atau memindahkan sisa batch ke CPU agar program tidak pernah crash.
- **`extract_hog_batch(...)`:** Pintu masuk utama yang memilih GPU atau CPU, sekaligus memastikan hasil berdimensi `(N, 1764)` dan tidak mengandung angka rusak (`NaN`/`Inf`).

### Hasil Eksekusi Nyata (*Parity Check* / Uji Kemiripan Rumus)
Sebelum dipakai melatih SVM, kode melakukan **uji pembuktian matematika** membandingkan implementasi kita dengan pustaka resmi `skimage.feature.hog`:
- **CPU NumPy vs `skimage`:** `dim = 1764` | kemiripan kosinus (`min_cos`) = **`1.000000`** | beda maks = `0.000000`.
- **GPU CUDA vs `skimage`:** `dim = 1764` | kemiripan kosinus (`min_cos`) = **`1.000000`** | beda maks = `0.000001`.
- Contoh potongan dan peta gradiennya disimpan di `hog_feature_examples.png`.

> **Kalimat Siap Presentasi:**  
> *"Setiap kotak kandidat dipotong ke 64×64 dan diringkas oleh HOG menjadi 1.764 angka pola tepi. Kami menulis implementasi GPU CUDA yang telah diuji kesamaannya dengan standar `skimage` dan mendapat kemiripan kosinus 1,000000."*

---

## Bagian 8: Melatih Linear SVM & *Hard Negative Mining* (`Cell 15–16`)

### Penjelasan Sederhana
Sekarang kita melatih sang "juri" (**Linear SVM**) dalam **2 putaran**.
- **Kenapa harus 2 putaran?** Di jalan raya, jumlah area *background* (aspal, pohon, gedung, tiang) jauh lebih banyak daripada mobil/orang. Di **Putaran 1**, juri belajar dari sampel acak. Tapi setelah Putaran 1 selesai, juri biasanya masih sering tertipu oleh benda mirip objek (misal tiang lampu yang mirip tiang rambu, atau bayangan di aspal yang mirip mobil).
- Di tahap **Hard Negative Mining (HNM)**, kita sengaja **mengumpulkan kotak-kotak background yang paling berhasil menipu model Putaran 1**, lalu memberikannya sebagai soal tambahan agar juri belajar ulang di **Putaran 2** supaya jauh lebih teliti!

### Cara Model Menilai Skor (`Cell 15`)
`LinearSVC` tidak mengeluarkan persentase peluang `0%–100%`, melainkan **jarak margin** ($\text{margin}_c = w_c \cdot x + b_c$) untuk masing-masing dari 7 kelas (`0=background`, `1=car`, ..., `6=bus`).  
Untuk mengukur seberapa yakin sebuah kotak adalah objek kelas $c$ dibanding latar belakang, kode menghitung **selisih margin**:
$$\text{skor\_deteksi}_c = \text{margin}_c - \text{margin}_{\text{background}}$$
Contoh di notebook: jika kotak tiang lampu (background, `IoU = 0,05`) mendapat `margin_traffic_sign = +0,62` dan `margin_background = -0,10`, maka `skor_deteksi = +0,62 - (-0,10) = +0,72` → inilah pengecoh berat (*hard negative*)!

### Bedah Kode (`Cell 16`)
1. **Persiapan & Pelatihan (`assign_proposal_labels`, `build_round1_dataset`, `fit_linear_svm`):**
   - **`assign_proposal_labels`:** Memberi label setiap proposal di `train`: `IoU >= 0,50` → kelas objek terkait; `IoU <= 0,30` → label `0` (`background`); `0,30 < IoU < 0,50` → `-1` (diabaikan).
   - **`build_round1_dataset`:** Mengambil maks. `1.400` positif per kelas dan `3.500` background acak dari `350` gambar `train`, lalu mengekstrak fitur HOG-nya.
   - **`fit_linear_svm`:** Melatih `LinearSVC(C=0.05, class_weight="balanced", dual=False, tol=1e-3, max_iter=2500)`. Parameter `class_weight="balanced"` memberi bobot lebih besar pada kelas langka seperti `bus` dan `truck`.
2. **Prediksi & Penilaian (`nms_per_class`, `score_image_proposals`, `predict_split`, `compute_ap_from_pr`, `compute_map50`):**
   - **`score_image_proposals`:** Untuk 1 foto → potong semua proposal → HOG → `decision_function` → hitung `margin_kelas - margin_bg` → ambil kelas dengan selisih tertinggi → rapikan dengan **`nms_per_class`** (`IoU_thr = 0,45`, maks `100` kotak).
   - **`compute_map50` & `compute_ap_from_pr`:** Menghitung **AP@0.5** per kelas (interpolasi *all-point* standar VOC2010+/COCO) dengan pencocokan ketat **1-to-1 greedy** (1 objek asli hanya boleh diklaim oleh 1 tebakan terbaik; tebakan ganda lain di objek yang sama langsung dihukum sebagai salah/FP), lalu menghasilkan **macro mAP@0.5** (rata-rata 6 kelas setara) dan **weighted mAP@0.5** (dibobot jumlah objek).
3. **Belajar dari Kesalahan (`mine_hard_negatives`):**
   - Mengambil hingga `150` foto `train` (`HNM_MAX_IMAGES`), memeriksa proposal `background` (`y == 0`) yang belum ada di Putaran 1 (`existing_neg_keys`), mencari hingga `20` pengecoh per gambar dengan skor `> -0,10` (diutamakan yang positif tertinggi), lalu mengambil hingga batas `3.500` (`HARD_NEG_CAP`) pengecoh terberat.
   - Menggabungkan pengecoh baru dengan data Putaran 1, melatih ulang **SVM Putaran 2**, lalu membandingkan skornya pada **Validation Set** untuk memilih model terbaik secara objektif.

### Hasil Eksekusi Nyata
- **Putaran 1:** `7.956` sampel (`bg: 3500`, `car: 1400`, `traffic sign: 1400`, `traffic light: 644`, `pedestrian: 560`, `truck: 263`, `bus: 189`) → latih `17,2 detik` (`12` iterasi, konvergen) → **`Val macro mAP@0.5 = 0,0164`** (`weighted = 0,0372`).
- **Hard Negative Mining:** Menjaring **`2.992` sampel pengecoh baru**.
- **Putaran 2:** `10.948` sampel (`7.956 + 2.992`) → latih `28,8 detik` (`13` iterasi, konvergen) → **`Val macro mAP@0.5` naik ke `0,0202`** (`weighted = 0,0392`, naik **+23%** relatif!).
- Model **Putaran 2 (+Hard Negative Mining)** otomatis terpilih, dan grafiknya disimpan ke `svm_training_hard_mining.png`.

> **Kalimat Siap Presentasi:**  
> *"SVM dilatih dua putaran. Hard Negative Mining menjaring 2.992 kotak background yang paling mengecoh model Putaran 1 lalu melatih ulang model di Putaran 2—hasilnya mAP validasi naik dari 0,0164 menjadi 0,0202."*

---

## Bagian 9: NMS & Mengunci Batas Skor (`Threshold`) di Data Validasi (`Cell 17–18`)

### Penjelasan Sederhana
Di sistem ini ada dua tahap penyaringan kotak:
1. **NMS (*Non-Maximum Suppression*):** Membuang kotak ganda yang menumpuk pada benda yang sama (contoh di `Cell 17`: ada 2 kotak `car` yang tumpang-tindih `IoU = 0,74 >= 0,45`, maka kotak skor `+1,40` dipertahankan dan kotak `+0,95` dihapus; sementara kotak `pedestrian` di dekatnya tetap disimpan karena NMS bekerja terpisah per kelas / *class-wise*).
2. **Threshold (`T*`):** Membuang tebakan yang skor keyakinannya terlalu rendah. Angka batas `T*` **tidak boleh dicari di data `test`** (itu curang!). Maka kita mencarinya di data **`val` (`80` foto)**, lalu **menguncinya** ke dalam file model sebelum menyentuh data `test`.

### Bedah Kode (`Cell 18`)
- **`precision_recall_f1(preds, records, score_thr, iou_thr=0.50)`:** Untuk suatu nilai `score_thr`, hanya kotak dengan `scores >= score_thr` yang diloloskan, lalu dihitung **TP** (tebakan benar), **FP** (salah tebak), **FN** (objek terlewat), **Precision**, **Recall**, dan **F1-Score** per kelas maupun gabungan (`ALL (micro)`).
- **Sweep 35 Kandidat Threshold (`thr_grid`):** Membuat rentang 35 angka batas dari `q_low` (kuantil 25% skor val) hingga `q_high` (kuantil 99,5% skor val), menguji semuanya pada `VAL_DETS`, lalu memilih `T*` dengan **micro-F1 tertinggi**.
- **Penguncian Bundel (`classic_hog_svm_bundle.joblib`):** Menyimpan `BEST_SVM`, `BEST_THR`, `CLASSES`, `CHOSEN_ROUND`, dan parameter HOG ke dalam satu berkas `.joblib`.

### Hasil Eksekusi Nyata
- Batas keyakinan optimal terkunci: **`T* = +0,701`**.
- Performa pada `Validation` dengan `T* = +0,701`: **`Precision = 0,062` | `Recall = 0,097` | `F1 = 0,075`**.
- Grafik kurva pemilihan ambang disimpan ke `validation_threshold_sweep.png`.

> **Kalimat Siap Presentasi:**  
> *"Kami menyapu 35 kandidat threshold pada 80 foto validasi dan mengunci nilai optimal T* = +0,701 ke dalam file `.joblib`, sehingga data test tetap murni steril."*

---

## Bagian 10: Ujian Akhir pada Test Set (`Cell 19–20`)

### Penjelasan Sederhana
Inilah momen ujian sesungguhnya: model dan angka batas `T* = +0,701` dimuat ulang dari file `.joblib`, lalu diuji pada **160 foto baru** (`test`) yang tidak pernah disentuh saat pelatihan maupun pemilihan threshold.

### Bedah Perbedaan `mAP@0.5` vs `Precision / Recall / F1` (`Cell 19`)
- **`AP@0.5` & `mAP@0.5`:** Mengukur kualitas **peringkat skor secara keseluruhan** dari skor tertinggi hingga terendah (tanpa dipotong `T*`). Semakin banyak tebakan benar berada di peringkat skor teratas, semakin tinggi AP-nya.
- **`Precision, Recall, F1`:** Mengukur kinerja **operasional nyata** ketika sistem hanya menampilkan kotak yang skornya $\ge T^*$ (`+0,701`):
  - **Precision:** Dari semua kotak yang ditampilkan sistem, berapa persen yang benar objek? ($\frac{TP}{TP+FP}$)
  - **Recall:** Dari semua objek asli yang ada di jalan, berapa persen yang berhasil ditemukan? ($\frac{TP}{TP+FN}$)
  - **F1:** Nilai keseimbangan antara Precision dan Recall ($\frac{2 \times P \times R}{P + R}$).

### Bedah Kode (`Cell 20`)
1. Memuat `classic_hog_svm_bundle.joblib` → mengambil `LOCKED_SVM` dan `LOCKED_THR = +0,701`.
2. Menjalankan `predict_split(test_recs, test_props, LOCKED_SVM)` untuk 160 gambar `test` (`1` di antaranya adalah gambar kosong tanpa 6 objek target).
3. Menghitung `compute_map50` dan `precision_recall_f1` pada `T* = +0,701`.
4. Menyimpan tabel rapor lengkap ke **`metrics/test_metrics_per_class.csv`** dan 50 sampel prediksi teratas ke **`predictions/sample_test_predictions.json`**.

### Hasil Eksekusi Nyata (Rapor Resmi `160` Foto Test, `1.876` Objek Asli)
- **mAP@0.5 Macro (rata-rata 6 kelas):** **`0,0150` (`1,5%`)**
- **mAP@0.5 Weighted (dibobot jumlah objek):** **`0,0271` (`2,7%`)**
- **Operasional pada `T* = +0,701`:** **`TP = 152`** | **`FP = 2.777`** | **`FN = 1.724`** → **`Precision = 0,052` | `Recall = 0,081` | `F1 = 0,063`**

**Rincian Per Kelas (`test_metrics_per_class.csv`):**
| Kelas | Jumlah Objek Asli (`n_GT`) | `AP@0.5` | `TP` | `FP` | `FN` | `Precision` | `Recall` | `F1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`traffic sign`** | 279 | **0,053** | 43 | 524 | 236 | 0,076 | **0,154** | **0,102** |
| **`car`** | 1.231 | **0,028** | **93** | 544 | 1.138 | **0,146** | 0,076 | 0,100 |
| `traffic light` | 158 | 0,005 | 6 | 234 | 152 | 0,025 | 0,038 | 0,030 |
| `truck` | 63 | 0,002 | 4 | 528 | 59 | 0,008 | 0,063 | 0,013 |
| `pedestrian` | 119 | 0,001 | 5 | 461 | 114 | 0,011 | 0,042 | 0,017 |
| `bus` | 26 | 0,000 *(0,0002)* | 1 | 486 | 25 | 0,002 | 0,038 | 0,004 |

> **Fakta Menarik untuk Presentasi:**  
> Meskipun `car` punya jumlah TP terbanyak (`93` mobil benar terdeteksi dan Precision tertinggi `0,146`), **`traffic sign` justru mencetak `AP@0.5` tertinggi (`0,053`) dan `F1` tertinggi (`0,102`)** karena bentuk rambu lalu lintas relatif konsisten (kotak/segitiga/lingkaran) saat dipadatkan menjadi `64×64`. Sebaliknya, `bus`, `pedestrian`, dan `truck` hampir gagal total karena sampel latih sedikit dan proporsi bentuknya terdistorsi ketika dipaksa menjadi persegi `64×64`.

---

## Bagian 11: Analisis Siang/Malam/Cuaca & Diagnosis Kesalahan (`Cell 21–22`)

### Penjelasan Sederhana
Mengetahui nilai akhir rendah saja tidak cukup; seorang peneliti harus membuktikan **di kondisi jalan seperti apa model bekerja lebih baik atau lebih buruk**, serta melihat langsung wujud kotak prediksi di foto.

### Bedah Kode (`Cell 22`)
1. **`evaluate_by_attribute(dets, records, attr, values, min_images=5)`:**
   - Memecah 160 gambar `test` menurut **`timeofday`** (`daytime`, `night`, `dawn/dusk`) dan **`weather`** (`clear`, `overcast`, `partly cloudy`, `rainy`, `snowy`).
   - Menghitung `mAP@0.5`, `Precision`, `Recall`, dan `F1` tiap kelompok, sekaligus menandai kelompok berisi `< 20` gambar sebagai `"sampel kecil (<20 img)"` agar tidak disimpulkan berlebihan.
   - Menyimpan tabel **`metrics/test_metrics_by_condition.csv`** dan grafik **`figures/condition_map50.png`**.
2. **Visualisasi `Sebelum NMS vs Sesudah NMS` (`before_after_nms.png`):**
   - Memanggil `score_image_proposals(..., return_raw=True)` pada 1 foto test untuk memperlihatkan secara nyata bagaimana puluhan kotak tumpang-tindih sebelum NMS diringkas oleh *Class-wise NMS*.
3. **`classify_image_tp_fp(...)` & Galeri Contoh (`prediction_examples_tp_fp_fn.png`):**
   - Membandingkan gambar **Ground Truth** vs **Prediksi Akhir (`T* = +0,701`)** pada foto siang, malam, dan kondisi lain.
   - Mewarnai tiap kotak prediksi: **Hijau (`#00e676`) = Benar (TP)** dan **Oranye (`#ff9800`) = Salah Tebak (FP)**, lengkap dengan hitungan `TP`, `FP`, dan `FN` di judul gambar.

### Temuan Penting dari Angka Nyata (`test_metrics_by_condition.csv`)
| Kondisi | Jumlah Foto | Jumlah GT | `mAP@0.5` | `Precision` | `Recall` | `F1` | Catatan |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `night` (malam) | 63 | 632 | **0,031** | **0,077** | 0,065 | **0,070** | cukup |
| `daytime` (siang) | 83 | 1.044 | **0,013** | 0,047 | **0,093** | 0,063 | cukup |
| `dawn/dusk` | 14 | 200 | 0,011 | 0,041 | 0,070 | 0,052 | sampel kecil |
| `clear` (cerah) | 80 | 875 | 0,019 | 0,059 | 0,077 | 0,066 | cukup |
| `rainy` / `snowy` / `partly cloudy` / `overcast` | 12 / 17 / 17 / 18 | 142–242 | 0,011–0,024 | — | — | 0,050–0,090 | sampel kecil |

**Mengapa `night` (`0,031`) justru lebih tinggi daripada `daytime` (`0,013`)?** *(Wajib dijelaskan saat presentasi karena berlawanan dengan tebakan umum!)*
1. **Bias Data Latih (dari Bagian 5):** `56%` foto di data `train` adalah kondisi **malam** (`196` dari `350` foto), sedangkan siang hanya `23%` (`80` foto). Jadi model jauh lebih sering berlatih pada suasana malam.
2. **Gangguan Tepi (*Edge Clutter*) di Siang Hari:** Pada siang hari, gedung, rambu lain, pohon, dan bayangan tajam menghasilkan ribuan garis tepi latar belakang yang mengecoh HOG. Pada malam hari, langit dan pinggiran jalan yang gelap meredam gangguan latar belakang sehingga siluet dan lampu kendaraan terlihat lebih kontras.

> **Kalimat Siap Presentasi:**  
> *"Meskipun secara teori malam hari sulit, hasil uji justru menunjukkan `night` (mAP 0,031) lebih tinggi dari `daytime` (0,013). Alasannya ada dua: 56% data latih kami memang malam hari, dan latar belakang malam yang gelap mengurangi gangguan garis tepi bagi HOG."*

---

## Bagian 12: Pengukuran Kecepatan, Uji Integritas Rumus, & Ekspor (`Cell 23–24`)

### Penjelasan Sederhana
Bagian terakhir menjawab dua pertanyaan penting sebelum presentasi ditutup:
1. **"Berapa kecepatan tiap tahap sistem ini? Mana yang paling lambat?"**
2. **"Dari mana kita yakin tidak ada salah ketik (*bug*) di rumus IoU, NMS, AP, dan pembagian data?"**

### Bedah Kode & Hasil (`Cell 24`)

#### 1. `run_stage_benchmark(records, proposals_list, svm, n_bench=20)`
Mengukur rata-rata waktu eksekusi setiap tahap pada **`20` gambar `test`** yang sama (`650` proposal/gambar):
| Tahap Pipeline | Perangkat | Waktu / Gambar | Porsi Waktu |
| :--- | :--- | :---: | :---: |
| 1. **Selective Search** | CPU (OpenCV C++) | **`1.200,34 ms`** | **80,4%** *(terlambat)* |
| 2. Potong & Resize `64×64` | CPU (OpenCV) | `33,61 ms` | 2,3% |
| 3. **Ekstraksi HOG (`1.764` dim)** | **GPU GTX 1650 Max-Q** | **`201,82 ms`** *(CPU: `586,72 ms`)* | 13,5% |
| 4. **Skoring `LinearSVC`** | CPU (`scikit-learn`) | **`5,88 ms`** *(tercepat)* | 0,4% |
| 5. Class-wise NMS | CPU (NumPy) | `51,88 ms` | 3,5% |
| **TOTAL End-to-End (Aktif)** | **Hybrid CPU + GPU HOG** | **`1.493,53 ms` (`0,67 FPS`)** | **100%** |
| *Total jika CPU-only* | *CPU saja* | *`1.878,43 ms` (`0,53 FPS`)* | — |

- **Percepatan GPU pada HOG:** GPU CUDA memangkas waktu HOG dari `586,7 ms` menjadi `201,8 ms` (**`2,9×` lebih cepat**, termasuk transfer data RAM ↔ VRAM), dengan `0` kali *out-of-memory*.
- Namun kecepatan total tetap **`0,67 FPS`** (~1,5 detik per frame) karena **80,4% waktu habis di Selective Search CPU**—sehingga metode ini belum mampu berjalan *real-time* untuk video kamera mobil (bandingkan dengan baseline *deep learning* `SSDLite320 MobileNetV3-Large` di proyek ini yang mencapai `23,87 FPS` dengan `mAP@0.5 = 0,0974`).

#### 2. `run_unit_self_tests()` — Uji Mandiri Bebas Bug
Program menguji dirinya sendiri menggunakan contoh kecil yang jawabannya sudah dihitung tangan:
- **Uji IoU:** Memastikan irisan `[0,0,10,10]` vs `[5,0,15,10]` tepat `50/150 = 0,333333`, kotak terpisah = `0`, dan kotak hanya bersentuhan tepi = `0`.
- **Uji NMS:** Memastikan 2 kotak `car` yang bertumpuk digabung menjadi 1, sedangkan 1 kotak kelas lain (`pedestrian`) di posisi sama tetap dipertahankan.
- **Uji AP & Pencocokan 1-to-1 GT:** Jika 1 objek asli didekati 2 tebakan sekaligus (`skor 2,0` & `skor 1,0`), tepat **`1` dihitung TP** dan **`1` lagi dihitung FP**, dengan `AP = 1,0`.
- **Uji Anti-Leakage:** Memastikan `LOCKED_THR` di tahap test persis sama dengan `best_thr` yang dikunci dari validasi.
- **Hasil:** **`Self-Test Unit & Integritas: SEMUA LULUS`**.

#### 3. `collect_hardware_info()` & Pengemasan Akhir
- Menyimpan seluruh rangkuman metrik, benchmark, dan spesifikasi perangkat ke **`outputs/classic_hog_svm/summary.json`**.
- Menyimpan grafik waktu tahap ke **`figures/benchmark_stages.png`**.
- Mengemas seluruh isi `outputs/classic_hog_svm/` ke arsip siap unduh **`hasil_classic_hog_svm_bdd100k.zip`**.

> **Kalimat Siap Presentasi:**  
> *"Sistem berjalan di 0,67 FPS karena 80,4% waktu (1,2 detik per gambar) habis di Selective Search CPU, sementara GPU CUDA mempercepat HOG 2,9 kali lipat. Seluruh rumus IoU, NMS, AP, dan isolasi test set juga sudah lolos uji unit otomatis."*

---

## Ringkasan 5 Poin Tajam untuk Menjawab Pertanyaan Penguji

| Pertanyaan yang Sering Muncul | Jawaban Singkat, Logis, & Berbasis Bukti Notebook |
| :--- | :--- |
| **1. Mengapa `mAP@0.5` metode klasik hanya `0,015`?** | Ada **3 penyebab utama**: *(a)* **Selective Search `480×270`** hanya menangkap **`35,3%`** objek asli di `val`, sehingga `64,7%` objek hilang sebelum dinilai SVM; *(b)* Semua objek—baik pejalan kaki yang tinggi kurus maupun bus yang memanjang—dipaksa menjadi persegi **`64×64`**, sehingga bentuk aslinya gepeng/terdistorsi; *(c)* Ketimpangan data (`car` 2.736 vs `bus` 60) dan HOG tidak mampu memahami konteks lingkungan sekitar seperti jaringan saraf CNN. |
| **2. Kenapa kelas `traffic sign` paling tinggi (`0,053`), sedangkan `bus` (`0,000`) dan `truck` (`0,002`) hampir nol?** | Rambu lalu lintas (`279` di test) punya bentuk geometris sederhana dan cukup simetris saat dipadatkan menjadi kotak `64×64`. Sebaliknya, `bus` dan `truck` jumlah contohnya sangat langka (**`60` & `88` di train; `26` & `63` di test**), dan bentuk kotak tepinya sering tertukar dengan `car` atau latar belakang setelah dipaksa menjadi persegi `64×64`. |
| **3. Apa bukti bahwa *Hard Negative Mining* di Bagian 8 benar-benar berguna?** | HNM menyaring **`2.992` kotak background tersulit** yang sempat mengecoh model Putaran 1 (`skor > -0,10`). Setelah dilatih ulang di Putaran 2 (`10.948` sampel), **`Val mAP@0.5` naik dari `0,0164` menjadi `0,0202`** (`+23%` relatif). |
| **4. Mengapa performa test pada malam hari (`0,031`) justru lebih tinggi daripada siang hari (`0,013`)?** | Karena **`56%` foto data latih (`196/350`) adalah malam hari** (siang hanya `23%`), ditambah latar belakang malam yang gelap mengurangi gangguan garis tepi (*edge clutter*) dari pohon/bangunan sehingga kontur lampu kendaraan lebih kontras untuk HOG. |
| **5. Tahap mana yang paling lambat, paling cepat, dan apa dampak GPU?** | Paling lambat adalah **Selective Search CPU (`1.200,3 ms`, 80,4% waktu)**; paling cepat adalah **Skoring LinearSVC (`5,9 ms`)**. GPU **GTX 1650 Max-Q** mempercepat HOG dari `586,7 ms` → `201,8 ms` (**`2,9×` lebih cepat**), namun kecepatan total tetap **`0,67 FPS` (`1.493,5 ms/gambar`)** karena bottleneck ada di Selective Search CPU. |
