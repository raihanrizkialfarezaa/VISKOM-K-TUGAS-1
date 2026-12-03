# Cheatsheet Presentasi & Pertahanan Sidang: Deteksi Objek Klasik BDD100K (Kelompok 5)
> **Urut persis mengikuti layar:** `VISKOM_K5_SelectiveSearch_HOG_SVM_BDD100K.ipynb` (Pembuka + Bagian `1` sampai `12`).

### Cara Pakai Cepat Saat Share Screen (4 Penanda Visual)
- **`🎙️ UCAPKAN`** $\rightarrow$ **Kalimat utama untuk dibaca penuh** menjelaskan tahap tersebut secara mengalir.
- **`📊 DATA & BACA LAYAR`** $\rightarrow$ **Angka, tabel, & cara baca gambar/grafik** yang sedang ditunjuk di layar.
- **`💡 KONSEP`** $\rightarrow$ **Penjelas singkat istilah/algoritma** (baca bila audiens/dosen butuh definisi).
- **`🛡️ ANTI-SKAKMAT`** $\rightarrow$ **Disclaimer & jawaban tajam** untuk mengantisipasi pertanyaan dosen killer.

---

> **🎙️ UCAPKAN (Pembuka 20 Detik ke Audiens):**
> *"Di proyek ini kami membangun detektor **6 kelas objek jalan raya** (`car`, `pedestrian`, `traffic sign`, `traffic light`, `truck`, `bus`) pada foto kamera dashcam **BDD100K**—**tanpa Deep Learning** (tanpa CNN atau YOLO). Sistem bekerja dalam **4 tahap klasik berurutan** yang setiap langkahnya bisa diaudit: **(1) Selective Search** mengusulkan maks. **650 kotak kandidat (proposal)** per foto, **(2) HOG** mengubah tiap kotak menjadi **1.764 angka pola garis tepi**, **(3) Linear SVM** mengklasifikasikan isinya (6 objek vs `background`), lalu **(4) Class-wise NMS & Threshold `T*`** membuang kotak duplikat dan deteksi yang skornya masih lemah."*

---

## Peta Data & Kamus 7 Istilah Kunci

- **📊 Bentuk Data Mentah:** Pasangan **citra `.jpg`** (`1280×720` px) dan **anotasi `.json`** (nama file, metadata `timeofday` & `weather`, koordinat kotak `box2d`, serta kategori objek).
- **📊 Pembagian 590 Gambar (Tanpa Irisan):** **350 `Train`** (melatih model) | **80 `Validation`** (memilih model & mengunci threshold terbaik) | **160 `Test`** (ujian akhir yang disegel sampai evaluasi final).

| Istilah | Penjelasan Singkat (Bahasa Mudah) | Patokan di Proyek Ini |
|---|---|---|
| **Ground Truth (GT)** | Kotak kunci jawaban asli buatan manusia dari file `.json` | **1.876 objek GT** di 160 gambar `Test` |
| **Region Proposal** | Kotak tebakan lokasi awal—baru menduga *"ada objek"*, belum tahu kelasnya | Maks. **650 kotak/gambar** dari Selective Search |
| **IoU** | Rasio tumpang-tindih kotak prediksi vs GT (`0` = pisah, `1` = identik) | **`IoU >= 0,50`** dianggap tepat mengenai objek |
| **HOG** | Ringkasan **arah & ketajaman garis tepi** (bentuk) tanpa bergantung warna cat | 1 potongan `64×64` px $\rightarrow$ **1.764 angka** |
| **Margin Score (SVM)** | Seberapa jauh skor kelas objek tertinggi mengungguli skor `background` | **Bukan probabilitas (`0..1`)!** Bisa negatif atau `> 1` |
| **NMS & Threshold `T*`** | **NMS:** hapus kotak ganda pada kelas sama. **`T*`:** batas minimal skor tampil | `NMS_IOU = 0,45`; hanya skor **`>= +0,701`** ditampilkan |
| **`mAP@0.5` vs `P/R/F1`** | **`mAP@0.5`:** nilai ranking *seluruh* skor tanpa `T*`. **`P/R/F1`:** performa nyata di `T*` | `Test`: `mAP = 0,0150` \| `P=0,052, R=0,081, F1=0,063` |

---

## Alur Presentasi per Bagian (Sesuai Urutan Layar Notebook)

### Pembuka · Gambaran Umum & Peran CPU vs GPU (`Cell 0` — Atas Notebook)
- **🎙️ UCAPKAN:** *"Sebelum masuk kode, bagian atas ini merangkum 4 tahap klasik sekaligus pembagian perangkatnya: CPU menangani tahap berbasis graf dan optimasi (Selective Search, pemotongan gambar, training Linear SVM, dan NMS), sedangkan GPU CUDA dipakai khusus mempercepat hitungan matriks HOG secara paralel—dan otomatis beralih ke CPU jika tidak ada GPU."*

### 1. Persiapan dan Instalasi Dependensi (`Cell 1–2` / Sel Kode 1)
- **🎙️ UCAPKAN:** *"Langkah pertama memastikan seluruh pustaka Python inti siap tanpa menginstal ulang paket yang sudah ada, lalu menjalankan tes singkat pada modul Selective Search untuk memastikan pustakanya aktif."*
- **📊 DATA & BACA LAYAR:** Output **`Verifikasi OpenCV 5.1.0 + Selective Search: OK`** menandakan semua library siap tanpa konflik.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa pakai `opencv-contrib-python-headless`, bukan `opencv-python` biasa?"* $\rightarrow$ Modul `ximgproc.segmentation` tempat Selective Search berada hanya ada di paket `contrib`, dan varian `-headless` aman berjalan tanpa dependensi GUI desktop/X11.

### 2. Konfigurasi Terpusat (`CFG`), Portabilitas Path, dan Deteksi Perangkat (`Cell 3–4` / Sel Kode 2)
- **💡 KONSEP (`CFG`):** Kelas *configuration* terpusat yang menyatukan seluruh parameter eksperimen agar tidak ada angka tercecer (*magic numbers*) dan *cache* otomatis berubah bila setelan diganti.
- **🎙️ UCAPKAN:** *"Seluruh aturan eksperimen dikunci dalam satu kelas `CFG` dengan profil default `standard`—350 gambar train, 80 validation, 160 test, ukuran gambar kerja 640×360, dan `seed=42` agar hasil 100% konsisten. GPU juga langsung diuji alokasi memorinya sebelum dipakai."*
- **📊 DATA & BACA LAYAR:** Berjalan di **Windows lokal**, GPU **`NVIDIA GeForce GTX 1650 Max-Q (4.0 GB VRAM)`** aktif, dan **tabel `stage_df`** menegaskan **hanya Tahap 3 (HOG) yang memakai GPU**.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa bukan semua tahap di GPU & kenapa pilih profil `standard`?"* $\rightarrow$ Selective Search berbasis graf OpenCV dan `LinearSVC` LIBLINEAR memang berbasis CPU; hanya ekstraksi HOG pada ratusan potongan gambar (*patch*) seragam 64×64 yang cocok diproses paralel di CUDA. Profil `standard` dipilih sebagai kompromi waktu karena Selective Search makan ~1,25 detik/gambar dan stok `train` lokal pun hanya 1.154 gambar.

### 3. Pengunduhan dan Penelusuran Dataset BDD100K (`Cell 5–6` / Sel Kode 3)
- **🎙️ UCAPKAN:** *"Di sini dataset BDD100K diunduh lewat `kagglehub`—otomatis memakai cache lokal jika sudah ada—lalu folder citra dan anotasi JSON untuk `train` dan `val` dipetakan."*
- **📊 DATA & BACA LAYAR:** Ditemukan **`1.160` file `train_img`** (`train_json` **`1.451,2 MB`**) dan **`10.000` file `val_img`** (`val_json` **`208,3 MB`**), semuanya `OK=True`.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa folder `test` resmi dilewati dan `train_img` cuma 1.160 (bukan 70.000)?"* $\rightarrow$ Folder `test` resmi BDD100K **tidak memiliki file label JSON publik**, sehingga tak bisa dievaluasi. Salinan Kaggle ini juga hanya menyertakan 1.160 foto `train` meski `train_json`-nya lengkap, sehingga folder `val` (`10.000` foto) nanti kita pecah terpisah menjadi `Validation` dan `Test`.

### 4. Pembersihan Anotasi dan Pembagian Data — Anti Data Leakage (`Cell 7–8` / Sel Kode 4)
- **💡 KONSEP (*Data Leakage*):** Kebocoran data uji ke tahap pelatihan/penyetelan yang membuat skor evaluasi bagus secara semu.
- **🎙️ UCAPKAN:** *"Dari file JSON, kami hanya mengambil kotak `box2d` untuk 6 kelas target dengan menggabungkan `'person'` ke `'pedestrian'`, memperbaiki koordinat terbalik (misalnya `x2 < x1`) atau yang keluar batas gambar, membuang kotak objek bersisi di bawah 16 piksel, menskalakan ke 640×360, serta tetap mempertahankan empty images. Pembagian datanya steril: 350 Train diambil acak dari kumpulan data `train`, lalu 10.000 data `val` diacak dulu dan dipotong terpisah menjadi 80 Validation dan 160 Test dengan pengecekan otomatis (`assert`) untuk memastikan 0 gambar kembar."*
- **📊 DATA & BACA LAYAR:** Kumpulan `train = 1.154` (`6.366` kotak mini dibuang = 30,7%) dan `val = 10.000` (`59.504` dibuang = 32,4%) $\rightarrow$ split bersih **`350 / 80 / 160`**.
- **🛡️ ANTI-SKAKMAT:** *"Buang ~31% kotak mini bukannya curang? Kenapa *empty images* disimpan & `Test` 2× lebih besar dari `Validation`?"* $\rightarrow$ Kotak `< 16 px` pada gambar asli (`1280×720`) menyusut jadi `< 8 px` pada ukuran kerja `640×360`—lebih kecil dari satu *cell* HOG (`8×8` px)—sehingga tak punya pola tepi; batasan ini kami nyatakan terbuka (evaluasi berlaku untuk objek `>= 16 px`). *Empty images* disimpan untuk menguji *false positive* di adegan tanpa objek, dan `Test` dibuat 2× `Validation` (`160` vs `80`) agar statistik per kelas & cuaca lebih stabil.

### 5. Eksplorasi Data (EDA) dan Verifikasi Visual Ground Truth (`Cell 9–10` / Sel Kode 5)
- **💡 KONSEP (EDA):** *Exploratory Data Analysis*—pemeriksaan distribusi kelas, kondisi waktu, dan akurasi kotak label sebelum melatih model agar potensi bias terbaca sejak awal.
- **🎙️ UCAPKAN:** *"Sebelum melatih model, kami melakukan EDA dan menemukan dua ketimpangan besar: ketimpangan jumlah kelas hingga 45,6 kali lipat antara mobil dan bus, serta pergeseran waktu siang-malam antara data latih dan data uji. Tiga foto contoh di bawah memastikan konversi koordinat GT sudah menempel presisi pada objeknya."*
- **📊 DATA & BACA LAYAR:**
  - **`eda_distributions.png` (Kiri — Kelas):** Di `Train` (`4.483` objek), `car` mendominasi (**`2.736`**) vs `truck` (`88`) dan `bus` (**`60`**) $\rightarrow$ rasio **`45,6×`**.
  - **`eda_distributions.png` (Kanan — Waktu):** ***Domain shift* tajam (perbedaan kondisi latih vs uji):** **`56,0%` `Train` (`196`) adalah malam (`night`)**, sedangkan `Validation` (`57,5%`) dan `Test` (`51,9%` = `83`) mayoritas **siang (`daytime`)**.
  - **`sample_ground_truth.png`:** Kotak GT menempel presisi di objek $\rightarrow$ bukti skala `×0,5` dan `BGR->RGB` akurat.
- **🛡️ ANTI-SKAKMAT:** *"Risiko *class imbalance* `45,6×` apa & bagaimana solusinya?"* $\rightarrow$ Model akan bias ke `car`. Di Section 8 kita menahannya lewat batas sampel per kelas (`cap 1.400`) + `class_weight="balanced"` pada `LinearSVC`.

### 6. Selective Search: Pembangkitan Kandidat Objek & Hitung Manual (`Cell 11–12` / Sel Kode 6)
- **💡 KONSEP (*Region Proposal* & *Selective Search*):** *Region proposal* adalah kotak kandidat lokasi sebelum diketahui kelasnya. **Selective Search** memecah citra menjadi *superpixel* homogen lalu menggabungkannya secara hierarkis (*bottom-up*) berdasarkan kemiripan warna, tekstur, ukuran, dan kecocokan ruang (*fill*)—jauh lebih hemat daripada *sliding window* ratusan ribu kotak.
- **🎙️ UCAPKAN:** *"Selective Search dijalankan pada resolusi 480×270 mode `fast` untuk menghasilkan maksimal 650 proposal per gambar, lalu diskala 4/3 kali ke 640×360 dan disimpan dalam cache. Contoh manual di markdown menunjukkan konversi koordinat dan IoU 0,333 yang masuk zona abu-abu 0,30–0,50 (setengah kena, batasnya rancu) sehingga diabaikan saat latih. Temuan terpenting: recall proposal di Validation hanya 35,3%—berarti 64,7% objek sudah gugur sebelum masuk tahap berikutnya."*
- **📊 DATA & BACA LAYAR:** `[Cache HIT]` 3 split; rata-rata **`~650` proposal/gambar**, **`Recall Proposal Validation = 35,3%`**. Di **`selective_search_examples.png`** (GT kiri vs 40 proposal teratas kanan): baris 1 hanya **2 kotak hijau** (`IoU >= 0,5`) dari 40; baris 2 **0/40 hijau** (kotak kuning hanya menangkap potongan seperti teks di badan bus sehingga `IoU < 0,5`).
- **🛡️ ANTI-SKAKMAT:** *"Kenapa `480×270` & maks. `650`, & kenapa GT disuntik (`inject_gt=True`) ke `Train` tapi tidak ke `Validation`/`Test`?"* $\rightarrow$ `480×270` dan `650` kotak adalah kompromi waktu komputasi (~1,25 detik/gambar). GT hanya diselipkan di `Train` agar kelas langka (`bus`) punya contoh utuh saat belajar; di `Validation`/`Test` wajib `False` (100% murni keluaran Selective Search) tanpa bocoran GT.

### 7. Ekstraksi Fitur HOG: Konsep Dasar & Hitung Manual (`Cell 13–14` / Sel Kode 7)
- **💡 KONSEP (HOG):** *Histogram of Oriented Gradients*—ekstraktor fitur bentuk klasik yang merangkum **arah dan ketajaman gradien garis tepi** di petak lokal, sehingga stabil terhadap perbedaan warna cat dan perubahan cahaya.
- **🎙️ UCAPKAN:** *"Setiap kotak diberi padding konteks 8%, diseragamkan menjadi 64×64, diredam perbedaan terang-gelapnya dengan akar kuadrat, lalu dihitung arah garis tepinya ke dalam 9 kelompok sudut (orientasi 0°–180°) pada grid 8×8 cell dan dinormalisasi `L2-Hys` per blok 2×2 menjadi vektor 1.764 fitur. Uji paritas membuktikan versi GPU CUDA kami identik 100% secara matematis dengan CPU dan `skimage`."*
- **📊 DATA & BACA LAYAR:** Parity CPU & GPU vs `skimage` sama-sama **`min_cos = 1,000000`** (kemiripan kosinus 1,0 = identik; `max_diff <= 0,000001`). Di **`hog_feature_examples.png`** (`64×64` atas vs peta gradien `inferno` bawah): 3 `traffic light` di atas buram/silau tetapi peta HOG-nya tetap membentuk **pola cincin konsisten**; `traffic sign` `"25"` membentuk **bingkai persegi kuning tegas**.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa HOG bukan RGB mentah, & apa kelemahan `64×64`?"* $\rightarrow$ RGB mentah sensitif terhadap warna cat & bayangan, sedangkan HOG fokus pada siluet tepi (`sqrt` + `L2-Hys` meredam silau). Kelemahannya: memaksa semua kotak ke persegi `64×64` mendistorsi *aspect ratio* (`bus`/`pedestrian` gepeng), memburamkan objek kecil, dan membuang informasi warna lampu lalu lintas.

### 8. Pelatihan Linear SVM dan *Hard Negative Mining* (`Cell 15–16` / Sel Kode 8)
- **💡 KONSEP (Linear SVM & HNM):** **`LinearSVC`** mencari bidang pemisah (*hyperplane*) ber-margin selebar mungkin di ruang 1.764 fitur dengan skema *One-vs-Rest* (`background` + 6 kelas). ***Hard Negative Mining* (HNM)** melatih model 2 putaran dengan menjaring kotak `background` yang paling menipu model Putaran 1 untuk dijadikan bahan latih ulang Putaran 2.
- **🎙️ UCAPKAN:** *"Skor deteksi dihitung dari selisih `margin kelas objek tertinggi − margin background`—jadi skor tinggi berarti kotak itu jauh lebih mirip suatu kelas objek dibanding latar belakang, seperti contoh tiang lampu dengan skor keliru +0,72 di layar. Pada Putaran 1 kami melatih 7.956 patch dengan background acak, lalu HNM memindai 150 gambar train dan menjaring 2.992 pengecoh tersulit sehingga Putaran 2 berlatih dengan 10.948 patch dan menaikkan mAP validasi sebesar 23% relatif."*
- **📊 DATA & BACA LAYAR:** Putaran 1 (`7.956` patch, `12` iter) $\rightarrow$ `Val mAP = 0,0164` (`weighted 0,0372`). HNM tambah **`2.992` pengecoh** $\rightarrow$ Putaran 2 (`10.948` patch, `13` iter) $\rightarrow$ **`Val mAP = 0,0202`** (`weighted 0,0392`, **+23% relatif**, otomatis terpilih). Di **`svm_training_hard_mining.png`**, kiri menunjukkan hanya batang `background` yang melonjak hampir 2× (`3.500 -> 6.492`).
- **🛡️ ANTI-SKAKMAT:** *"Kenapa `LinearSVC` bukan neural network, kenapa tak ada kurva *loss vs epoch*, & apa efek samping HNM?"* $\rightarrow$ Jalur klasik non-DL; `LinearSVC` menyelesaikan optimasi konveks (langsung mencari titik minimum global hingga konvergen, bukan bertahap per *epoch* SGD), `dual=False` (primal) lebih cepat saat sampel (`~8–11 ribu`) > fitur (`1.764`), plus `C=0,05` (regularisasi kuat agar margin lebar dan anti-*overfitting*). Efek sampingnya: saat `background` naik 2× dengan `class_weight="balanced"`, penalti kelas langka `bus` ikut melonjak sehingga model agresif menebak `bus`/`truck` (memicu banyak FP di Section 10).

### 9. Non-Maximum Suppression (NMS) dan Penentuan Threshold pada Validation (`Cell 17–18` / Sel Kode 9)
- **💡 KONSEP (*Class-wise NMS* & *Threshold* `T*`):** **NMS** mempertahankan kotak berskor tertinggi lalu menghapus duplikat **pada kelas yang sama** jika `IoU >= 0,45` (contoh manual: `K1` `+1,40` menghapus `K2` `+0,95` karena `IoU=0,74`, sementara `K4` `pedestrian` tetap aman). **`T*`** adalah ambang minimal skor agar deteksi ditampilkan.
- **🎙️ UCAPKAN:** *"Setelah kotak duplikat dibersihkan per kelas oleh NMS, kami menyapu 35 kandidat threshold pada Validation Set untuk mencari nilai micro-F1 tertinggi (keseimbangan terbaik Precision dan Recall), lalu mengunci model dan threshold terpilih `T* = +0,701` ke file `.joblib` sebelum menyentuh Test Set."*
- **📊 DATA & BACA LAYAR:** Terkunci **`T* = +0,701`** (`Val: P=0,062 | R=0,097 | F1=0,075`). Di **`validation_threshold_sweep.png`**, seiring naiknya threshold, **Precision melonjak ~11× (`0,024 -> 0,268`)** (bukti skor SVM bermakna, bukan tebakan acak) dan `F1` memuncak tepat di `+0,701`.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa NMS per kelas & kenapa 1 threshold global `+0,701`?"* $\rightarrow$ *Class-wise* mencegah objek beda kelas yang berdekatan (`pedestrian` di sebelah `car`) saling menghapus. `T*` dikunci di `Validation` agar `Test` bebas *data leakage*, dan memakai 1 angka global karena jumlah GT `bus` (`16`) & `truck` (`27`) di `Validation` terlalu sedikit untuk menyetel threshold terpisah tanpa risiko *overfitting*.

### 10. Evaluasi Akhir pada Data Uji (*Test Set*) & Hitung Manual (`Cell 19–20` / Sel Kode 10)
- **💡 KONSEP (`mAP@0.5` vs `P/R/F1`):** `mAP@0.5` menghitung luas di bawah kurva *Precision–Recall* pada **seluruh peringkat skor** tanpa dipotong `T*` (`macro` = rata-rata 6 kelas setara; `weighted` = diboboti `n_GT`). Sebaliknya, `P/R/F1` (`micro`) mengukur performa operasional hanya untuk prediksi **`>= T*`**.
- **🎙️ UCAPKAN:** *"Di tahap ini bundel model dan `T* = +0,701` yang sudah terkunci dimuat ulang untuk diuji sekali jalan pada 160 gambar Test—berisi 1.876 objek GT dan 1 gambar kosong—menggunakan aturan 1-to-1 greedy matching (1 GT hanya boleh diklaim 1 prediksi berskor tertinggi, seperti contoh manual `P=0,333, R=0,500, F1=0,400` di layar)."*
- **📊 DATA & BACA LAYAR:** **`mAP@0.5 macro = 0,0150` (`1,5%`)**, **`weighted = 0,0271`**, **`TP = 152 | FP = 2.777 | FN = 1.724`** (`P = 0,052 | R = 0,081 | F1 = 0,063`). Terbaik **`traffic sign` (`AP 0,053`, `F1 0,102`, `43/279`)**, kedua **`car` (`AP 0,028`, `93/1.231`)**; *false positive* menumpuk di **`truck` (`528 FP`)** dan **`bus` (`486 FP`)**.
- **🛡️ ANTI-SKAKMAT:** *"Kok `mAP` cuma `1,5%`? Kodenya error ya, & kenapa `traffic sign` unggul tapi `bus`/`truck` banjir FP?"* $\rightarrow$ Bukan *bug* (lolos semua *self-test* Section 12). Penyebabnya adalah **corong kehilangan performa**: **64,7% objek hilang di Selective Search (`recall 35,3%`)**, separuhnya hilang di SVM+NMS (`~18,6%`), turun ke `8,1%` setelah `T*`, plus `17,4` FP/gambar & tidak adanya *bounding box regression* (penggeser koordinat kotak agar lebih pas). `traffic sign` unggul karena bentuk tepinya kaku dan konsisten (persegi/lingkaran), sedangkan `bus`/`truck` langka + bobot penalti tinggi (`class_weight="balanced"`) + pemakaian 1 threshold global.

### 11. Analisis Kondisi Pencahayaan/Cuaca dan Diagnosis Kesalahan (`Cell 21–22` / Sel Kode 11)
- **🎙️ UCAPKAN:** *"Terakhir sebelum benchmark, kami membedah performa per kondisi siang/malam/cuaca serta menampilkan visual sebelum vs sesudah NMS dan 3 contoh diagnosis TP/FP/FN secara jujur."*
- **📊 DATA & BACA LAYAR:**
  - **`condition_map50.png`:** **`night` (`0,031`, `n=63`)** > **`daytime` (`0,013`, `n=83`)**; `rainy` (`0,024`, `n=12`) > `clear` (`0,019`, `n=80`).
  - **`before_after_nms.png`:** Sama-sama **`11 vs 11` kotak** karena kotak bertumpuk di foto contoh ke-0 ini **berbeda kelas** sehingga tidak saling hapus.
  - **`prediction_examples_tp_fp_fn.png`** *(Kiri GT warna kelas; Kanan Prediksi Hijau = TP, Oranye = FP)*: Foto 1 (`TP=1, FP=10`) gelap malam berlabel `"daytime"`; Foto 2 (`TP=0, FP=9`) papan toko **"FLIGHT 23"** keliru dikira `bus/truck/traffic light`; Foto 3 (`TP=1, FP=6`) rambu *"DO NOT BLOCK"* kena TP (`+1,37`), sedangkan kotak di atasnya (`+1,11`) posisinya bergeser sehingga lolos NMS (`IoU < 0,45`) namun menjadi FP karena GT sudah diklaim `+1,37`.
- **🛡️ ANTI-SKAKMAT:** *"Kenapa `night` unggul dari `daytime`, & kenapa total foto cuaca cuma 144 (bukan 160)?"* $\rightarrow$ `16` gambar `Test` berlabel cuaca `"undefined"`. `night` tampak lebih tinggi bukan karena malam lebih mudah, melainkan karena selisih tipis di angka sangat rendah (`0,01–0,03`, rentan *noise* sampel), **56% data `Train` adalah malam**, latar malam yang gelap meredam garis tepi objek latar belakang (gedung/pohon) yang biasa mengecoh HOG, banyak grup cuaca bersampel kecil (`< 20`), plus ketidakakuratan metadata BDD100K.

### 12. Pengukuran Kecepatan per Tahap, Uji Mandiri Integritas, dan Ekspor Hasil (`Cell 23–24` / Sel Kode 12)
- **🎙️ UCAPKAN:** *"Di sel penutup, kami mengukur latensi tiap tahap pada 20 gambar Test, menjalankan 4 unit self-test otomatis untuk menjamin rumus IoU, NMS, AP 1-to-1, dan kunci threshold bebas bug, lalu mengekspor seluruh artefak ke `summary.json` dan arsip `.zip`."*
- **📊 DATA & BACA LAYAR (`benchmark_stages.png`):** **`Self-Test Unit & Integritas: SEMUA LULUS`**. Total latensi **`1.570,1 ms/gambar` (`0,64 FPS`)** = **Selective Search CPU `1.246,2 ms` (`79,4%`)**, *Crop & Resize* `34,9 ms` (`2,2%`), **HOG GPU `225,2 ms` (`14,3%`)** *(vs CPU `606,6 ms`)*, `LinearSVC` **`6,1 ms` (`0,4%`)**, NMS `57,8 ms` (`3,7%`).
- **🛡️ ANTI-SKAKMAT:** *"Sudah pakai GPU GTX 1650 kok tetap `0,64 FPS`?"* $\rightarrow$ GPU mempercepat tahap HOG **`2,7×`** (`606,6 -> 225,2 ms`). Namun sesuai **Hukum Amdahl** (*kecepatan total dibatasi tahap paling lambat*), karena **79,4%** waktu habis di Selective Search CPU (`1.246,2 ms`), percepatan keseluruhan hanya naik **`1,24×`** (`0,51 -> 0,64 FPS`).
