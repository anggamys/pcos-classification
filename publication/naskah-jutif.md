# Impact of Wavelet Denoising and Unsupervised Dark-Region Candidate ROI Generation on PCOS Classification from Ultrasound Images Using Attention-Based DenseNet-121

**Nama Penulis 1\*, Nama Penulis 2**
_[FILL: nama tanpa gelar; tanda \* pada penulis korespondensi]_

_Department of Informatics, Jenderal Soedirman University, Indonesia_
Email: [FILL: email penulis korespondensi saja]

**Abstract.** Polycystic ovary syndrome (PCOS) classification from ultrasound images is sensitive to acquisition and interpretation. This study evaluates BayesShrink wavelet denoising, unsupervised dark-region candidate region-of-interest (ROI) generation, and self-attention versus CBAM in DenseNet-121. Six configurations were evaluated on the PCOS-XAI Ultrasound Dataset after byte-identical deduplication (3,996 images: 3,184 PCOS and 812 healthy). A non-stratified, image-level 70/15/15 split yielded 2,797/599/600 images, including 479 PCOS and 121 healthy in the test set. Denoising changed accuracy from 97.67% to 98.17%; the paired 95% confidence interval (CI) for the accuracy difference included zero. Otsu crop changed accuracy from 94.50% to 97.00% and F1 from 96.43% to 98.09%, while masked input yielded 98.67% accuracy and AUC 0.9980. H2 was accepted under its prespecified operational rule, although the AUC difference was 0.0001 and its 95% CI included zero. CBAM had 35.6% fewer parameters but 17% higher model-only CPU latency; H3 was rejected. In the pHash audit, 56.7% of test images had a training neighbour within distance 6; this was close to the 57.5% median (empirical 2.5th–97.5th percentile range 56.3–58.7%) across 200 training-set resamples with the test identities held fixed. In the 157 test images with nearest distance >10, the E4−E3 F1 difference was 0.48 percentage points (paired 95% CI: −1.49 to 2.68). These findings describe an image-level benchmark and do not establish patient-independent generalization.

**Keywords:** attention mechanism; CBAM; dark-region candidate ROI; deep learning; polycystic ovary syndrome; ultrasound classification

---

## 1. Pendahuluan

Polycystic Ovary Syndrome (PCOS) adalah gangguan endokrin yang menyerang
sekitar 8–13% wanita usia reproduksi dan menjadi salah satu penyebab utama
infertilitas [1]. Diagnosisnya ditegakkan
berdasarkan kombinasi tanda klinis, laboratorium, dan pencitraan; kriteria
Rotterdam menggabungkan oligo-ovulasi, hiperandrogenisme, dan morfologi
ovarium polikistik [2]. Ultrasonografi dapat menjadi salah satu komponen
evaluasi sesuai indikasi dan kriteria diagnosis yang berlaku. Penilaian
morfologi ovarium pada citra USG bergantung pada kualitas akuisisi dan
interpretasi operator; struktur ovarium berukuran kecil dapat sulit dinilai
secara konsisten [3]. Variasi ini memotivasi kajian sistem analisis citra,
namun keluaran klasifikasi citra tidak menggantikan diagnosis klinis.

Klasifikasi berbasis _convolutional neural network_ (CNN) dapat mengurangi
ketergantungan tersebut. Dua karya terkini menunjukkan kelayakannya.
Tiwari, Shukla, & Sharma [4] membangun arsitektur ringan ber-attention dengan
empat backbone dan melaporkan akurasi 99.13% pada PCOS-XAI Ultrasound Dataset,
dengan DenseNet-121 + self-attention sebagai kombinasi terbaik; penulis
menutup dengan klaim kelayakan untuk skrining real-time dan _low-resource_.
Sundari dkk. [5] menggabungkan transfer learning dan _Bayesian Optimization_
pada backbone EfficientNet-B3 dan mencapai akurasi 94.8% dengan visualisasi
Grad-CAM sebagai lapis interpretabilitasnya.

Dua studi tersebut memberi konteks bagi tiga aspek yang diuji di sini, bukan
menjadi dasar klaim bahwa pendekatan terdahulu tidak memiliki bukti. Pertama,
kontribusi BayesShrink belum dipisahkan melalui perbandingan berpasangan
dengan dan tanpa denoising pada konfigurasi yang sama dalam studi Tiwari dkk.
[4]. Kedua, kedua studi menggunakan mekanisme attention tertentu tanpa
perbandingan langsung antara self-attention dan CBAM pada backbone serta
protokol yang sama. Ketiga, laporan Tiwari dkk. [4] tidak menyajikan
pengukuran latensi yang dapat dibandingkan dengan pengujian di sini. Karena
cakupan data terbatas, penelitian ini memusatkan evaluasi pada ablasi
preprocessing, perbandingan dua mekanisme attention, dan pengukuran latensi
model; hasilnya tidak dimaksudkan sebagai validasi klinis atau eksternal.

Tujuan penelitian dirumuskan dalam tiga pertanyaan yang saling terkait:

1. Seberapa besar pengaruh _wavelet denoising_ (BayesShrink) terhadap
   perubahan karakteristik citra USG dan performa klasifikasi?
2. Apakah region of interest (ROI) kandidat berbasis area gelap yang
   dibangkitkan secara unsupervised (crop atau input ber-mask) mengubah
   kinerja klasifikasi dibanding citra penuh?
3. Mekanisme attention mana yang memberi trade-off lebih baik antara
   akurasi dan efisiensi: self-attention atau CBAM?

Untuk menjawabnya, penelitian ini merancang matriks enam eksperimen (E1–E6)
di atas DenseNet-121 + attention pada dataset raw yang sudah dibersihkan
dedup, ditambah audit kemiripan perseptual untuk menguji ketahanan hasil
terhadap near-duplicate yang lolos deduplikasi byte. Tiga pertanyaan tersebut
dijawab melalui pasangan eksperimen dengan kriteria keberhasilan yang
prespecified dan diuraikan pada Subbab 3.6.

## 2. Studi Terkait Klasifikasi PCOS dari Citra Ultrasonografi

Tabel 1 merangkum dua studi terdekat dan celah metodologis yang tersisa dari
keduanya. Studi lain memperluas bukti bahwa USG ovarium dapat
diklasifikasikan secara otomatis, tetapi berbeda pada objek, rancangan
validasi, dan metrik yang dilaporkan. Fan dkk. [6] mengusulkan Ocys-Net,
jaringan ringan dengan _efficient channel attention_ untuk klasifikasi kista
ovarium pada citra USG, dan melaporkan akurasi 95.93%. Studi tersebut
menargetkan kista ovarium, bukan PCOS. Suha dan Islam [7] mengekstraksi fitur
VGG16 dari 594 citra USG ovarium lalu mengklasifikasikan PCOS dengan
_stacking ensemble_ dan XGBoost, serta melaporkan akurasi 99.89% pada dataset
kecil. Zhao dkk. [8] memakai rancangan diagnostik prospektif pada perempuan
dengan dugaan PCOS dari dua pusat (1.751 perempuan terdaftar, 933 dianalisis),
membagi data pusat pertama pada tingkat pasien (7:3), dan memakai pusat kedua
sebagai validasi eksternal; model YOLOv11 mencapai AUC 0.953–0.973 pada
data pelatihan dan validasi internal (0.967 pada validasi eksternal). Zhao
dkk. [8] secara eksplisit melaporkan validasi eksternal dan pemisahan
tingkat pasien.
Perbandingan terarah pada Tabel 1 tetap dibatasi pada dua studi terdekat
karena keduanya paling dekat pada dataset dan pertanyaan attention yang diuji
di sini; studi [6]–[8] dipakai untuk menunjukkan variasi rancangan, bukan
sebagai pembanding angka langsung.

**Tabel 1. Perbandingan studi terkait PCOS dari citra ultrasonografi.**

| Studi            | Metode                                                                     | Preprocessing                                     | Attention                  | Ablasi                 | Dataset                               | Validasi eksternal | Pengukuran efisiensi     |
| ---------------- | -------------------------------------------------------------------------- | ------------------------------------------------- | -------------------------- | ---------------------- | ------------------------------------- | ------------------ | ------------------------ |
| Tiwari dkk. [4]  | 4 backbone (kustom, VGG19, DenseNet-121, EfficientNet-B0) + self-attention | BayesShrink + Gaussian smoothing (tanpa ablation) | Self-attention             | Backbone saja          | PCOS-XAI, 11.784 citra                | Tidak ada          | Tidak ada latensi/memori |
| Sundari dkk. [5] | Enhanced EfficientNet-B3, attention, BN/dropout, Bayesian Optimization     | Resize dan augmentasi citra; SMOTE pada fitur klinis tabular | Modul attention pada tahap konvolusi; jenisnya tidak dirinci | Tidak ada ablasi terkontrol antarkomponen | PCOSGen (~3.200 citra) dan metadata klinis; pemakaian fitur klinis pada model tidak jelas | Internal saja       | Tidak dilaporkan         |

Untuk Sundari dkk. [5], artikel menyebut dataset PCOSGen memiliki metadata
klinis dan membahas pendekatan integratif, tetapi bagian kesimpulan menyatakan
integrasi biomarker sebagai arah penelitian berikutnya. Karena alur fusi
fitur klinis ke model yang dievaluasi tidak dijelaskan secara konsisten,
Tabel 1 tidak menganggap fitur tersebut pasti menjadi masukan model.

Tabel 1 membatasi perbandingan pada dua studi terdekat dan bukan tinjauan
menyeluruh atas seluruh literatur PCOS. Dalam ruang lingkup tersebut,
penelitian ini menambahkan perbandingan internal yang mengisolasi BayesShrink,
menguji ROI kandidat berbasis area gelap, serta membandingkan self-attention
dan CBAM pada backbone yang sama. Hasilnya tetap terbatas pada dataset dan
protokol yang dilaporkan; penelitian ini tidak mengklaim bahwa aspek-aspek
tersebut belum pernah dikaji dalam seluruh literatur.

## 3. Metode: Klasifikasi PCOS dengan ROI Kandidat Area Gelap dan Attention

Secara operasional, citra dideduplikasi lalu masuk ke konfigurasi preprocessing
masing-masing; pada E3–E6 CLAHE mendahului BayesShrink. Untuk E4–E5, mask
kandidat dibentuk dari citra hasil preprocessing pada kanvas kerja 224×224,
lalu digunakan untuk crop atau masking sebelum transformasi input model.
DenseNet-121 dengan attention terpilih menghasilkan prediksi yang dievaluasi
pada set uji; audit pHash dan Grad-CAM menjadi analisis tambahan. Tahapan
data, pemrosesan, model, pelatihan, dan evaluasi diuraikan pada Subbab 3.1–3.6.

### 3.1. Dataset dan Deduplikasi

Dataset yang digunakan adalah PCOS-XAI Ultrasound Dataset dari Kaggle [9],
dengan 11.784 citra pada dua folder kelas: 6.784 berlabel PCOS dan 5.000
berlabel sehat. Folder sumber menggunakan label infected untuk PCOS dan
noninfected untuk sehat. Dokumentasi yang tersedia untuk penelitian ini
tidak menjelaskan prosedur penetapan label atau verifikasi diagnosis klinis;
karena itu, label diperlakukan sebagai label dataset, bukan diagnosis klinis
yang terkonfirmasi. Identitas pasien atau pemeriksaan juga tidak
didokumentasikan untuk membentuk split berkelompok. Nama file memuat beberapa
pola seri, tetapi hubungannya dengan pasien atau rekaman tidak diketahui;
1.424 nama file muncul di kedua folder kelas dengan isi yang berbeda. Berkas
yang dianalisis diunduh pada 19 November 2026. Resolusi bervariasi dengan
sisi 108–984 piksel (median 300×300), sedangkan metadata perangkat,
institusi, dan tanggal akuisisi tidak tersedia. Karena itu karakteristik
akuisisi tidak dapat dilaporkan lebih rinci dan menjadi batas generalisasi.

Sebelum pembagian data, berkas citra diurutkan berdasarkan nama dalam tiap
folder, dengan kelas sehat diproses lebih dahulu. Salinan byte-identik dihapus
dengan hash MD5 dan aturan mempertahankan salinan pertama. Audit deduplikasi
menemukan 1.956 kelompok hash identik yang seluruhnya berada dalam kelas yang
sama; tidak ada hash identik yang muncul pada kedua kelas, sehingga aturan
keep-first tidak menimbulkan konflik label pada dataset ini. Dari 5.000 citra
sehat mentah dipertahankan 812 citra unik, dan dari 6.784 citra PCOS
dipertahankan 3.184 citra unik. Setelah deduplikasi tersisa 3.996 citra.
Data dibagi secara acak dan tidak terstratifikasi pada tingkat citra dengan
seed 42; ukuran set latih dan validasi dibulatkan ke bawah dari rasio 70/15/15,
sedangkan sisanya masuk set uji. Karena metadata pasien dan pemeriksaan tidak
tersedia, hasil evaluasi hanya merepresentasikan performa pada protokol
pembagian data ini dan belum dapat digunakan untuk mengestimasi generalisasi
terhadap pasien yang independen. Deduplikasi mencegah salinan byte-identik
melintasi split, tetapi tidak menghilangkan kemiripan perseptual. Audit pada
Subbab 4.5 memeriksa kemiripan tersebut tanpa menganggapnya sebagai bukti
identitas pasien atau rekaman. Distribusi kelas tiap split ditampilkan pada
Tabel 2. Ketimpangan kelas ditangani dengan pembobotan loss yang dihitung
hanya dari data latih (Subbab 3.5); metrik evaluasi mencakup F1,
spesifisitas, dan AUC selain akurasi.

**Tabel 2. Distribusi kelas sebelum deduplikasi dan pada setiap split.**

| Kelompok                    | PCOS  | Sehat | Total  |
| --------------------------- | ----- | ----- | ------ |
| Mentah (pra-dedup)          | 6.784 | 5.000 | 11.784 |
| Unik (pasca-dedup)          | 3.184 | 812   | 3.996  |
| Train                       | 2.236 | 561   | 2.797  |
| Validasi                    | 469   | 130   | 599    |
| Test                        | 479   | 121   | 600    |

### 3.2. Pipeline Pemrosesan Awal

Semua citra dibaca sebagai RGB. Pada E1 citra tidak menjalani CLAHE atau
denoising; E2 memakai BayesShrink, sedangkan E3–E6 menjalankan CLAHE
(_contrast limited adaptive histogram equalization_) [11] lebih dahulu,
lalu BayesShrink [12], [13]. CLAHE diimplementasikan secara mandiri: citra
dikonversi ke grayscale, dibagi menjadi grid 8×8 tile, histogram 256 bin
dipotong pada clip limit 2.0, lalu CDF tiap tile dipetakan ke 0–255 tanpa
interpolasi antar-tile. Hasil grayscale direplikasi ke tiga kanal RGB,
sehingga E3–E6 tidak mempertahankan informasi warna asli. Urutan ini
mengikuti implementasi eksperimen.
Untuk mode ROI, citra yang telah diproses sementara diubah ke kanvas persegi
224×224 dengan interpolasi bilinear untuk pembentukan mask; mask kemudian
dikembalikan ke ukuran citra asal menggunakan nearest-neighbour. Crop atau
masking diterapkan pada citra berukuran asal, lalu transformasi model
mengubah hasilnya ke 224×224. Pada pelatihan, citra RGB diubah menjadi tensor
dan dinormalisasi menggunakan mean serta simpangan baku ImageNet; rincian
augmentasi disajikan pada Subbab 3.5. Tahap pemrosesan awal dipilih karena
variasi kontras dan kualitas akuisisi dapat menggeser performa pengklasifikasi
citra medis [10]. Gambar 1 merangkum alur eksperimen.

![Gambar 1. Diagram alur sistem klasifikasi PCOS berbasis DenseNet-121 dengan prapemrosesan wavelet, pembangkitan ROI kandidat berbasis area gelap secara unsupervised, dan mekanisme attention.](figures/fig1_pipeline.png)

**Gambar 1. Diagram alur sistem klasifikasi PCOS berbasis DenseNet-121 dengan prapemrosesan wavelet, pembangkitan ROI kandidat berbasis area gelap secara unsupervised, dan mekanisme attention.**

Denoising wavelet menerapkan soft thresholding pada koefisien detail setiap
subband. Dekomposisi memakai wavelet Daubechies db4 pada tiga level dengan
mode batas simetris (default PyWavelets), diterapkan terpisah pada setiap
kanal RGB setelah penskalaan ke [0,1]. Subband aproksimasi tidak diubah;
jika estimasi noise nol, threshold dilewati dan kanal dikembalikan tanpa
perubahan. Varian noise diestimasi dari subband HH level terhalus (HH1) melalui
_median absolute deviation_ pada Persamaan (1):

σ̂ = median(|w| : w ∈ HH1) / 0.6745 (1)

Ambang adaptif tiap subband j dihitung dari varian noise dan estimasi varian
sinyal subband tersebut. Estimasi standar deviasi sinyal dinyatakan pada
Persamaan (2), dan ambang subband pada Persamaan (3):

σ̂\_{x,j} = √(max(mean(w_j²) − σ̂², 0)) (2)

T_j = σ̂² / σ̂\_{x,j} (3)

dengan w_j koefisien detail subband j, σ̂ estimasi standar deviasi noise dari
subband HH1, dan σ̂\_{x,j} estimasi standar deviasi sinyal pada subband j.
Nilai max(·, 0) mencegah varian negatif pada subband yang didominasi noise,
dan implementasi memberi lantai 1e-10 pada σ̂\_{x,j} agar pembagian tetap
terdefinisi. Momen kedua mean(w_j²) dipakai sebagai aproksimasi varian karena
koefisien detail subband hampir bermean nol; selisihnya kecil untuk citra USG
yang telah dinormalisasi.

Dua metrik deskriptif sisi pengolahan citra menyertai tahap ini:
_peak signal-to-noise ratio_ (PSNR) dan _structural similarity_
(SSIM) [14], dihitung untuk citra denoised terhadap citra raw. Karena
dataset tidak memiliki citra bersih ground-truth, keduanya mengukur seberapa
besar citra berubah akibat denoising, bukan seberapa baik kualitas citra
tersebut, sehingga dilaporkan sebagai bukti deskriptif sisi PCD dan bukan
penentu keputusan hipotesis (kriteria keputusan pada Subbab 3.6).

### 3.3. Pembangkitan ROI Kandidat Area Gelap dan Mode Input

Untuk menguji apakah pembatasan piksel gelap mengubah klasifikasi, E4 dan E5
menggunakan mask kandidat area gelap yang dibentuk dengan Otsu [15]. Metode
adaptive threshold tersedia dalam implementasi, tetapi tidak digunakan pada
matriks utama. Pada citra hasil CLAHE lalu BayesShrink, citra dikonversi ke
grayscale dengan konversi luminans PIL (mode L), lalu diubah ke 224×224; Otsu
memakai 256 bin pada rentang 0–255 dan piksel di bawah ambang menjadi kandidat
mask. Pembersihan mask menerapkan binary opening dengan elemen struktur cakram
berjari-jari 2 piksel, lalu binary closing berjari-jari 3 piksel. Komponen
terhubung menggunakan konektivitas default empat arah; komponen yang menyentuh
batas citra dibuang, kemudian region dengan luas di bawah 80 piksel dihapus.
Cakupan dihitung setelah seluruh operasi pembersihan. Jika cakupan melebihi
50%, ambang diganti ke persentil ke-15 dari distribusi grayscale yang sama dan
seluruh pembersihan diulang; jika cakupan masih melebihi 50% setelah fallback,
mask tersebut dipakai apa adanya tanpa fallback ketiga. Tidak ada operasi
pengisian lubang eksplisit. Mask hasil kerja diperbesar ke ukuran citra asal
menggunakan nearest-neighbour.

Prosedur ini adalah detektor kandidat area gelap berdasarkan intensitas,
bukan detektor ovarium atau segmentasi anatomi yang tervalidasi. Folikel,
background, dan bayangan akustik dapat sama-sama tampak gelap; tanpa anotasi
mask ovarium, kesesuaian anatomis tidak dapat dinilai. Karena itu istilah
ROI pada naskah merujuk pada wilayah kandidat yang dihasilkan oleh mask, bukan
pada lokasi ovarium yang telah dikonfirmasi.

Tiga mode input membedakan cara mask digunakan: **Full** (citra penuh),
**ROI** (crop ke kotak pembatas gabungan seluruh komponen mask yang tersisa,
dengan padding 8 piksel), dan **Masked** (piksel di luar mask digelapkan).
Jika mask kosong setelah pembersihan, fungsi crop dan masking mengembalikan
citra tanpa perubahan. Opsi ini dirangkum pada Tabel 3; tiap eksperimen
menggunakan split dan seed yang sama.

**Tabel 3. Mode input hasil pembangkitan ROI.**

| Mode   | Sumber piksel                                               | Efek pada model                                     |
| ------ | ----------------------------------------------------------- | --------------------------------------------------- |
| Full   | Citra penuh                                                 | Model mempelajari citra dan background               |
| ROI    | Kotak pembatas mask gabungan + padding 8 px, lalu resize    | Memusatkan input pada kandidat area gelap            |
| Masked | Citra penuh dengan area di luar mask digelapkan             | Posisi citra dipertahankan; piksel luar mask ditekan |

Pada mode Masked, intensitas piksel di luar mask kandidat dinolkan
(diberikan nilai nol atau latar belakang hitam), sementara ukuran spasial
citra dipertahankan.

### 3.4. Arsitektur Attention dan Backbone

Backbone yang digunakan adalah DenseNet-121 [16] dengan bobot pralatih
ImageNet varian DenseNet121_Weights.IMAGENET1K_V1 dari torchvision; penggunaan
transfer learning dari ImageNet mengikuti praktik umum [17]. Setelah blok
fitur terakhir dan ReLU, classifier menerapkan global average pooling, lalu
Linear 1024→256, ReLU, dropout 0.3, dan Linear 256→1. Keluaran model berupa
logit tanpa sigmoid. Dense connectivity menghubungkan fitur antar-lapisan,
berbeda dari koneksi residual pada keluarga ResNet [18]; arsitektur residual
tidak diuji sebagai pembanding dalam studi ini. Pada input 224×224, peta fitur
akhir berukuran (B, 1024, 7, 7). Empat keluarga mekanisme attention dibahas
sebagai kandidat, tetapi hanya self-attention dan CBAM yang dimasukkan ke
matriks eksperimen.

E1 adalah baseline preprocessing, bukan baseline arsitektur: E1 memakai
DenseNet-121 dengan satu blok self-attention tanpa CLAHE atau BayesShrink.
Tidak ada konfigurasi DenseNet-121 tanpa attention dalam matriks ini, sehingga
hasil tidak boleh dibaca sebagai efek attention terhadap backbone standar.

Pada self-attention, satu blok attention diterapkan pada peta fitur; peta fitur
diubah menjadi 49 token dengan dimensi 1024.
Proyeksi gabungan Q, K, dan V menghasilkan tiga vektor berdimensi 1024; fitur
dibagi menjadi delapan head (128 dimensi per head), sehingga d_k = 128.
Hasil attention diproyeksikan kembali ke dimensi 1024 dan dilewatkan melalui
koneksi residual serta LayerNorm. Perhitungan scaled dot-product mengikuti
Persamaan (4):

Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V (4)

CBAM [19] diterapkan pada peta fitur akhir yang sama dengan rasio reduksi
kanal 16 dan kernel spatial 7×7; modul menjalankan channel attention lalu
spatial attention. SE-Net [20] dan transformer-attention [21] dibahas sebagai
mekanisme lain, tetapi tidak dievaluasi dalam matriks E1–E6. Jumlah parameter
model adalah total parameter backbone, attention, dan classifier; seluruh
parameter model tercatat trainable pada ringkasan eksperimen. Self-attention
memiliki 11.416.961 parameter dan CBAM 7.347.683 parameter.

Perbandingan eksperimen hanya menguji self-attention dan CBAM pada
DenseNet-121 dengan preprocessing dan mode ROI yang sama (E4 vs E6).
MobileNetV2 [22] disebut sebagai contoh prinsip desain arsitektur ringan pada
evaluasi aslinya, bukan sebagai pembanding yang diuji pada dataset ini.

### 3.5. Protokol Pelatihan dan Penanganan Ketimpangan Kelas

Pelatihan memakai Adam (learning rate 1e-4, weight decay 1e-4), batch size
64, maksimum 30 epoch, dan _automatic mixed precision_ pada GPU Tesla T4.
Checkpoint dengan loss validasi terendah dipertahankan; penghentian dini
menggunakan monitor loss validasi dan patience 10. Penjadwal laju belajar
memakai ReduceLROnPlateau mode min dengan patience 5 dan faktor 0.5;
parameter lain memakai default PyTorch (threshold 1e-4, cooldown 0, min_lr 0).
Jumlah epoch aktual adalah 30, 30, 17, 12, 21, dan 12 untuk E1–E6, dengan
checkpoint terbaik pada epoch 29, 27, 7, 2, 11, dan 2. Augmentasi set latih
diterapkan berurutan: Resize 224×224, rotasi acak hingga 15°, flip horizontal
dengan peluang 0.5, lalu RandomResizedCrop 224×224 dengan skala area 0.8–1.0
dan rasio aspek 0.75–1.33 [23], [24]. Validasi dan set uji hanya menjalani
Resize 224×224, ToTensor, dan normalisasi ImageNet tanpa augmentasi acak;
interpolasi resize dan crop memakai default bilinear. Proses pemuatan data
menggunakan dua pekerja.

Seed 42 digunakan pada pengacakan split, urutan batch, transformasi acak,
dan inisialisasi model untuk menyamakan kondisi antar eksperimen. Seed ini
meningkatkan konsistensi, tetapi tidak menjamin determinisme penuh pada
operasi GPU. Lingkungan eksperimen yang dicatat adalah Python 3.13.16, PyTorch
2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0, dan Tesla T4.

Ketimpangan kelas sekitar 4:1 ditangani dengan loss binary cross-entropy
berbasis logit dan bobot positif w. Pada Persamaan (5), w sama dengan rasio
n_negatif/n_positif yang dihitung hanya dari split latih:

ℓ = (1/N) Σ [ −w · yᵢ · log pᵢ − (1−yᵢ) · log(1−pᵢ) ] (5)

dengan yᵢ biner label kelas positif (PCOS), zᵢ logit keluaran model, dan
pᵢ = σ(zᵢ) peluang prediksi. Implementasi memakai BCEWithLogitsLoss sehingga
sigmoid dan BCE dihitung bersama secara numerik stabil; model tidak menerapkan
sigmoid sebelum loss. Karena PCOS adalah kelas mayoritas, w < 1; pembobotan
ini menyetarakan kontribusi agregat loss kedua kelas berdasarkan jumlah sampel
train, bukan menjamin keseimbangan gradien pada setiap batch atau sampel, dan
tidak mengubah distribusi data. Pendekatan ini berbeda dari resampling, SMOTE,
atau augmentasi berlebih yang dapat memperbesar risiko overfitting pada kelas
minoritas [25]. Pada split latih terdapat 561 citra sehat (negatif) dan 2.236
citra PCOS (positif), sehingga w = 561/2.236 = 0.2509. Nilai ini diterapkan
secara seragam pada seluruh eksperimen.

### 3.6. Hipotesis, Matriks Eksperimen, dan Metrik Evaluasi

Hipotesis dirumuskan sebagai pasangan H0/H1 dengan kriteria keberhasilan
yang ditetapkan sebelum evaluasi. Keputusan utama tetap deskriptif mengikuti
aturan tersebut. Karena desain hanya memakai satu split dan satu eksperimen
per konfigurasi, uji signifikansi formal untuk generalisasi lintas pelatihan
tidak dapat dilakukan; sebagai analisis sekunder, ketidakpastian sampling
set uji diukur dengan bootstrap dan McNemar, dan hasilnya tidak mengubah
keputusan prespecified. Tabel 4 memetakan enam konfigurasi eksperimen ke
hipotesis.

**Tabel 4. Matriks eksperimen E1–E6 dan pemetaan hipotesis.**

| ID  | Preprocessing              | Mode ROI    | Attention      | Menguji                  |
| --- | -------------------------- | ----------- | -------------- | ------------------------ |
| E1  | baseline preprocessing     | Full        | self-attention | baseline H1              |
| E2  | BayesShrink                | Full        | self-attention | H1                       |
| E3  | BayesShrink + CLAHE        | Full        | self-attention | baseline H2              |
| E4  | BayesShrink + CLAHE        | ROI (Otsu)  | self-attention | H2, baseline H3          |
| E5  | BayesShrink + CLAHE        | Masked (Otsu) | self-attention | H2 (deskriptif)        |
| E6  | BayesShrink + CLAHE        | ROI (Otsu)  | CBAM           | H3                       |

Kriteria operasional H1–H3 didokumentasikan sebelum eksperimen utama yang
hasilnya dilaporkan. Toleransi 0.005 setara sekitar tiga kesalahan klasifikasi
pada set uji ini (satu kesalahan = 0.167 poin persentase) dan dipilih sebagai
batas regresi praktis, bukan ambang signifikansi statistik. H1 (denoising)
diterima bila akurasi atau AUC E2 lebih tinggi dari E1 pada setidaknya satu
metrik tanpa regresi lebih dari 0.005 pada metrik lainnya. H2 memakai E4
(crop mask Otsu) sebagai perbandingan utama dan diterima bila AUC E4 > E3
serta F1 E4 tidak lebih buruk dari E3 melebihi 0.005. E5 (masked) adalah
pembanding sekunder dan tidak menentukan keputusan H2. Perbandingan E5–E4
yang disertai uji statistik dilaporkan sebagai analisis eksploratif tanpa
koreksi pengujian berganda. H3 diterima bila akurasi dan AUC E6 tidak turun
lebih dari 0.005 dari E4, jumlah parameter lebih sedikit, dan latensi tidak
lebih besar. Penerimaan H2 menurut aturan operasional tidak berarti selisih
AUC terbukti secara statistik; hal ini dibahas bersama interval kepercayaan
pada Subbab 4.2. Toleransi 0.005 dan penggunaan satu seed membatasi kekuatan
kesimpulan.

Metrik klasifikasi meliputi akurasi, precision, recall, F1, spesifisitas,
dan AUC. Kelas PCOS (label 1) ditetapkan sebagai kelas positif. Precision,
recall, F1, dan spesifisitas dihitung dengan skema biner; spesifisitas adalah
recall kelas negatif. Prediksi biner memakai ambang >0.5 pada probabilitas
sigmoid, dan AUC dihitung dari probabilitas kelas PCOS sebelum penerapan
ambang. Ambang tidak dipilih dari set uji. Jumlah parameter dihitung pada
seluruh model, termasuk backbone, modul attention, dan classifier. Latensi
yang dilaporkan adalah latensi inferensi model saja, tidak termasuk
preprocessing. Untuk benchmark latensi, model dibangun tanpa bobot pralatih,
diatur ke mode evaluasi, lalu dijalankan pada input acak batch 1 berukuran
3×224×224 dalam mode tanpa gradien. Model dipanaskan tiga kali, lalu diukur
dalam lima putaran masing-masing 20 forward secara bergantian. Nilai yang
dilaporkan adalah median putaran. Identitas CPU dan jumlah thread pengukuran
tidak tercatat; karena itu angka ini hanya perbandingan relatif dalam sesi
tersebut, bukan tolok ukur perangkat atau keseluruhan pipeline.

Seluruh konfigurasi dibandingkan pada set uji yang sama. Karena set uji juga
dipakai untuk membandingkan enam konfigurasi, konfigurasi dengan nilai
tertinggi diperlakukan sebagai temuan eksploratif pada protokol ini, bukan
estimasi performa akhir pada data independen. Set validasi dipakai untuk
memilih checkpoint tiap konfigurasi, bukan untuk memilih di antara E1–E6;
pemilihan konfigurasi berdasarkan set uji tetap merupakan sumber
_optimistic bias_ yang tidak dapat dihilangkan dari desain ini.

Metrik perubahan citra (PSNR dan SSIM terhadap input awal), statistik mask
(jumlah region, cakupan, luas rata-rata dan maksimum), serta overlay dihitung
secara deterministik. Untuk Tabel 5, masing-masing 100 citra per kelas
disampel secara acak tanpa pengembalian dari citra unik setelah deduplikasi,
bukan khusus dari set uji; sampling memakai seed 42. Sampel ini hanya dipakai
untuk analisis deskriptif dan tidak digunakan untuk memilih parameter,
ambang, atau konfigurasi model.

Interval kepercayaan 95% dihitung dengan bootstrap persentil pada tingkat
citra uji sebanyak 5.000 resample, dengan seed 42 untuk set uji penuh.
Resampling tidak terstratifikasi menurut kelas; indeks yang sama digunakan
untuk kedua model dalam setiap perbandingan. Untuk subset pHash > 10
digunakan 5.000 resample berpasangan dengan seed 43. Uji McNemar eksak
membandingkan jumlah sampel yang hanya benar pada model pertama dengan yang
hanya benar pada model kedua. Nilai p tidak dikoreksi untuk pengujian
berganda. Bootstrap dan McNemar mengukur ketidakpastian sampling set uji,
bukan variasi antar-inisialisasi atau antar-pelatihan. Audit pHash memakai
DCT 64-bit pada citra grayscale 32×32 dan menghitung jarak Hamming minimum
ke seluruh citra latih. Hasilnya dibandingkan dengan 200 resampling set latih
tanpa pengembalian dari pool latih+validasi, memakai seed 0, dengan identitas
set uji aktual tetap. Pembanding ini mengendalikan jumlah kandidat dan query
uji, tetapi bukan distribusi nol untuk citra independen atau split pasien.

Batas desain meliputi: (a) tidak tersedia mask ground-truth, sehingga mask
kandidat tidak dapat dievaluasi dengan metrik segmentasi anatomis; (b) satu
seed dan satu eksperimen per konfigurasi; (c) split dilakukan pada tingkat
citra, bukan pasien atau rekaman, sehingga korelasi antar-citra dari sumber
yang sama tidak dapat dikesampingkan; (d) sumber daya komputasi membatasi
replikasi multi-seed; dan (e) set uji yang sama dipakai untuk membandingkan
enam konfigurasi, sehingga nilai tertinggi bersifat eksploratif.

## 4. Hasil dan Pembahasan

Metrik klasifikasi pada bab ini dihitung pada 600 citra uji yang tidak
digunakan untuk pelatihan atau pemilihan checkpoint. Setiap konfigurasi
dilatih dengan seed 42 pada GPU Tesla T4. Set uji memuat 479 label PCOS dan
121 label sehat; satu kesalahan klasifikasi setara dengan 0.17 poin
persentase akurasi. Seluruh konfigurasi dibandingkan pada set uji yang sama;
nilai tertinggi karena itu bersifat eksploratif dan belum menjadi estimasi
performa pada data independen. Audit Subbab 4.5 menemukan kemiripan
lintas-split; pada resampling set latih yang mempertahankan identitas set uji,
frekuensinya serupa dengan pembanding berukuran sama. Hasil itu tidak
membuktikan independensi pasien atau rekaman.

### 4.1. Perubahan Citra dan Klasifikasi (E1 vs E2)

Tabel 5 merangkum metrik perubahan citra dan statistik mask dari 100 citra
per kelas yang disampel dari pool unik setelah deduplikasi. BayesShrink
mengubah citra relatif kecil: PSNR 50.35 ± 1.95 dB pada kelas PCOS dan
52.07 ± 1.08 dB pada kelas sehat, dengan SSIM 0.996 di kedua kelas.
Sebaliknya, CLAHE menghasilkan perubahan piksel lebih besar: PSNR 17.05 ±
1.18 dB (PCOS) dan 17.59 ± 1.50 dB (sehat), sementara SSIM berada pada
rentang 0.74–0.77. Nilai ini mengukur perubahan terhadap input awal, bukan
kedekatan terhadap citra bersih rujukan. Delapan dari 200 citra sampel
menghasilkan mask Otsu kosong; nilai region, coverage, dan luas untuk citra
tersebut tercatat nol dan tetap disertakan dalam rata-rata. Pada sampel
tersebut, mask Otsu menghasilkan rata-rata 10.2 region per citra; coverage
rata-rata 28.49% pada PCOS dan 38.53% pada kelas sehat. Luas region maksimum
juga lebih tinggi pada sampel sehat (14.425 vs 7.614 piksel). Perbedaan
statistik ini tidak
memvalidasi ataupun menolak interpretasi anatomis mask; mask dapat menangkap
background gelap dan bayangan, seperti terlihat pada contoh Gambar 2. Dengan
tidak adanya anotasi ovarium, hasilnya hanya mendukung deskripsi mask sebagai
kandidat area gelap.

Pada sisi klasifikasi, denoising meningkatkan performa secara konsisten
namun kecil: akurasi E2 98.17% berbanding E1 97.67% (+0.50 poin persentase),
AUC 0.9976 berbanding 0.9968 (+0.0008), dan F1 98.84% berbanding 98.52%;
spesifisitas tetap 100% pada keduanya. Kriteria H1 mensyaratkan E2 lebih
tinggi ketat pada akurasi atau AUC tanpa regresi melebihi 0.005 pada metrik
lainnya; kedua syarat tersebut terpenuhi, sehingga **H1 diterima**. Bukti
ini lemah secara statistik: selisih akurasi +0.50 poin persentase memiliki
95% CI [−0.50, +1.67]. Pada uji McNemar, E2 saja benar pada 7 citra dan E1
saja benar pada 4 citra (p = 0.55). Verdict dipertahankan karena aturan prespecified, bukan karena
selisihnya terpisah dari noise.

BayesShrink menghasilkan PSNR sekitar 51 dB terhadap input awal, yang
menunjukkan perubahan piksel relatif kecil, tetapi tidak membuktikan bahwa
citra awal bersih atau bahwa hasil denoising lebih dekat ke citra ideal.
Sebaliknya, CLAHE menghasilkan perubahan lebih besar menurut PSNR dan SSIM.
Pada E3 (BayesShrink + CLAHE), akurasi turun menjadi 94.50% (−3.67 poin
dibanding E2), sementara AUC tetap 0.9970. Perubahan kontras dapat menggeser
skor prediksi di sekitar ambang 0.5; hasil ini menunjukkan akurasi yang lebih
rendah pada ambang tersebut dengan kemampuan diskriminasi AUC yang relatif
tetap. Karena tidak tersedia citra bersih rujukan, PSNR dan SSIM di sini hanya
meringkas perubahan terhadap input, bukan kualitas denoising.

**Tabel 5. Metrik perubahan citra terhadap input awal dan statistik mask per kelas
(n = 100 per kelas).**

| Metrik                     | PCOS (mean ± std) | Sehat (mean ± std) |
| -------------------------- | ----------------- | ------------------ |
| PSNR denoised (dB)         | 50.35 ± 1.95      | 52.07 ± 1.08       |
| SSIM denoised              | 0.9959 ± 0.0026   | 0.9967 ± 0.0022    |
| PSNR CLAHE (dB)            | 17.05 ± 1.18      | 17.59 ± 1.50       |
| SSIM CLAHE                 | 0.7386 ± 0.0395   | 0.7735 ± 0.0465    |
| Region Otsu (jumlah)       | 10.11 ± 5.23      | 10.36 ± 4.73       |
| Coverage Otsu (%)          | 28.49 ± 17.37     | 38.53 ± 10.59      |
| Luas region rata-rata (px) | 1624.07 ± 1609.38 | 2114.35 ± 1234.11  |
| Luas region maksimum (px)  | 7613.99 ± 6068.78 | 14425.13 ± 5342.91 |

![Gambar 2. Contoh keluaran prapemrosesan pada satu citra per kelas (kiri ke kanan: citra asli, denoised BayesShrink, CLAHE, dan overlay mask Otsu): (a) kelas PCOS dan (b) kelas kontrol sehat.](figures/fig2_preprocessing.png)

**Gambar 2. Contoh keluaran prapemrosesan pada satu citra per kelas (kiri ke kanan: citra asli, denoised BayesShrink, CLAHE, dan overlay mask Otsu): (a) kelas PCOS dan (b) kelas kontrol sehat.**

### 4.2. Pengaruh ROI Kandidat Area Gelap terhadap Klasifikasi (E3 vs E4 vs E5)

Perbandingan utama H2 adalah E4 (crop mask Otsu) terhadap E3. AUC E4
0.9971 hanya 0.0001 lebih tinggi dari E3 0.9970; 95% CI selisihnya
[−0.0008, +0.0013], sehingga bukti peningkatan AUC tidak kuat. Akurasi
berubah dari 94.50% menjadi 97.00% (+2.50 poin persentase; 95% CI
[+0.67, +4.33]), sedangkan F1 berubah dari 96.43% menjadi 98.09%
(+1.65 poin; 95% CI [+0.44, +2.89]). McNemar membandingkan kesalahan
berpasangan: E4 saja benar pada 23 citra dan E3 saja benar pada 8 citra
(p = 0.011). **H2 diterima menurut kriteria operasional yang ditetapkan
sebelum eksperimen utama**, tetapi hasil ini tidak membuktikan bahwa selisih
AUC berbeda dari nol. Dengan demikian, hasil lebih mendukung perubahan
performa pada ambang 0.5 daripada peningkatan kemampuan diskriminasi secara
umum.

E5 (masked) adalah pembanding sekunder dan tidak menentukan keputusan H2.
Pada set uji penuh, E5 memperoleh akurasi 98.67%, F1 99.16%, dan AUC
0.9980; spesifisitasnya 97.52% karena tiga dari 121 label sehat diprediksi
sebagai PCOS. Perbandingan eksploratif E5−E4 menunjukkan selisih akurasi
+1.67 poin (95% CI [+0.33, +3.17]) dan F1 +1.08 poin (95% CI
[+0.22, +2.09]). E5 saja benar pada 15 citra dan E4 saja benar pada 5 citra
(McNemar p = 0.0414, tidak dikoreksi untuk pengujian berganda); hasil ini
tidak digunakan untuk keputusan H2.

Perbedaan E3–E5 menunjukkan bahwa mode crop dan masking berkaitan dengan
performa yang berbeda pada set uji ini; hasilnya tidak mengidentifikasi
penyebab anatomis karena mask tidak divalidasi terhadap lokasi ovarium. ROI
crop mengubah bidang pandang dan ukuran relatif kandidat area gelap, sedangkan
masked input menekan piksel di luar mask pada citra penuh. E5 menghasilkan
tiga false positive, yang menurunkan spesifisitas menjadi 97.52%. Interpretasi
ini dibatasi oleh set uji yang hanya memuat 121 label sehat (20.2%) serta
hasil audit kemiripan pada Subbab 4.5. Tabel 6 merangkum keenam konfigurasi;
perbandingan dengan studi terdahulu dibahas menggunakan nama penulis dan
sitasi pada Subbab 4.6.

**Tabel 6. Hasil klasifikasi enam eksperimen pada set uji (n = 600).**

| ID  | Preprocessing       | Mode ROI | Attention      | Acc (%) | Prec (%) | Recall (%) | F1 (%) | Spec (%) | AUC    | Param (M) | Lat. (ms CPU) |
| --- | ------------------- | -------------- | -------------- | ------- | -------- | ---------- | ------ | -------- | ------ | --------- | ------------- |
| E1  | Baseline            | Full           | Self-attention | 97.67   | 100.00   | 97.08      | 98.52  | 100.00   | 0.9968 | 11.42     | 138.86        |
| E2  | BayesShrink         | Full           | Self-attention | 98.17   | 100.00   | 97.70      | 98.84  | 100.00   | 0.9976 | 11.42     | 114.08        |
| E3  | BayesShrink + CLAHE | Full           | Self-attention | 94.50   | 100.00   | 93.11      | 96.43  | 100.00   | 0.9970 | 11.42     | 114.36        |
| E4  | BayesShrink + CLAHE | ROI            | Self-attention | 97.00   | 100.00   | 96.24      | 98.09  | 100.00   | 0.9971 | 11.42     | 128.93        |
| E5  | BayesShrink + CLAHE | Masked         | Self-attention | 98.67   | 99.37    | 98.96      | 99.16  | 97.52    | 0.9980 | 11.42     | 119.95        |
| E6  | BayesShrink + CLAHE | ROI            | CBAM           | 96.33   | 100.00   | 95.41      | 97.65  | 100.00   | 0.9965 | 7.35      | 150.87        |

Selisih pada narasi dihitung dari nilai metrik sebelum pembulatan; nilai di
tabel dibulatkan dua desimal sehingga pengurangan angka tampilan dapat
berbeda 0.01 poin persentase.

![Gambar 3. Kurva ROC dan matriks konfusi konfigurasi utama: (a) kurva ROC E4 (ROI crop), (b) matriks konfusi E4, (c) kurva ROC E5 (masked input), dan (d) matriks konfusi E5.](figures/fig3_evaluation.png)

**Gambar 3. Kurva ROC dan matriks konfusi konfigurasi utama: (a) kurva ROC E4 (ROI crop), (b) matriks konfusi E4, (c) kurva ROC E5 (masked input), dan (d) matriks konfusi E5.**

### 4.3. Perbandingan Mekanisme Attention (E4 vs E6)

Verdict H3 diuji dengan membandingkan E6 (CBAM) terhadap E4 (self-attention)
pada preprocessing dan mode input yang sama. E6 memakai 7.35 juta parameter,
35.6% lebih sedikit daripada 11.42 juta pada E4. Namun E6 hanya mencapai
akurasi 96.33% (vs 97.00%) dan AUC 0.9965 (vs 0.9971), dengan latensi CPU
150.87 ms (vs 128.93 ms, +17.0%). Selisih akurasi −0.67 poin persentase
memiliki 95% CI [−2.17, +0.83]. Pada uji McNemar, E6 saja benar pada 8
citra dan E4 saja benar pada 12 citra (p = 0.50). Selisih AUC −0.0006
memiliki CI [−0.0023, +0.0007]; kedua interval mencakup nol. Secara titik,
penurunan akurasi 0.0067 melewati toleransi 0.005, tetapi bukti yang tegas
adalah latensi: E6 lebih lambat 17.0%. Kriteria H3 menuntut akurasi dan AUC
tidak turun lebih dari 0.005, parameter lebih sedikit, dan latensi tidak
lebih besar; karena syarat latensi gagal dan penurunan akurasi di atas
toleransi, **H3 ditolak**. Penolakan ini bertumpu pada biaya inferensi,
bukan pada klaim bahwa CBAM secara signifikan lebih rendah akurasinya.

Hasil ini menunjukkan bahwa jumlah parameter yang lebih kecil tidak otomatis
menurunkan biaya inferensi. Survei mekanisme attention menunjukkan bahwa tidak
ada satu varian yang unggul di semua tugas, sehingga perbandingan harus
diikat pada konteks arsitektur dan perangkat [26]. CBAM menambahkan dua tahap
gating berurutan, yaitu channel attention lalu spatial attention, pada peta
fitur akhir sebelum pooling. Pada CPU, rangkaian operasi tersebut lebih mahal
daripada proyeksi Q/K/V self-attention yang berjalan pada 49 token. Parameter
dan latensi adalah dua sumbu efisiensi yang berbeda; klaim arsitektur ringan
pada Tiwari dkk. [4] tanpa pengukuran latensi tidak cukup untuk menyimpulkan
kesiapan low-resource. Karena identitas CPU dan jumlah thread tidak tercatat,
temuan latensi ini hanya berlaku untuk sesi benchmark tersebut dan tidak dapat
digeneralisasi ke perangkat lain. Tabel 7 merangkum keputusan ketiga hipotesis
beserta kriterianya.

**Tabel 7. Ringkasan keputusan evaluasi hipotesis penelitian.**

| Hipotesis | Perbandingan | Kriteria                                                                         | Verdict        |
| --------- | ------------ | -------------------------------------------------------------------------------- | -------------- |
| H1        | E2 vs E1     | akurasi/AUC lebih tinggi ketat tanpa regresi > 0.005                             | diterima       |
| H2        | E4 vs E3     | AUC lebih tinggi dan F1 tidak turun > 0.005                                      | diterima       |
| H3        | E6 vs E4     | akurasi dan AUC ≥ E4 − 0.005, parameter lebih sedikit, latensi tidak lebih besar | ditolak         |

### 4.4. Interpretasi Kualitatif dengan Grad-CAM

Gambar 4 menampilkan heatmap Grad-CAM [27] dari E4 untuk lima citra uji
pertama. Kelimanya kebetulan terklasifikasi benar, tetapi pemilihan sampel
tidak didasarkan pada kebenaran prediksi, kelas, maupun tingkat kesulitan;
gambar ini karena itu bukan sampel representatif. Grad-CAM dihitung pada
keluaran denseblock4, yaitu peta fitur 1024×7×7 sebelum norm5, attention, dan
pooling. Grad-CAM adalah metode penjelasan pasca-hoc [28], dan satu sel
heatmap mewakili area 32×32 piksel pada input 224×224. Resolusi tersebut tidak
cukup untuk menempatkan struktur gelap berukuran 2–9 mm [3].

Pada Gambar 4, aktivasi E4 membentuk blob kasar pada area citra yang masuk
ke model; pada beberapa sampel, massa aktivasi mencapai tepi citra. Heatmap
ini tidak cukup untuk mengidentifikasi struktur anatomis yang digunakan model.
Gambar tersebut tidak membuktikan deteksi ovarium atau struktur individual,
tidak menunjukkan keselarasan kuantitatif dengan mask Otsu, dan tidak
menyingkirkan kemungkinan pemanfaatan artefak tepi, penanda perangkat, atau
korelasi dengan kelas. Karena hanya lima sampel diperiksa
dan tidak ada kuantifikasi korelasi heatmap terhadap mask, subbab ini
bersifat ilustratif dan tidak dipakai sebagai bukti H2.

![Gambar 4. Visualisasi heatmap Grad-CAM konfigurasi E4 pada lima citra uji pertama (citra asli, heatmap aktivasi, dan overlay aktivasi).](figures/fig4_gradcam.png)

**Gambar 4. Visualisasi heatmap Grad-CAM konfigurasi E4 pada lima citra uji pertama (citra asli, heatmap aktivasi, dan overlay aktivasi).**

### 4.5. Audit Kemiripan Perseptual dan Sensitivitas Hasil

Deduplikasi MD5 pada Subbab 3.1 hanya membuang salinan byte-identik. Audit
perseptual menghitung *perceptual hash* (pHash) 64-bit dari citra grayscale
32×32 menggunakan DCT 2D; 8×8 koefisien frekuensi rendah diambangkan terhadap
median. Untuk setiap citra uji, jarak Hamming minimum dihitung terhadap
seluruh 2.797 citra latih. Ambang pada Tabel 8 merupakan kisi deskriptif
untuk analisis sensitivitas, bukan batas klinis atau batas duplikasi yang
telah tervalidasi.

Pembanding satu pasangan acak tidak digunakan karena tidak sebanding dengan
pencarian minimum terhadap ribuan kandidat. Sebagai referensi bersyarat,
identitas 600 citra uji dipertahankan, lalu 200 set latih berukuran 2.797
disampel tanpa pengembalian dari pool 3.396 citra non-uji (latih aktual dan
validasi) dengan seed 0. Sisa 599 citra menjadi set validasi. Jarak minimum
setiap citra uji dihitung terhadap semua kandidat latih pada tiap resampling.
Referensi ini mempertahankan jumlah kandidat dan citra uji. Namun, prosedur
tersebut tidak membentuk pembanding yang merepresentasikan citra independen
atau pembagian data berdasarkan pasien. Split aktual direkonstruksi dari
urutan file, penghapusan MD5 keep-first, dan seed 42; metrik E1–E6 cocok
dengan Tabel 6 hingga empat desimal.

**Tabel 8. Jarak Hamming minimum citra uji ke citra latih terdekat dan
referensi resampling set latih dengan identitas uji tetap (pHash 64-bit,
n = 600).**

| Jarak minimum | Citra uji (n) | Persentase aktual | Referensi resampling set latih: median [persentil 2.5–97.5] |
| ------------- | ------------- | ---------------- | --------------------------------------------------------- |
| ≤ 0           | 100           | 16.7%            | 17.2% [16.0, 18.2]                                        |
| ≤ 2           | 212           | 35.3%            | 35.8% [34.2, 37.2]                                        |
| ≤ 4           | 287           | 47.8%            | 48.2% [46.8, 49.5]                                        |
| ≤ 6           | 340           | 56.7%            | 57.5% [56.3, 58.7]                                        |
| ≤ 8           | 391           | 65.2%            | 65.7% [64.3, 66.8]                                        |
| ≤ 10          | 443           | 73.8%            | 75.0% [73.8, 76.0]                                        |

Proporsi split aktual berada di dalam rentang persentil resampling set latih
pada semua ambang yang ditampilkan. Pada jarak ≤ 6, proporsinya 56.7%
dibanding median referensi 57.5%; pada jarak ≤ 10, 73.8% dibanding 75.0%.
Dengan jumlah kandidat dan citra uji yang sama, split aktual tidak
menunjukkan tingkat kemiripan yang lebih tinggi daripada set latih alternatif
pada resampling bersyarat ini. Namun, referensi tersebut tetap berasal dari
pool yang sama dan tidak membuktikan bahwa citra latih dan uji independen.
Analisis resampling hanya mengevaluasi apakah tingkat kemiripan split aktual
berbeda dari pembagian acak alternatif dalam pool yang sama; analisis ini
tidak menguji independensi pasien, pemeriksaan, atau sumber citra.

Pada 100 pasangan dengan jarak pHash minimum 0, pemeriksaan piksel setelah
resize 128×128 menemukan 13 pasangan dengan MAE < 1 dan 33 dengan korelasi
> 0.99. Tetangga terdekat dipilih sebagai indeks dengan jarak minimum pertama
pada urutan set latih, tanpa tie-break acak: 269 dari 600 citra uji memiliki
lebih dari satu kandidat latih pada jarak minimum (maksimum 26 kandidat), dan
100 citra berjarak nol memiliki 342 pasangan nol dengan 148 citra latih unik.
Pemeriksaan piksel pada 100 pasangan pertama karena itu tidak mewakili seluruh
pasangan berjarak nol; 100 pasangan tersebut berasal dari 100 citra uji dan
bukan 100 kelompok duplikat unik. Hash identik tidak
dengan sendirinya berarti file atau rekaman identik; angka pixel-level
tersebut menunjukkan kemiripan kuat pada sebagian pasangan, tetapi tidak
menetapkan asal citra. Secara deskriptif, median jarak minimum adalah 4 pada
label PCOS dan 10 pada label sehat; 307/479 citra PCOS serta 33/121 citra
sehat memiliki tetangga latih pada jarak ≤ 6. Perbedaan ini tidak cukup untuk
menyimpulkan bahwa metrik kelas tertentu terangkat.

Sebagai analisis sensitivitas eksploratif, metrik juga dihitung pada 157 citra
dengan jarak minimum pHash > 10 (47 berlabel sehat dan 110 berlabel PCOS).
Kriteria ini hanya membentuk subset kemiripan rendah; ia tidak menjamin
kebebasan dari duplikasi atau ketergantungan sumber.

**Tabel 9. Metrik pada set uji penuh dan subset dengan jarak pHash minimum > 10.**

| ID  | Acc penuh (%) | F1 penuh (%) | AUC penuh | Acc pHash > 10 (%) | F1 pHash > 10 (%) | AUC pHash > 10 |
| --- | ------------- | ------------ | --------- | ------------------ | ----------------- | -------------- |
| E1  | 97.67         | 98.52        | 0.9968    | 97.45              | 98.15             | 0.9983         |
| E2  | 98.17         | 98.84        | 0.9976    | 98.09              | 98.62             | 0.9963         |
| E3  | 94.50         | 96.43        | 0.9970    | 96.18              | 97.20             | 0.9963         |
| E4  | 97.00         | 98.09        | 0.9971    | 96.82              | 97.67             | 0.9959         |
| E5  | 98.67         | 99.16        | 0.9980    | 98.09              | 98.62             | 0.9990         |
| E6  | 96.33         | 97.65        | 0.9965    | 96.18              | 97.20             | 0.9934         |

Pada subset kemiripan rendah, selisih F1 E4−E3 adalah +0.48 poin persentase,
dengan paired-bootstrap 95% CI [−1.49, +2.68]; selisih AUC adalah −0.0004
(95% CI [−0.0031, +0.0015]). McNemar mencatat E4 saja benar pada 3 citra dan
E3 saja benar pada 2 citra (p = 1.00); uji ini menilai kesalahan klasifikasi
berpasangan, bukan selisih F1. Untuk E5−E4, McNemar mencatat 3 berbanding 1
citra yang hanya benar pada masing-masing model (p = 0.63). Analisis subset
ini bersifat eksploratif, berukuran kecil, dan tidak menggantikan evaluasi
pada split yang dikelompokkan menurut sumber atau pasien.

Hasil audit menunjukkan bahwa jarak pHash dekat umum terjadi pada pembagian
acak citra dari pool ini, tetapi tidak membuktikan apakah citra dekat berasal
dari pasien atau rekaman yang sama. Karena itu metrik Tabel 6 berpotensi
dipengaruhi kemiripan antar-split, namun bukan estimasi performa
pasien-independen. Evaluasi berdasarkan identitas pasien/rekaman, jika
metadata dapat diperoleh, atau pemisahan klaster citra yang terverifikasi
diperlukan untuk menjawab pertanyaan generalisasi tersebut.

### 4.6. Perbandingan dengan Studi Terdahulu

E5 mencapai akurasi 98.67% dan AUC 0.9980; E2 mencapai akurasi 98.17% dan
AUC 0.9976 pada set uji penelitian ini. Tiwari dkk. [4] melaporkan akurasi
99.13% pada dataset yang sama dan menyatakan bahwa data memuat kelompok
duplikat. Artikel tersebut tidak menjelaskan secara eksplisit apakah
deduplikasi dilakukan sebelum pembagian data, sehingga kesetaraan protokol
evaluasi tidak dapat dipastikan. Penelitian ini menghapus 7.788 salinan
byte-identik, tetapi audit pHash menunjukkan bahwa kemiripan lintas-split
umum terjadi pada pembagian acak dari pool ini. Karena prosedur deduplikasi
dan evaluasinya tidak sebanding, selisih angka akurasi tidak dapat ditafsirkan
sebagai keunggulan salah satu metode. Angka 99.13% dipakai sebagai konteks,
bukan sebagai tolok ukur yang setara. Perbandingan dengan Sundari dkk. [5]
juga terbatas karena dataset dan komposisi datanya berbeda.

Perbandingan utama dalam penelitian ini adalah antar-konfigurasi pada split
yang sama. E1 mencapai akurasi 97.67%; E2 berbeda +0.50 poin. Perubahan
performa pada E3–E5 perlu dibaca bersama interval ketidakpastian pada Subbab
4.2 dan analisis sensitivitas pada Subbab 4.5. Hasil hanya mendukung
pernyataan tentang benchmark tingkat citra ini. Pengukuran parameter dan
latensi merupakan latensi model saja pada satu sesi CPU, bukan evaluasi
deployment pada perangkat sasaran.

### 4.7. Batasan dan Ancaman Validitas

1. Pembagian dilakukan pada tingkat citra dan tidak terstratifikasi; metadata
   pasien atau rekaman tidak tersedia dalam berkas yang dianalisis. Referensi
   resampling set latih dengan identitas uji tetap menunjukkan bahwa tingkat
   pHash dekat split aktual tidak lebih tinggi daripada resampling alternatif
   dalam pool yang sama, tetapi tidak mengungkap asal pasangan atau
   independensi pasien. Pengaruh kemiripan terhadap metrik tidak dapat
   dikuantifikasi dari audit ini.
2. Setiap konfigurasi memakai satu seed dan satu eksperimen. Bootstrap pada
   tingkat citra hanya menangkap variasi sampling set uji, bukan variasi
   inisialisasi atau pelatihan. Replikasi multi-seed dan evaluasi pada split
   yang dikelompokkan menurut pasien/rekaman, jika metadata tersedia,
   diperlukan.
3. Set uji kecil (600 citra: 479 berlabel PCOS, 121 sehat); satu kesalahan
   mengubah akurasi sebesar 0.17 poin. Set uji yang sama dipakai untuk
   membandingkan enam konfigurasi, sehingga nilai tertinggi bersifat
   eksploratif. AUC E4 hanya 0.0001 di atas E3 dan interval selisihnya
   mencakup nol. H2 diterima sesuai aturan operasional, sementara F1 E4−E3
   pada subset pHash > 10 memiliki 95% CI yang juga mencakup nol.
4. Rasio kelas set latih sekitar 4:1. Karena itu akurasi dibaca bersama
   precision, recall, F1, spesifisitas, dan AUC; bobot loss dihitung dari
   distribusi kelas set latih.
5. Mask tidak memiliki anotasi ground-truth. Ia merupakan kandidat area
   gelap berbasis intensitas, bukan segmentasi ovarium tervalidasi. Statistik
   region dan contoh overlay tidak menggantikan evaluasi terhadap anotasi
   anatomis.
6. Latensi yang dilaporkan hanya mengukur forward model pada CPU dalam satu
   sesi, bukan preprocessing atau keseluruhan pipeline. Identitas CPU dan
   jumlah thread tidak tercatat, sehingga angka tersebut bukan benchmark
   perangkat sasaran.
7. Audit deduplikasi menemukan nol konflik label lintas kelas, tetapi
   dokumentasi yang tersedia tidak menjelaskan prosedur penetapan label
   klinis. Karakteristik perangkat, institusi, dan tanggal akuisisi juga tidak
   tersedia. Hasil dipahami sebagai klasifikasi label dataset, bukan diagnosis
   klinis. Pernyataan etik dan ketersediaan kode perlu mengikuti dokumentasi
   dataset, kebijakan jurnal, dan keputusan penulis sebelum pengiriman.

## 5. Kesimpulan

Penelitian ini mengukur tiga aspek pada satu benchmark: BayesShrink,
pembangkitan ROI kandidat berbasis area gelap, dan perbandingan self-attention
dengan CBAM. E2 memperoleh akurasi 98.17% dibanding 97.67% pada E1, tetapi
selisih +0.50 poin memiliki 95% CI [−0.50, +1.67]; H1 diterima hanya menurut
kriteria operasional yang ditetapkan. Untuk H2, E4 memperoleh akurasi 97.00%
dan F1 98.09% dibanding 94.50% dan 96.43% pada E3. H2 memenuhi aturan
operasional, namun selisih AUC hanya +0.0001 dengan interval yang mencakup
nol. E5 mencapai nilai tertinggi pada set uji penuh (akurasi 98.67%, F1
99.16%, AUC 0.9980), tetapi tetap merupakan hasil pembanding sekunder dan
eksploratif karena set uji yang sama dipakai untuk membandingkan enam
konfigurasi.

Audit pHash dengan 200 resampling set latih yang mempertahankan identitas uji
menunjukkan bahwa 56.7% citra uji pada split aktual memiliki tetangga latih
berjarak ≤6, dibanding median referensi 57.5%. Pada subset kemiripan rendah
dengan jarak minimum >10, selisih F1 E4−E3 adalah +0.48 poin dengan 95% CI
[−1.49, +2.68]. Audit ini tidak membuktikan kebocoran atau independensi
pasien; hasil klasifikasi tetap terbatas pada pembagian data tingkat citra
yang digunakan. Audit deduplikasi tidak menemukan konflik label lintas kelas,
tetapi label dataset tetap tidak terverifikasi secara klinis. CBAM memiliki
35.6% lebih sedikit parameter tetapi latensi model-only CPU 17.0% lebih tinggi
pada sesi pengukuran, sehingga H3 ditolak berdasarkan kriteria efisiensi yang
ditetapkan, bukan karena perbedaan akurasi yang terbukti signifikan.

Kesimpulan perlu diuji kembali melalui split berdasarkan pasien/rekaman atau
klaster sumber yang tervalidasi, replikasi multi-seed, dan evaluasi eksternal.
Mask kandidat area gelap juga memerlukan validasi anatomis sebelum disebut
sebagai ROI ovarium. Karena dokumentasi lokal tidak menetapkan asal klinis
label, hasil ini ditafsirkan sebagai klasifikasi label dataset, bukan
kemampuan diagnosis klinis.

## Konflik Kepentingan

Penulis menyatakan tidak ada konflik kepentingan dalam penelitian ini.

## Pendanaan

[FILL: nyatakan sumber pendanaan, atau konfirmasi pernyataan bahwa penelitian
ini tidak menerima pendanaan khusus dari lembaga publik, komersial, maupun
nirlaba.]

## Kontribusi Penulis

[FILL: uraikan kontribusi tiap penulis (konseptualisasi, metodologi, perangkat
lunak, validasi, analisis formal, penulisan, dan supervisi) setelah disepakati
seluruh penulis.]

## Ucapan Terima Kasih

Penulis mengucapkan terima kasih kepada penyedia PCOS-XAI Ultrasound:
Real-World Training Dataset di Kaggle yang telah menyediakan data secara
terbuka untuk penelitian ini.

## Ketersediaan Data dan Kode

Dataset tersedia melalui sumber yang dirujuk pada [9] dan tidak disertakan
ulang. Kode sumber, konfigurasi eksperimen, dan skrip evaluasi tersedia di
https://github.com/anggamys/pcos-classification pada versi
[FILL: tag/commit yang menghasilkan Tabel 5–9].

## Pernyataan Etik

[FILL: konfirmasi kewajiban atau persetujuan etik berdasarkan dokumentasi
penyedia dataset dan kebijakan institusi; jangan menyatakan pengecualian tanpa
konfirmasi.]

## Daftar Pustaka

[1] H. J. Teede et al., "Recommendations from the 2023 International Evidence-based Guideline for the Assessment and Management of Polycystic Ovary Syndrome," Fertility and Sterility, vol. 120, no. 4, pp. 767–793, 2023, doi: 10.1016/j.fertnstert.2023.07.025.

[2] Rotterdam ESHRE/ASRM-Sponsored PCOS Consensus Workshop Group, "Revised 2003 consensus on diagnostic criteria and long-term health risks related to polycystic ovary syndrome," Fertility and Sterility, vol. 81, no. 1, pp. 19–25, 2004, doi: 10.1016/j.fertnstert.2003.10.004.

[3] M. A. Coelho Neto et al., "Counting ovarian antral follicles by ultrasound: A practical guide," Ultrasound in Obstetrics & Gynecology, vol. 51, no. 1, pp. 10–20, 2017, doi: 10.1002/uog.18945.

[4] S. Tiwari, A. Shukla, and A. K. Sharma, "Attention-guided lightweight deep learning architecture for classification of polycystic ovary syndrome from ultrasound images," Intelligence-Based Medicine, vol. 13, 100358, 2026, doi: 10.1016/j.ibmed.2026.100358.

[5] M. S. Sundari, N. V. Sailaja, D. Swapna, S. Vikkurty, V. C. Jadala, K. Durga, and P. Thottempudi, "Transfer learning-enhanced CNN model for integrative ultrasound and biomarker-based diagnosis of polycystic ovarian disease," Scientific Reports, vol. 15, no. 1, 34519, 2025, doi: 10.1038/s41598-025-17711-w.

[6] J. Fan, J. Liu, Q. Chen, W. Wang, and Y. Wu, "Accurate ovarian cyst classification with a lightweight deep learning model for ultrasound images," IEEE Access, vol. 11, pp. 110681–110691, 2023, doi: 10.1109/ACCESS.2023.3321408.

[7] S. A. Suha and M. N. Islam, "An extended machine learning technique for polycystic ovary syndrome detection using ovary ultrasound image," Scientific Reports, vol. 12, no. 1, 17123, 2022, doi: 10.1038/s41598-022-21724-0.

[8] B. Zhao et al., "A deep learning-based automatic recognition model for polycystic ovary ultrasound images," Balkan Medical Journal, vol. 42, no. 5, pp. 419–428, 2025, doi: 10.4274/balkanmedj.galenos.2025.2025-5-114.

[9] ibadeus, "PCOS-XAI Ultrasound: Real-World Training Dataset," Kaggle, 2025. [Online]. Available: https://www.kaggle.com/datasets/ibadeus/pcos-xai-ultrasound-dataset. [Accessed: Nov. 19, 2026].

[10] D. Murcia-Gómez, I. Rojas, and O. Valenzuela, "Impact of image preprocessing methods and deep learning models for classifying histopathological breast cancer images," Applied Sciences, vol. 12, no. 22, 11375, 2022, doi: 10.3390/app122211375.

[11] S. M. Pizer et al., "Adaptive histogram equalization and its variations," Computer Vision, Graphics, and Image Processing, vol. 39, no. 3, pp. 355–368, 1987, doi: 10.1016/S0734-189X(87)80186-X.

[12] D. L. Donoho and J. M. Johnstone, "Ideal spatial adaptation by wavelet shrinkage," Biometrika, vol. 81, no. 3, pp. 425–455, 1994, doi: 10.1093/biomet/81.3.425.

[13] S. G. Chang, B. Yu, and M. Vetterli, "Adaptive wavelet thresholding for image denoising and compression," IEEE Transactions on Image Processing, vol. 9, no. 9, pp. 1528–1546, 2000, doi: 10.1109/83.862633.

[14] Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, "Image quality assessment: From error visibility to structural similarity," IEEE Transactions on Image Processing, vol. 13, no. 4, pp. 600–612, 2004, doi: 10.1109/TIP.2003.819861.

[15] N. Otsu, "A threshold selection method from gray-level histograms," IEEE Transactions on Systems, Man, and Cybernetics, vol. 9, no. 1, pp. 62–66, 1979, doi: 10.1109/TSMC.1979.4310076.

[16] G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, "Densely connected convolutional networks," in Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2017, pp. 4700–4708, doi: 10.1109/CVPR.2017.243.

[17] H. E. Kim, A. Cosa-Linan, N. Santhanam, M. Jannesari, M. E. Maros, and T. Ganslandt, "Transfer learning for medical image classification: A literature review," BMC Medical Imaging, vol. 22, no. 1, 69, 2022, doi: 10.1186/s12880-022-00793-7.

[18] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.

[19] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, "CBAM: Convolutional block attention module," in Proc. European Conference on Computer Vision (ECCV), 2018, pp. 3–19, doi: 10.1007/978-3-030-01234-2_1.

[20] J. Hu, L. Shen, and G. Sun, "Squeeze-and-excitation networks," in Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2018, pp. 7132–7141, doi: 10.1109/CVPR.2018.7454510.

[21] A. Vaswani et al., "Attention is all you need," in Proc. Advances in Neural Information Processing Systems (NeurIPS), 2017, pp. 5998–6008.

[22] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2018, pp. 4510–4520, doi: 10.1109/CVPR.2018.00474.

[23] C. Shorten and T. M. Khoshgoftaar, "A survey on image data augmentation for deep learning," Journal of Big Data, vol. 6, no. 1, 60, 2019, doi: 10.1186/s40537-019-0197-0.

[24] F. Garcea, A. Serra, F. Lamberti, and L. Morra, "Data augmentation for medical imaging: A systematic literature review," Computers in Biology and Medicine, vol. 152, 106391, 2022, doi: 10.1016/j.compbiomed.2022.106391.

[25] C. J. Hellín et al., "Unraveling the impact of class imbalance on deep-learning models for medical image classification," Applied Sciences, vol. 14, no. 8, 3419, 2024, doi: 10.3390/app14083419.

[26] M.-H. Guo et al., "Attention mechanisms in computer vision: A survey," Computational Visual Media, vol. 8, no. 3, pp. 331–368, 2022, doi: 10.1007/s41095-022-0271-y.

[27] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Batra, and D. Parikh, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in Proc. IEEE International Conference on Computer Vision (ICCV), 2017, pp. 618–626, doi: 10.1109/ICCV.2017.74.

[28] C. Patrício, J. C. Neves, and L. F. Teixeira, "Explainable deep learning methods in medical image classification: A survey," ACM Computing Surveys, vol. 56, no. 4, pp. 1–41, 2023, doi: 10.1145/3625287.
