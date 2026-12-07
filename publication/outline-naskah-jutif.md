# Outline Naskah JUTIF — PCOS Classification

Target: JUTIF Vol. 7 No. 2 (Februari 2026) atau terbitan berikutnya (rolling submission).
Sumber konten: `references/kajian-literatur-gap-hipotesis.md` (sumber tunggal narasi),
`README.md` (teknis), `experiments/results/results.csv` (hasil E1–E6, tersedia).

## Keputusan pra-penulisan (perlu dikunci lebih dulu)

| Keputusan                   | Opsi                                                                                                                                                                                                                 | Status                                               |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| Bahasa isi                  | Indonesia (judul/abstrak/kata kunci Inggris) atau full Inggris                                                                                                                                                       | Dikunci: Indonesia, judul/abstrak/kata kunci Inggris |
| Cara tulis                  | Edit langsung `JUTIF-Template.docx`                                                                                                                                                                                  | Sesuai saran panduan                                 |
| Bagian Result               | E1–E6 selesai; draf revisi memuat audit pHash dengan referensi split berukuran sama dan bootstrap subset kemiripan rendah                                                                                         | Revisi metode dan framing selesai; metadata penulis masih kosong |
| Framing replikasi Artikel 1 | Angka awal 99,72% dan klaim duplikasi 81% tidak dimasukkan sebagai hasil naskah karena artefak audit awal tidak tersedia untuk verifikasi                                                                              | Disimpan sebagai catatan internal, bukan bukti artikel |
| Sudut evaluasi              | Analisis Citra Medis (performa diagnostik + interpretabilitas); PSNR/SSIM dari sisi PCD dilaporkan sebagai bukti deskriptif H1, bukan cerita utama                                                                   | Sesuai README proyek                                 |

## Judul (≤ 20 kata, Inggris, tanpa nama studi kasus)

Judul yang digunakan (19 kata):

> **Impact of Wavelet Denoising and Unsupervised Dark-Region Candidate ROI
> Generation on PCOS Classification from Ultrasound Images Using Attention-Based
> DenseNet-121**

Alternatif judul (14 kata, menonjolkan perbandingan attention):

> **Dark-Region Candidate ROI and Attention Mechanism Comparison for PCOS
> Ultrasound Classification with Grad-CAM**

Catatan: kata "Grad-CAM" di judul opsional; cukup di abstrak/kata kunci bila ingin judul fokus metode.

## Informasi penulis (placeholder)

- Nama tanpa gelar; `*` pada corresponding author.
- Afiliasi Inggris: Department of Informatics, Jenderal Soedirman University, Indonesia.
- Email hanya corresponding author; nomor telepon/WhatsApp diisi di sistem submission (tidak tampil).

## Abstrak (150–250 kata, Inggris, spasi 1, tanpa sitasi)

Lima gerakan, masing-masing 1–2 kalimat:

1. **Latar belakang**: interpretasi USG PCOS subjektif antar-operator; dua studi
   terdahulu memakai attention tanpa ablasi denoising dan tanpa membandingkan
   mekanisme attention.
2. **Tujuan**: mengukur pengaruh wavelet denoising (BayesShrink) dan
   pembangkitan ROI kandidat area gelap terhadap DenseNet-121 + attention,
   serta membandingkan self-attention dengan CBAM.
3. **Metode**: enam konfigurasi E1–E6 pada PCOS-XAI (3.996 citra unik setelah
   deduplikasi MD5; split acak non-stratified 70/15/15; kelas train 2.236 PCOS
   dan 561 sehat); metrik klasifikasi, latensi model, dan Grad-CAM.
4. **Hasil**: H1 diterima menurut aturan operasional, tetapi bukti statistik
   lemah; H2 diterima secara operasional meski selisih AUC kecil; E5 adalah
   pembanding sekunder; H3 ditolak terutama karena latensi. pHash split aktual
   dibandingkan dengan 200 split acak berukuran sama; pada 157 citra dengan
   jarak minimum >10, paired-bootstrap F1 E4−E3 memiliki CI yang mencakup nol.
5. **Temuan/dampak**: perbandingan ini terbatas pada benchmark tingkat citra;
   tidak membuktikan generalisasi pasien-independen atau validitas anatomis
   mask kandidat area gelap.

Kata kunci (3–6, alfabetis, Inggris): Attention Mechanism; CBAM;
Dark-Region Candidate ROI; Deep Learning; Polycystic Ovary Syndrome;
Ultrasound Classification.

## Sistematika bab (judul eksplisit, maksimal 2 level; total ±4.000–5.000 kata di luar abstrak/referensi)

### 1. Introduction (10–20% → ±600–900 kata)

1.1 Konteks: PCOS, peran USG transvaginal, kriteria Rotterdam, subjektivitas
operator. (±2 paragraf)

1.2 Kebutuhan CAD berbasis deep learning + kajian pustaka mini: Artikel 1
(Tiwari dkk.), Artikel 2 (Sundari dkk.), ditambah 2–4 studi lain, disusun
naratif → mengarah ke **gap G4 (tanpa perbandingan mekanisme attention) dan sisa
G5 (klaim lightweight tanpa pengukuran)**. G1–G3 disebut singkat sebagai
keterbatasan/laporkan, bukan scope. (±2–3 paragraf)

1.3 Tujuan eksplisit (3 rumusan masalah dari §3 kajian literatur) dan implikasi
metode secara implisit. (±1 paragraf)

Sumber kalimat: §1–§2 kajian literatur. Jangan duplikasi detail panjang artikel —
pindahkan ke Related Work/Method agar alur hemat kata.

### 2. Related Work (opsional bab terpisah; JUTIF membolehkan bab tambahan)

Judul eksplisit bila dipisah: "Related Works on Ultrasound-Based PCOS
Classification". Isi: komparasi Artikel 1 vs Artikel 2 (+ studi lain) dalam
tabel ringkas (arsitektur, preprocessing, dataset, ablasi, attention,
ketidakpastian, pengukuran efisiensi), ditutup narasi benang yang tinggal.

Pilihan ini menambah jumlah kata; bila total mepet batas, gabungkan ke dalam
Introduction tanpa bab sendiri.

### 3. Proposed Method (20–30% → ±1.200–1.700 kata)

Judul: dark-region candidate ROI generation; hindari klaim segmentasi atau
deteksi ovarium tervalidasi.

3.1 **Dataset and Deduplication** — PCOS-XAI 11.784 citra mentah → MD5
keep-first → 3.996 unik (3.184 PCOS, 812 sehat). Split acak non-stratified
70/15/15 seed 42; laporkan distribusi kelas tiap split dan keterbatasan label
serta metadata pasien yang tidak tersedia.

3.2 **Preprocessing Pipeline** — RGB; CLAHE lebih dahulu pada E3–E6, lalu
BayesShrink; mask sementara dihitung pada kanvas 224×224; crop/masking pada
ukuran asal; transformasi model dan normalisasi ImageNet setelahnya. Fig. 1
menunjukkan ROI kandidat area gelap dan mode input.

3.3 **Dark-Region Candidate ROI Generation and Input Modes** — E4/E5 Otsu
saja; 224×224, 256 bin, opening disk r=2, closing disk r=3, buang komponen
tepi, min-area 80, fallback persentil 15 jika coverage >50%; mask kosong
mengembalikan citra asal. Adaptive threshold dan hole filling tidak digunakan
dalam eksperimen utama.

3.4 **Attention Mechanisms and Backbone** — hanya self-attention dan CBAM
dievaluasi. Self-attention: peta fitur 1024×7×7, 49 token, 8 head; CBAM:
reduction 16 dan kernel spatial 7×7. SE-Net dan transformer hanya disebut
sebagai kandidat yang tidak dievaluasi.

3.5 **Training Protocol and Class Imbalance Handling** — Adam (lr 1e-4,
weight decay 1e-4), 30 epoch maksimum, AMP, early stopping berdasar val loss
(patience 10), scheduler (patience 5, factor 0.5), augmentasi lengkap, dan
bobot loss n_neg/n_pos dari train split saja.

3.6 **Hypotheses, Experiment Matrix, and Evaluation Metrics** — Table 4
memetakan E1–E6 ke H1–H3. Laporkan threshold klasifikasi 0.5; bootstrap
berpasangan 5.000 resample (seed 42 penuh, seed 43 subset, tidak stratified);
McNemar exact dengan discordant counts dan tanpa koreksi berganda. Latensi
model-only, CPU identity/thread tidak tercatat. Audit pHash memakai 200
resampling train set dari train+validasi dengan identitas test tetap. Nyatakan
keterbatasan single seed, split image-level, mask tanpa anotasi anatomis, dan
label klinis yang tidak diverifikasi.

Catatan JUTIF: state of the art masuk di bagian ini — sertakan singkat kenapa
pilihan lain (MBBO, SMOTE, EfficientNet-B3 pada Artikel 2) berada di luar scope
(fokus: wavelet denoising, pembangkitan ROI kandidat area gelap, DenseNet-121 + Attention,
Grad-CAM).

### 4. Results and Discussion (50–65% → ±2.400–3.200 kata)

Semua caption tabel di atas tabel; caption gambar di bawah gambar; semua dirujuk
dengan nomor (bukan "tabel di bawah"). Desimal titik. Teks dalam figur
berbahasa Inggris.

Tabel/gambar rencana:

- Table 5: kualitas sisi pemrosesan citra (`evaluate_quality.py`: PSNR/SSIM
  raw vs denoised; statistik ROI: jumlah region, coverage, luas rata-rata/maks).
- Table 6: hasil klasifikasi E1–E6 (`results.csv`: Accuracy, F1, Specificity,
  AUC + params + latency).
- Table 7: verdict H1–H3 (`accepted`/`not_accepted` dari `matrix_summary.json`).
- Fig. 2: contoh hasil pembangkitan ROI (original → mask → ROI crop).
- Fig. 3: kurva ROC + confusion matrix model utama.
- Fig. 4: Grad-CAM overlay untuk menunjukkan batas interpretasi (peta fitur
  7×7; blob kasar, bukan bukti deteksi anatomi).

  4.1 **Denoising Effect on Image Quality and Classification (E1 vs E2)** — dari
  verdict H1; sisipkan Table 5 dan Fig. 2 bila relevan.

  4.2 **Effect of Dark-Region Candidate ROI on Classification (E3 vs E4 vs E5)** —
  H2 dinilai dari E4 vs E3; AUC rule operational dengan CI eksplisit; E5
  sekunder, dan uji E5–E4 ditandai eksploratif tanpa koreksi berganda.

  4.3 **Accuracy–Efficiency Trade-off of Attention Mechanisms (E4 vs E6)** —
  verdict H3; bandingkan parameter + `infer_ms_cpu`.

  4.4 **Qualitative Interpretation with Grad-CAM** — lima citra uji pertama
  (bukan sampel representatif); peta fitur 7×7 hanya mendukung klaim tingkat
  area ovarium, bukan folikel individual; jangan klaim keselarasan mask.

  4.5 **Perceptual-Hash Similarity Audit and Sensitivity** — minimum Hamming
  distance per test image vs 2.797 train images; compare with 200 train-set
  resamples from train+validation while fixing test identities; low-similarity
  subset pHash > 10, paired F1 bootstrap CI; no independent-image null claim.

  4.6 **Comparison with Prior Studies** — report Tiwari dkk. [4] and Sundari
  dkk. [5] as context only; state that protocols/datasets are not equivalent.

  4.7 **Threats to Validity and Limitations** — image-level split, no patient
  identifiers or clinically verified label provenance in local materials,
one run per configuration, unvalidated mask, model-only latency.

Angka bagian ini sudah terisi di Draf 4 dan dilacak ke
`experiments/results/`, `experiments/quality/summary.json`, dan
`experiments/quality/near_duplicate_audit.json`.

### 5. Conclusion (paragraf, bukan daftar; jangan mengulang abstrak; ±150–250 kata)

(a) Jawaban atas 3 rumusan masalah + verdictnya; (b) klaim dibatasi: deskriptif,
satu seed, rasio 4:1; (c) arah lanjutan: G2 (validasi antar dataset),
G3 (ketidakpastian), G1 (multimodal), replikasi multi-seed.

### 6. Conflict of Interest

1 kalimat standar.

### 7. Acknowledgement

Opsional; isi bila ada dana/dosen/pihak yang perlu diacungi.

### 8. References — ≥25 entri, IEEE, semua dikutip di teks

Target komposisi: ≥80% jurnal/konferensi dalam 5 tahun terakhir, buku ≤20%,
self-citation ≤3, nama jurnal tidak disingkat, wajib volume+nomor+halaman+DOI.

Rencana blok referensi sudah dieksekusi; daftar final berisi 28 entri yang
seluruhnya dikutip di teks dan sudah diverifikasi melalui Crossref/OpenAlex:

1. PCOS klinis dan USG: Teede dkk. 2023 (pedoman internasional), konsensus
   Rotterdam 2004, Coelho Neto dkk. 2017 (penghitungan folikel).
2. Studi CNN/ML pada USG ovarium: Tiwari dkk. 2026, Sundari dkk. 2025,
   Fan dkk. 2023, Suha & Islam 2022, Zhao dkk. 2025.
3. Metode inti: DenseNet-121, ResNet, CBAM, SE-Net, transformer, MobileNetV2,
   Otsu, CLAHE (Pizer dkk.), wavelet BayesShrink (Donoho–Johnstone; Chang dkk.),
   SSIM, augmentasi (Shorten; Garcea dkk.), penanganan ketidakseimbangan kelas.
4. Interpretabilitas: Grad-CAM (Selvaraju dkk.) dan survei XAI medis.
5. Dataset: PCOS-XAI Ultrasound Dataset (Kaggle).

Semua entri memakai nama jurnal lengkap, volume/nomor/halaman, dan DOI
(kecuali prosiding NeurIPS dan dataset Kaggle yang tidak memiliki DOI).

Contoh format target (IEEE, nama jurnal penuh):

```text
[1] S. Tiwari, A. Shukla, and A. K. Sharma, "Attention-guided lightweight deep
learning architecture for classification of polycystic ovary syndrome from
ultrasound images," Intelligence-Based Medicine, vol. 13, 100358, 2026,
doi: 10.1016/j.ibmed.2026.100358.
```

## Rencana artefak gambar/tabel (dari repo)

| Artefak                     | Sumber repo                                                  | Ketergantungan                                      |
| --------------------------- | ------------------------------------------------------------ | --------------------------------------------------- |
| Fig. 1 pipeline diagram     | dibuat baru                                                  | hanya butuh waktu                                   |
| Fig. 2 overlay segmentasi   | `experiments/quality/` (figure overlay)                      | `evaluate_quality.py` (CPU, bisa jalan detik-menit) |
| Fig. 3 ROC/confusion matrix | artefak tiap run eksperimen                                  | Selesai (E1–E6)                                     |
| Fig. 4 Grad-CAM             | `experiments/results/<run>/gradcam_visualization.png`        | Selesai (E1–E6)                                     |
| Table 1–7                   | `results.csv`, `matrix_summary.json`, quality `summary.json` | E1–E6 selesai untuk tabel 6–7                       |

Semua figur: ≥300 dpi, teks Inggris, gaya formal, tanpa judul berlebihan di
dalam gambar (caption yang berfungsi).

## Risiko / pertanyaan terbuka

1. **E1–E6 sudah selesai** → bagian Result, abstrak, dan conclusion terisi;
   risiko yang tersisa adalah satu seed/satu run dan test set kecil (600
   citra), yang sudah dinyatakan sebagai batasan.
2. **Replikasi Artikel 1 tidak valid** → cukup disebut terang di 4.6 sebagai
   justifikasi desain dedup, bukan sebagai klaim hasil.
3. **Perbandingan antar studi tidak 1-1** (beda dataset/split/seed) → hindari
   klaim mengalahkan; fokus ke metrik yang benar-benar diukur (params,
   `infer_ms_cpu`).
4. **Estimasi jumlah kata**: Introduction 900 + Related Work 400 + Method
   1.600 + Results and Discussion 2.800 + Conclusion 250 ≈ 5.950 — kemungkinan
   lebih dari butuh; bila mepet, gabungkan Related Work ke Introduction.
