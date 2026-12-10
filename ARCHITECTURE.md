# Arsitektur Kode & Pemodelan

Dokumen ini menjelaskan struktur kode dan arsitektur pemodelan sistem klasifikasi Polycystic Ovary Syndrome (PCOS) berbasis citra ultrasound pada repositori `pcos-classification`, ditelusuri mulai dari titik masuk eksekusi (`main.py`) hingga peran setiap modul di `src/`, `experiments/`, `tests/`, dan `publication/`.

---

## Daftar Isi

1. [Gambaran Alur Eksekusi End-to-End](#1-gambaran-alur-eksekusi-end-to-end)
2. [Titik Masuk `main.py` & Orkestrasi Satu Run](#2-titik-masuk-mainpy--orkestrasi-satu-run)
3. [Arsitektur Pemodelan (`DenseNet121Attention`)](#3-arsitektur-pemodelan-densenet121attention)
4. [Pipeline Data & Preprocessing PCD](#4-pipeline-data--preprocessing-pcd)
5. [Pipeline Training, Evaluasi, & Interpretabilitas Grad-CAM](#5-pipeline-training-evaluasi--interpretabilitas-grad-cam)
6. [Orkestrasi Matriks Eksperimen & Audit (`experiments/`)](#6-orkestrasi-matriks-eksperimen--audit-experiments)
7. [Peta Lengkap File & Kegunaan](#7-peta-lengkap-file--kegunaan)

---

## 1. Gambaran Alur Eksekusi End-to-End

Repositori ini melayani dua mode eksekusi utama:

1. **Single Run (`main.py`)** — Menjalankan satu konfigurasi eksperimen secara penuh: memuat dan melakukan deduplikasi dataset, preprocessing PCD deterministik, split train/val/test, inisialisasi `DenseNet121Attention`, training dengan AMP dan early stopping, evaluasi set uji, visualisasi Grad-CAM (opsional), serta penyimpanan ringkasan terstruktur `run_summary.json`.
2. **Orkestrasi Matriks & Audit (`experiments/`)** — Menjalankan matriks eksperimen `E1`–`E6` dari `experiments/experiments.yml` lewat `experiments/run_matrix.py` (mode satu seed atau multi-seed), mengevaluasi kualitas citra PCD tanpa training (`experiments/evaluate_quality.py`), serta mengaudit kemiripan lintas-split dan analisis sensitivitas (`experiments/audit_near_duplicates.py`, `experiments/sensitivity_analysis.py`).

```
                         experiments/experiments.yml
                                     │
                                     ▼
                       experiments/run_matrix.py
                     (or direct CLI invocation)
                                     │
                                     ▼
                                 main.py
   ┌───────────────┬─────────────────┼─────────────────┬────────────────┐
   ▼               ▼                 ▼                 ▼                ▼
src/cli.py   src/device.py     src/dataset.py    src/models/      src/train.py
(parse_args  (resolve_device)  (PCOSDataset +    densenet121.py   (Adam, AMP,
 build_config)                  preprocessing/    + attention.py   pos_weight,
                                wavelet, quality,                  ReduceLROnPlateau,
                                segmentation)                      early stopping)
                                                       │
                                                       ▼
                                           checkpoints/best_model.pth
                                                       │
                       ┌───────────────────────────────┼──────────────────────┐
                       ▼                               ▼                      ▼
               src/evaluate.py                  src/gradcam.py         src/run_summary.py
          (metrik, CM, ROC, kurva)         (Grad-CAM denseblock4)     (run_summary.json)
```

---

## 2. Titik Masuk `main.py` & Orkestrasi Satu Run

`main.py` bertindak sebagai orkestrator satu run pelatihan dan evaluasi.

### Alur Fungsi `main()` → `_run_pipeline()`

1. **Parsing CLI & Konfigurasi (`src/cli.py`)**
   - `parse_args()` membaca flag data (`--data-dir`, `--batch-size`, `--image-size`, `--num-workers`, `--seed`, `--no-dedupe`), flag preprocessing (`--denoise`, `--enhance`, `--segment`, `--input-mode`, `--seg-pad`), flag training (`--epochs`, `--lr`, `--weight-decay`, `--patience`, `--no-pos-weight`, `--device`, `--save-dir`), flag model (`--attention`, `--dropout`, `--no-pretrained`), serta flag Grad-CAM (`--gradcam`, `--gradcam-samples`).
   - `build_config(args)` menyusun `dict` konfigurasi untuk modul dataset, training, dan `run_summary.json`.
2. **Duplikasi Log Konsol (`_Tee`)**
   - Membuat direktori `args.save_dir` dan membuka `<save_dir>/training.log` dalam mode append.
   - Kelas `_Tee` menduplikasi seluruh output `sys.stdout` dan `sys.stderr` (termasuk progress bar `tqdm`) ke terminal dan `training.log` secara bersamaan, dan mengembalikan stream asli di blok `finally`.
3. **Reproduksibilitas (`set_seed`) & Resolusi Perangkat (`src/device.py`)**
   - `set_seed(args.seed)` menetapkan seed pada `random`, `numpy`, `torch.manual_seed`, dan `torch.cuda.manual_seed_all`.
   - `resolve_device(args.device)` memilih perangkat:
     - `auto` (default): memakai `cuda` bila tersedia, selain itu jatuh ke `cpu`.
     - `cuda`: memaksa GPU dan melempar `RuntimeError` secara eksplisit jika CUDA tidak tersedia.
     - `cpu`: memaksa CPU.
4. **Pembuatan DataLoader (`src/dataset.py`)**
   - `create_dataloaders(...)` membangun `train_loader`, `val_loader`, dan `test_loader` dengan rasio split default `0.70 / 0.15 / 0.15`, mencatat jumlah sampel dan `duplicates_removed`.
5. **Konstruksi Model (`get_model`)**
   - Memanggil `DenseNet121Attention(pretrained=not args.no_pretrained, dropout=args.dropout, attention_type=args.attention)` dari `src/models/densenet121.py`.
   - Menghitung `total_params` dan `trainable_params`.
6. **Training & Plot Kurva (`src/train.py`, `src/evaluate.py`)**
   - `train(model, train_loader, val_loader, config, device=device)` melatih model dan menyimpan bobot validation loss terbaik ke `<save_dir>/best_model.pth`.
   - `plot_training_history(history, ...)` menyimpan `<save_dir>/training_history.png`.
7. **Evaluasi Set Uji (`src/evaluate.py`)**
   - Memuat ulang `best_model.pth` (`weights_only=True`) dan menjalankan `evaluate_model(model, test_loader, device)`.
   - `compute_metrics(results)` menghitung Accuracy, Precision, Recall, F1-Score, Specificity, ROC-AUC, dan Average Precision (PR-AUC).
   - `print_report`, `plot_confusion_matrix`, dan `plot_roc_curve` mencetak classification report serta menyimpan `confusion_matrix.png` dan `roc_curve.png`.
8. **Interpretabilitas Grad-CAM (`src/gradcam.py`, opsional)**
   - Bila `--gradcam` aktif, `visualize_gradcam(...)` menghasilkan `gradcam_visualization.png` untuk `args.gradcam_samples` sampel set uji.
9. **Ringkasan Machine-Readable (`src/run_summary.py`)**
   - `save_run_summary(...)` menulis `<save_dir>/run_summary.json` yang merekam timestamp UTC, hash commit git, informasi environment (`torch`, `torchvision`, CUDA, `cudnn_benchmark`), `config`, `pos_weight`, metadata model, ukuran dataset, history per-epoch, `best_epoch`, `early_stopped`, `test_metrics`, dan daftar artefak yang benar-benar ada di disk.

---

## 3. Arsitektur Pemodelan (`DenseNet121Attention`)

Model utama didefinisikan di `src/models/densenet121.py` dan mekanisme attention-nya di `src/models/attention.py`.

### 3.1 Diagram Aliran Tensor

Untuk ukuran input standar `(B, 3, 224, 224)`:

```
Input citra USG (B, 3, 224, 224)
        │
        ▼
[Backbone: DenseNet-121 Features] (IMAGENET1K_V1, tanpa head 1000-kelas)
  - conv0 -> pool0 -> denseblock1 -> transition1 -> denseblock2 -> transition2
  - -> denseblock3 -> transition3 -> denseblock4 -> norm5
  - Output: (B, 1024, 7, 7)
        │
        ▼
[F.relu(..., inplace=True)]  ──► (B, 1024, 7, 7)
        │
        ├─── jika use_2d=True (se_net / cbam) ───────────────────┐
        │                                                        ▼
        │                                         [Attention 2D: (B, 1024, 7, 7)]
        │                                                        │
        └─── jika use_2d=False (self_attention / transformer) ───┤
             │                                                   │
             ▼                                                   │
       flatten(2).transpose(1, 2) ──► (B, 49, 1024)              │
             │                        (N = 7×7 token spasial)    │
             ▼                                                   │
       [Attention Sekuens: (B, 49, 1024)]                        │
             │                                                   │
             ▼                                                   │
       transpose(1, 2).reshape(B, 1024, 7, 7) ◄──────────────────┘
        │
        ▼
[Global Average Pooling: F.adaptive_avg_pool2d(..., 1)] ──► (B, 1024, 1, 1) -> view(B, 1024)
        │
        ▼
[Classifier Head (MLP)]
  - Linear(1024 → 256)
  - ReLU(inplace=True)
  - Dropout(p=0.3)
  - Linear(256 → 1)
        │
        ▼
Logit Biner (B, 1)  ──► training: BCEWithLogitsLoss(pos_weight)
                    ──► inferensi: sigmoid(logit) > 0.5
```

### 3.2 Detail Implementasi Backbone & Head

- **Backbone (`torchvision.models.densenet121`)**: Menggunakan bobot `DenseNet121_Weights.IMAGENET1K_V1` (kecuali `--no-pretrained`). Head klasifikasi bawaan (`Linear(1024, 1000)`) diganti dengan `nn.Identity()` saat inisialisasi agar `1.025.000` parameter mati tidak ikut terhitung dalam `total_params`.
- **Ekstraksi Fitur & ReLU**: `forward()` memanggil `self.backbone.features(image_batch)` (yang di `torchvision` berakhir pada `norm5`), kemudian menerapkan `F.relu(features, inplace=True)` agar konsisten dengan alur standar DenseNet sebelum pooling.
- **Keluaran Logit Tunggal**: Model mengembalikan logit mentah berdimensi `(B, 1)` tanpa sigmoid di akhir arsitektur, karena `nn.BCEWithLogitsLoss` menggabungkan sigmoid dan binary cross-entropy secara stabil secara numerik.

### 3.3 Empat Mekanisme Attention (`src/models/attention.py`)

Semua mekanisme bekerja **sebelum Global Average Pooling** di atas peta fitur spasial `7×7` (bukan setelah pooling, karena pooling mereduksi dimensi spasial menjadi `1×1` dan membuat self-attention terdegenerasi menjadi bobot konstan `1.0`).

| `attention_type` | Kelas (`attention.py`) | Jalur Input               | Komponen Internal                                                                                                                                                       | Parameter Attention | Total Parameter Model |
| :--------------- | :--------------------- | :------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------: | --------------------: |
| `self_attention` | `SelfAttention`        | Token `(B, 49, 1024)`     | `num_heads=8`, `head_dim=128`, `qkv: Linear(1024, 3072)`, `proj: Linear(1024, 1024)`, residual + `LayerNorm(1024)`                                                      |           4.200.448 |        **11.416.961** |
| `se_net`         | `SEAttention`          | Peta 2D `(B, 1024, 7, 7)` | `AdaptiveAvgPool2d(1)` → `Linear(1024, 64, bias=False)` → `ReLU` → `Linear(64, 1024, bias=False)` → `Sigmoid`                                                           |             131.072 |         **7.347.585** |
| `cbam`           | `CBAMAttention`        | Peta 2D `(B, 1024, 7, 7)` | `ChannelGate(1024, reduction=16)` (Avg+Max pool dengan shared MLP `1024→64→1024`) → `SpatialGate(kernel_size=7)` (`Conv2d(2, 1, 7, padding=3, bias=False)` + `Sigmoid`) |             131.170 |         **7.347.683** |
| `transformer`    | `TransformerAttention` | Token `(B, 49, 1024)`     | `TransformerEncoder` 2 lapis (`d_model=1024`, `nhead=8`, `dim_feedforward=4096`, `dropout`) + `LayerNorm(1024)`                                                         |          25.194.496 |        **32.411.009** |

Catatan rincian parameter dasar (konstan di semua varian):

- **Backbone (`backbone.features`)**: `6.953.856` parameter.
- **Classifier Head (`1024 → 256 → 1`)**: `262.657` parameter.
- **Guard Token Degenerasi**: `SelfAttention` dan `TransformerAttention` memeriksa `N < 2` dan melempar `ValueError` jika input citra terlalu kecil sehingga peta fitur hanya memiliki 1 token spasial.

---

## 4. Pipeline Data & Preprocessing PCD

Diimplementasikan di `src/dataset.py` dan subpaket `src/preprocessing/`.

### 4.1 Struktur Dataset & Deduplikasi (`src/dataset.py`)

- **Kelas Target**: `PCOSDataset` membaca `*.jpg` (case-sensitive) dari dua subdirektori:
  - `noninfected/` → label `0`
  - `infected/` → label `1`
- **Deduplikasi MD5 Keep-First**: Aktif secara default (`dedupe=True`, matikan dengan `--no-dedupe`). `PCOSDataset._remove_duplicates()` menghitung digest MD5 isi byte tiap file sesuai urutan pembacaan (`noninfected` lalu `infected`) dan membuang salinan byte-identik sebelum dataset di-split agar set uji tidak terkontaminasi salinan persis dari set latih.
  - Pada dataset PCOS-XAI Ultrasound (`11.784` citra mentah), deduplikasi menyisakan `3.996` citra unik (`812` sehat, `3.184` PCOS; rasio sekitar `1:4`).
  - Validasi dilakukan agar kedua kelas tetap terwakili setelah deduplikasi (`ValueError` jika tersisa `< 2` kelas).
- **Split Deterministik & `TransformedSubset`**:
  - `create_dataloaders(...)` mengacak indeks menggunakan `torch.randperm(total, generator=torch.Generator().manual_seed(seed))` dan membagi dataset menjadi **70% train / 15% val / 15% test** (`train_ratio=0.7, val_ratio=0.15`).
  - `TransformedSubset` membungkus subset indeks dengan transform terpisah:
    - **Train**: `Resize((224, 224))` → `RandomRotation(15)` → `RandomHorizontalFlip(p=0.5)` → `RandomResizedCrop(224, scale=(0.8, 1.0))` → `ToTensor()` → `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`.
    - **Val & Test**: `Resize((224, 224))` → `ToTensor()` → `Normalize(...)`.

### 4.2 Urutan Preprocessing PCD & Cache In-Memory

Di dalam `PCOSDataset.__getitem__`, operasi preprocessing deterministik dijalankan berurutan sebelum `transform`:

1. **Contrast Enhancement (`src/preprocessing/quality.py` → `enhance`)**
   - Bila `enhance == "clahe"`, `enhance_clahe(pil_image, tiles=8, clip=2.0)` mengonversi citra ke grayscale, membagi citra menjadi kisi `8×8` tile, memotong histogram per tile berdasarkan `clip * tile.size / 256.0`, mendistribusikan kelebihan secara merata, melakukan ekualisasi CDF, lalu mengonversi kembali ke RGB.
2. **Wavelet Denoising (`src/preprocessing/wavelet.py` → `wavelet_denoise`)**
   - Bila `denoise == True`, `bayes_shrink_denoise(channel, wavelet="db4", level=3)` memproses tiap kanal warna pada rentang `[0, 1]`.
   - Estimasi standar deviasi noise memakai estimator Chang-Yu-Vetterli dari subband detail diagonal terhalus ($HH_1$): $\hat{\sigma} = \text{median}(|HH_1|) / 0.6745$.
   - **Guard $\sigma \le 0$**: Jika subband $HH_1$ datar (`sigma <= 0` atau non-finit), fungsi mengembalikan salinan kanal asli tanpa soft-thresholding guna menghindari pembagian nol / `NaN` di PyWavelets.
   - Untuk tiap subband detail pada 3 level dekomposisi, dihitung varians sinyal $\hat{\sigma}_X = \max(\sqrt{\max(\text{mean}(d^2) - \hat{\sigma}^2, 0)}, 10^{-10})$ dan threshold adaptif $T = \hat{\sigma}^2 / \hat{\sigma}_X$, diikuti `pywt.threshold(..., mode="soft")` dan rekonstruksi `pywt.waverec2`.
3. **Segmentasi Kandidat Folikel Unsupervised (`src/preprocessing/segmentation.py` → `segment`)**
   - Aktif bila `input_mode in ("roi", "masked")` atau `segment != "none"`.
   - **Skala Kerja Tetap (`SEGMENT_WORK_SIZE = 224`)**: Citra di-resize ke `224×224` (`segment_at_scale`) sebelum segmentasi agar radius morfologi dan `min_area` konsisten lintas resolusi asli, lalu mask boolean di-upscale nearest-neighbor ke ukuran citra asli (`_upscale_mask`).
   - **Metode Thresholding**:
     - `otsu`: `otsu_threshold` memaksimalkan varians antar-kelas pada histogram 256 bin; region gelap (`gray < threshold`) dipilih. Jika cakupan mask melebihi `max_coverage = 0.5` (Otsu mengunci batas latar hitam-jaringan), otomatis fallback ke persentil tergelap `fallback_percentile = 15.0`.
     - `adaptive`: `adaptive_mean_threshold` membandingkan tiap piksel dengan rata-rata lokal (`window=31`) dikurangi `offset=7.0`.
   - **Pembersihan Morfologi (`cleanup_mask`)**: `binary_opening` (cakram radius `2`) → `binary_closing` (cakram radius `3`) → pelabelan komponen terhubung (`scipy.ndimage.label`) → penghapusan komponen yang menyentuh tepi citra (`remove_border=True`) → penyaringan luas minimum (`min_area=80` piksel).
4. **In-Memory Cache & Mode Input (`full` / `roi` / `masked`)**
   - Pasangan `(image, mask)` hasil tahap 1–3 disimpan di `self._cache[img_path]` (ketika salah satu dari `denoise`, `enhance != "none"`, atau `mask is not None` aktif) agar tidak dihitung ulang pada epoch berikutnya. Augmentasi acak di `TransformedSubset` tidak pernah ikut ter-cache.
   - Setelah pengambilan cache, `input_mode` diterapkan:
     - `full`: citra penuh diteruskan ke `transform`.
     - `roi`: `apply_roi_crop` memotong citra ke kotak pembatas gabungan (`union_bounding_box`) seluruh region pada `mask` ditambah padding `seg_pad=8` piksel. Jika mask kosong, mengembalikan citra asli.
     - `masked`: `apply_masked` menolkan piksel di luar `mask` (`background=0`). Jika mask kosong, mengembalikan citra asli (bukan citra hitam total).

---

## 5. Pipeline Training, Evaluasi, & Interpretabilitas Grad-CAM

### 5.1 Training (`src/train.py`)

- **Penanganan Ketimpangan Kelas (`compute_pos_weight` & `build_criterion`)**:
  - Karena rasio kelas pasca-deduplikasi sekitar `1:4` (`noninfected : infected`), `compute_pos_weight(train_loader)` menghitung rasio `n_negatif / n_positif` **hanya dari split train** (tanpa menyentuh val/test). Nilai ini diberikan ke `nn.BCEWithLogitsLoss(pos_weight=...)` untuk menyeimbangkan gradien kelas mayoritas tanpa resampling data (dapat dimatikan lewat `--no-pos-weight`).
- **Optimizer & Scheduler**:
  - Optimizer: `Adam(lr=1e-4, weight_decay=1e-4)`.
  - Scheduler: `ReduceLROnPlateau(mode="min", patience=5, factor=0.5)` yang dipantau pada `val_loss`.
- **Mixed Precision & Determinisme GPU**:
  - Pada CUDA, `autocast(device_type="cuda", enabled=True)` + `GradScaler(enabled=True)` mengaktifkan training FP16.
  - `torch.backends.cudnn.benchmark = False` dan `torch.set_float32_matmul_precision("high")` diatur agar run dengan seed sama tetap reprodusibel.
- **Checkpointing & Early Stopping**:
  - Setiap epoch dengan `val_loss < best_val_loss` menyimpan `<save_dir>/best_model.pth` berisi `epoch`, `model_state_dict`, `optimizer_state_dict`, `val_loss`, `val_acc`, dan `pos_weight`. _(Catatan: file `.pth` tidak menyimpan konfigurasi arsitektur; gunakan `run_summary.json` atau `experiments.yml` saat memuat ulang checkpoint.)_
  - Training berhenti lebih awal jika `val_loss` tidak membaik selama `patience` epoch berturut-turut (default `10`).

### 5.2 Evaluasi (`src/evaluate.py`)

- `evaluate_model`: Menjalankan inferensi `torch.no_grad()` pada `test_loader`, mengonversi logit menjadi probabilitas `torch.sigmoid(outputs)`, dan mengklasifikasikan `probabilities > 0.5`.
- `compute_metrics`: Menghitung `accuracy`, `precision`, `recall` (sensitivity), `f1`, `specificity` (`recall_score` dengan `pos_label=0`), `auc` (ROC-AUC), `average_precision` (PR-AUC), serta titik kurva ROC dan PR.
- Fungsi plotting menghasilkan `training_history.png`, `confusion_matrix.png`, dan `roc_curve.png` (serta `plot_pr_curve` tersedia sebagai utilitas).

### 5.3 Grad-CAM (`src/gradcam.py`)

- **Pemilihan Lapisan Target (`get_gradcam_target_layer`)**: Mengambil `model.backbone.features.denseblock4` (fallback ke `norm5`), yakni blok konvolusi terakhir dengan peta fitur spasial `(B, 1024, 7, 7)`.
- **Hook Forward & Backward (`GradCAM`)**:
  - Mendaftarkan `register_forward_hook` untuk menyimpan `activations` dan `register_full_backward_hook` untuk menyimpan `gradients`.
  - **Penanganan Logit Tunggal Biner**: Untuk model dengan 1 keluaran logit (`output.shape[1] == 1`) dan `target_class=None`:
    - Jika prediksi adalah **PCOS** (`sigmoid(logit) > 0.5`), backward dijalankan terhadap `+logit`.
    - Jika prediksi adalah **Normal** (`sigmoid(logit) <= 0.5`), backward dijalankan terhadap `-logit` supaya gradien fitur pendukung kelas Normal bernilai positif dan tidak terpotong `F.relu(cam)`.
  - Bobot kanal dihitung via global average pooling gradien (`gradients.mean(dim=(2, 3), keepdim=True)`), dikombinasikan linear dengan `activations`, dilewatkan `ReLU`, di-upsample bilinear ke ukuran input (`224×224`), dan dinormalisasi ke `[0, 1]`.
- `visualize_gradcam`: Menghasilkan panel 3 kolom (`Original`, `Grad-CAM`, `Overlay`) untuk `num_samples` citra uji dan menyimpannya ke `<save_dir>/gradcam_visualization.png`.

---

## 6. Orkestrasi Matriks Eksperimen & Audit (`experiments/`)

### 6.1 Matriks Eksperimen `E1`–`E6` (`experiments/experiments.yml`, `exp_config.py`, `run_matrix.py`)

`experiments/experiments.yml` adalah sumber kebenaran tunggal (_single source of truth_) untuk 6 konfigurasi eksperimen dengan default bersama (`epochs: 30`, `batch_size: 64`, `image_size: 224`, `lr: 1e-4`, `weight_decay: 1e-4`, `patience: 10`, `dropout: 0.3`, `seg_pad: 8`, `pos_weight: true`, `device: auto`):

| ID     | Deskripsi                            | `denoise` | `enhance` | `segment` | `input_mode` | `attention`      | Peran Hipotesis             |
| :----- | :----------------------------------- | :-------: | :-------: | :-------: | :----------: | :--------------- | :-------------------------- |
| **E1** | Baseline tanpa denoise               |  `false`  |  `none`   |  `none`   |    `full`    | `self_attention` | Baseline H1                 |
| **E2** | BayesShrink wavelet denoising        |  `true`   |  `none`   |  `none`   |    `full`    | `self_attention` | Uji H1                      |
| **E3** | Denoise + CLAHE enhancement          |  `true`   |  `clahe`  |  `none`   |    `full`    | `self_attention` | Baseline H2                 |
| **E4** | Preprocessing + ROI crop Otsu        |  `true`   |  `clahe`  |  `otsu`   |    `roi`     | `self_attention` | Uji H2 (utama), Baseline H3 |
| **E5** | Preprocessing + masked input Otsu    |  `true`   |  `clahe`  |  `otsu`   |   `masked`   | `self_attention` | H2 deskriptif sekunder      |
| **E6** | Preprocessing + ROI crop Otsu + CBAM |  `true`   |  `clahe`  |  `otsu`   |    `roi`     | `cbam`           | Uji H3                      |

Cara kerja `experiments/run_matrix.py`:

1. `exp_config.load_config` memvalidasi kunci wajib dan pilihan valid di YAML, lalu `resolve_overrides` & `select_experiments` menerapkan flag CLI (`--only`, `--data-dir`, `--epochs`, `--batch-size`, `--seed`, `--out-dir`, `--gradcam-samples`).
2. `stream_subprocess` mengeksekusi `python -u main.py ...` per eksperimen secara unbuffered sambil mengalirkan byte output real-time ke konsol dan menyimpannya ke `stdout.log`.
3. `load_or_measure_latency` mengukur latency inferensi CPU secara bergantian (`interleaved`, default 5 putaran × 20 forward pada input `1×3×224×224`) dan menyimpannya ke `latency.json` agar semua seed memakai tolok ukur latency yang konsisten.
4. **Mode Single-Seed vs Multi-Seed**:
   - Single-seed: menulis `results.csv` dan `matrix_summary.json` di `out_root`.
   - Multi-seed (`--seeds 42,43,44` atau `--aggregate-only`): menyimpan hasil per seed di `seed-<n>/E*` dan `seed-<n>/results.csv`, lalu menggabungkan menjadi `aggregate.csv` (mean & SD sampel) dan `matrix_summary.json`.

### 6.2 Evaluasi Hipotesis Prespecified (`experiments/hypotheses.py`)

Kriteria deskriptif H1–H3 (`METRIC_TOLERANCE = 0.005`):

- **H1 (`E2` vs `E1`)**: `E2` unggul ketat pada minimal satu metrik (`accuracy` atau `auc`) tanpa regresi melebihi `0.005` pada metrik satunya.
- **H2 (`E4` vs `E3`)**: `auc(E4) > auc(E3)` dan `f1(E4) >= f1(E3) - 0.005`. `E5` hanya dilaporkan deskriptif.
- **H3 (`E6` vs `E4`)**: `accuracy(E6) >= accuracy(E4) - 0.005`, `auc(E6) >= auc(E4) - 0.005`, `total_params(E6) < total_params(E4)`, dan `infer_ms_cpu(E6) <= infer_ms_cpu(E4)`.
- **Aturan Multi-Seed (`evaluate_replicated_hypotheses`)**: Status akhir `accepted` menuntut verdict agregat (pada rata-rata lintas seed) `accepted` **dan** dukungan mayoritas seed (`>= n // 2 + 1`).

### 6.3 Evaluasi Kualitas PCD, Audit Near-Duplicate, & Analisis Sensitivitas

- **`experiments/evaluate_quality.py`**: Mengukur metrik sisi PCD tanpa training pada `samples_per_class` citra unik (MD5 dedup, seed 42):
  - Menghitung `psnr` dan `ssim` untuk `raw vs denoised` serta `raw vs clahe`.
  - Menghitung statistik region (`num_regions`, `coverage`, `mean_area`, `max_area`) untuk `otsu` dan `adaptive` di atas citra `CLAHE -> denoise` pada skala kerja `224×224`.
  - Menulis `quality.csv`, `summary.txt`, `summary.json`, dan panel visual di `experiments/quality/figures/`.
- **`experiments/audit_near_duplicates.py`**: Merekonstruksi urutan dedup MD5 dan split `seed=42`, menghitung 64-bit DCT perceptual hash (`32×32` grayscale) untuk seluruh citra unik, menghitung jarak Hamming minimum tiap citra uji ke set latih, menjalankan pembanding _conditional train-resampling_ (200 split), memverifikasi kemiripan level piksel (`128×128`), dan menyimpan hasilnya ke `experiments/quality/near_duplicate_audit.json`.
- **`experiments/sensitivity_analysis.py`**: Memuat checkpoint `E1`–`E6` dan `near_duplicate_audit.json`, meng-cache probabilitas set uji ke `experiments/quality/predictions/*.npz`, membandingkan performa pada seluruh set uji vs subset kemiripan rendah (`nearest_distance > 10`), serta menghitung interval kepercayaan bootstrap berpasangan (5000 resamples) dan uji McNemar eksak ke `experiments/quality/sensitivity_analysis.json`.

---

## 7. Peta Lengkap File & Kegunaan

| Path                                       | Peran / Kegunaan                                                                                                                                                                                                                                                                                                                              |
| :----------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`main.py`**                              | Titik masuk single-run: seed, tee logging (`training.log`), data loading, inisialisasi model, training, evaluasi set uji, Grad-CAM, dan `run_summary.json`.                                                                                                                                                                                   |
| **`requirements.txt`**                     | Daftar dependensi Python inti (`torch`, `torchvision`, `pywavelets`, `scikit-learn`, `matplotlib`, `numpy`, `pillow`, `tqdm`, `pyyaml`).                                                                                                                                                                                                      |
| **`README.md`**                            | Dokumentasi utama proyek: instalasi, argumen CLI, ringkasan arsitektur pemodelan, cara menjalankan eksperimen, dan catatan hasil.                                                                                                                                                                                                             |
| **`ARCHITECTURE.md`**                      | Dokumen arsitektur kode & pemodelan lengkap dari `main.py` hingga modul pendukung.                                                                                                                                                                                                                                                            |
| **`src/cli.py`**                           | Definisi parser argumen CLI (`parse_args`) dan penyusun dict konfigurasi (`build_config`).                                                                                                                                                                                                                                                    |
| **`src/device.py`**                        | Resolusi perangkat komputasi (`resolve_device`) untuk `auto`, `cuda` (fail-fast), dan `cpu`.                                                                                                                                                                                                                                                  |
| **`src/dataset.py`**                       | `PCOSDataset` (MD5 keep-first dedup, preprocessing PCD + cache in-memory), `TransformedSubset`, `get_transforms` (augmentasi train vs eval), dan `create_dataloaders` (split 70/15/15).                                                                                                                                                       |
| **`src/preprocessing/__init__.py`**        | Re-ekspor API publik paket preprocessing (`quality`, `wavelet`, `segmentation`).                                                                                                                                                                                                                                                              |
| **`src/preprocessing/quality.py`**         | Implementasi CLAHE custom berbasis tile (`enhance_clahe`, `enhance`), metrik kualitas citra (`psnr`, `ssim`), dan ringkasan statistik (`summarize`).                                                                                                                                                                                          |
| **`src/preprocessing/wavelet.py`**         | Denoising wavelet `db4` level-3 dengan threshold adaptif BayesShrink + guard `sigma <= 0` (`bayes_shrink_denoise`, `wavelet_denoise`), serta `gaussian_smooth`.                                                                                                                                                                               |
| **`src/preprocessing/segmentation.py`**    | Segmentasi kandidat folikel unsupervised (`otsu_threshold` + fallback persentil, `adaptive_mean_threshold`), pembersihan morfologi (`cleanup_mask`), pemrosesan skala tetap `224×224` (`segment_at_scale`, `segment`), statistik region (`analyze_regions`), mode input (`apply_roi_crop`, `apply_masked`), dan visualisasi (`overlay_mask`). |
| **`src/models/__init__.py`**               | Ekspor kelas `DenseNet121Attention` dan empat kelas attention.                                                                                                                                                                                                                                                                                |
| **`src/models/densenet121.py`**            | Arsitektur `DenseNet121Attention`: backbone DenseNet-121 `IMAGENET1K_V1` tanpa head 1000-kelas, ReLU, perutean 2D vs token spasial ke modul attention, Global Average Pooling, dan classifier MLP `1024→256→1`.                                                                                                                               |
| **`src/models/attention.py`**              | Implementasi `SelfAttention`, `SEAttention`, `CBAMAttention` (`ChannelGate` + `SpatialGate`), dan `TransformerAttention`.                                                                                                                                                                                                                     |
| **`src/train.py`**                         | Loop pelatihan (`train`, `train_one_epoch`, `validate`), `compute_pos_weight` dari split train saja, `build_criterion` (`BCEWithLogitsLoss`), AMP FP16 (`GradScaler`/`autocast`), `ReduceLROnPlateau`, dan early stopping + checkpoint `best_model.pth`.                                                                                      |
| **`src/evaluate.py`**                      | Inferensi set uji (`evaluate_model`), perhitungan metrik (`compute_metrics`), `print_report`, serta plotting (`plot_confusion_matrix`, `plot_roc_curve`, `plot_pr_curve`, `plot_training_history`).                                                                                                                                           |
| **`src/gradcam.py`**                       | Implementasi custom `GradCAM` (forward/backward hook, penanganan `-logit` untuk prediksi Normal), `get_gradcam_target_layer` (`denseblock4`), dan `visualize_gradcam`.                                                                                                                                                                        |
| **`src/run_summary.py`**                   | Serialisasi metadata run terstruktur ke `run_summary.json` (git commit, environment, config, `pos_weight`, model, dataset, history, metrik, artefak).                                                                                                                                                                                         |
| **`experiments/experiments.yml`**          | Konfigurasi deklaratif YAML untuk defaults dan definisi matriks eksperimen `E1`–`E6`.                                                                                                                                                                                                                                                         |
| **`experiments/exp_config.py`**            | Loader dan validator YAML eksperimen (`load_config`, `resolve_overrides`, `select_experiments`).                                                                                                                                                                                                                                              |
| **`experiments/hypotheses.py`**            | Evaluasi deskriptif hipotesis H1–H3 (`evaluate_hypotheses`), agregasi lintas seed (`aggregate_seed_rows`), dan aturan dukungan mayoritas (`evaluate_replicated_hypotheses`).                                                                                                                                                                  |
| **`experiments/run_matrix.py`**            | Runner matriks `E1`–`E6` via subprocess live-streaming, benchmark latency CPU bergantian (`latency.json`), agregator multi-seed (`aggregate.csv`, `matrix_summary.json`).                                                                                                                                                                     |
| **`experiments/evaluate_quality.py`**      | Evaluasi kualitas preprocessing PCD tanpa training (`quality.csv`, `summary.txt`, `summary.json`, dan overlay di `experiments/quality/figures/`).                                                                                                                                                                                             |
| **`experiments/audit_near_duplicates.py`** | Audit kemiripan perseptual 64-bit DCT pHash lintas-split dan conditional train-resampling (`near_duplicate_audit.json`).                                                                                                                                                                                                                      |
| **`experiments/sensitivity_analysis.py`**  | Evaluasi sensitivitas subset bersih (`nearest_distance > 10`), cache prediksi `.npz`, bootstrap berpasangan, dan uji McNemar eksak (`sensitivity_analysis.json`).                                                                                                                                                                             |
| **`tests/test_pos_weight.py`**             | Unit test perhitungan `pos_weight`, integrasi `train()`, dan validasi kelas tunggal.                                                                                                                                                                                                                                                          |
| **`tests/test_wavelet.py`**                | Unit test guard `sigma <= 0` BayesShrink dan validasi output finit.                                                                                                                                                                                                                                                                           |
| **`tests/test_segmentation_scale.py`**     | Unit test konsistensi skala kerja `224×224` dan fallback mask kosong.                                                                                                                                                                                                                                                                         |
| **`tests/test_failure_paths.py`**          | Negative tests untuk input rusak, konfigurasi invalid, dan fail-fast error.                                                                                                                                                                                                                                                                   |
| **`tests/test_aggregation.py`**            | Unit test agregasi multi-seed, dukungan mayoritas, dan benchmark latency.                                                                                                                                                                                                                                                                     |
| **`tests/test_device.py`**                 | Unit test `resolve_device` (`auto`, `cuda`, `cpu`) dan parsing argumen CLI.                                                                                                                                                                                                                                                                   |
| **`tests/test_quality_eval_paths.py`**     | Unit test validasi path dataset dan pesan error pada `evaluate_quality.py`.                                                                                                                                                                                                                                                                   |
| **`tests/test_streaming.py`**              | Unit test live streaming stdout/stderr subprocess pada `run_matrix.py`.                                                                                                                                                                                                                                                                       |
| **`publication/`**                         | Naskah publikasi (`naskah-jutif.md`, `outline-naskah-jutif.md`), dokumentasi publikasi (`publication/README.md`), dan generator gambar (`figures/generate_fig1.py` beserta `fig1_pipeline.png`–`fig4_gradcam.png`).                                                                                                                           |
| **`references/`**                          | Kajian literatur & hipotesis (`kajian-literatur-gap-hipotesis.md`), protokol tahapan penelitian (`tahapan-penelitian.md`), dan salinan artikel rujukan.                                                                                                                                                                                       |
