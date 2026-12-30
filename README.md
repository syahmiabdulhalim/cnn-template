# Image Classifier CNN

Template CNN (TensorFlow/Keras) untuk mengenal **apa-apa subjek gambar**: burung, bunga, buah, haiwan, produk dan lain-lain. Letak gambar dalam folder, train, kemudian guna melalui browser, window desktop atau terminal.

Prinsipnya mudah: **satu folder = satu kelas**. Bilangan output model ikut bilangan folder secara automatik.

> **Repo ini tidak mengandungi gambar atau model siap.** Kau perlu letak gambar sendiri dan train dulu sebelum guna app.

## 1. Setup

Perlu Python 3 dan Git. Diuji dengan Python 3.12 di Linux (WSL2).

```bash
git clone https://github.com/syahmiabdulhalim/cnn-template.git
cd cnn-template
```

**Linux / macOS / WSL**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Aktifkan semula `.venv` setiap kali buka terminal baru.

## 2. Sediakan gambar

Contoh asal guna 5 kelas burung: `crow`, `ostrich`, `penguin`, `pigeon`, `swan`. Untuk tukar kelas:

```bash
python scripts/create_classes.py rose tulip sunflower --remove-empty
```

`--remove-empty` hanya buang folder kelas lama yang kosong. Folder yang ada gambar tidak dibuang.

Kemudian letak gambar dalam folder masing-masing:

```text
data/dataset/
├── rose/
├── tulip/
└── sunflower/
```

- Perlu sekurang-kurangnya 2 kelas dan 10 gambar setiap kelas. Untuk hasil yang berguna, sasarkan **500 atau lebih setiap kelas**.
- Guna JPG, PNG, WebP atau BMP.
- Kalau boleh, sediakan juga versi yang **dipotong rapat pada subjek** dalam folder kedua (contohnya `data/cropped/`), dengan nama kelas dan nama fail yang sama. Melatih dengan kedua-duanya beri hasil terbaik (lihat [Hasil contoh](#hasil-contoh)).
- Pelbagaikan sudut, latar belakang dan pencahayaan.

## 3. Train

```bash
python src/train.py
```

Pilihan tambahan:

```bash
python src/train.py --epochs 80 --img-size 160
python src/train.py --data-dir data/dataset data/cropped
```

Gambar dibahagi 70% training, 15% validation dan 15% test. Versi penuh dan potong bagi gambar yang sama sentiasa berada dalam bahagian yang sama. Kalau `data/SOURCES.csv` ada lajur `file` dan `attribution`, semua gambar daripada jurugambar yang sama turut disatukan.

Hasilnya:

| Fail | Isi |
|---|---|
| `models/image_classifier.keras` | Model yang digunakan oleh app |
| `models/class_names.json` | Nama kelas |
| `outputs/classification_report.txt` | Precision, recall dan accuracy pada test set |
| `outputs/confusion_matrix.png` | Kelas mana yang tertukar |
| `outputs/training_history.png` | Graf accuracy dan loss |

Train semula setiap kali tukar kelas atau tambah gambar.

## 4. Guna

**Browser (disyorkan)**

```bash
python web.py
```

Buka http://localhost:8000, kemudian:

1. Tekan **Upload image**, atau **Use camera** dan **Capture**.
2. Seret kotak supaya seluruh subjek berada di dalamnya. Jawapan dikemas kini sendiri.
3. Tekan **Use whole image** untuk kembali ke gambar penuh.

Tekan `Ctrl+C` di terminal untuk berhenti. App hanya boleh dibuka dari komputer yang menjalankannya. Selepas train semula, restart `web.py`.

**Window desktop**

```bash
python app.py
```

**Terminal** (guna seluruh gambar; gambar yang dipotong rapat lebih tepat)

```bash
python src/predict.py path/to/image.jpg
```

Tukar tajuk app melalui `APP_TITLE` dalam `src/config.py`.

## Hasil contoh

5 kelas burung, 548 gambar setiap kelas (2,740 semuanya). Accuracy pada **421 gambar test** daripada jurugambar yang tiada dalam data training:

| Dilatih dengan | Test: gambar penuh | Test: gambar potong |
|---|---|---|
| Gambar potong sahaja | 55% | 75% |
| **Gambar penuh + potong** | **70%** | **77%** |

Recall setiap kelas bagi model penuh + potong:

| Kelas | Gambar penuh | Gambar potong |
|---|---|---|
| ostrich | 87% | 89% |
| swan | 70% | 79% |
| crow | 67% | 73% |
| pigeon | 55% | 72% |
| penguin | 67% | 71% |

Test set tidak digunakan untuk training atau memilih model. Hasil berubah sedikit setiap kali train.

Gambar contoh datang dari [iNaturalist](https://www.inaturalist.org) dan tidak disertakan, sebab kebanyakannya berlesen CC BY-NC. Senarai jurugambar, lesen dan pautan asal ada dalam `data/SOURCES.csv`.

## Architecture

```text
Input 128×128×3
→ Rescaling 1/255
→ Data augmentation (flip, rotation, zoom, contrast)
→ Conv2D 16  (3×3, same, ReLU) → MaxPooling
→ Conv2D 32  (3×3, same, ReLU) → MaxPooling
→ Conv2D 64  (3×3, same, ReLU) → MaxPooling
→ Conv2D 128 (3×3, same, ReLU) → MaxPooling
→ Flatten
→ Dense 128 (ReLU)
→ Dropout 0.40
→ Dense bilangan kelas (softmax)
```

Default: maksimum 50 epoch, batch size 32, split 70% training / 15% validation / 15% test. Learning rate dikecilkan separuh jika validation loss tidak bertambah baik selama 4 epoch, dan training berhenti awal selepas 10 epoch tanpa peningkatan.

## Struktur projek

```text
├── web.py                    # app browser
├── app.py                    # app desktop (Tkinter)
├── requirements.txt
├── data/
│   ├── dataset/              # satu folder untuk setiap kelas
│   └── SOURCES.csv           # sumber dan lesen gambar contoh
├── models/                   # model selepas training
├── outputs/                  # graf dan report
├── notebook/
│   └── image_classifier_template.ipynb
├── scripts/
│   └── create_classes.py     # buat folder kelas
├── tests/
│   └── test_split.py         # semak pembahagian gambar
└── src/
    ├── config.py             # tajuk, saiz gambar, epoch, split
    ├── model.py              # architecture CNN
    ├── train.py              # training dan evaluation
    └── predict.py            # predict satu gambar
```

Untuk Jupyter atau Google Colab, buka `notebook/image_classifier_template.ipynb`, upload dataset, betulkan `DATA_DIR`, kemudian run dari atas ke bawah.

## Masalah biasa

| Masalah | Penyelesaian |
|---|---|
| `Model not found` | Train dulu: `python src/train.py` |
| `Class '...' has only 0 images` | Tambah gambar, atau buang folder kelas yang tidak digunakan |
| `No module named 'tensorflow'` | Aktifkan `.venv` dan ulang `pip install -r requirements.txt` |
| TensorFlow gagal import selepas numpy dinaik taraf | `pip install "numpy<2.5"` |
| `No module named 'tkinter'` (Ubuntu/Debian) | `sudo apt install python3-tk`, atau guna `web.py` |
| Kamera tidak berfungsi dalam `app.py` di WSL2 | Guna `web.py`, yang memakai kamera browser |
| `Address already in use` | Tutup `web.py` yang masih berjalan, atau tukar `PORT` dalam `web.py` |

## Had

- Model hanya kenal kelas yang dilatih. Gambar subjek lain tetap dipaksa masuk salah satu kelas.
- Accuracy bergantung pada bilangan dan kualiti gambar.
- Untuk demo, guna gambar yang tiada dalam data training supaya hasilnya jujur.

## Asal dan rujukan

Bermula daripada projek CSC583 Bird Species Identification, kemudian dijadikan template umum.

- Nicholas Renotte: https://www.youtube.com/watch?v=jztwpsIzEGc
- codebasics CNN: https://www.youtube.com/watch?v=7HPwo4wnJeA
- codebasics data augmentation: https://www.youtube.com/watch?v=mTVf7BN7S8w
- Keith Galli Tkinter: https://www.youtube.com/watch?v=D8-snVfekto

## Lesen

Kod dalam repo ini berlesen [MIT](LICENSE). Gambar yang disenaraikan dalam `data/SOURCES.csv` kekal di bawah lesen jurugambar masing-masing.
