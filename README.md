# Proyek Klasifikasi Gambar: Sayuran

- **Nama:** [Nama Anda]
- **Email:** [email@contoh.com]
- **ID Dicoding:** [id-dicoding-anda]

## Deskripsi Proyek
Proyek ini membangun model klasifikasi gambar untuk mengenali dua puluh lima jenis sayuran menggunakan pendekatan transfer learning dengan backbone DenseNet121. Model dibangun dalam struktur `Sequential`, dilengkapi lapisan `Conv2D`, `BatchNormalization`, dan `Pooling Layer` tambahan di atas backbone, sebelum masuk ke lapisan `Dense` untuk klasifikasi akhir.

## Dataset
Data dikumpulkan dari dua sumber Kaggle yang digabungkan lewat `kagglehub` untuk memperbesar jumlah gambar dan menambah variasi sumber:

- **Fruits and Vegetables Image Recognition Dataset**
  Sumber: https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition
  Dipakai sebagai sumber utama, hanya kelas sayuran yang diambil, kelas buah diabaikan. Gambar berasal dari hasil crawling mesin pencari sehingga resolusinya bervariasi apa adanya, tidak diseragamkan oleh pembuat dataset.

- **Vegetable Image Dataset**
  Sumber: https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset
  Dipakai sebagai sumber tambahan khusus untuk delapan kelas yang juga tersedia di dataset utama, yaitu cabbage, capsicum, carrot, cauliflower, cucumber, eggplant, potato, dan tomato, guna memperbesar jumlah data pada kelas tersebut. Gambar pada dataset ini sudah diseragamkan ke ukuran 224 x 224 oleh pembuatnya.

**Jumlah kelas:** 25 jenis sayuran, yaitu beetroot, bell pepper, cabbage, capsicum, carrot, cauliflower, chilli pepper, corn, cucumber, eggplant, garlic, ginger, jalepeno, lettuce, onion, paprika, peas, potato, raddish, soy beans, spinach, sweetcorn, sweetpotato, tomato, dan turnip.

Delapan kelas yang disebut di atas muncul di kedua sumber dataset sehingga jumlah datanya jauh lebih besar dibanding tujuh belas kelas lainnya yang hanya tersedia di salah satu sumber. Dataset dibagi menjadi train, validation, dan test set dengan rasio 80:10:10, lalu train set diseimbangkan lewat oversampling dan pengambilan sampel supaya total datanya sekitar sepuluh ribu gambar tanpa kelas mana pun terlalu mendominasi.

## Struktur Folder Submission
```
submission/
├── README.md
├── requirements.txt
├── Proyek_Klasifikasi_Gambar.ipynb
├── saved_model/
│   ├── saved_model.pb
│   ├── fingerprint.pb
│   ├── assets/
│   └── variables/
│       ├── variables.index
│       └── variables.data-00000-of-00001
├── tflite/
│   ├── model.tflite
│   └── label.txt
└── tfjs_model/
    ├── model.json
    └── group1-shard*.bin
```

## Ringkasan Hasil
- **Model:** DenseNet121 (transfer learning, backbone dibekukan pada tahap awal training) ditambah satu blok `Conv2D`, `BatchNormalization`, `Activation`, dan `GlobalAveragePooling2D`, dilanjutkan `Dense` dengan `Dropout` sebagai regularisasi, seluruhnya disusun dalam satu `Sequential`.
- **Callback:** `EarlyStopping`, `ModelCheckpoint`, dan `TargetAccuracyCallback` yang menghentikan training otomatis begitu target akurasi tercapai.
- **Akurasi Training:** 90,30%
- **Akurasi Test:** 87,69%

  Keduanya sudah melampaui syarat minimal 85%.
- **Precision, Recall, F1-score (macro average):** lebih rendah dibanding akurasi keseluruhan, karena ketimpangan jumlah data antar kelas membuat performa model lebih kuat pada delapan kelas dengan data besar dibanding tujuh belas kelas dengan data lebih sedikit. Detail lengkap tersedia pada classification report dan confusion matrix di dalam notebook.
- **Format model yang disimpan:**
  - `SavedModel` — format standar TensorFlow untuk deployment di server atau cloud.
  - `TF-Lite` — dioptimalkan untuk perangkat mobile dan embedded.
  - `TFJS` — untuk dijalankan di browser lewat TensorFlow.js.
- Bukti inferensi menggunakan model hasil ekspor tersedia pada bagian akhir notebook, berupa gambar hasil prediksi beserta label dan tingkat keyakinan model.

## Cara Menjalankan
1. Pasang dependency lewat `pip install -q -r requirements.txt`, dilanjutkan `pip install -q --no-deps tensorflowjs`.
2. Jalankan seluruh sel pada `Proyek_Klasifikasi_Gambar.ipynb` secara berurutan dari atas ke bawah.
3. Dataset diunduh otomatis lewat `kagglehub`, tidak perlu diunduh secara manual.
