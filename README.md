# Hotel CRM — Prediksi Pembatalan Reservasi & Segmentasi Tamu

Final Project Data Mining dan Visualisasi 2026 · Dataset: Hotel Reservations (Kaggle)

## Struktur folder
```
hotel_crm/
├── Hotel_CRM_Analysis.ipynb      # notebook analisis lengkap + output (preprocessing s.d. deployment)
├── app.py                        # dashboard Streamlit (6 halaman)
├── .streamlit/config.toml        # tema gelap (warna dasar widget)
├── assets/hero_hotel.svg         # ilustrasi hotel untuk hero (bisa diganti assets/hero.jpg)
├── requirements.txt
├── data/
│   ├── Hotel Reservations.csv            # data mentah
│   ├── hotel_reservations_clean.xlsx     # dataset bersih (untuk dikumpulkan)
│   ├── dashboard_data.csv                # data + persona + probabilitas, dibaca dashboard
│   └── sample_upcoming_bookings.csv      # contoh/template untuk halaman Batch Scoring
├── models/
│   ├── cancel_model.joblib       # pipeline Random Forest ringkas (model terbaik, ±14 MB)
│   ├── cluster_model.joblib      # scaler + K-Means + nama persona
│   └── metadata.json             # metrik, kurva ROC, feature importance, dll.
└── figures/                      # 14 grafik PNG dari notebook untuk artikel/PPT
```

## Menjalankan
```bash
pip install -r requirements.txt
jupyter notebook Hotel_CRM_Analysis.ipynb   # opsional: melatih ulang & membuat ulang artefak
streamlit run app.py
```
Notebook harus dijalankan dari folder ini, karena memakai path relatif `data/`, `models/`, dan `figures/`.

## Deploy ke Streamlit Community Cloud
1. Upload seluruh folder ini ke repositori GitHub (publik). Semua file berukuran di bawah 25 MB (model terbesar sekitar 14 MB), jadi bisa diunggah lewat tombol **Add file → Upload files** di web GitHub.
2. Di share.streamlit.io pilih **Create app**, lalu arahkan ke repositori, branch, dan file `app.py`.
3. Di **Advanced settings**, pilih **Python 3.12 atau 3.13** (pandas 3 membutuhkan Python ≥ 3.11).
4. Pastikan folder `.streamlit` (berisi `config.toml`) dan `assets` ikut terupload. Folder `.streamlit` diawali titik sehingga sering tersembunyi di File Explorer/Finder; kalau tidak terbawa, buat manual di GitHub lewat **Add file → Create new file** dengan nama `.streamlit/config.toml` lalu salin isinya.
5. Salin link aplikasi ke file `.txt` dan ke PPT sesuai ketentuan.

Jika notebook dijalankan ulang dengan versi scikit-learn lain, perbarui versi di `requirements.txt` agar sama, karena file model `.joblib` hanya dapat dibaca oleh versi yang sama.

## Mengganti gambar hero
Taruh foto hotel milik sendiri (atau foto berlisensi bebas) dengan nama `assets/hero.jpg` atau `assets/hero.png`. Aplikasi otomatis memakai foto itu menggantikan ilustrasi bawaan `assets/hero_hotel.svg`. Gunakan foto lanskap dengan objek hotel di sisi kanan, karena sisi kiri tertutup gradasi gelap untuk teks.
