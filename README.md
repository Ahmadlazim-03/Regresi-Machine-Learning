Regresi Machine Learning - AdaBoost & Gradient Boosting

Deskripsi
- Proyek ini melatih dua model regresi (AdaBoostRegressor dan GradientBoostingRegressor) untuk memprediksi harga menggunakan data sekunder `data/housing.csv` (California Housing). Evaluasi meliputi MAE, MAPE, RMSE, MSE, dan R², serta menghasilkan laporan PDF berisi proses training dan testing (dengan gambar/plot).

Struktur
- `data/housing.csv` — dataset input
- `src/train_and_report.py` — skrip utama training + evaluasi + laporan PDF
- `reports/` — folder keluaran (PDF, metrics.csv, dan gambar)
- `requirements.txt` — dependensi Python

Persiapan Lingkungan
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Menjalankan Training dan Membuat Laporan
```bash
python3 src/train_and_report.py \
	--data-path data/housing.csv \
	--target median_house_value \
	--test-size 0.2 \
	--random-state 42 \
	--group-number 123 \
	--report-dir reports
```

Catatan:
- Argumen `--target` opsional. Jika tidak diisi, skrip akan mencoba menginfer target (default: `median_house_value`).
- File laporan akan tersimpan sebagai `reports/Regresi_Kelompok 123.pdf` (ganti 123 sesuai kelompok).
- Metrik evaluasi juga disimpan sebagai `reports/metrics.csv` dan gambar di `reports/figs/`.

Metode Evaluasi
- MAE, MAPE (aman untuk nilai 0), RMSE, MSE, R²

Output Laporan (PDF)
- Bagian A: Proses training (info dataset, fitur, split, parameter model)
- Bagian B: Proses testing (tabel metrik dan gambar):
	- Feature Importances (jika tersedia)
	- Predicted vs Actual (scatter)
	- Residuals (histogram dan scatter)

Lisensi
- Untuk keperluan tugas/edukasi.