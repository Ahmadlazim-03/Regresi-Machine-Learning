# Penjelasan Code Python - Regresi Machine Learning

## Overview Program
Program ini mengimplementasikan **regresi** menggunakan dua algoritma ensemble learning:
1. **AdaBoost Regressor** - Adaptive Boosting
2. **Gradient Boosting Regressor**

---

## Struktur Code & Penjelasannya

### 1. Import Libraries
```python
import matplotlib
matplotlib.use('Agg')  # Backend non-interaktif untuk server/headless
```
- **matplotlib.use('Agg')**: Setting backend matplotlib agar bisa generate gambar di server tanpa GUI
- **scikit-learn**: Library utama untuk machine learning (preprocessing, model, evaluasi)
- **pandas & numpy**: Manipulasi data dan operasi numerik
- **jinja2 & pdfkit**: Render template HTML dan konversi ke PDF

---

### 2. Fungsi `safe_mape()`
```python
def safe_mape(y_true, y_pred, eps=1e-8):
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)))
```
**Fungsi**: Menghitung Mean Absolute Percentage Error (MAPE) dengan aman  
**Cara Kerja**:
- Menghindari pembagian dengan nol menggunakan epsilon (eps)
- Formula: `|actual - predicted| / max(|actual|, eps)` 
- Return: Rata-rata error dalam bentuk desimal (kalikan 100 untuk persen)

---

### 3. Fungsi `infer_target_column()`
**Fungsi**: Auto-detect kolom target dari dataset  
**Cara Kerja**:
1. Cek apakah user sudah specify kolom target
2. Jika tidak, cari dari daftar nama kolom yang umum (`price`, `median_house_value`, dll)
3. Fallback: gunakan kolom terakhir

---

### 4. Fungsi `build_preprocessor()`
**Fungsi**: Membuat pipeline preprocessing untuk fitur numerik dan kategorikal  
**Cara Kerja**:

#### Fitur Numerik:
1. **SimpleImputer(strategy="median")**: Isi nilai missing dengan median kolom
2. **StandardScaler()**: Normalisasi data ke mean=0, std=1 (Z-score)

#### Fitur Kategorikal:
1. **SimpleImputer(strategy="most_frequent")**: Isi nilai missing dengan modus
2. **OneHotEncoder()**: Konversi kategori ke binary columns (dummy variables)

#### Output:
- `preprocessor`: ColumnTransformer yang menggabungkan kedua pipeline
- `numeric_features`: List nama kolom numerik
- `categorical_features`: List nama kolom kategorikal

---

### 5. Fungsi `get_feature_names()`
**Fungsi**: Ekstrak nama fitur setelah preprocessing (termasuk hasil one-hot encoding)  
**Contoh**:
- Input: `ocean_proximity` dengan nilai [`NEAR BAY`, `INLAND`, `ISLAND`]
- Output: `ocean_proximity_NEAR BAY`, `ocean_proximity_INLAND`, `ocean_proximity_ISLAND`

---

### 6. Fungsi Visualisasi

#### `plot_feature_importances()`
**Fungsi**: Membuat horizontal bar chart untuk 20 fitur terpenting  
**Interpretasi**:
- Semakin tinggi bar = semakin penting fitur tersebut untuk prediksi
- Warna gradient viridis untuk estetika

#### `plot_pred_vs_actual()`
**Fungsi**: Scatter plot membandingkan prediksi vs nilai aktual  
**Interpretasi**:
- **Garis merah diagonal**: Prediksi sempurna (y=x)
- **Titik dekat garis**: Prediksi akurat
- **Titik jauh dari garis**: Prediksi meleset
- **Pola**: Jika titik membentuk pola tertentu (bukan random), ada bias model

#### `plot_residuals()`
**Fungsi**: Analisis error model (residual = actual - predicted)  

**2 Subplot**:
1. **Histogram**: Distribusi error
   - Idealnya: Centered di 0, berbentuk normal distribution
   - Jika skewed: Model bias ke satu arah

2. **Residuals vs Predicted**: Scatter plot error vs prediksi
   - Idealnya: Random scatter, tidak ada pola
   - Jika ada pola (cone shape, curve): Model tidak capture pola tertentu

---

### 7. Fungsi `render_html_and_pdf()`
**Fungsi**: Render template HTML dengan data dan konversi ke PDF  
**Cara Kerja**:
1. **Load template Jinja2** dari folder `templates/`
2. **Convert path gambar** ke relatif (dari folder reports)
3. **Render context** (data, metrik, parameter, gambar) ke HTML
4. **Save HTML** untuk preview
5. **wkhtmltopdf**: Konversi HTML → PDF dengan opsi:
   - Page size: A4
   - Margins: 15mm top/bottom, 12mm left/right
   - Enable local file access untuk load gambar

**Debugging**:
- Print path gambar di console untuk verifikasi
- Jika PDF gagal, HTML tetap tersimpan untuk inspeksi manual

---

### 8. Fungsi `main()` - Alur Utama Program

#### STEP 1: Load Dataset
```python
df = pd.read_csv(data_path)
target_col = infer_target_column(df, args.target)
```
- Baca CSV menggunakan pandas
- Auto-detect kolom target

#### STEP 2: Build Preprocessor
```python
preprocessor, num_cols, cat_cols = build_preprocessor(df, target_col)
```
- Identifikasi tipe fitur (numerik vs kategorikal)
- Buat pipeline preprocessing

#### STEP 3: Split Data
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```
- **80% data training**, 20% testing
- **random_state=42**: Agar hasil reproducible

#### STEP 4: Define Models
```python
adaboost = AdaBoostRegressor(n_estimators=300, learning_rate=0.05)
gbr = GradientBoostingRegressor()
```

**AdaBoost Parameters**:
- `n_estimators=300`: 300 weak learners (decision trees)
- `learning_rate=0.05`: Setiap tree kontribusi 5% (lebih konservatif)

**Gradient Boosting**: Default parameters (100 trees, learning_rate=0.1)

#### STEP 5: Training
```python
ada_pipe.fit(X_train, y_train)
gbr_pipe.fit(X_train, y_train)
```
- Fit preprocessing + model dalam satu pipeline
- Training menggunakan data training

#### STEP 6: Evaluation
**5 Metrik yang dihitung**:

1. **MAE (Mean Absolute Error)**
   - Rata-rata selisih absolut
   - Satuan: sama dengan target
   - Semakin kecil semakin baik

2. **MAPE (Mean Absolute Percentage Error)**
   - Error dalam bentuk persentase
   - Mudah diinterpretasi (misal: 20% error)
   - Semakin kecil semakin baik

3. **RMSE (Root Mean Squared Error)**
   - Akar dari MSE
   - Lebih sensitif terhadap outlier dibanding MAE
   - Satuan: sama dengan target

4. **MSE (Mean Squared Error)**
   - Rata-rata kuadrat error
   - Lebih besar karena dikuadratkan
   - Semakin kecil semakin baik

5. **R² (R-squared / Coefficient of Determination)**
   - Proporsi variansi yang dijelaskan model
   - Range: 0 hingga 1 (atau negatif jika model buruk)
   - **1.0** = prediksi sempurna
   - **0.76** = model jelaskan 76% variansi data
   - Semakin tinggi semakin baik

#### STEP 7: Generate Plots
Untuk setiap model, generate 3 visualisasi:
1. Feature importances
2. Predicted vs Actual
3. Residuals analysis

#### STEP 8: Generate Report
- Compile semua hasil ke HTML
- Konversi ke PDF profesional
- Save metrics ke CSV untuk analisis lebih lanjut

---

## Cara Menjalankan Program

### Basic
```bash
python3 src/train_and_report.py
```

### Custom Parameters
```bash
python3 src/train_and_report.py \
  --data-path data/housing.csv \
  --target median_house_value \
  --test-size 0.2 \
  --random-state 42 \
  --group-number 045 \
  --report-dir reports
```

**Parameter yang bisa diubah**:
- `--data-path`: Path ke file CSV
- `--target`: Nama kolom target (opsional)
- `--test-size`: Proporsi data testing (default 0.2 = 20%)
- `--random-state`: Seed untuk reproducibility
- `--group-number`: Nomor kelompok untuk nama PDF
- `--report-dir`: Folder output

---

## Output Program

### 1. PDF Report (`Regresi_Kelompok XXX.pdf`)
- Section A: Info training (dataset, split, parameter)
- Section B: Tabel metrik evaluasi
- Section C: Feature importances (bar chart)
- Section D: Predicted vs Actual (scatter plot)
- Section E: Residuals analysis (histogram + scatter)

### 2. HTML Report (`report.html`)
- Versi HTML dari PDF (untuk preview di browser)

### 3. Metrics CSV (`metrics.csv`)
- Tabel metrik dalam format CSV untuk analisis Excel/Python

### 4. Folder `figs/`
- Semua gambar visualisasi dalam PNG (DPI 200)

---

## Tips Interpretasi Hasil

### Model Bagus Jika:
- ✅ R² mendekati 1.0 (misal > 0.7)
- ✅ MAPE rendah (< 20%)
- ✅ MAE/RMSE kecil relatif terhadap range target
- ✅ Residuals histogram centered di 0, berbentuk normal
- ✅ Residuals vs Predicted tidak ada pola

### Model Perlu Improvement Jika:
- ❌ R² rendah (< 0.5)
- ❌ MAPE tinggi (> 40%)
- ❌ Residuals ada pola (underfitting/overfitting)
- ❌ Scatter plot pred vs actual sangat menyebar

---

## Kelebihan & Kekurangan Model

### AdaBoost
**Kelebihan**:
- Sederhana, mudah dimengerti
- Robust terhadap overfitting
- Cocok untuk data dengan noise

**Kekurangan**:
- Sensitif terhadap outlier
- Training lebih lambat

### Gradient Boosting
**Kelebihan**:
- Biasanya performa lebih baik
- Fleksibel (banyak hyperparameter)
- Bisa capture pola kompleks

**Kekurangan**:
- Mudah overfit jika tidak di-tune
- Membutuhkan lebih banyak memory
- Training lebih lambat dari AdaBoost

---

## Troubleshooting

### Gambar tidak muncul di PDF
1. Cek file `report.html` di browser - apakah gambar tampil?
2. Pastikan folder `figs/` berisi file PNG
3. Periksa console log untuk path gambar
4. Pastikan wkhtmltopdf terinstall: `which wkhtmltopdf`

### Error saat training
1. Cek missing values: `df.isnull().sum()`
2. Cek tipe data: `df.dtypes`
3. Pastikan kolom target adalah numerik

### Memory error
1. Kurangi `n_estimators` (misal 100 instead of 300)
2. Gunakan sample data: `df.sample(n=5000)`

---

## Referensi

- **Scikit-learn Documentation**: https://scikit-learn.org/
- **AdaBoost Paper**: Freund & Schapire (1997)
- **Gradient Boosting**: Friedman (2001)
- **Evaluation Metrics**: https://scikit-learn.org/stable/modules/model_evaluation.html

---

**Dibuat oleh**: [Nama Kelompok]  
**Tanggal**: November 2025  
**Untuk**: Tugas Regresi Machine Learning
