"""
Program Regresi Machine Learning dengan AdaBoost dan Gradient Boosting

Program ini melakukan:
1. Loading dan preprocessing dataset
2. Training model AdaBoost dan Gradient Boosting
3. Evaluasi dengan berbagai metrik (MAE, MAPE, RMSE, MSE, R2)
4. Visualisasi hasil (feature importance, predicted vs actual, residuals)
5. Generate laporan PDF profesional

Author: [Nama Kelompok]
Date: November 2025
"""

import argparse
import os
from pathlib import Path
import math
import json
from datetime import datetime
import base64

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Backend non-interaktif untuk server/headless
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from jinja2 import Environment, FileSystemLoader
import pdfkit


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """
    Menghitung Mean Absolute Percentage Error (MAPE) dengan aman.
    
    Args:
        y_true: Array nilai aktual
        y_pred: Array nilai prediksi
        eps: Epsilon kecil untuk menghindari pembagian dengan nol
    
    Returns:
        Nilai MAPE dalam bentuk desimal (bukan persen)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)))


def infer_target_column(df: pd.DataFrame, explicit: str | None) -> str:
    """
    Mendeteksi kolom target secara otomatis dari DataFrame.
    
    Args:
        df: DataFrame yang akan dianalisis
        explicit: Nama kolom target yang ditentukan user (opsional)
    
    Returns:
        Nama kolom yang akan dijadikan target
    """
    if explicit and explicit in df.columns:
        return explicit
    # Daftar nama kolom yang biasa digunakan sebagai target
    candidates = [
        'median_house_value', 'price', 'Price', 'SalePrice', 'target', 'y'
    ]
    for c in candidates:
        if c in df.columns:
            return c
    # Fallback: gunakan kolom terakhir
    return df.columns[-1]


def build_preprocessor(df: pd.DataFrame, target_col: str) -> tuple[ColumnTransformer, list, list]:
    """
    Membangun preprocessor untuk handle fitur numerik dan kategorikal.
    
    Preprocessing steps:
    - Fitur numerik: Imputasi (median) + Standardisasi (Z-score)
    - Fitur kategorikal: Imputasi (mode) + One-Hot Encoding
    
    Args:
        df: DataFrame lengkap
        target_col: Nama kolom target yang akan dipisahkan
    
    Returns:
        Tuple berisi (preprocessor, list fitur numerik, list fitur kategorikal)
    """
    feature_df = df.drop(columns=[target_col])
    numeric_features = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = feature_df.select_dtypes(exclude=[np.number]).columns.tolist()

    # Pipeline untuk fitur numerik
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),  # Isi nilai missing dengan median
        ("scaler", StandardScaler())  # Standardisasi ke mean=0, std=1
    ])

    # Pipeline untuk fitur kategorikal
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),  # Isi dengan nilai paling sering
        ("onehot", OneHotEncoder(handle_unknown="ignore"))  # Konversi ke binary columns
    ])

    # Gabungkan kedua transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor, numeric_features, categorical_features


def get_feature_names(preprocessor: ColumnTransformer, num_cols: list[str], cat_cols: list[str]) -> list[str]:
    """
    Mengekstrak nama-nama fitur setelah preprocessing.
    
    Args:
        preprocessor: ColumnTransformer yang sudah di-fit
        num_cols: List nama fitur numerik
        cat_cols: List nama fitur kategorikal
    
    Returns:
        List lengkap nama fitur setelah one-hot encoding
    """
    names = []
    if len(num_cols) > 0:
        names.extend(num_cols)
    if len(cat_cols) > 0:
        ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        ohe_names = ohe.get_feature_names_out(cat_cols)
        names.extend(ohe_names.tolist())
    return names


def plot_feature_importances(model_name: str, pipeline: Pipeline, feature_names: list[str], outdir: Path) -> Path | None:
    """
    Membuat visualisasi feature importance (20 teratas).
    
    Feature importance menunjukkan seberapa penting setiap fitur dalam
    membuat prediksi model. Semakin tinggi nilai, semakin penting fitur tersebut.
    
    Args:
        model_name: Nama model (untuk title dan filename)
        pipeline: Pipeline yang sudah di-train
        feature_names: List nama fitur
        outdir: Directory untuk menyimpan gambar
    
    Returns:
        Path file gambar yang di-generate, atau None jika model tidak support
    """
    model = pipeline.named_steps.get("model")
    if not hasattr(model, "feature_importances_"):
        return None
    importances = getattr(model, "feature_importances_")
    if importances is None:
        return None
    
    # Ambil 20 fitur terpenting
    n_show = min(20, len(importances))
    idx = np.argsort(importances)[-n_show:][::-1]
    
    # Buat plot horizontal bar chart
    plt.figure(figsize=(12, 7), facecolor='white')
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, n_show))
    plt.barh(np.array(feature_names)[idx], importances[idx], color=colors, edgecolor='#1e40af', linewidth=0.8)
    plt.title(f"Top {n_show} Feature Importances - {model_name}", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Importance", fontsize=12, fontweight='bold')
    plt.ylabel("Feature", fontsize=12, fontweight='bold')
    plt.grid(axis='x', alpha=0.3, linestyle='--')
    outpath = outdir / f"{model_name.lower().replace(' ', '_')}_feature_importances.png"
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    return outpath


def plot_pred_vs_actual(model_name: str, y_true: np.ndarray, y_pred: np.ndarray, outdir: Path) -> Path:
    """
    Membuat scatter plot untuk membandingkan nilai prediksi vs aktual.
    
    Plot ini menunjukkan seberapa baik model memprediksi:
    - Titik di garis merah = prediksi sempurna
    - Titik jauh dari garis = prediksi kurang akurat
    
    Args:
        model_name: Nama model
        y_true: Array nilai aktual (ground truth)
        y_pred: Array nilai prediksi model
        outdir: Directory output
    
    Returns:
        Path file gambar
    """
    plt.figure(figsize=(8, 8), facecolor='white')
    
    # Tentukan batas axis agar square dan proporsional
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    
    # Scatter plot: prediksi vs aktual
    plt.scatter(y_true, y_pred, s=15, alpha=0.6, c='#3b82f6', 
                edgecolors='#1e40af', linewidth=0.5, label='Predictions')
    
    # Garis diagonal merah = perfect prediction
    plt.plot(lims, lims, 'r--', linewidth=2, label='Perfect Prediction')
    
    plt.xlabel("Actual Value", fontsize=12, fontweight='bold')
    plt.ylabel("Predicted Value", fontsize=12, fontweight='bold')
    plt.title(f"Predicted vs Actual - {model_name}", fontsize=14, fontweight='bold', pad=15)
    plt.legend(loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    
    outpath = outdir / f"{model_name.lower().replace(' ', '_')}_pred_vs_actual.png"
    plt.savefig(outpath, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    
    return outpath


def plot_residuals(model_name: str, y_true: np.ndarray, y_pred: np.ndarray, outdir: Path) -> Path:
    """
    Membuat visualisasi analisis residual (error).
    
    Residual = Actual - Predicted
    - Histogram: Distribusi error (idealnya centered di 0)
    - Scatter: Pola error vs predicted (idealnya random, tidak ada pola)
    
    Args:
        model_name: Nama model
        y_true: Nilai aktual
        y_pred: Nilai prediksi
        outdir: Directory output
    
    Returns:
        Path file gambar
    """
    residuals = y_true - y_pred
    plt.figure(figsize=(14, 5), facecolor='white')
    
    # Subplot 1: Histogram residuals
    plt.subplot(1, 2, 1)
    plt.hist(residuals, bins=40, color='#3b82f6', alpha=0.7, edgecolor='#1e40af', linewidth=1)
    plt.axvline(0, color='r', linestyle='--', linewidth=2, label='Zero Error')
    plt.title(f"Residuals Histogram - {model_name}", fontsize=12, fontweight='bold', pad=10)
    plt.xlabel("Residual", fontsize=11, fontweight='bold')
    plt.ylabel("Frequency", fontsize=11, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')

    # Subplot 2: Residuals vs Predicted
    plt.subplot(1, 2, 2)
    plt.scatter(y_pred, residuals, s=15, alpha=0.6, c='#3b82f6', edgecolors='#1e40af', linewidth=0.5)
    plt.axhline(0, color='r', linestyle='--', linewidth=2, label='Zero Error')
    plt.title(f"Residuals vs Predicted - {model_name}", fontsize=12, fontweight='bold', pad=10)
    plt.xlabel("Predicted Value", fontsize=11, fontweight='bold')
    plt.ylabel("Residual", fontsize=11, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    outpath = outdir / f"{model_name.lower().replace(' ', '_')}_residuals.png"
    plt.savefig(outpath, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    
    return outpath


def render_html_and_pdf(
    html_path: Path,
    pdf_path: Path,
    template_dir: Path,
    dataset_info: dict,
    train_info: dict,
    metrics_rows: list[dict],
    fig_paths: dict[str, list[Path]],
):
    """
    Render template HTML dengan data dan konversi ke PDF.
    
    Menggunakan path relatif untuk gambar agar lebih compatible dengan wkhtmltopdf.
    
    Args:
        html_path: Path untuk menyimpan HTML
        pdf_path: Path untuk menyimpan PDF
        template_dir: Directory template Jinja2
        dataset_info: Informasi dataset
        train_info: Informasi training
        metrics_rows: Baris-baris metrik evaluasi
        fig_paths: Dictionary path gambar-gambar
    """
    env = Environment(loader=FileSystemLoader(str(template_dir)))
    
    # Add tojson filter untuk JSON serialization di template
    if "tojson" not in env.filters:
        import json as _json
        env.filters["tojson"] = lambda v, indent=None: _json.dumps(v, indent=indent, ensure_ascii=False)

    template = env.get_template("report.html")
    
    # Convert ke path relatif dari HTML file
    html_dir = html_path.parent
    def to_relative_path(path_list):
        result = []
        for p in path_list:
            rel_path = Path(p).relative_to(html_dir)
            result.append(str(rel_path).replace('\\', '/'))  # Untuk Windows compatibility
        return result
    
    # Siapkan context data untuk template
    context = {
        "generated_at": datetime.now().strftime("%d %B %Y, %H:%M WIB"),
        "dataset": {
            "path": dataset_info.get("path"),
            "n_samples": dataset_info.get("n_samples"),
            "n_features": dataset_info.get("n_features"),
            "target": dataset_info.get("target"),
            "num_features": dataset_info.get("num_features", []),
            "cat_features": dataset_info.get("cat_features", []),
        },
        "split": {
            "test_pct": int(train_info.get("test_size", 0.2) * 100),
            "random_state": train_info.get("random_state"),
        },
        "adaboost_params": train_info.get("adaboost_params", {}),
        "gbr_params": train_info.get("gbr_params", {}),
        "metrics": metrics_rows,
        "figures": {
            "feature_importances": to_relative_path(fig_paths.get("feature_importances", [])),
            "pred_vs_actual": to_relative_path(fig_paths.get("pred_vs_actual", [])),
            "residuals": to_relative_path(fig_paths.get("residuals", [])),
        },
    }
    
    # Render template dan save HTML
    html = template.render(**context)
    html_path.write_text(html, encoding="utf-8")
    
    print(f"HTML saved to: {html_path}")
    print(f"Images paths in HTML: {context['figures']}")

    # Opsi untuk wkhtmltopdf
    options = {
        "page-size": "A4",
        "margin-top": "15mm",
        "margin-right": "12mm",
        "margin-bottom": "15mm",
        "margin-left": "12mm",
        "encoding": "UTF-8",
        "enable-local-file-access": None,  # Izinkan akses file lokal
        "no-stop-slow-scripts": None,
        "javascript-delay": 1000,
        "print-media-type": None,  # Gunakan print media CSS
    }

    # Konfigurasi wkhtmltopdf
    config = None
    wkhtml_path = os.environ.get("WKHTMLTOPDF_PATH", "/usr/bin/wkhtmltopdf")
    if Path(wkhtml_path).exists():
        config = pdfkit.configuration(wkhtmltopdf=wkhtml_path)
    
    # Konversi HTML ke PDF
    try:
        pdfkit.from_file(str(html_path), str(pdf_path), options=options, configuration=config)
        print(f"PDF generated successfully: {pdf_path}")
    except Exception as e:
        print(f"Error generating PDF: {e}")
        print("HTML file is still available for manual inspection.")


def main():
    """
    Fungsi utama program.
    
    Alur kerja:
    1. Parse command-line arguments
    2. Load dan eksplorasi dataset
    3. Preprocessing (imputasi, scaling, encoding)
    4. Split data train/test
    5. Training 2 model (AdaBoost dan Gradient Boosting)
    6. Evaluasi dengan 5 metrik (MAE, MAPE, RMSE, MSE, R2)
    7. Generate visualisasi (feature importance, pred vs actual, residuals)
    8. Compile laporan HTML dan konversi ke PDF
    """
    # Parse argumen command line
    parser = argparse.ArgumentParser(description="Train AdaBoost and GradientBoosting on a regression dataset and generate a PDF report.")
    parser.add_argument("--data-path", type=str, default="data/housing.csv", help="Path to CSV dataset.")
    parser.add_argument("--target", type=str, default=None, help="Target column name (optional). If omitted, will be inferred.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test size fraction.")
    parser.add_argument("--random-state", type=int, default=42, help="Random state for splitting and models.")
    parser.add_argument("--group-number", type=str, default="XXX", help="Group number for the PDF name, e.g. 123 -> Regresi_Kelompok 123.pdf")
    parser.add_argument("--report-dir", type=str, default="reports", help="Directory for outputs and report.")
    args = parser.parse_args()

    # Setup paths
    data_path = Path(args.data_path)
    report_dir = Path(args.report_dir)
    figs_dir = report_dir / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)

    # 1. LOAD DATASET
    print("=" * 60)
    print("STEP 1: Loading Dataset")
    print("=" * 60)
    df = pd.read_csv(data_path)
    print(f"Dataset loaded: {data_path}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Deteksi kolom target
    target_col = infer_target_column(df, args.target)
    print(f"Target column: {target_col}")

    # 2. BUILD PREPROCESSOR
    print("\n" + "=" * 60)
    print("STEP 2: Building Preprocessor")
    print("=" * 60)
    preprocessor, num_cols, cat_cols = build_preprocessor(df, target_col)
    print(f"Numeric features ({len(num_cols)}): {num_cols}")
    print(f"Categorical features ({len(cat_cols)}): {cat_cols}")

    # 3. SPLIT DATA
    print("\n" + "=" * 60)
    print("STEP 3: Splitting Data")
    print("=" * 60)
    X = df.drop(columns=[target_col])
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    # 4. DEFINE MODELS
    print("\n" + "=" * 60)
    print("STEP 4: Defining Models")
    print("=" * 60)
    adaboost = AdaBoostRegressor(random_state=args.random_state, n_estimators=300, learning_rate=0.05)
    gbr = GradientBoostingRegressor(random_state=args.random_state)
    print("Models defined:")
    print(f"  - AdaBoostRegressor: n_estimators=300, learning_rate=0.05")
    print(f"  - GradientBoostingRegressor: default parameters")

    # Build pipelines (preprocessor + model)
    ada_pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", adaboost)])
    gbr_pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", gbr)])

    # 5. TRAINING
    print("\n" + "=" * 60)
    print("STEP 5: Training Models")
    print("=" * 60)
    print("Training AdaBoost...")
    ada_pipe.fit(X_train, y_train)
    print("Training Gradient Boosting...")
    gbr_pipe.fit(X_train, y_train)
    print("Training completed!")

    models = {
        "AdaBoost": ada_pipe,
        "Gradient Boosting": gbr_pipe
    }

    # Get feature names setelah preprocessing
    feature_names = get_feature_names(ada_pipe.named_steps["preprocess"], num_cols, cat_cols)

    # 6. EVALUATION & VISUALIZATION
    print("\n" + "=" * 60)
    print("STEP 6: Evaluation & Visualization")
    print("=" * 60)
    
    rows = [["Model", "MAE", "MAPE", "RMSE", "MSE", "R2"]]
    fig_sections: dict[str, list[Path]] = {
        "Gambar: Feature Importances": [],
        "Gambar: Predicted vs Actual": [],
        "Gambar: Residuals": []
    }

    metrics_records = []
    metrics_rows_for_html = []

    for name, pipe in models.items():
        print(f"\nEvaluating {name}...")
        
        # Prediksi
        y_pred_test = pipe.predict(X_test)
        y_pred_train = pipe.predict(X_train)

        # Hitung metrik
        mae = mean_absolute_error(y_test, y_pred_test)
        mse = mean_squared_error(y_test, y_pred_test)
        rmse = math.sqrt(mse)
        r2 = r2_score(y_test, y_pred_test)
        mape = safe_mape(y_test, y_pred_test)

        print(f"  MAE:  {mae:,.2f}")
        print(f"  MAPE: {mape*100:.2f}%")
        print(f"  RMSE: {rmse:,.2f}")
        print(f"  MSE:  {mse:,.2f}")
        print(f"  R2:   {r2:.4f}")

        # Simpan metrik
        rows.append([name, f"{mae:,.2f}", f"{mape*100:.2f}%", f"{rmse:,.2f}", f"{mse:,.2f}", f"{r2:.4f}"])
        metrics_records.append({
            "model": name,
            "mae": mae,
            "mape": mape,
            "rmse": rmse,
            "mse": mse,
            "r2": r2
        })
        metrics_rows_for_html.append({
            "model": name,
            "mae_fmt": f"{mae:,.2f}",
            "mape_pct": f"{mape*100:.2f}%",
            "rmse_fmt": f"{rmse:,.2f}",
            "mse_fmt": f"{mse:,.2f}",
            "r2_fmt": f"{r2:.4f}",
        })

        # Generate plots
        print(f"  Generating plots for {name}...")
        imp_path = plot_feature_importances(name, pipe, feature_names, figs_dir)
        if imp_path:
            fig_sections["Gambar: Feature Importances"].append(imp_path)
        pva_path = plot_pred_vs_actual(name, y_test, y_pred_test, figs_dir)
        fig_sections["Gambar: Predicted vs Actual"].append(pva_path)
        res_path = plot_residuals(name, y_test, y_pred_test, figs_dir)
        fig_sections["Gambar: Residuals"].append(res_path)

    # 7. SAVE METRICS CSV
    print("\n" + "=" * 60)
    print("STEP 7: Saving Results")
    print("=" * 60)
    metrics_df = pd.DataFrame(metrics_records)
    metrics_df.to_csv(report_dir / "metrics.csv", index=False)
    print(f"Metrics saved to: {report_dir / 'metrics.csv'}")

    # Siapkan info untuk laporan
    dataset_info = {
        "path": str(data_path),
        "n_samples": df.shape[0],
        "n_features": df.shape[1] - 1,
        "target": target_col,
        "num_features": num_cols,
        "cat_features": cat_cols,
    }
    train_info = {
        "test_size": args.test_size,
        "random_state": args.random_state,
        "adaboost_params": adaboost.get_params(),
        "gbr_params": gbr.get_params(),
    }

    # 8. GENERATE PDF REPORT
    print("\n" + "=" * 60)
    print("STEP 8: Generating PDF Report")
    print("=" * 60)
    
    pdf_name = f"Regresi_Kelompok {args.group_number}.pdf"
    pdf_path = report_dir / pdf_name
    html_path = report_dir / "report.html"

    # Re-map figures untuk HTML
    html_figs = {
        "feature_importances": fig_sections["Gambar: Feature Importances"],
        "pred_vs_actual": fig_sections["Gambar: Predicted vs Actual"],
        "residuals": fig_sections["Gambar: Residuals"],
    }

    render_html_and_pdf(
        html_path=html_path,
        pdf_path=pdf_path,
        template_dir=Path(__file__).resolve().parent.parent / "templates",
        dataset_info=dataset_info,
        train_info=train_info,
        metrics_rows=metrics_rows_for_html,
        fig_paths=html_figs,
    )

    print("\n" + "=" * 60)
    print("COMPLETED!")
    print("=" * 60)
    print(f"Report generated: {pdf_path}")
    print(f"Metrics saved to: {report_dir / 'metrics.csv'}")
    print(f"Figures saved to: {figs_dir}")
    print(f"HTML report saved to: {html_path}")


if __name__ == "__main__":
    main()
