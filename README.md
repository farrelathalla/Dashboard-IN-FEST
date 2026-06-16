# Dashboard Prediksi Keberhasilan UMKM

Dashboard tiga halaman untuk kompetisi DSC INFEST 2026. Dibangun dengan Streamlit
dan Plotly, mengikuti pendekatan Indeks Kesiapan Formalisasi (IKF) dan model akhir
Logistic Regression + Feature Engineering.

## Halaman

1. **Eksplorasi Data** - EDA interaktif dengan filter, KPI, dan tiga baris chart.
2. **Kinerja Model** - bukti hasil: ablasi, ambang keputusan, held-out test, SHAP,
   segmentasi risiko, dan simulasi counterfactual.
3. **Prediksi UMKM** - input profil usaha, keluar peluang keberhasilan, tingkat
   risiko, dan pilar prioritas yang perlu dibenahi.

## Menjalankan

```
pip install -r requirements.txt
python scripts/precompute.py      # sekali, menghasilkan model + data/processed
streamlit run app.py
```

`scripts/precompute.py` menjalankan ulang bagian pipeline (seed 42, scikit-learn)
dan menulis:

- `models/deploy_model.joblib` - model final yang dipakai halaman Prediksi
- `data/processed/*.csv|json` - seluruh angka untuk halaman Kinerja Model

Tabel ablasi tujuh pendekatan diambil dari hasil notebook (paper Tabel 7) karena
melibatkan model boosting. Sisanya dihitung ulang dan cocok satu-satu dengan paper
(ROC AUC test 0,989, F1 0,8889, threshold 0,500, confusion matrix 35/3/0/12).

## Struktur

```
app.py                     entry point, halaman ringkasan
pages/                     1 Eksplorasi Data, 2 Kinerja Model, 3 Prediksi UMKM
src/                       data_loader, feature_engineering, charts, styling
data/raw/                  umkm_success.csv
data/processed/            hasil precompute
models/                    deploy_model.joblib
assets/                    plot SHAP dari notebook
scripts/precompute.py      regenerasi seluruh artefak
```
