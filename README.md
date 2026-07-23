# Eksperimen SML — Telco Customer Churn

Repository Kriteria 1 kelas **Membangun Sistem Machine Learning** — eksplorasi,
EDA, dan preprocessing terotomasi dataset Telco Customer Churn.

**Nama:** Vika Putri Ariyanti

## Struktur

```
Eksperimen_SML_Vika-Putri-Ariyanti
├── .github/workflows/preprocess.yml            # Advanced: preprocessing otomatis via Actions
├── telco_raw.csv                               # dataset mentah (7.043 baris)
└── preprocessing/
    ├── Eksperimen_Vika-Putri-Ariyanti.ipynb    # notebook: loading -> EDA -> preprocessing
    ├── automate_Vika-Putri-Ariyanti.py         # fungsi preprocessing otomatis
    └── telco_preprocessing/                     # output: train.csv, test.csv, scaler, kolom
```

## Menjalankan

```bash
pip install pandas numpy scikit-learn joblib matplotlib seaborn
cd preprocessing
# jalankan notebook (Jupyter) atau langsung otomatisasi:
python automate_Vika-Putri-Ariyanti.py --input ../telco_raw.csv --output telco_preprocessing
```

## GitHub Actions (Advanced)

Workflow `.github/workflows/preprocess.yml` berjalan pada setiap push yang mengubah
dataset/skrip preprocessing (atau via *Run workflow*). Ia menjalankan
`automate_Vika-Putri-Ariyanti.py`, mengunggah artifact, dan meng-commit dataset
hasil preprocessing terbaru ke repository.

## Dataset

Telco Customer Churn — klasifikasi biner `Churn` (Yes/No). Preprocessing:
perbaikan `TotalCharges`, drop `customerID`, one-hot encoding, standard scaling,
split stratified 80/20.
