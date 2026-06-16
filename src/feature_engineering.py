"""Feature engineering UMKM. Replikasi persis fungsi dari notebook pipeline.

Dipakai bersama oleh scripts/precompute.py dan halaman inference (pages/3).
Semua feature dihitung tanpa menyentuh label, jadi aman dari kebocoran.
"""

import pandas as pd

PILLARS = ["Business_Plan", "Initial_Capital", "Internet_Usage", "Financial_Record_Keeping"]

RAW_COLUMNS = [
    "Age", "Education", "Initial_Capital", "Financial_Record_Keeping",
    "Internet_Usage", "Business_Plan", "Marketing_Effort", "Partnership",
    "Parent_Business_Experience", "Industry_Experience", "Owner_Gender",
    "Professional_Advice",
]


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    d["IKF"] = d[PILLARS].sum(axis=1)
    d["IKF_sq"] = d["IKF"] ** 2
    d["exp_x_IKF"] = d["Industry_Experience"] * d["IKF"]
    d["advice_x_IKF"] = d["Professional_Advice"] * d["IKF"]
    d["all_pillars"] = (d["IKF"] == 4).astype(int)
    d["digital_finance"] = d["Internet_Usage"] * d["Financial_Record_Keeping"]
    d["plan_capital"] = d["Business_Plan"] * d["Initial_Capital"]
    d["high_experience"] = (d["Industry_Experience"] >= 11).astype(int)
    return d


ENGINEERED_COLUMNS = [
    "IKF", "IKF_sq", "exp_x_IKF", "advice_x_IKF",
    "all_pillars", "digital_finance", "plan_capital", "high_experience",
]
