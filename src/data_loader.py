"""Loader data dan filter untuk dashboard UMKM.

Raw CSV (250 baris) diolah on the fly karena kecil dan harus reaktif ke filter.
Angka statistik final dan hasil model dibaca dari data/processed (precompute).
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "umkm_success.csv"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"

PILLARS = ["Business_Plan", "Initial_Capital", "Internet_Usage", "Financial_Record_Keeping"]


def compute_ikf(df):
    df["IKF"] = df[PILLARS].sum(axis=1)
    return df


def bin_age(df):
    df["Age_bin"] = pd.cut(df["Age"], [17, 30, 45, 60], labels=["18-30", "31-45", "46-60"])
    return df


def bin_industry(df):
    df["Industry_Experience_bin"] = pd.cut(
        df["Industry_Experience"], [-1, 5, 10, 20], labels=["0-5", "6-10", "11-20"])
    return df


@st.cache_data(show_spinner=False)
def load_raw_data():
    df = pd.read_csv(RAW)
    df = compute_ikf(df)
    df = bin_age(df)
    df = bin_industry(df)
    return df


@st.cache_data(show_spinner=False)
def load_eda_stats():
    with open(PROC / "eda_stats.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_csv(name):
    return pd.read_csv(PROC / name)


@st.cache_data(show_spinner=False)
def load_json(name):
    with open(PROC / name, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_model():
    path = MODELS / "deploy_model.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def apply_filters(df, success_status, ikf_range, pillars_selected, exp_range):
    out = df.copy()
    if success_status == "Berhasil":
        out = out[out["Success"] == 1]
    elif success_status == "Tidak Berhasil":
        out = out[out["Success"] == 0]
    out = out[(out["IKF"] >= ikf_range[0]) & (out["IKF"] <= ikf_range[1])]
    out = out[(out["Industry_Experience"] >= exp_range[0])
              & (out["Industry_Experience"] <= exp_range[1])]
    for p in pillars_selected:
        out = out[out[p] == 1]
    return out
