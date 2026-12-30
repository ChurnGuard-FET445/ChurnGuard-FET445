"""Alaa Dabbit (23040301139): veri hazırlığı ve ön işleme Pipeline'ı.

Yükleme, temizlik, ortak bölme, öznitelik türetme, ön işleme ve Pipeline kurulumu.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectorMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
N_JOBS = 8
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits.npz"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"

TARGET = "Churn"
ID = "CustomerID"
NUM_RAW = ["Age", "Tenure", "Usage Frequency", "Support Calls",
           "Payment Delay", "Total Spend", "Last Interaction"]
CAT = ["Gender", "Subscription Type", "Contract Length"]
NUM_NEW = ["TenurePerCall", "CallsPerMonth", "MonthlySpend",
           "SpendPerUsage", "DelayXCalls", "UsageRecency"]


# ---------------------------------------------------------------- veri
def load_raw(which="training"):
    return pd.read_csv(RAW / f"customer_churn_dataset-{which}-master.csv")


def clean(df):
    """Hedefi boş satırı atar, kimlik sütununu çıkarır, harcamayı tam sayıya yuvarlar.

    Yuvarlama gerekçesi: ondalık kısım müşteri davranışı değil, dosyanın üretim izidir
    ve hedefi ele verir (bkz. not defteri 01, bölüm 3.2).
    """
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    df["Total Spend"] = df["Total Spend"].round()
    return df.drop(columns=[ID]), df[TARGET].astype(int)


def load_xy(which="training"):
    df, y = clean(load_raw(which))
    return df.drop(columns=[TARGET]), y


def make_splits(y):
    """%80/%20 katmanlı bölme + eğitim içinde 5 kat; indeksler diske yazılır."""
    tr, te = train_test_split(np.arange(len(y)), test_size=0.20,
                              stratify=y, random_state=SEED)
    tr, te = np.sort(tr), np.sort(te)
    fold = np.empty(len(tr), dtype=np.int8)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(skf.split(tr, y.iloc[tr])):
        fold[va] = k
    np.savez_compressed(SPLITS, train=tr.astype(np.int32),
                        test=te.astype(np.int32), fold=fold)


def load_train():
    """Yalnızca eğitim kümesi ve ortak katlar."""
    X, y = load_xy()
    s = np.load(SPLITS)
    folds = [(np.where(s["fold"] != k)[0], np.where(s["fold"] == k)[0])
             for k in range(5)]
    return (X.iloc[s["train"]].reset_index(drop=True),
            y.iloc[s["train"]].reset_index(drop=True), folds)


def load_test():
    """Test kümesi: yalnızca final model seçildikten sonra çağrılır."""
    X, y = load_xy()
    s = np.load(SPLITS)
    return (X.iloc[s["test"]].reset_index(drop=True),
            y.iloc[s["test"]].reset_index(drop=True))


# ---------------------------------------------------------------- hazırlık
def add_features(X):
    """Satır içi türetme: başka satırdan bilgi almaz, bu yüzden sızıntı yaratmaz."""
    X = X.copy()
    X["TenurePerCall"] = X["Tenure"] / (X["Support Calls"] + 1)
    X["CallsPerMonth"] = X["Support Calls"] / X["Tenure"].clip(lower=1)
    X["MonthlySpend"] = X["Total Spend"] / X["Tenure"].clip(lower=1)
    X["SpendPerUsage"] = X["Total Spend"] / X["Usage Frequency"].clip(lower=1)
    X["DelayXCalls"] = X["Payment Delay"] * X["Support Calls"]
    X["UsageRecency"] = X["Usage Frequency"] / X["Last Interaction"].clip(lower=1)
    return X


def make_preprocessor(engineered=True):
    num = NUM_RAW + (NUM_NEW if engineered else [])
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(drop="if_binary", sparse_output=False,
                                                handle_unknown="ignore"))]), CAT),
    ], verbose_feature_names_out=False)


class SubsampleSelector(SelectorMixin, BaseEstimator):
    """Seçiciyi, o katın eğitim verisinden alınan bir alt örneklemde fit eder."""

    def __init__(self, selector, n=20000, random_state=SEED):
        self.selector, self.n, self.random_state = selector, n, random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        idx = np.arange(len(y))
        if len(y) > self.n:
            idx, _ = train_test_split(idx, train_size=self.n, stratify=y,
                                      random_state=self.random_state)
        self.selector_ = clone(self.selector).fit(X[idx], y[idx])
        self.n_features_in_ = X.shape[1]
        return self

    def _get_support_mask(self):
        return self.selector_.get_support()


def make_pipeline_(model, selector=None, engineered=True):
    steps = []
    if engineered:
        steps.append(("feat", FunctionTransformer(add_features)))
    steps.append(("prep", make_preprocessor(engineered)))
    if selector is not None:
        steps.append(("select", SubsampleSelector(selector)))
    steps.append(("model", model))
    return Pipeline(steps)


def feature_names(pipe):
    """Modele giren sütunların adları (seçim varsa yalnızca seçilenler)."""
    names = np.asarray(pipe.named_steps["prep"].get_feature_names_out())
    if "select" in pipe.named_steps:
        names = names[pipe.named_steps["select"].get_support()]
    return list(names)
