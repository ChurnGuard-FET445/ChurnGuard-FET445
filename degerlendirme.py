"""Alaa Dabbit (23040301139): değerlendirme protokolü.

Ölçütler, hiperparametre araması, 5 katlı çapraz doğrulama ve karşılaştırma tablosu.
"""
import json
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     train_test_split)

from veri_hazirlama import RESULTS, SEED, feature_names

METRICS = ["f1_macro", "roc_auc", "pr_auc", "f1_churn"]   # ilki birincil ölçüt
METRIC_TR = {"f1_macro": "F1 (makro)", "roc_auc": "ROC-AUC",
             "pr_auc": "PR-AUC", "f1_churn": "F1 (churn)"}


def scores(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    return {"f1_macro": f1_score(y, yhat, average="macro"),
            "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p),
            "f1_churn": f1_score(y, yhat)}


def tune(pipe, params, X, y, n_iter=6, n_sub=40000):
    """Yalnızca eğitim verisinin katmanlı alt örnekleminde RandomizedSearchCV."""
    if not params:
        return pipe, {}
    idx, _ = train_test_split(np.arange(len(y)), train_size=n_sub, stratify=y,
                              random_state=SEED)
    space = {f"model__{k}": v for k, v in params.items()}
    size = int(np.prod([len(v) for v in params.values()]))
    cache = tempfile.mkdtemp()      # aynı katın ön işlemesi her denemede yinelenmesin
    rs = RandomizedSearchCV(clone(pipe).set_params(memory=cache), space, n_iter=min(n_iter, size), scoring="f1_macro",
                            cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                            random_state=SEED, n_jobs=1, refit=False)
    rs.fit(X.iloc[idx], y.iloc[idx])
    shutil.rmtree(cache, ignore_errors=True)
    best = {k.replace("model__", ""): v for k, v in rs.best_params_.items()}
    return clone(pipe).set_params(**rs.best_params_), best


def cv_evaluate(pipe, X, y, folds, n_train_eval=20000):
    """Ortak 5 katta ortalama ± ss, eğitim skoru, süre ve kat dışı olasılıklar."""
    rows, tr_f1, secs, chosen = [], [], [], []
    oof = np.zeros(len(y))
    rng = np.random.default_rng(SEED)
    for tr, va in folds:
        p = clone(pipe)
        t0 = time.perf_counter()
        p.fit(X.iloc[tr], y.iloc[tr])
        secs.append(time.perf_counter() - t0)
        oof[va] = p.predict_proba(X.iloc[va])[:, 1]
        rows.append(scores(y.iloc[va], oof[va]))
        sub = rng.choice(tr, n_train_eval, replace=False)
        tr_f1.append(scores(y.iloc[sub], p.predict_proba(X.iloc[sub])[:, 1])["f1_macro"])
        chosen.append(feature_names(p))
    r = pd.DataFrame(rows)
    out = {"mean": r.mean().to_dict(), "sd": r.std(ddof=1).to_dict(),
           "train_f1_macro": float(np.mean(tr_f1)), "fit_s": float(np.mean(secs)),
           "n_features": len(chosen[0]), "features_by_fold": chosen}
    return out, oof


def save_json(name, obj):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(
        json.dumps(obj, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def load_json(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def comparison_table(results, final_key=None, test=None):
    """§6 karşılaştırma tablosu; her ölçütte en iyi değer ★ ile işaretlenir."""
    best = {m: max(r["mean"][m] for r in results) for m in METRICS}
    rows = []
    for r in results:
        row = {"Model": r["model"], "Öznitelik kümesi": f'{r["subset"]} ({r["n_features"]})'}
        for m in METRICS:
            star = " ★" if r["mean"][m] == best[m] else ""
            row[f"ÇD {METRIC_TR[m]}"] = f'{r["mean"][m]:.4f} ± {r["sd"][m]:.4f}{star}'
        row["Eğitim−ÇD farkı"] = f'{r["train_f1_macro"] - r["mean"]["f1_macro"]:+.4f}'
        row["Eğitim süresi (sn)"] = f'{r["fit_s"]:.1f}'
        is_final = final_key == (r["model"], r["subset"])
        row["Test F1 (makro)"] = f'{test["f1_macro"]:.4f}' if is_final and test else "–"
        rows.append(row)
    return pd.DataFrame(rows)
