"""Classical Feature-Engineered qEEG Tabular Baselines (RF, HGB, MLP) on VeriEEG v3 (All 9 Datasets).

Evaluates 6 supervised tasks (TUSZ, HMC, TUAB, TUEV, EEGMAT, ADFTD) + 3 zero-shot external hospitals
(CHB-MIT & Siena via TUSZ classifier; SleepEDF 2-ch via HMC classifier) + probability calibration AUROC/AURC!
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2", "baselines"))
sys.path.insert(0, os.path.join(REPO_ROOT, "route2_v3"))

from train_qeeg_ml import extract_qeeg_vector
from eval_calibration_v3 import _auroc, _aurc_continuous, _ece, _temp_scale_cv

CACHE_DIR = os.path.join(REPO_ROOT, "data", "route2_v3", "raw_cache")
OUT_DIR = os.path.join(REPO_ROOT, "outputs", "route2_v3", "baselines_qeeg_ml")


def load_feats(task: str, split: str) -> Tuple[np.ndarray, Dict] | Tuple[None, None]:
    xp = os.path.join(CACHE_DIR, f"{task}_{split}_X.npy")
    mp = os.path.join(CACHE_DIR, f"{task}_{split}_meta.json")
    if not (os.path.exists(xp) and os.path.exists(mp)):
        return None, None
    X = np.load(xp)
    meta = json.load(open(mp))
    t0 = time.time()
    F = extract_qeeg_vector(X)
    print(f"  [{task:8s}_{split:5s}] X={X.shape} -> F={F.shape} ({time.time()-t0:.1f}s)", flush=True)
    return F, meta


def make_clf(name: str, seed: int = 42):
    if name == "qeeg_rf":
        return RandomForestClassifier(n_estimators=400, max_depth=20, min_samples_leaf=2,
                                      class_weight="balanced", n_jobs=-1, random_state=seed)
    if name == "qeeg_hgb":
        return HistGradientBoostingClassifier(max_iter=350, max_depth=8, learning_rate=0.05,
                                              l2_regularization=1.0, class_weight="balanced", random_state=seed)
    if name == "qeeg_mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(256, 128), alpha=1e-3, learning_rate_init=1e-3,
            max_iter=200, early_stopping=True, random_state=seed))
    raise ValueError(name)


def _cal_stats(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> Dict:
    corr = (y_pred == y_true).astype(np.float64)
    conf = np.max(probs, axis=1).astype(np.float64)
    cal = _temp_scale_cv(corr, conf, n_folds=5)
    aurc, e_aurc, cov_pts = _aurc_continuous(corr, conf)
    return {
        "auroc": round(_auroc(corr, conf), 4),
        "ece_raw": round(_ece(corr, conf), 4),
        "ece_cal": round(_ece(corr, cal), 4),
        "aurc_pct": round(aurc * 100, 2),
        "cov_80": cov_pts["cov_80"],
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = {}
    for task in ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd"):
        data[(task, "train")] = load_feats(task, "train")
        data[(task, "test")] = load_feats(task, "test")
    for task in ("chbmit", "siena", "sleepedf"):
        data[(task, "test")] = load_feats(task, "test")

    all_res = {}
    for mname in ("qeeg_rf", "qeeg_hgb", "qeeg_mlp"):
        t0 = time.time()
        res = {"model": mname}
        all_corr, all_conf = [], []

        for task in ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd"):
            F_tr, m_tr = data[(task, "train")]
            F_te, m_te = data[(task, "test")]
            y_tr, y_te = np.array(m_tr["y"], dtype=np.int64), np.array(m_te["y"], dtype=np.int64)
            clf = make_clf(mname)
            clf.fit(F_tr, y_tr)
            probs = clf.predict_proba(F_te)
            pred = np.argmax(probs, axis=1)
            bacc = round(balanced_accuracy_score(y_te, pred) * 100.0, 2)
            cal = _cal_stats(y_te, pred, probs)
            entry = {"bAcc": bacc, "n": int(len(y_te)), "cal": cal}
            all_corr.append((pred == y_te).astype(np.float64))
            all_conf.append(np.max(probs, axis=1))

            if task == "tusz":
                st_tr = np.array(m_tr["seizure_type"], dtype=np.int64)
                st_te = np.array(m_te["seizure_type"], dtype=np.int64)
                sm = (y_tr == 1) & (st_tr >= 0)
                clf_sub = make_clf(mname)
                clf_sub.fit(F_tr[sm], st_tr[sm])
                tpm = (y_te == 1) & (pred == 1) & (st_te >= 0)
                entry["type_acc_cond"] = round(float((clf_sub.predict(F_te[tpm]) == st_te[tpm]).mean() * 100.0), 2) if tpm.sum() else 0.0
                # Zero-shot CHB-MIT & Siena
                for zt in ("chbmit", "siena"):
                    Fz, mz = data[(zt, "test")]
                    if Fz is None:
                        continue
                    yz = np.array(mz["y"], dtype=np.int64)
                    pz_prob = clf.predict_proba(Fz)
                    pz = np.argmax(pz_prob, axis=1)
                    res[zt] = {"bAcc": round(balanced_accuracy_score(yz, pz) * 100.0, 2), "n": int(len(yz)), "cal": _cal_stats(yz, pz, pz_prob)}
                    all_corr.append((pz == yz).astype(np.float64))
                    all_conf.append(np.max(pz_prob, axis=1))
            elif task == "hmc":
                entry["bAcc_4cls"] = round(float(np.mean([(pred[y_te == c] == c).mean() for c in range(4)]) * 100.0), 2)
                Fz, mz = data[("sleepedf", "test")]
                if Fz is not None:
                    yz = np.array(mz["y"], dtype=np.int64)
                    pz_prob = clf.predict_proba(Fz)
                    pz = np.argmax(pz_prob, axis=1)
                    res["sleepedf"] = {"bAcc": round(balanced_accuracy_score(yz, pz) * 100.0, 2), "n": int(len(yz)), "cal": _cal_stats(yz, pz, pz_prob)}
                    all_corr.append((pz == yz).astype(np.float64))
                    all_conf.append(np.max(pz_prob, axis=1))

            res[task] = entry

        indom = [res[t]["bAcc"] for t in ("tusz", "hmc", "tuab", "tuev", "eegmat", "adftd")]
        zshot = [res[t]["bAcc"] for t in ("chbmit", "siena", "sleepedf") if t in res]
        res["mean_indomain_6"] = round(float(np.mean(indom)), 2)
        res["mean_zeroshot_3"] = round(float(np.mean(zshot)), 2) if zshot else 0.0
        res["mean_all_9"] = round(float(np.mean(indom + zshot)), 2)
        ac, af = np.concatenate(all_corr), np.concatenate(all_conf)
        aurc, _, pts = _aurc_continuous(ac, af)
        res["cal_all"] = {"auroc": round(_auroc(ac, af), 4), "aurc_pct": round(aurc * 100, 2), "cov_80": pts["cov_80"]}
        res["elapsed_s"] = round(time.time() - t0, 1)
        all_res[mname] = res
        print(f"  DONE {mname:<10} | InDom6={res['mean_indomain_6']:5.2f} | 0Shot3={res['mean_zeroshot_3']:5.2f} | "
              f"All9={res['mean_all_9']:5.2f} | Cal-AUROC={res['cal_all']['auroc']:.4f} ({res['elapsed_s']}s)", flush=True)

    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(all_res, f, indent=2)


if __name__ == "__main__":
    main()
