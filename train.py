
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")                     
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split

from knn_scratch import KNNClassifier

warnings.filterwarnings("ignore")

# ============================== CONFIG ==============================
DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "load_dataset_with_timestamp.xlsx"
TARGET = "circuit"                                   # class column: RC, RL, LC, L, C, R, RLC
# identifiers / metadata -> not real electrical features (edit if you disagree)
DROP_COLS = ["sample_id", "behaviour", "timestamp", "hour_of_day"]
TEST_SIZE = 0.2
SEED = 42
K_GRID = [1, 3, 5, 7, 9, 11, 15, 21]
WEIGHTS_GRID = ["uniform", "distance"]
SCALE_GRID = [True, False]                           # z-score scaling on/off (let CV decide)
CV_FOLDS = 5
SHAP_BACKGROUND = 100                                # reference samples for SHAP masking
SHAP_N_EXPLAIN = 150                                 # test samples to explain
SHAP_MAX_EVALS = 500                                 # model evaluations per explained sample
OUT = Path("outputs")
# ====================================================================

for sub in ("model", "metrics", "plots", "shap"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(OUT / "plots" / name, dpi=150, bbox_inches="tight")
    plt.close()


# ------------------------------------------------------------------ data
def load_data():
    df = pd.read_excel(DATA_PATH)
    if TARGET not in df.columns:
        sys.exit(f"Target column '{TARGET}' not found. Columns: {list(df.columns)}")
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    y = df[TARGET].astype(str).str.strip().to_numpy().astype(str)

    feats = df.drop(columns=[c for c in DROP_COLS + [TARGET] if c in df.columns])
    feats = feats.select_dtypes(include="number")            # keep numeric columns only
    feats = feats.loc[:, feats.nunique(dropna=True) > 1]     # drop constant columns
    print(f"Samples: {len(df)} | Features used: {feats.shape[1]}")
    print("Class counts:", dict(pd.Series(y).value_counts()))
    return df, feats.to_numpy(dtype=float), y, list(feats.columns)


# ---------------------------------------------------------------- tuning
def tune(X, y):
    n_splits = max(2, min(CV_FOLDS, int(pd.Series(y).value_counts().min())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rows = []
    for sc in SCALE_GRID:
        for w in WEIGHTS_GRID:
            for k in K_GRID:
                scores = []
                for tr, va in skf.split(X, y):
                    m = KNNClassifier(k=k, weights=w, standardize=sc).fit(X[tr], y[tr])
                    scores.append(f1_score(y[va], m.predict(X[va]), average="macro"))
                rows.append({"standardize": sc, "weights": w, "k": k,
                             "cv_f1_macro_mean": np.mean(scores), "cv_f1_macro_std": np.std(scores)})
                print(f"  scale={sc!s:<5} weights={w:<8} k={k:<3} "
                      f"CV macro-F1 = {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "metrics" / "cv_results.csv", index=False)
    best = res.loc[res["cv_f1_macro_mean"].idxmax()]

    plt.figure(figsize=(7, 4.5))
    for sc in SCALE_GRID:
        for w in WEIGHTS_GRID:
            r = res[(res["standardize"] == sc) & (res["weights"] == w)]
            plt.errorbar(r["k"], r["cv_f1_macro_mean"], yerr=r["cv_f1_macro_std"], marker="o",
                         capsize=3, label=f"{w}, {'scaled' if sc else 'unscaled'}")
    plt.xlabel("k"); plt.ylabel("CV macro-F1"); plt.title("Hyperparameter search (stratified CV)")
    plt.legend(fontsize=8); plt.grid(alpha=.3)
    save_fig("cv_k_selection.png")
    return int(best["k"]), best["weights"], bool(best["standardize"])


# ------------------------------------------------------------ evaluation
def evaluate(y_true, y_pred, proba, classes):
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    try:
        m["roc_auc_ovr_macro"] = roc_auc_score(y_true, proba, multi_class="ovr",
                                               average="macro", labels=classes)
    except ValueError as e:
        print("ROC-AUC skipped:", e)
    return {k: float(v) for k, v in m.items()}


def make_eval_plots(y_true, y_pred, proba, classes, report, feats_df):
    # confusion matrices (counts + row-normalised)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mat, title, fmt in [(axes[0], cm, "Confusion matrix (counts)", "d"),
                                (axes[1], cmn, "Confusion matrix (row-normalised)", ".2f")]:
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
        ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                        color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    save_fig("confusion_matrix.png")
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(OUT / "metrics" / "confusion_matrix.csv")

    # one-vs-rest ROC curves
    plt.figure(figsize=(6, 5))
    for i, c in enumerate(classes):
        is_c = (y_true == c).astype(int)
        if is_c.sum() == 0 or is_c.sum() == len(is_c):
            continue
        fpr, tpr, _ = roc_curve(is_c, proba[:, i])
        plt.plot(fpr, tpr, label=f"{c} (AUC={roc_auc_score(is_c, proba[:, i]):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves (one-vs-rest)"); plt.legend(fontsize=8); plt.grid(alpha=.3)
    save_fig("roc_curves.png")

    # per-class precision / recall / F1
    r = pd.DataFrame(report).T.loc[list(classes), ["precision", "recall", "f1-score"]]
    r.plot(kind="bar", figsize=(8, 4)); plt.ylim(0, 1.05); plt.xticks(rotation=0)
    plt.title("Per-class metrics (test set)"); plt.grid(alpha=.3, axis="y")
    save_fig("per_class_metrics.png")

    # feature correlation (explains why SHAP credit gets shared between related features)
    corr = feats_df.corr()
    plt.figure(figsize=(9, 8))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
    plt.xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    plt.yticks(range(len(corr)), corr.columns, fontsize=7)
    plt.title("Feature correlation")
    save_fig("feature_correlation.png")


# ------------------------------------------------------------------ SHAP
def run_shap(model, X_train, X_test, feature_names, classes):
    try:
        import shap
    except ImportError:
        print("shap not installed -> skipping SHAP (pip install shap)")
        return
    print("Running SHAP (permutation explainer) ...")
    rng = np.random.default_rng(SEED)
    bg = X_train[rng.choice(len(X_train), min(SHAP_BACKGROUND, len(X_train)), replace=False)]
    sel = rng.choice(len(X_test), min(SHAP_N_EXPLAIN, len(X_test)), replace=False)
    X_exp = X_test[sel]

    # model takes RAW features (scaling is inside), so SHAP plots stay in real units
    masker = shap.maskers.Independent(bg, max_samples=len(bg))
    explainer = shap.Explainer(model.predict_proba, masker, algorithm="permutation",
                               feature_names=feature_names, output_names=list(classes),
                               seed=SEED)
    max_evals = max(SHAP_MAX_EVALS, 2 * len(feature_names) + 1)
    values = np.asarray(explainer(X_exp, max_evals=max_evals, silent=True).values)
    if values.shape[0] == len(classes) and values.shape[-1] != len(classes):   # old list format
        values = np.transpose(values, (1, 2, 0))
    # values: (n_samples, n_features, n_classes)

    # --- tables
    glob = np.abs(values).mean(axis=(0, 2))
    per_class = np.abs(values).mean(axis=0)                       # (features, classes)
    order = np.argsort(glob)[::-1]
    pd.DataFrame({"feature": np.array(feature_names)[order], "mean_abs_shap": glob[order]}) \
        .to_csv(OUT / "shap" / "shap_importance_global.csv", index=False)
    pd.DataFrame(per_class, index=feature_names, columns=classes).loc[np.array(feature_names)[order]] \
        .to_csv(OUT / "shap" / "shap_importance_per_class.csv")
    np.savez_compressed(OUT / "shap" / "shap_values.npz", values=values, X_explained=X_exp,
                        feature_names=np.array(feature_names), classes=np.array(classes))

    # --- global bar
    top = order[:20][::-1]
    plt.figure(figsize=(7, 6))
    plt.barh(np.array(feature_names)[top], glob[top], color="steelblue")
    plt.xlabel("mean |SHAP|  (avg over samples and classes)")
    plt.title("Global feature importance")
    save_fig("shap_global_importance.png")

    # --- per-class heatmap
    top = order[:20]
    plt.figure(figsize=(8, 7))
    plt.imshow(per_class[top], aspect="auto", cmap="viridis"); plt.colorbar(label="mean |SHAP|")
    plt.yticks(range(len(top)), np.array(feature_names)[top])
    plt.xticks(range(len(classes)), classes)
    plt.title("Feature importance per class")
    save_fig("shap_per_class_heatmap.png")

    # --- beeswarm per class
    for c, name in enumerate(classes):
        shap.summary_plot(values[:, :, c], X_exp, feature_names=feature_names,
                          max_display=15, show=False)
        plt.title(f"SHAP summary - class {name}")
        save_fig(f"shap_summary_{name}.png")
    print("SHAP done.")


# ------------------------------------------------------------------ main
def main():
    df, X, y, feature_names = load_data()
    classes = np.unique(y)
    print("start")

    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=TEST_SIZE,
                                      stratify=y, random_state=SEED)
    X_tr, X_te, y_tr, y_te = X[idx_tr], X[idx_te], y[idx_tr], y[idx_te]

    # class distribution plot
    pd.DataFrame({"train": pd.Series(y_tr).value_counts(), "test": pd.Series(y_te).value_counts()}) \
        .reindex(classes).plot(kind="bar", figsize=(6, 4)); plt.xticks(rotation=0)
    plt.title("Class distribution"); save_fig("class_distribution.png")

    # baseline = your original setup (no scaling, k=3, majority vote) for comparison
    base = KNNClassifier(k=3, weights="uniform", standardize=False).fit(X_tr, y_tr)
    base_pred = base.predict(X_te)

    print("Tuning k / weighting with stratified CV ...")
    best_k, best_w, best_sc = tune(X_tr, y_tr)
    print(f"Best: k={best_k}, weights={best_w}, standardize={best_sc}")

    t0 = time.time(); model = KNNClassifier(k=best_k, weights=best_w, standardize=best_sc).fit(X_tr, y_tr)
    fit_time = time.time() - t0
    t0 = time.time(); proba = model.predict_proba(X_te)
    pred_time = time.time() - t0
    y_pred = model.classes_[proba.argmax(axis=1)]

    metrics = evaluate(y_te, y_pred, proba, list(model.classes_))
    metrics.update({
        "best_k": best_k, "best_weights": best_w,
        "best_standardize": best_sc, "n_train": len(y_tr), "n_test": len(y_te),
        "n_features": len(feature_names), "fit_time_s": fit_time,
        "predict_time_s": pred_time, "predict_ms_per_1000": 1000 * pred_time / len(y_te) * 1000,
        "baseline_unscaled_k3_accuracy": float(accuracy_score(y_te, base_pred)),
        "baseline_unscaled_k3_f1_macro": float(f1_score(y_te, base_pred, average="macro")),
    })
    with open(OUT / "metrics" / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

    report = classification_report(y_te, y_pred, labels=list(classes), output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(OUT / "metrics" / "classification_report.csv")
    print(classification_report(y_te, y_pred, labels=list(classes), zero_division=0))

    pred_df = pd.DataFrame(proba, columns=[f"p_{c}" for c in model.classes_])
    pred_df.insert(0, "true", y_te); pred_df.insert(1, "pred", y_pred)
    pred_df.insert(2, "correct", y_te == y_pred)
    if "sample_id" in df.columns:
        pred_df.insert(0, "sample_id", df.loc[idx_te, "sample_id"].to_numpy())
    pred_df.to_csv(OUT / "metrics" / "test_predictions.csv", index=False)

    make_eval_plots(y_te, y_pred, proba, list(model.classes_), report,
                    pd.DataFrame(X, columns=feature_names))

    # dump model (+ metadata so it can be reused without this script)
    joblib.dump(model, OUT / "model" / "knn_model.joblib")
    with open(OUT / "model" / "model_meta.json", "w") as f:
        json.dump({"feature_names": feature_names, "classes": list(model.classes_),
                   "k": best_k, "weights": best_w, "standardize": best_sc,
                   "target": TARGET}, f, indent=2)
    print("Model saved ->", OUT / "model" / "knn_model.joblib")

    run_shap(model, X_tr, X_te, feature_names, list(model.classes_))
    print("\nAll outputs in:", OUT.resolve())


if __name__ == "__main__":
    main()