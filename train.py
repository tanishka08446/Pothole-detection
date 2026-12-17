import os
import time
import cv2
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import extract_pothole_features

BASE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE, "dataset")
MODEL_OUT = os.path.join(BASE, "pothole_model.pkl")
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _extract_worker(task):
    fpath, label, augment_flip = task
    try:
        raw = np.fromfile(fpath, dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size > 0 else None
    except Exception:
        img = cv2.imread(fpath)
    if img is None:
        return []
    items = []
    tab, full = extract_pothole_features(img)
    items.append((tab, full, label))
    if augment_flip:
        img_flip = cv2.flip(img, 1)
        tab_f, full_f = extract_pothole_features(img_flip)
        items.append((tab_f, full_f, label))
    return items


def load_split(split: str, augment_flip: bool = False):
    split_dir = os.path.join(DATASET, split)
    if not os.path.isdir(split_dir):
        return np.empty((0,)), np.empty((0,)), np.empty((0,), dtype=np.int32)

    tasks = []
    for dname in sorted(os.listdir(split_dir)):
        folder = os.path.join(split_dir, dname)
        if not os.path.isdir(folder):
            continue
        cls_low = dname.lower()
        if cls_low not in ("pothole", "normal"):
            continue
        label = 1 if cls_low == "pothole" else 0
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(EXTS):
                tasks.append((os.path.join(folder, fname), label, augment_flip))

    if not tasks:
        return np.empty((0,)), np.empty((0,)), np.empty((0,), dtype=np.int32)

    n_workers = min(12, max(1, (os.cpu_count() or 4) - 2))
    results = joblib.Parallel(n_jobs=n_workers, prefer="processes")(
        joblib.delayed(_extract_worker)(t) for t in tasks
    )

    tabs, fulls, labels = [], [], []
    for group in results:
        for tab, full, lbl in group:
            tabs.append(tab)
            fulls.append(full)
            labels.append(lbl)

    return (
        np.array(tabs, dtype=np.float32),
        np.array(fulls, dtype=np.float32),
        np.array(labels, dtype=np.int32),
    )


def predict_ensemble_proba(bundle: dict, X_tab: np.ndarray, X_full: np.ndarray) -> np.ndarray:
    weights = bundle["weights"]
    models = bundle["models"]
    prob = (
        weights["hgb"] * models["hgb"].predict_proba(X_tab)[:, 1]
        + weights["svm"] * models["svm"].predict_proba(X_full)[:, 1]
        + weights["mlp"] * models["mlp"].predict_proba(X_full)[:, 1]
        + weights["et"] * models["et"].predict_proba(X_tab)[:, 1]
    )
    return prob


def main():
    t0 = time.perf_counter()
    print("Extracting multi-scale CV features for training set (with horizontal flip augmentation)...")
    Xtr_tab, Xtr_full, y_train = load_split("train", augment_flip=True)
    print(
        f"Training samples: {len(y_train)} | pothole: {int(y_train.sum())} | "
        f"normal: {int((y_train == 0).sum())} ({time.perf_counter() - t0:.1f}s)"
    )
    if len(set(y_train)) < 2:
        raise SystemExit("Need images of BOTH classes in dataset/train")

    print("\n[1/4] Training Calibrated RBF-SVM on full features (HOG + Texture + Morphology)...")
    svm_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=420, whiten=True, random_state=42)),
            (
                "svm",
                CalibratedClassifierCV(
                    SVC(C=4.0, kernel="rbf", gamma="scale", random_state=42),
                    cv=3,
                ),
            ),
        ]
    )
    svm_pipe.fit(Xtr_full, y_train)

    print("[2/4] Training HistGradientBoosting on engineered morphology/texture/color features...")
    hgb = HistGradientBoostingClassifier(
        max_iter=450,
        learning_rate=0.045,
        max_leaf_nodes=63,
        min_samples_leaf=20,
        l2_regularization=1.5,
        random_state=42,
    )
    hgb.fit(Xtr_tab, y_train)

    print("[3/4] Training MLP Neural Network on PCA-whitened full features...")
    mlp_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=320, whiten=True, random_state=42)),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(256, 128),
                    alpha=1.2,
                    early_stopping=True,
                    max_iter=120,
                    random_state=42,
                ),
            ),
        ]
    )
    mlp_pipe.fit(Xtr_full, y_train)

    print("[4/4] Training Regularized ExtraTrees Classifier...")
    et = ExtraTreesClassifier(
        n_estimators=160,
        max_features="sqrt",
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )
    et.fit(Xtr_tab, y_train)

    bundle = {
        "model_type": "multiscale_cv_ensemble_v2",
        "threshold": 0.5,
        "weights": {
            "hgb": 0.40,
            "svm": 0.35,
            "mlp": 0.15,
            "et": 0.10,
        },
        "models": {
            "hgb": hgb,
            "svm": svm_pipe,
            "mlp": mlp_pipe,
            "et": et,
        },
    }

    joblib.dump(bundle, MODEL_OUT, compress=3)
    size_mb = os.path.getsize(MODEL_OUT) / (1024 * 1024)
    print(f"\nSaved ensemble model to {MODEL_OUT} ({size_mb:.2f} MB)")

    tr_prob = predict_ensemble_proba(bundle, Xtr_tab, Xtr_full)
    tr_pred = (tr_prob >= bundle["threshold"]).astype(int)
    print(f"Training accuracy: {accuracy_score(y_train, tr_pred):.4f}")

    for split in ("validation", "test"):
        X_tab, X_full, y = load_split(split, augment_flip=False)
        if len(y) == 0:
            print(f"\n[{split}] folder is empty - skipped")
            continue
        probs = predict_ensemble_proba(bundle, X_tab, X_full)
        preds = (probs >= bundle["threshold"]).astype(int)
        print(
            f"\n[{split}] accuracy: {accuracy_score(y, preds):.4f} | "
            f"ROC-AUC: {roc_auc_score(y, probs):.4f}"
        )
        print(confusion_matrix(y, preds, labels=[0, 1]))
        print(
            classification_report(
                y,
                preds,
                labels=[0, 1],
                target_names=["Normal", "Pothole"],
                zero_division=0,
            )
        )


if __name__ == "__main__":
    main()
