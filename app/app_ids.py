"""Interface Web de test pour l'IDS Multi-classes (Flask).

Permet de :
1. Tester un flux réseau unitaire (avec préréglages issus de vrais flux de test)
   et comparer en direct les prédictions de Forêt aléatoire, Arbre de décision, KNN et SVM (RBF).
2. Importer un fichier CSV (format CIC-IDS2017 complet ou réduit) pour analyser
   un lot de flux réseau.
3. Consulter les performances globales issues de l'évaluation.
"""

from __future__ import annotations

import io
import os
import pickle
import socket
import threading
import warnings
import webbrowser
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from flask import Flask, jsonify, render_template, request, send_file
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent
BUNDLE_PATH = BASE_DIR / "models" / "modele_ids.joblib"
if not BUNDLE_PATH.exists():
    BUNDLE_PATH = BASE_DIR / "modele_ids.joblib"

app = Flask(__name__, template_folder="templates")

FEATURE_GROUPS = [
    (
        "IDENTIFICATION, PORT & EN-TÊTES TCP",
        [
            ("Destination Port", "Port TCP/UDP ciblé (ex: 80 HTTP, 443 HTTPS, 22 SSH, 21 FTP)"),
            ("Init_Win_bytes_forward", "Taille de fenêtre TCP initiale côté client (sens aller)"),
            ("Init_Win_bytes_backward", "Taille de fenêtre TCP initiale côté serveur (sens retour)"),
            ("min_seg_size_forward", "Taille minimale observée d'un en-tête/segment TCP aller"),
            ("Fwd Header Length.1", "Total d'octets d'en-têtes dans le sens aller"),
            ("Bwd Header Length", "Total d'octets d'en-têtes dans le sens retour"),
        ],
    ),
    (
        "VOLUMÉTRIE & PAQUETS ALLER (FORWARD)",
        [
            ("Total Length of Fwd Packets", "Volume total d'octets envoyés dans le sens aller"),
            ("Subflow Fwd Bytes", "Moyenne d'octets envoyés par sous-flux aller"),
            ("Fwd Packet Length Max", "Taille maximale d'un paquet envoyé (octets)"),
            ("Fwd Packet Length Mean", "Taille moyenne d'un paquet envoyé (octets)"),
            ("Avg Fwd Segment Size", "Taille moyenne d'un segment envoyé (octets)"),
        ],
    ),
    (
        "PAQUETS RETOUR (BACKWARD), TAILLE GLOBALE & DÉBIT",
        [
            ("Total Length of Bwd Packets", "Volume total d'octets reçus en réponse (sens retour)"),
            ("Bwd Packet Length Mean", "Taille moyenne d'un paquet reçu en réponse"),
            ("Bwd Packet Length Min", "Plus petit paquet reçu en réponse (octets)"),
            ("Bwd Packet Length Std", "Écart-type de la taille des paquets reçus"),
            ("Avg Bwd Segment Size", "Taille moyenne d'un segment reçu en réponse"),
            ("Max Packet Length", "Plus grand paquet observé dans tout le flux (octets)"),
            ("Packet Length Mean", "Taille moyenne globale des paquets du flux"),
            ("Average Packet Size", "Taille moyenne rapportée au nombre de paquets"),
            ("Flow Bytes/s", "Débit total du flux en octets par seconde"),
            ("Flow IAT Max", "Temps maximal écoulé entre deux paquets du flux (µs)"),
        ],
    ),
]


def _appliquer_smote_train(X_arr: np.ndarray, y_arr: np.ndarray, cible_min: int = 600, random_state: int = 42):
    """Sur-échantillonnage de type SMOTE sur le jeu d'entraînement uniquement."""
    rng = np.random.default_rng(random_state)
    cls_u, counts = np.unique(y_arr, return_counts=True)
    nouveaux_X, nouveaux_y = [X_arr], [y_arr]
    for cls, cnt in zip(cls_u, counts):
        if cnt < cible_min and cnt >= 2:
            X_cls = X_arr[y_arr == cls]
            k_nn = min(5, cnt - 1)
            nn = NearestNeighbors(n_neighbors=k_nn + 1).fit(X_cls)
            indices = nn.kneighbors(X_cls, return_distance=False)[:, 1:]
            a_generer = cible_min - cnt
            idx_base = rng.integers(0, cnt, size=a_generer)
            idx_voisin = indices[idx_base, rng.integers(0, k_nn, size=a_generer)]
            alpha = rng.random((a_generer, 1))
            synth = X_cls[idx_base] + alpha * (X_cls[idx_voisin] - X_cls[idx_base])
            nouveaux_X.append(synth)
            nouveaux_y.append(np.full(a_generer, cls))
    return np.vstack(nouveaux_X), np.concatenate(nouveaux_y)


def _build_all_models(bundle: dict) -> dict:
    """Charge ou reconstruit les 4 modèles du cours pour la version locale de scikit-learn."""
    cache_path = APP_DIR / f"_models_cache_{sklearn.__version__}.joblib"
    if cache_path.exists() and cache_path.stat().st_mtime >= BUNDLE_PATH.stat().st_mtime:
        try:
            return joblib.load(cache_path)
        except Exception:
            pass

    X_tr = pd.DataFrame(bundle["train_X"], columns=bundle["features"])
    y_tr = np.asarray(bundle["train_y"])

    # 1. Random Forest
    rf_model = None
    if "modele_bytes" in bundle and bundle.get("sklearn_version") == sklearn.__version__:
        try:
            rf_model = pickle.loads(bundle["modele_bytes"])
        except Exception:
            rf_model = None
    if rf_model is None:
        rf_model = Pipeline([
            ("scale", QuantileTransformer(n_quantiles=500, output_distribution="uniform", random_state=42)),
            ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)),
        ])
        rf_model.fit(X_tr, y_tr)

    # 2. Arbre de décision
    dt_model = Pipeline([
        ("scale", QuantileTransformer(n_quantiles=500, output_distribution="uniform", random_state=42)),
        ("clf", DecisionTreeClassifier(max_depth=15, class_weight="balanced", random_state=42)),
    ])
    dt_model.fit(X_tr, y_tr)

    # 3. KNN (k=5) avec QuantileTransformer et SMOTE sur le train uniquement
    knn_scaler = QuantileTransformer(n_quantiles=500, output_distribution="uniform", random_state=42)
    X_tr_sc = knn_scaler.fit_transform(X_tr)
    X_tr_knn, y_tr_knn = _appliquer_smote_train(X_tr_sc, y_tr, cible_min=600)
    knn_clf = KNeighborsClassifier(n_neighbors=5, algorithm="brute")
    knn_clf.fit(X_tr_knn, y_tr_knn)
    knn_model = Pipeline([("scale", knn_scaler), ("clf", knn_clf)])

    # 4. SVM (RBF, C=3.0) avec QuantileTransformer et probabilités activées
    svm_model = Pipeline([
        ("scale", QuantileTransformer(n_quantiles=500, output_distribution="uniform", random_state=42)),
        ("clf", SVC(kernel="rbf", C=3.0, class_weight="balanced", max_iter=4000, cache_size=1000, probability=True, random_state=42)),
    ])
    svm_model.fit(X_tr, y_tr)

    models = {
        "Random Forest": rf_model,
        "Arbre de décision": dt_model,
        "KNN (k=5)": knn_model,
        "SVM (RBF)": svm_model,
    }
    try:
        joblib.dump(models, cache_path, compress=3)
    except Exception:
        pass
    return models


def load_artifacts() -> dict:
    """Charge le bundle principal (modele_ids.joblib) et prépare les 4 modèles."""
    bundle = joblib.load(BUNDLE_PATH)
    models = _build_all_models(bundle)
    exemples_df = pd.DataFrame(bundle.get("exemples_demo", []))

    return {
        "selected_features": bundle["features"],
        "feature_medians": bundle["medianes"],
        "class_names": bundle["classes"],
        "models": models,
        "benchmark_test": bundle.get("benchmark_test", []),
        "best_model": bundle.get("nom_modele", "Foret Aleatoire"),
        "sample_df": exemples_df,
    }


ARTIFACTS = None


def get_artifacts() -> dict:
    global ARTIFACTS
    if ARTIFACTS is None:
        ARTIFACTS = load_artifacts()
    return ARTIFACTS


@app.route("/")
def index():
    art = get_artifacts()
    presets = {}
    sample_df = art["sample_df"]
    if not sample_df.empty and "RealLabel" in sample_df.columns:
        for fam in art["class_names"]:
            sub = sample_df[sample_df["RealLabel"] == fam]
            if not sub.empty:
                row = sub.iloc[0][art["selected_features"]].to_dict()
                presets[fam] = {k: round(float(v), 4) for k, v in row.items()}

    selected_set = set(art["selected_features"])
    grouped_features = []
    assigned = set()
    for group_title, items in FEATURE_GROUPS:
        group_items = [
            {"name": fname, "desc": desc}
            for fname, desc in items
            if fname in selected_set
        ]
        if group_items:
            grouped_features.append({"title": group_title, "fields": group_items})
            assigned.update(it["name"] for it in group_items)

    remaining = [
        {"name": f, "desc": "Variable réseau sélectionnée"}
        for f in art["selected_features"]
        if f not in assigned
    ]
    if remaining:
        grouped_features.append({"title": "AUTRES VARIABLES", "fields": remaining})

    return render_template(
        "index.html",
        features=art["selected_features"],
        grouped_features=grouped_features,
        medians={k: round(float(v), 4) for k, v in art["feature_medians"].items()},
        presets=presets,
        model_names=list(art["models"].keys()),
        class_names=art["class_names"],
        benchmark=art["benchmark_test"],
        best_model=art["best_model"],
    )


@app.route("/demo_csv")
def demo_csv():
    art = get_artifacts()
    buf = io.BytesIO(art["sample_df"].to_csv(index=False).encode("utf-8"))
    return send_file(buf, mimetype="text/csv", as_attachment=True, download_name="sample_test_flows.csv")


@app.route("/api/predict_one", methods=["POST"])
def predict_one():
    art = get_artifacts()
    payload = request.get_json(force=True)
    values = payload.get("features", {})

    row = []
    for f in art["selected_features"]:
        val = values.get(f, art["feature_medians"].get(f, 0.0))
        try:
            num = float(val)
            if not np.isfinite(num):
                num = float(art["feature_medians"].get(f, 0.0))
        except (TypeError, ValueError):
            num = float(art["feature_medians"].get(f, 0.0))
        row.append(num)
    X_df = pd.DataFrame([row], columns=art["selected_features"])

    predictions = {}
    for name, clf in art["models"].items():
        raw_pred = clf.predict(X_df)[0]
        pred_label = art["class_names"][int(raw_pred)] if isinstance(raw_pred, (int, np.integer)) else str(raw_pred)
        confidence = None
        probs_dict = {}
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_df)[0]
            confidence = round(float(np.max(probs)) * 100, 2)
            probs_dict = {
                art["class_names"][i]: round(float(p) * 100, 2) for i, p in enumerate(probs)
            }
        predictions[name] = {
            "label": pred_label,
            "is_attack": pred_label != "BENIGN",
            "confidence": confidence,
            "probabilities": probs_dict,
        }

    return jsonify({"predictions": predictions})


@app.route("/api/predict_csv", methods=["POST"])
def predict_csv():
    art = get_artifacts()
    if "file" not in request.files:
        return jsonify({"error": "Aucun fichier reçu."}), 400

    model_name = request.form.get("model_name", "Random Forest")
    clf = art["models"].get(model_name)
    if clf is None:
        return jsonify({"error": f"Modèle inconnu : {model_name}"}), 400

    file = request.files["file"]
    try:
        df = pd.read_csv(file, nrows=5000, low_memory=False)
    except Exception as exc:
        return jsonify({"error": f"Impossible de lire le fichier CSV : {exc}"}), 400
    df.columns = df.columns.str.strip()

    missing = [f for f in art["selected_features"] if f not in df.columns]
    if missing:
        return jsonify(
            {
                "error": f"Colonnes manquantes dans le CSV : {missing[:5]}... "
                "(Le CSV doit contenir les variables CIC-IDS2017)."
            }
        ), 400

    X = df[art["selected_features"]].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(art["feature_medians"])
    if X.empty:
        return jsonify({"error": "Le fichier CSV ne contient aucune ligne à analyser."}), 400

    y_pred = clf.predict(X)
    pred_labels = [
        art["class_names"][int(v)] if isinstance(v, (int, np.integer)) else str(v)
        for v in y_pred
    ]

    counts = pd.Series(pred_labels).value_counts().to_dict()
    preview_rows = []
    actual_col = "RealLabel" if "RealLabel" in df.columns else ("Label" if "Label" in df.columns else None)

    for idx in range(min(30, len(pred_labels))):
        item = {
            "row": idx + 1,
            "prediction": pred_labels[idx],
            "is_attack": pred_labels[idx] != "BENIGN",
            "dest_port": str(df.iloc[idx].get("Destination Port", "-")),
            "flow_duration": str(df.iloc[idx].get("Flow Duration", "-")),
        }
        if actual_col:
            item["actual"] = str(df.iloc[idx][actual_col])
        preview_rows.append(item)

    return jsonify(
        {
            "model_used": model_name,
            "total_flows": len(pred_labels),
            "distribution": counts,
            "preview": preview_rows,
        }
    )


def _find_free_port(preferred: int = 5000) -> int:
    for port in [preferred] + list(range(5050, 5100)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return 0


if __name__ == "__main__":
    print("Chargement des modèles en cours...")
    get_artifacts()
    port = _find_free_port(5000)
    url = f"http://127.0.0.1:{port}"
    print(f"Interface de test IDS disponible sur : {url}")
    if os.environ.get("IDS_NO_BROWSER") != "1":
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False)
