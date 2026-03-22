# app.py — GridGuard Flask Backend (Fixed)
# Upload any CSV/TXT -> train -> detect properly

import warnings, random
import numpy as np
import pandas as pd
import networkx as nx
from flask import Flask, render_template, jsonify, request
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
app = Flask(__name__)

MODELS    = {"rf": None, "svm": None, "xgb": None}
FEAT_COLS = []
METRICS   = {}
NUM_COLS  = []


def spatial_features(X, k=5):
    corr = X.corr().replace([np.inf, -np.inf], np.nan).fillna(0.0).abs()
    sensors = list(X.columns)
    dist = 1 - corr.values
    np.fill_diagonal(dist, 0.0)
    G = nx.Graph()
    G.add_nodes_from(sensors)
    kk = min(k, max(len(sensors) - 1, 1))
    for i, si in enumerate(sensors):
        for j in [x for x in np.argsort(dist[i]) if x != i][:kk]:
            w = 1.0 - dist[i, j]
            if np.isfinite(w) and w > 0:
                G.add_edge(si, sensors[j], weight=float(w))
    deg = np.array([G.degree[n] for n in sensors], dtype=float)
    cl  = nx.clustering(G, weight="weight")
    clv = np.array([float(cl.get(n, 0.0)) for n in sensors], dtype=float)
    nbr = [float(corr.loc[n, list(G.neighbors(n))].mean()) if list(G.neighbors(n)) else 0.0 for n in sensors]
    s = lambda a, f: float(f(np.asarray(a, float))) if np.isfinite(np.asarray(a, float)).any() else 0.0
    return {"deg_mean": s(deg,np.mean), "deg_std": s(deg,np.std),
            "clust_mean": s(clv,np.mean), "clust_std": s(clv,np.std),
            "nbrcorr_mean": s(nbr,np.mean), "nbrcorr_std": s(nbr,np.std)}


def temporal_features(X):
    return {"t_mean":    float(X.mean(axis=0).mean()),
            "t_std":     float(X.std(axis=0).mean()),
            "t_min":     float(X.min(axis=0).mean()),
            "t_max":     float(X.max(axis=0).mean()),
            "t_fd_mean": float(X.diff().abs().mean(axis=0).fillna(0).mean())}


def extract_features(X):
    f = spatial_features(X, k=5)
    f.update(temporal_features(X))
    return f


def inject_attack(X, mode="fdi"):
    rng  = np.random.default_rng()
    Xp   = X.copy()
    cols = list(Xp.columns)
    if mode == "fdi":
        sel = rng.choice(cols, size=max(1, len(cols)//3), replace=False)
        Xp[sel] = Xp[sel].values + rng.normal(0.5, 0.2, (len(Xp), len(sel))) * 2.0
    elif mode == "laa":
        sel  = rng.choice(cols, size=max(1, len(cols)//3), replace=False)
        mask = rng.choice([0,1], size=len(Xp), p=[0.9,0.1]).astype(float)
        Xp[sel] = Xp[sel].values + (mask[:,None] * rng.normal(1.5,0.5,(len(Xp),len(sel)))) * 2.0
    elif mode == "noise":
        Xp += rng.normal(0, 0.1 * float(X.values.std()), X.shape)
    return Xp


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/metrics")
def api_metrics():
    return jsonify(METRICS)


@app.route("/api/train", methods=["POST"])
def api_train():
    global MODELS, FEAT_COLS, METRICS, NUM_COLS

    data = request.get_json()
    rows = data.get("rows", [])

    if len(rows) < 30:
        return jsonify({"error": "Need at least 30 rows"}), 400

    df = pd.DataFrame(rows)
    NUM_COLS = [c for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().sum() > 5]

    if len(NUM_COLS) < 2:
        return jsonify({"error": "Need at least 2 numeric columns"}), 400

    df = df[NUM_COLS].copy().replace([np.inf,-np.inf], np.nan)
    df.loc[:, NUM_COLS] = SimpleImputer(strategy="median").fit_transform(df[NUM_COLS])
    for c in NUM_COLS:
        df[c] = pd.Series(df[c].values).rolling(5, min_periods=1, center=True).mean().values

    WIN = 10
    STRIDE = 5
    all_windows = []
    for i in range(0, len(df) - WIN, STRIDE):
        all_windows.append((i, df.iloc[i:i+WIN][NUM_COLS].copy()))

    if len(all_windows) < 10:
        return jsonify({"error": "Not enough rows. Upload at least 100 rows."}), 400

    TOTAL     = min(max(len(all_windows)//8, 30), 200)
    TOTAL     = min(TOTAL, len(all_windows))
    random.seed(42)
    nrm_wins  = random.sample(all_windows, k=TOTAL)
    atk_seeds = random.sample(all_windows, k=TOTAL)
    atk_wins  = [(i, inject_attack(Xw, mode=random.choice(["fdi","laa","noise"]))) for i,Xw in atk_seeds]

    def build_table(windows, label):
        rows_list = []
        for _, Xw in windows:
            f = extract_features(Xw)
            f["label"] = label
            rows_list.append(f)
        return pd.DataFrame(rows_list)

    dfN = build_table(nrm_wins, 0)
    dfA = build_table(atk_wins, 1)
    dfF = pd.concat([dfN, dfA]).sample(frac=1, random_state=42).reset_index(drop=True)

    X = dfF.drop(columns=["label"]).replace([np.inf,-np.inf], np.nan)
    X = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), columns=X.columns)
    y = dfF["label"].values
    FEAT_COLS = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    MODELS["rf"]  = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    MODELS["svm"] = Pipeline([("sc", StandardScaler()), ("svc", SVC(kernel="rbf", probability=True, random_state=42))])
    MODELS["xgb"] = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, eval_metric="logloss", n_jobs=-1, random_state=42)

    METRICS = {}
    for name, clf in [("RF",MODELS["rf"]),("SVM",MODELS["svm"]),("XGB",MODELS["xgb"])]:
        clf.fit(X_train, y_train)
        p    = clf.predict_proba(X_test)[:,1]
        pred = (p>=0.5).astype(int)
        acc  = accuracy_score(y_test, pred)
        pr,rc,f1,_ = precision_recall_fscore_support(y_test, pred, average="binary", zero_division=0)
        METRICS[name] = {"acc":round(acc*100,2),"prec":round(pr*100,2),"rec":round(rc*100,2),"f1":round(f1*100,2)}

    p_rf  = MODELS["rf"].predict_proba(X_test)[:,1]
    p_svm = MODELS["svm"].predict_proba(X_test)[:,1]
    p_xgb = MODELS["xgb"].predict_proba(X_test)[:,1]
    ens   = 0.34*p_rf + 0.33*p_svm + 0.33*p_xgb
    ep    = (ens>=0.5).astype(int)
    acc   = accuracy_score(y_test, ep)
    pr,rc,f1,_ = precision_recall_fscore_support(y_test, ep, average="binary", zero_division=0)
    METRICS["Ensemble"] = {"acc":round(acc*100,2),"prec":round(pr*100,2),"rec":round(rc*100,2),"f1":round(f1*100,2)}

    print(f"\n[TRAINED] {len(dfF)} windows | {len(NUM_COLS)} sensor columns")
    for k,v in METRICS.items():
        print(f"  {k:<10} Acc={v['acc']}%  F1={v['f1']}%")

    return jsonify({"status":"trained","rows_received":len(rows),"windows":len(all_windows),
                    "train_windows":TOTAL*2,"features":FEAT_COLS,"num_cols":NUM_COLS,"metrics":METRICS})


@app.route("/api/detect", methods=["POST"])
def api_detect():
    if MODELS["rf"] is None:
        return jsonify({"error": "Models not trained. Click Step 1 first."}), 400

    data      = request.get_json()
    windows   = data.get("windows", [])
    threshold = float(data.get("threshold", 0.5))

    if not windows:
        return jsonify({"error": "No windows provided"}), 400

    output = []
    for i, win_dict in enumerate(windows):
        try:
            # win_dict = { "col1": [v1,v2,...], "col2": [v1,v2,...], ... }
            Xw   = pd.DataFrame(win_dict)
            cols = [c for c in NUM_COLS if c in Xw.columns]
            if not cols:
                continue
            Xw = Xw[cols].astype(float).fillna(0.0)
            if len(Xw) < 3:
                continue

            feat = extract_features(Xw)
            row  = pd.DataFrame([[feat.get(c, 0.0) for c in FEAT_COLS]], columns=FEAT_COLS).fillna(0.0)

            rf_p  = float(MODELS["rf"].predict_proba(row)[0,1])
            svm_p = float(MODELS["svm"].predict_proba(row)[0,1])
            xgb_p = float(MODELS["xgb"].predict_proba(row)[0,1])
            ens_p = 0.34*rf_p + 0.33*svm_p + 0.33*xgb_p
            is_atk = ens_p >= threshold

            if is_atk:
                if feat["t_std"] > abs(feat["t_mean"])*0.15 and feat["nbrcorr_mean"] < 0.44:
                    atype = "FDI"
                elif feat["t_fd_mean"] > feat["t_std"]*0.55 and feat["deg_std"] > 1.1:
                    atype = "LAA"
                else:
                    atype = "Noise"
            else:
                atype = "Normal"

            output.append({"window":i+1,"rf":round(rf_p*100,2),"svm":round(svm_p*100,2),
                           "xgb":round(xgb_p*100,2),"ensemble":round(ens_p*100,2),
                           "is_attack":bool(is_atk),"type":atype,
                           "features":{k:round(v,4) for k,v in feat.items()}})
        except Exception as e:
            print(f"Window {i} error: {e}")
            continue

    attacks = sum(1 for r in output if r["is_attack"])
    return jsonify({"total":len(output),"attacks":attacks,"normal":len(output)-attacks,
                    "threshold":threshold,"results":output})


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  GridGuard — Smart Grid Cyberattack Detection")
    print("  Open  ->  http://localhost:5000")
    print("  1. Upload CSV/TXT")
    print("  2. Click  Step 1 - Train Models")
    print("  3. Click  Step 2 - Run Detection")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)