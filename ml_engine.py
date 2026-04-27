"""
ml_engine.py
ML models + Natural Language Query Engine for System Health Monitor.
"""
import numpy as np
import pandas as pd
import json, os, pickle, re
from datetime import datetime

from sklearn.ensemble import IsolationForest, RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
DATA_DIR   = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR,   exist_ok=True)

FEATURE_COLS = [
    "cpu_percent", "cpu_freq_mhz", "load_avg_1m", "load_avg_5m",
    "mem_percent", "swap_percent", "disk_percent",
    "active_connections", "total_processes",
]

# ─────────────────────────────────────────────
# 1.  Training Data
# ─────────────────────────────────────────────
def generate_training_data(n_samples=2000):
    np.random.seed(42)
    rows = []
    for _ in range(n_samples):
        scenario = np.random.choice(["healthy","warning","critical"], p=[0.6,0.25,0.15])
        if scenario == "healthy":
            row = dict(
                cpu_percent       = np.clip(np.random.normal(30,10),0,100),
                cpu_freq_mhz      = np.random.uniform(1800,3200),
                load_avg_1m       = np.random.uniform(0.1,1.5),
                load_avg_5m       = np.random.uniform(0.1,1.2),
                mem_percent       = np.clip(np.random.normal(40,10),0,100),
                swap_percent      = np.random.uniform(0,20),
                disk_percent      = np.clip(np.random.normal(35,10),0,100),
                active_connections= np.random.randint(5,60),
                total_processes   = np.random.randint(80,200),
                health_label      = "healthy")
        elif scenario == "warning":
            row = dict(
                cpu_percent       = np.clip(np.random.normal(70,10),0,100),
                cpu_freq_mhz      = np.random.uniform(1200,2000),
                load_avg_1m       = np.random.uniform(2.0,5.0),
                load_avg_5m       = np.random.uniform(1.5,4.0),
                mem_percent       = np.clip(np.random.normal(75,8),0,100),
                swap_percent      = np.random.uniform(20,60),
                disk_percent      = np.clip(np.random.normal(70,8),0,100),
                active_connections= np.random.randint(60,200),
                total_processes   = np.random.randint(200,400),
                health_label      = "warning")
        else:
            row = dict(
                cpu_percent       = np.clip(np.random.normal(90,5),0,100),
                cpu_freq_mhz      = np.random.uniform(800,1400),
                load_avg_1m       = np.random.uniform(5.0,20.0),
                load_avg_5m       = np.random.uniform(4.0,15.0),
                mem_percent       = np.clip(np.random.normal(90,5),0,100),
                swap_percent      = np.random.uniform(60,100),
                disk_percent      = np.clip(np.random.normal(88,5),0,100),
                active_connections= np.random.randint(200,500),
                total_processes   = np.random.randint(400,700),
                health_label      = "critical")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA_DIR,"training_data.csv"), index=False)
    return df

# ─────────────────────────────────────────────
# 2.  Train
# ─────────────────────────────────────────────
def train_models():
    df = generate_training_data()
    le = LabelEncoder()
    df["label_enc"] = le.fit_transform(df["health_label"])
    X = df[FEATURE_COLS].values
    y = df["label_enc"].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(Xs, y, test_size=0.2, random_state=42)
    rf  = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
    gb  = GradientBoostingClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
    iso = IsolationForest(contamination=0.15, random_state=42).fit(Xs)
    km  = KMeans(n_clusters=3, random_state=42, n_init=10).fit(Xs)
    pca = PCA(n_components=2).fit(Xs)
    results = dict(
        rf_accuracy  = round(accuracy_score(y_test, rf.predict(X_test))*100, 2),
        gb_accuracy  = round(accuracy_score(y_test, gb.predict(X_test))*100, 2),
        trained_at   = datetime.now().isoformat(),
        n_samples    = len(df),
        label_classes= list(le.classes_),
        feature_cols = FEATURE_COLS,
    )
    for name, obj in [("rf",rf),("gb",gb),("iso",iso),("km",km),("pca",pca),
                       ("scaler",scaler),("le",le)]:
        pickle.dump(obj, open(os.path.join(MODELS_DIR,f"{name}.pkl"),"wb"))
    json.dump(results, open(os.path.join(MODELS_DIR,"results.json"),"w"), indent=2)
    print(f"[ML] RF={results['rf_accuracy']}%  GB={results['gb_accuracy']}%")
    return results

# ─────────────────────────────────────────────
# 3.  Load (cached)
# ─────────────────────────────────────────────
_cache = {}
def load_models():
    global _cache
    if _cache: return _cache
    try:
        for k in ["rf","gb","iso","km","pca","scaler","le"]:
            _cache[k] = pickle.load(open(os.path.join(MODELS_DIR,f"{k}.pkl"),"rb"))
        _cache["results"] = json.load(open(os.path.join(MODELS_DIR,"results.json")))
    except FileNotFoundError:
        train_models(); return load_models()
    return _cache

# ─────────────────────────────────────────────
# 4.  Predict health
# ─────────────────────────────────────────────
def predict_health(metrics: dict) -> dict:
    m = load_models()
    row = np.array([float(metrics.get(c,0)) for c in FEATURE_COLS]).reshape(1,-1)
    Xs  = m["scaler"].transform(row)

    rf_pred  = m["le"].inverse_transform(m["rf"].predict(Xs))[0]
    gb_pred  = m["le"].inverse_transform(m["gb"].predict(Xs))[0]
    rf_proba = m["rf"].predict_proba(Xs)[0]
    gb_proba = m["gb"].predict_proba(Xs)[0]
    iso_raw  = float(m["iso"].score_samples(Xs)[0])
    is_anom  = int(m["iso"].predict(Xs)[0]) == -1
    cluster  = int(m["km"].predict(Xs)[0])
    classes  = list(m["le"].classes_)

    cpu  = metrics.get("cpu_percent",  0)
    mem  = metrics.get("mem_percent",  0)
    disk = metrics.get("disk_percent", 0)
    swap = metrics.get("swap_percent", 0)

    health_score = round(
        max(0,100-cpu)*0.35 + max(0,100-mem)*0.30 +
        max(0,100-disk)*0.20 + max(0,100-swap)*0.15, 1)

    final = rf_pred if rf_pred == gb_pred else (
        "critical" if health_score<30 else "warning" if health_score<65 else "healthy")

    recs = []
    if cpu  > 80: recs.append("⚠️ High CPU — check top processes and consider load balancing.")
    if mem  > 80: recs.append("⚠️ Memory critical — free RAM or add more memory.")
    if swap > 50: recs.append("⚠️ High swap — investigate memory leaks.")
    if disk > 80: recs.append("⚠️ Disk high — clean logs and temp files.")
    if metrics.get("active_connections",0) > 300:
        recs.append("⚠️ High connections — check for connection leaks or DDoS.")
    if is_anom: recs.append("🚨 ML anomaly detected — behavior deviates from baseline.")
    if not recs: recs.append("✅ System operating within normal parameters.")

    return dict(
        health_label   = final,
        health_score   = health_score,
        rf_prediction  = rf_pred,
        gb_prediction  = gb_pred,
        rf_confidence  = {c: round(float(p)*100,1) for c,p in zip(classes,rf_proba)},
        gb_confidence  = {c: round(float(p)*100,1) for c,p in zip(classes,gb_proba)},
        is_anomaly     = is_anom,
        anomaly_score  = round(iso_raw,4),
        cluster        = cluster,
        recommendations= recs,
        model_accuracy = dict(random_forest=m["results"]["rf_accuracy"],
                              gradient_boosting=m["results"]["gb_accuracy"]),
    )

# ─────────────────────────────────────────────
# 5.  NLP Query Engine
# ─────────────────────────────────────────────
def answer_query(question: str, metrics: dict, prediction: dict) -> str:
    q = question.lower().strip()

    def pct_label(v):
        if v < 40: return "low ✅"
        if v < 70: return "moderate 🟡"
        if v < 85: return "high ⚠️"
        return "critical 🔴"

    # ── CPU ──
    if any(w in q for w in ["cpu","processor","processing"]):
        v = metrics.get("cpu_percent",0)
        freq = metrics.get("cpu_freq_mhz",0)
        la = metrics.get("load_avg_1m",0)
        if any(w in q for w in ["high","heavy","overload","busy","spike"]):
            if v > 80:
                return (f"🔴 Yes, CPU is currently HIGH at {v:.1f}%. Load average is {la}. "
                        f"This is causing performance degradation. Top processes are consuming most resources. "
                        f"Consider killing heavy processes or distributing the workload.")
            return (f"✅ No, CPU is normal at {v:.1f}%. Load average: {la}. System is not overloaded.")
        if any(w in q for w in ["normal","ok","fine","good","healthy"]):
            if v < 60:
                return f"✅ Yes, CPU is healthy at {v:.1f}%. Load avg: {la}. No action needed."
            return f"⚠️ CPU is at {v:.1f}% which is above the comfortable threshold. Monitor it."
        return (f"📊 CPU Usage: {v:.1f}% ({pct_label(v)})\n"
                f"   Frequency: {freq} MHz\n"
                f"   Load Average (1m): {la}\n"
                f"   Status: {'Needs attention' if v>70 else 'Normal'}")

    # ── Memory / RAM ──
    if any(w in q for w in ["memory","ram","mem","swap"]):
        mem  = metrics.get("mem_percent",0)
        swap = metrics.get("swap_percent",0)
        used = metrics.get("mem_used_gb",0)
        tot  = metrics.get("mem_total_gb",0)
        if any(w in q for w in ["high","full","leak","pressure","overload"]):
            if mem > 80:
                return (f"🔴 Yes, Memory is HIGH at {mem:.1f}% ({used:.1f}/{tot:.1f} GB used). "
                        f"Swap usage: {swap:.1f}%. "
                        f"Consider closing unused applications or increasing RAM.")
            return f"✅ Memory is normal at {mem:.1f}% ({used:.1f}/{tot:.1f} GB). Swap: {swap:.1f}%."
        if "swap" in q:
            lbl = "high ⚠️" if swap>50 else "normal ✅"
            return (f"💾 Swap Usage: {swap:.1f}% — {lbl}\n"
                    f"   High swap indicates RAM pressure. RAM used: {mem:.1f}%.")
        return (f"💾 Memory Status:\n"
                f"   RAM: {mem:.1f}% ({used:.1f} GB / {tot:.1f} GB) — {pct_label(mem)}\n"
                f"   Swap: {swap:.1f}% — {pct_label(swap)}\n"
                f"   Recommendation: {'Free memory immediately.' if mem>85 else 'OK' if mem<60 else 'Monitor closely.'}")

    # ── Disk ──
    if any(w in q for w in ["disk","storage","drive","space","read","write"]):
        dp   = metrics.get("disk_percent",0)
        used = metrics.get("disk_used_gb",0)
        tot  = metrics.get("disk_total_gb",0)
        r    = metrics.get("disk_read_mb",0)
        w    = metrics.get("disk_write_mb",0)
        if any(w2 in q for w2 in ["full","high","space","low"]):
            if dp > 80:
                return (f"🔴 Disk is {dp:.1f}% full ({used:.1f}/{tot:.1f} GB). "
                        f"Clean old logs, temp files, and unused data immediately.")
            return f"✅ Disk has {100-dp:.1f}% free ({tot-used:.1f} GB). No action needed."
        return (f"💿 Disk Status:\n"
                f"   Used: {dp:.1f}% ({used:.1f} / {tot:.1f} GB) — {pct_label(dp)}\n"
                f"   Read: {r:.0f} MB total | Write: {w:.0f} MB total\n"
                f"   Status: {'⚠️ Low space' if dp>80 else '✅ Healthy'}")

    # ── Network ──
    if any(w in q for w in ["network","net","connection","internet","bandwidth","packet"]):
        conn  = metrics.get("active_connections",0)
        sent  = metrics.get("net_bytes_sent_mb",0)
        recv  = metrics.get("net_bytes_recv_mb",0)
        if any(w in q for w in ["high","heavy","slow","overload","attack","ddos"]):
            if conn > 300:
                return (f"🔴 Yes, active connections are very HIGH at {conn}. "
                        f"This may indicate a DDoS attack or connection leak. Investigate immediately.")
            return f"✅ Network is normal. Active connections: {conn}."
        return (f"🌐 Network Status:\n"
                f"   Active Connections: {conn}\n"
                f"   Data Sent: {sent:.0f} MB | Received: {recv:.0f} MB\n"
                f"   Status: {'⚠️ High load' if conn>200 else '✅ Normal'}")

    # ── Process ──
    if any(w in q for w in ["process","processes","task","tasks","program","programs"]):
        total   = metrics.get("total_processes",0)
        running = metrics.get("running_processes",0)
        top     = metrics.get("top_cpu_processes",[])
        top_str = ", ".join([f"{p['name']}({p['cpu']}%)" for p in top[:3]])
        return (f"⚙️ Process Status:\n"
                f"   Total: {total} | Running: {running}\n"
                f"   Top CPU consumers: {top_str or 'None'}\n"
                f"   Status: {'⚠️ Many processes' if total>400 else '✅ Normal'}")

    # ── Health / Overall ──
    if any(w in q for w in ["health","healthy","overall","status","system","how is","how are","what is","report","summary"]):
        score = prediction.get("health_score", 0)
        label = prediction.get("health_label","unknown")
        anom  = prediction.get("is_anomaly", False)
        recs  = prediction.get("recommendations",[])
        emoji = "✅" if label=="healthy" else "⚠️" if label=="warning" else "🔴"
        return (f"{emoji} System Health Report:\n"
                f"   Overall Status : {label.upper()}\n"
                f"   Health Score   : {score}/100\n"
                f"   CPU            : {metrics.get('cpu_percent',0):.1f}%\n"
                f"   Memory         : {metrics.get('mem_percent',0):.1f}%\n"
                f"   Disk           : {metrics.get('disk_percent',0):.1f}%\n"
                f"   Anomaly        : {'YES 🚨' if anom else 'No ✅'}\n"
                f"   Top Advice     : {recs[0] if recs else 'All good!'}")

    # ── Anomaly ──
    if any(w in q for w in ["anomaly","anomalies","unusual","strange","weird","abnormal"]):
        anom  = prediction.get("is_anomaly", False)
        score = prediction.get("anomaly_score", 0)
        if anom:
            return (f"🚨 ANOMALY DETECTED!\n"
                    f"   Isolation Forest Score: {score} (lower = more anomalous)\n"
                    f"   System behaviour significantly deviates from the trained baseline.\n"
                    f"   Recommended: Check all resource metrics and running processes immediately.")
        return (f"✅ No anomaly detected.\n"
                f"   Isolation Forest Score: {score}\n"
                f"   System behaviour is within the normal baseline range.")

    # ── Performance ──
    if any(w in q for w in ["performance","speed","slow","fast","bottleneck","lag"]):
        cpu  = metrics.get("cpu_percent",0)
        mem  = metrics.get("mem_percent",0)
        disk = metrics.get("disk_percent",0)
        issues = []
        if cpu  > 80: issues.append(f"CPU at {cpu:.1f}%")
        if mem  > 80: issues.append(f"Memory at {mem:.1f}%")
        if disk > 80: issues.append(f"Disk at {disk:.1f}%")
        if issues:
            return (f"🔴 Performance Issues Found:\n"
                    f"   Bottlenecks: {', '.join(issues)}\n"
                    f"   These are causing slowdowns. Address the highest metric first.")
        return (f"✅ System performance is good.\n"
                f"   CPU: {cpu:.1f}% | Memory: {mem:.1f}% | Disk: {disk:.1f}%\n"
                f"   No significant bottlenecks detected.")

    # ── Prediction ──
    if any(w in q for w in ["predict","forecast","future","will","going to"]):
        load5  = metrics.get("load_avg_5m",0)
        load15 = metrics.get("load_avg_15m",0)
        trend  = "increasing" if load5 > load15 else "stable or decreasing"
        score  = prediction.get("health_score",0)
        return (f"🔮 Predictive Analysis:\n"
                f"   Load trend (5m vs 15m): {trend}\n"
                f"   Current health score: {score}/100\n"
                f"   ML Model says: {prediction.get('health_label','unknown').upper()}\n"
                f"   If trend continues: {'Intervention may be needed soon.' if trend=='increasing' and score<60 else 'System should remain stable.'}")

    # ── Recommendation ──
    if any(w in q for w in ["recommend","advice","suggest","fix","improve","tip","help","what should"]):
        recs = prediction.get("recommendations",[])
        score= prediction.get("health_score",0)
        tips = "\n   ".join(recs)
        return (f"💡 ML Recommendations (Health Score: {score}/100):\n   {tips}")

    # ── Compare models ──
    if any(w in q for w in ["model","accuracy","random forest","gradient","algorithm","ml","machine learning"]):
        acc  = prediction.get("model_accuracy",{})
        rf_p = prediction.get("rf_prediction","?")
        gb_p = prediction.get("gb_prediction","?")
        return (f"🤖 ML Model Analysis:\n"
                f"   Random Forest   → Predicts: {rf_p.upper()} | Accuracy: {acc.get('random_forest','?')}%\n"
                f"   Gradient Boost  → Predicts: {gb_p.upper()} | Accuracy: {acc.get('gradient_boosting','?')}%\n"
                f"   Isolation Forest → Anomaly: {'YES 🚨' if prediction.get('is_anomaly') else 'No ✅'}\n"
                f"   K-Means Cluster  → Cluster {prediction.get('cluster','?')} (0=normal, 1=moderate, 2=high)")

    # ── Greeting ──
    if any(w in q for w in ["hello","hi","hey","hii","helo"]):
        label = prediction.get("health_label","unknown")
        score = prediction.get("health_score",0)
        return (f"👋 Hello! I'm your ML System Health Assistant.\n"
                f"   Right now your system is: {label.upper()} (Score: {score}/100)\n"
                f"   Ask me anything — CPU, memory, disk, network, anomalies, predictions!")

    # ── Help ──
    if any(w in q for w in ["help","what can you","what do you","commands","topics"]):
        return ("🧠 I can answer questions about:\n"
                "   • CPU status and load\n"
                "   • Memory and swap usage\n"
                "   • Disk space and I/O\n"
                "   • Network connections\n"
                "   • Running processes\n"
                "   • Overall health report\n"
                "   • Anomaly detection\n"
                "   • Performance bottlenecks\n"
                "   • Predictions and trends\n"
                "   • ML model results\n"
                "   • Recommendations\n\n"
                "   Try: 'Is my CPU high?', 'How is memory?', 'Any anomalies?'")

    # ── Fallback ──
    score = prediction.get("health_score",0)
    label = prediction.get("health_label","unknown")
    cpu   = metrics.get("cpu_percent",0)
    mem   = metrics.get("mem_percent",0)
    return (f"🤔 I'm not sure about that specific query, but here's a quick snapshot:\n"
            f"   System: {label.upper()} | Score: {score}/100\n"
            f"   CPU: {cpu:.1f}% | Memory: {mem:.1f}%\n"
            f"   Try asking: 'How is my CPU?', 'Is memory high?', 'Give me a health report'")


# ─────────────────────────────────────────────
# 6.  Algorithm Info
# ─────────────────────────────────────────────
ALGO_INFO = {
    "Random Forest": {
        "type": "Ensemble Classifier", "train_complexity": "O(n·d·T·log n)",
        "predict_complexity": "O(T·log n)", "space_complexity": "O(T·n)",
        "description": "Builds multiple decision trees and aggregates votes. Robust to overfitting.",
        "pros": ["High accuracy","Feature importance","Handles noisy data","Parallelizable"],
        "cons": ["High memory","Slow for large T","Black-box"],
        "use_case": "Health state classification from OS metrics",
    },
    "Gradient Boosting": {
        "type": "Ensemble Boosting", "train_complexity": "O(n·d·T·log n)",
        "predict_complexity": "O(T·log n)", "space_complexity": "O(T·n)",
        "description": "Sequential weak learners, each correcting prior errors. High accuracy.",
        "pros": ["Very high accuracy","Built-in regularization","Heterogeneous features"],
        "cons": ["Slow training","Sensitive to outliers","Many hyperparameters"],
        "use_case": "Secondary classifier for ensemble validation",
    },
    "Isolation Forest": {
        "type": "Anomaly Detection", "train_complexity": "O(n·T·log n)",
        "predict_complexity": "O(T·log n)", "space_complexity": "O(T·n)",
        "description": "Isolates anomalies by random partitioning. Anomalies require fewer splits.",
        "pros": ["No labels needed","Scales well","High-dimensional"],
        "cons": ["May miss clustered anomalies","Contamination sensitive"],
        "use_case": "Detecting unusual system behaviour without labels",
    },
    "K-Means Clustering": {
        "type": "Unsupervised Clustering", "train_complexity": "O(n·k·I·d)",
        "predict_complexity": "O(k·d)", "space_complexity": "O(n+k)",
        "description": "Groups data into k clusters by minimising intra-cluster distance.",
        "pros": ["Simple","Scalable","Interpretable"],
        "cons": ["Requires k upfront","Sensitive to init","Assumes spherical"],
        "use_case": "Grouping system states into behavioural profiles",
    },
    "PCA": {
        "type": "Dimensionality Reduction", "train_complexity": "O(n·d²)",
        "predict_complexity": "O(d·k)", "space_complexity": "O(d²)",
        "description": "Reduces feature dimensions while preserving variance.",
        "pros": ["Reduces dimensionality","Removes correlation","Fast"],
        "cons": ["Loses interpretability","Linear only","Scaling sensitive"],
        "use_case": "Visualising 9-dimensional OS metrics in 2D",
    },
}

def get_algorithm_analysis():
    return ALGO_INFO
