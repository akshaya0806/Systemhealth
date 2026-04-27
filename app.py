"""
app.py — Flask backend for ML System Health Monitor v2
With Login, Register, Dashboard, and NLP Query Engine.
Run: python app.py
"""
import json, os, threading, time
from collections import deque
from datetime import datetime
from functools import wraps

from flask import (Flask, jsonify, render_template, request,
                   redirect, url_for, session)

from data_collector import collect_all_metrics
from ml_engine import (predict_health, train_models,
                        get_algorithm_analysis, load_models, answer_query)
from auth import register_user, login_user, ensure_demo_user

app = Flask(__name__)
app.secret_key = "syshealth_secret_key_2024_change_in_production"

HISTORY_SIZE = 60
history = deque(maxlen=HISTORY_SIZE)
_running = True


# ── Auth helpers ─────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return decorated


# ── Background collector ──────────────────────────────
def background_collector():
    while _running:
        try:
            metrics = collect_all_metrics()
            pred    = predict_health(metrics)
            record  = {**metrics, **pred, "collected_at": datetime.now().isoformat()}
            history.append(record)
        except Exception as e:
            print(f"[Collector Error] {e}")
        time.sleep(5)


# ── Pages ─────────────────────────────────────────────
@app.route("/")
def index():
    if "user" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login_page"))


@app.route("/login", methods=["GET"])
def login_page():
    if "user" in session:
        return redirect(url_for("dashboard"))
    return render_template("login.html")


@app.route("/register", methods=["GET"])
def register_page():
    if "user" in session:
        return redirect(url_for("dashboard"))
    return render_template("register.html")


@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html", username=session.get("user","User"))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login_page"))


# ── Auth API ──────────────────────────────────────────
@app.route("/api/login", methods=["POST"])
def api_login():
    data     = request.get_json() or {}
    username = data.get("username","")
    password = data.get("password","")
    result   = login_user(username, password)
    if result["success"]:
        session["user"]  = result["username"]
        session["role"]  = result.get("role","user")
        session["email"] = result.get("email","")
    return jsonify(result)


@app.route("/api/register", methods=["POST"])
def api_register():
    data     = request.get_json() or {}
    username = data.get("username","")
    password = data.get("password","")
    email    = data.get("email","")
    result   = register_user(username, password, email)
    return jsonify(result)


# ── Metrics API ───────────────────────────────────────
@app.route("/api/metrics")
@login_required
def api_metrics():
    try:
        metrics = collect_all_metrics()
        pred    = predict_health(metrics)
        return jsonify({"status": "ok", "metrics": metrics, "prediction": pred})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/history")
@login_required
def api_history():
    safe = []
    for r in list(history):
        safe.append({k: v for k, v in r.items()
                     if isinstance(v, (int, float, str, bool, list, dict, type(None)))})
    return jsonify({"status": "ok", "history": safe})


@app.route("/api/train")
@login_required
def api_train():
    try:
        results = train_models()
        return jsonify({"status": "ok", "results": results})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/algorithms")
@login_required
def api_algorithms():
    return jsonify({"status": "ok", "algorithms": get_algorithm_analysis()})


@app.route("/api/model_info")
@login_required
def api_model_info():
    try:
        models = load_models()
        return jsonify({"status": "ok", "info": models["results"]})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ── NLP Query API ─────────────────────────────────────
@app.route("/api/query", methods=["POST"])
@login_required
def api_query():
    try:
        data     = request.get_json() or {}
        question = data.get("question", "").strip()
        if not question:
            return jsonify({"status": "error", "message": "Empty question."}), 400
        metrics = collect_all_metrics()
        pred    = predict_health(metrics)
        answer  = answer_query(question, metrics, pred)
        return jsonify({
            "status":   "ok",
            "question": question,
            "answer":   answer,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/session_info")
def api_session_info():
    if "user" in session:
        return jsonify({"logged_in": True, "user": session["user"], "role": session.get("role")})
    return jsonify({"logged_in": False})


# ── Main ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("   ML System Health Monitor v2")
    print("=" * 55)
    ensure_demo_user()
    print("[*] Training ML models...")
    train_models()
    print("[*] Starting background collector...")
    t = threading.Thread(target=background_collector, daemon=True)
    t.start()
    print("[*] Server → http://127.0.0.1:5000")
    print("[*] Login  → username: admin | password: admin123")
    print("=" * 55)
    app.run(debug=False, host="0.0.0.0", port=5000)
