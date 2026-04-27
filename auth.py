"""
auth.py
Simple file-based user authentication (no external DB needed).
Stores users in data/users.json with hashed passwords.
"""
import json, os, hashlib, secrets
from datetime import datetime

USERS_FILE = os.path.join(os.path.dirname(__file__), "data", "users.json")
os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)


def _load_users():
    if not os.path.exists(USERS_FILE):
        return {}
    try:
        return json.load(open(USERS_FILE))
    except Exception:
        return {}


def _save_users(users):
    json.dump(users, open(USERS_FILE, "w"), indent=2)


def _hash_password(password: str, salt: str) -> str:
    return hashlib.sha256((salt + password).encode()).hexdigest()


def register_user(username: str, password: str, email: str = "") -> dict:
    username = username.strip().lower()
    if len(username) < 3:
        return {"success": False, "message": "Username must be at least 3 characters."}
    if len(password) < 4:
        return {"success": False, "message": "Password must be at least 4 characters."}
    users = _load_users()
    if username in users:
        return {"success": False, "message": "Username already exists."}
    salt = secrets.token_hex(16)
    users[username] = {
        "password_hash": _hash_password(password, salt),
        "salt": salt,
        "email": email,
        "created_at": datetime.now().isoformat(),
        "role": "admin" if not users else "user",
    }
    _save_users(users)
    return {"success": True, "message": "Account created successfully!", "username": username}


def login_user(username: str, password: str) -> dict:
    username = username.strip().lower()
    users = _load_users()
    if username not in users:
        return {"success": False, "message": "Invalid username or password."}
    u = users[username]
    if _hash_password(password, u["salt"]) != u["password_hash"]:
        return {"success": False, "message": "Invalid username or password."}
    return {"success": True, "username": username, "role": u.get("role","user"),
            "email": u.get("email",""), "message": "Login successful!"}


def ensure_demo_user():
    """Create a demo account on first run."""
    users = _load_users()
    if "admin" not in users:
        register_user("admin", "admin123", "admin@syshealth.local")
        print("[Auth] Demo account created → username: admin | password: admin123")
