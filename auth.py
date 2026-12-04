import os
import re
import secrets
from functools import wraps

from flask import Blueprint, request, jsonify, session, redirect, render_template

import db

auth_bp = Blueprint("auth", __name__)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD = 8


def load_secret_key(path=os.path.join(os.environ.get("DATA_DIR", "."), "secret.key")):
    """Create the session secret once and reuse it, so logins survive a restart."""
    if os.path.exists(path):
        with open(path, "r") as f:
            return f.read().strip()
    key = secrets.token_hex(32)
    with open(path, "w") as f:
        f.write(key)
    return key


def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if "doctor_id" not in session:
            if request.method == "POST" or request.path.startswith("/api/"):
                return jsonify({"error": "login required"}), 401
            return redirect("/login")
        return view(*args, **kwargs)
    return wrapper


def doctor_json(row):
    return {"doctor_id": row["doctor_id"], "name": row["name"], "email": row["email"]}


# ---------------- Pages ----------------
@auth_bp.route("/login")
def login_page():
    if "doctor_id" in session:
        return redirect("/")
    return render_template("login.html")


# ---------------- Doctor auth ----------------
@auth_bp.route("/api/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not name:
        return jsonify({"error": "Doctor name is required."}), 400
    if not EMAIL_RE.match(email):
        return jsonify({"error": "Enter a valid email address."}), 400
    if len(password) < MIN_PASSWORD:
        return jsonify({"error": f"Password must be at least {MIN_PASSWORD} characters."}), 400

    doctor_id = db.create_doctor(name, email, password)
    if doctor_id is None:
        return jsonify({"error": "This email is already registered."}), 409

    session["doctor_id"] = doctor_id
    return jsonify(doctor_json(db.get_doctor(doctor_id))), 201


@auth_bp.route("/api/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    doctor = db.check_login(email, password)
    if doctor is None:
        return jsonify({"error": "Wrong email or password."}), 401

    session["doctor_id"] = doctor["doctor_id"]
    return jsonify(doctor_json(doctor))


@auth_bp.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"ok": True})


@auth_bp.route("/api/me")
@login_required
def me():
    doctor = db.get_doctor(session["doctor_id"])
    if doctor is None:
        session.clear()
        return jsonify({"error": "login required"}), 401
    return jsonify(doctor_json(doctor))


# ---------------- Patients ----------------
@auth_bp.route("/api/patients")
@login_required
def patients_list():
    rows = db.list_patients(session["doctor_id"])
    return jsonify([{"patient_id": r["patient_id"], "name": r["name"]} for r in rows])


@auth_bp.route("/api/patients", methods=["POST"])
@login_required
def patients_add():
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"error": "Patient name is required."}), 400
    patient_id = db.create_patient(name, session["doctor_id"])
    return jsonify({"patient_id": patient_id, "name": name}), 201

