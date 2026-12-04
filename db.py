import os

from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from werkzeug.security import generate_password_hash, check_password_hash

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://dentai:dentai_pass@localhost:5432/dentai"
)

def get_conn():
    # `with get_conn() as conn:` commits on success, rolls back on error, then closes.
    return psycopg.connect(DATABASE_URL, row_factory=dict_row)


def init_db():
    with get_conn() as conn:
        conn.execute(Path(__file__).with_name("schema.sql").read_text())


# ---------------- Doctors ----------------
def create_doctor(name, email, password):
    """Return the new doctor_id, or None if the email already exists."""
    try:
        with get_conn() as conn:
            row = conn.execute(
                "INSERT INTO doctors (name, email, password_hash) VALUES (%s, %s, %s) "
                "RETURNING doctor_id",
                (name, email, generate_password_hash(password)),
            ).fetchone()
            return row["doctor_id"]
    except psycopg.errors.UniqueViolation:
        return None


def check_login(email, password):
    """Return the doctor row if email/password are correct, else None."""
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM doctors WHERE email = %s", (email,)).fetchone()
    if row and check_password_hash(row["password_hash"], password):
        return row
    return None


def get_doctor(doctor_id):
    with get_conn() as conn:
        return conn.execute(
            "SELECT doctor_id, name, email FROM doctors WHERE doctor_id = %s", (doctor_id,)
        ).fetchone()


# ---------------- Patients ----------------
def create_patient(name, doctor_id):
    with get_conn() as conn:
        row = conn.execute(
            "INSERT INTO patients (name, doctor_id) VALUES (%s, %s) RETURNING patient_id",
            (name, doctor_id),
        ).fetchone()
        return row["patient_id"]


def list_patients(doctor_id):
    with get_conn() as conn:
        return conn.execute(
            "SELECT patient_id, name FROM patients WHERE doctor_id = %s ORDER BY patient_id DESC",
            (doctor_id,),
        ).fetchall()


def get_patient(patient_id, doctor_id):
    """Return the patient only if it belongs to this doctor, else None."""
    with get_conn() as conn:
        return conn.execute(
            "SELECT patient_id, name FROM patients WHERE patient_id = %s AND doctor_id = %s",
            (patient_id, doctor_id),
        ).fetchone()


# ---------------- Analyses (images / findings / reports) ----------------
def save_analysis(patient_id, original_path, annotated_path, findings, report_text):
    """Save one analysis in a single transaction. Return image_id.

    findings: list of dicts with tooth, finding, confidence, bbox=[x1, y1, x2, y2]
    """
    with get_conn() as conn:
        image_id = conn.execute(
            "INSERT INTO images (patient_id, original_path, annotated_path) "
            "VALUES (%s, %s, %s) RETURNING image_id",
            (patient_id, original_path, annotated_path),
        ).fetchone()["image_id"]

        for f in findings:
            x1, y1, x2, y2 = f["bbox"]
            conn.execute(
                "INSERT INTO ai_findings "
                "(image_id, tooth_number, finding, confidence_score, x1, y1, x2, y2) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (image_id, f["tooth"], f["finding"], f["confidence"], x1, y1, x2, y2),
            )

        conn.execute(
            "INSERT INTO reports (image_id, report_text) VALUES (%s, %s)",
            (image_id, report_text),
        )
        return image_id


def get_analysis(image_id, doctor_id):
    """Return image row + findings + report for this doctor's patient, else None."""
    with get_conn() as conn:
        image = conn.execute(
            "SELECT i.*, p.name AS patient_name FROM images i "
            "JOIN patients p ON p.patient_id = i.patient_id "
            "WHERE i.image_id = %s AND p.doctor_id = %s",
            (image_id, doctor_id),
        ).fetchone()
        if image is None:
            return None
        findings = conn.execute(
            "SELECT * FROM ai_findings WHERE image_id = %s ORDER BY finding_id", (image_id,)
        ).fetchall()
        report = conn.execute(
            "SELECT * FROM reports WHERE image_id = %s ORDER BY report_id DESC LIMIT 1",
            (image_id,),
        ).fetchone()
    return {"image": image, "findings": findings, "report": report}


def set_report_pdf(image_id, pdf_path):
    with get_conn() as conn:
        conn.execute("UPDATE reports SET pdf_path = %s WHERE image_id = %s", (pdf_path, image_id))
