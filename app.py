import os
import io
import re
import hashlib
import threading
import time
import uuid
from collections import OrderedDict

import requests
from flask import request, Flask, jsonify, redirect, render_template, session, send_file
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from waitress import serve

import db
from auth import auth_bp, login_required, load_secret_key
from pdf_report import build_pdf

app = Flask(__name__)
app.secret_key = load_secret_key()
app.register_blueprint(auth_bp)
db.init_db()

# ----------------------------------------------------------------------
# Models (loaded once at startup)
# ----------------------------------------------------------------------
teeth_model = YOLO("numbering_yolo11n_v2.pt")                  # Detector 1: tooth numbering (FDI)
caries_model = YOLO("caries_v2_best.pt")       # Detector 2: caries only (trained at imgsz=1024)
other_model = YOLO("findings_yolo11s_v2.pt")   # Detector 3: 10-class findings model

# The new findings model has no caries classes, so nothing to skip
SKIP_CLASSES = set()

# Settings
TEETH_CONF, TEETH_IOU = 0.35, 0.5
CARIES_CONF, CARIES_IMGSZ = 0.4, 1024
OTHER_IMGSZ = 640
OTHER_PREDICT_CONF = 0.1   # low floor; the real per-class filter is below
MIN_OVERLAP = 0.1          # minimum overlap to link a finding to a tooth

# Per-class thresholds, chosen on the validation split (best F1)
OTHER_THRESHOLDS = {
    "Filling": 0.302,
    "Impacted tooth": 0.362,
    "Root Canal Treatment": 0.296,
    "Crown": 0.33,
    "Periapical lesion": 0.1,
    "Missing teeth": 0.281,
    "Root Piece": 0.245,
    "Implant": 0.513,
    "Bone Loss": 0.171,
    "Retained root": 0.123,
}
DEFAULT_THRESHOLD = 0.4

# Existing treatments are NOT diseases
EXISTING_TREATMENTS = {"Filling", "Crown", "Implant", "Root Canal Treatment"}
# Weak classes: always shown as "possible finding, needs review"
REVIEW_CLASSES = {"Periapical lesion", "Bone Loss", "Retained root"}
# Wide boxes along the bone: not tied to one tooth
REGION_CLASSES = {"Bone Loss"}

# Fixed suggested action per finding (written in code, not by the LLM)
ACTIONS = {
    "Caries": "Dentist evaluation for possible caries",
    "Periapical lesion": "Dentist evaluation for a possible periapical lesion",
    "Impacted tooth": "Dentist evaluation of the impacted tooth and follow-up",
    "Missing teeth": "Dentist review of the missing tooth area",
    "Root Piece": "Dentist evaluation of a possible root fragment",
    "Retained root": "Dentist evaluation of a possible retained root (experimental)",
    "Bone Loss": "Periodontal evaluation by a dentist for possible bone loss",
}

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "120"))

DISCLAIMER = (
    "\n\n---\n⚠️ **AI-assisted result.** This report was generated automatically and may contain "
    "errors. It must be reviewed by a licensed dentist before any clinical decision is made."
)

# Ultralytics models are not guaranteed to be thread-safe, so we lock inference
infer_lock = threading.Lock()

# Small cache so /detect and /generate_report do not run inference twice on the same image
_cache = OrderedDict()
CACHE_SIZE = 8


# Routes

@app.route("/")
def root():
    if "doctor_id" not in session:
        return redirect("/login")
    return render_template("index.html")


@app.route("/api/status")
def status():
    """Tell the signed-in page whether its configured local report model is ready."""
    try:
        tags_url = OLLAMA_URL.rsplit("/", 1)[0] + "/tags"
        models = requests.get(tags_url, timeout=2).json().get("models", [])
        available = {model.get("name") for model in models}
        return jsonify(local=True, report_model=OLLAMA_MODEL in available)
    except requests.RequestException:
        return jsonify(local=False, report_model=False)


@app.route("/detect", methods=["POST"])
@login_required
def detect_objects():
    image_bytes = read_upload()
    if image_bytes is None:
        return jsonify([])
    try:
        teeth_boxes, disease_boxes = get_detections(image_bytes)
        return jsonify(teeth_boxes + disease_boxes)
    except Exception as e:
        print("Error in /detect:", e)
        return jsonify([])


@app.route("/generate_report", methods=["POST"])
@login_required
def generate_report_route():
    image_bytes = read_upload()
    if image_bytes is None:
        return jsonify({"error": "no image"}), 400
    patient = get_form_patient()
    if patient is None:
        return jsonify({"error": "Select one of your patients first."}), 400
    try:
        teeth_boxes, disease_boxes = get_detections(image_bytes)
        report_text = generate_report(teeth_boxes, disease_boxes)
        result = {"report": report_text, "findings_count": len(disease_boxes)}
        # A saving problem must not hide a report that was generated successfully
        try:
            result["image_id"] = save_analysis_files(
                patient["patient_id"], image_bytes, teeth_boxes, disease_boxes, report_text
            )
        except Exception as e:
            print("Error saving analysis:", e)
            result["save_error"] = "The report was generated but could not be saved."
        return jsonify(result)
    except Exception as e:
        print("Error in /generate_report:", e)
        return jsonify({"error": str(e)}), 500


@app.route("/api/analyses/<int:image_id>/pdf")
@login_required
def analysis_pdf(image_id):
    """Build (or rebuild) the PDF of a saved analysis and download it."""
    data = db.get_analysis(image_id, session["doctor_id"])
    if data is None or data["report"] is None:
        return jsonify({"error": "analysis not found"}), 404
    doctor = db.get_doctor(session["doctor_id"])
    pdf_path = data["image"]["annotated_path"].replace("_annotated.jpg", "_report.pdf")
    try:
        build_pdf(pdf_path, data, doctor["name"])
    except Exception as e:
        print("Error building PDF:", e)
        return jsonify({"error": "could not build the PDF"}), 500
    db.set_report_pdf(image_id, pdf_path)
    return send_file(pdf_path, mimetype="application/pdf", as_attachment=True,
                     download_name=f"DentAI_report_{image_id}.pdf")


def get_form_patient():
    """Return the selected patient only if it belongs to the logged-in doctor."""
    try:
        patient_id = int(request.form.get("patient_id", ""))
    except ValueError:
        return None
    return db.get_patient(patient_id, session["doctor_id"])


def read_upload():
    """Return the uploaded image bytes, or None if there is no valid upload."""
    if "image_file" not in request.files:
        return None
    file = request.files["image_file"]
    if file.filename == "":
        return None
    return file.read()



# Saving an analysis (files on disk, paths + findings + report in PostgreSQL)

UPLOAD_DIR = os.path.join(os.environ.get("DATA_DIR", "."), "uploads")


def draw_annotated(image, boxes):
    """Draw the same boxes and labels the web page draws, and return a new image."""
    out = image.copy()
    draw = ImageDraw.Draw(out)
    font_size = max(14, round(out.width / 80))
    font = ImageFont.load_default(size=font_size)
    line_width = max(2, round(out.width / 360))
    color, dark = (34, 199, 189), (8, 44, 63)
    pad = max(4, font_size // 3)
    for x1, y1, x2, y2, label, conf in boxes:
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
        text = f"{label} {conf}%"
        left, top_, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = right - left, bottom - top_
        top = y1 - text_h - 2 * pad
        if top < 0:
            top = y1
        draw.rectangle([x1, top, x1 + text_w + 2 * pad, top + text_h + 2 * pad], fill=color)
        draw.text((x1 + pad - left, top + pad - top_), text, fill=dark, font=font)
    return out


def save_analysis_files(patient_id, image_bytes, teeth_boxes, disease_boxes, report_text):
    """Save original + annotated image to disk and the rest to the database. Return image_id."""
    image = Image.open(io.BytesIO(image_bytes))
    fmt = (image.format or "PNG").lower()
    ext = "jpg" if fmt == "jpeg" else fmt
    image = image.convert("RGB")

    folder = os.path.join(UPLOAD_DIR, str(patient_id))
    os.makedirs(folder, exist_ok=True)
    name = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    original_path = os.path.join(folder, f"{name}_original.{ext}")
    annotated_path = os.path.join(folder, f"{name}_annotated.jpg")

    with open(original_path, "wb") as f:      # the original file, untouched
        f.write(image_bytes)
    draw_annotated(image, teeth_boxes + disease_boxes).save(annotated_path, quality=92)

    linked = dedupe_findings(link_findings_to_teeth(teeth_boxes, disease_boxes))
    return db.save_analysis(patient_id, original_path, annotated_path, linked, report_text)



# Detection

def run_detector(model, image, conf, imgsz=None, iou=None, skip=()):
    """Run one YOLO model and return [x1, y1, x2, y2, class_name, confidence%]."""
    kwargs = {"conf": conf}
    if imgsz:
        kwargs["imgsz"] = imgsz
    if iou:
        kwargs["iou"] = iou

    with infer_lock:
        result = model.predict(image, verbose=False, **kwargs)[0]

    out = []
    for box in result.boxes:
        class_name = result.names[int(box.cls[0].item())]
        if class_name in skip:
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        prob = round(box.conf[0].item() * 100, 1)
        out.append([x1, y1, x2, y2, class_name, prob])
    return out


def get_detections(image_bytes):
    key = hashlib.md5(image_bytes).hexdigest()
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # 1. Tooth numbering: keep only the best box per tooth number
    best_per_class = {}
    for box in run_detector(teeth_model, image, TEETH_CONF, iou=TEETH_IOU):
        name, prob = box[4], box[5]
        if name not in best_per_class or prob > best_per_class[name][5]:
            best_per_class[name] = box
    teeth_boxes = list(best_per_class.values())

    # 2. Caries (v2 model, imgsz 1024) -> normalize name to "Caries"
    caries = run_detector(caries_model, image, CARIES_CONF, imgsz=CARIES_IMGSZ)
    for c in caries:
        c[4] = "Caries"

    # 3. Other findings: low floor, then a per-class threshold (confidence is in %)
    others = run_detector(other_model, image, OTHER_PREDICT_CONF,
                          imgsz=OTHER_IMGSZ, skip=SKIP_CLASSES)
    others = [b for b in others
              if b[5] >= OTHER_THRESHOLDS.get(b[4], DEFAULT_THRESHOLD) * 100]

    disease_boxes = caries + others

    _cache[key] = (teeth_boxes, disease_boxes)
    if len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return teeth_boxes, disease_boxes


# Linking findings to teeth

def compute_overlap(tooth_box, finding_box):
    """Fraction of the finding box that lies inside the tooth box."""
    ax1, ay1, ax2, ay2 = tooth_box
    bx1, by1, bx2, by2 = finding_box
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    intersection = (ix2 - ix1) * (iy2 - iy1)
    finding_area = (bx2 - bx1) * (by2 - by1)
    return intersection / finding_area if finding_area > 0 else 0.0


def link_findings_to_teeth(teeth_boxes, disease_boxes):
    linked = []
    for d in disease_boxes:
        d_box, finding_name, confidence = d[:4], d[4], d[5]

        if finding_name in REGION_CLASSES:
            tooth = "region-level"
        else:
            best_tooth, best_overlap = None, MIN_OVERLAP
            for t in teeth_boxes:
                overlap = compute_overlap(t[:4], d_box)
                if overlap > best_overlap:
                    best_overlap, best_tooth = overlap, t[4]
            tooth = best_tooth or "Unspecified"

        linked.append({
            "tooth": tooth,
            "finding": finding_name,
            "confidence": confidence,
            "bbox": d_box,
        })
    return linked


def tooth_sort_key(t):
    return (0, int(t)) if t.isdigit() else (1, 0)


def dedupe_findings(linked):
    best, others = {}, []
    for f in linked:
        if f["tooth"] in ("region-level", "Unspecified"):
            others.append(f)
            continue
        key = (f["tooth"], f["finding"])
        if key not in best or f["confidence"] > best[key]["confidence"]:
            best[key] = f
    return list(best.values()) + others


def split_findings(linked):
    conditions = sorted(
        [f for f in linked if f["finding"] not in EXISTING_TREATMENTS],
        key=lambda x: (x["finding"], -x["confidence"]),
    )
    existing = [f for f in linked if f["finding"] in EXISTING_TREATMENTS]
    return conditions, existing


def existing_text(existing):
    lines = []
    for name in sorted({f["finding"] for f in existing}):
        items = [f for f in existing if f["finding"] == name]
        teeth = sorted({f["tooth"] for f in items if f["tooth"] != "Unspecified"},
                       key=tooth_sort_key)
        unspecified = sum(1 for f in items if f["tooth"] == "Unspecified")
        line = f"- {name}: {len(items)} detected"
        if teeth:
            line += f" (teeth: {', '.join(teeth)})"
        if unspecified:
            line += f"; {unspecified} with unspecified location"
        lines.append(line)
    return "\n".join(lines) or "No existing dental work was detected."


def conditions_table(conditions):
    rows = ["| Tooth | Finding | Confidence | Suggested Action |", "|---|---|---|---|"]
    for f in conditions:
        tooth = "Region" if f["tooth"] == "region-level" else f["tooth"]
        review = " (needs review)" if f["finding"] in REVIEW_CLASSES else ""
        action = ACTIONS.get(f["finding"], "Should be evaluated by a dentist")
        rows.append(f"| {tooth} | {f['finding']}{review} | {f['confidence']}% | {action} |")
    return "\n".join(rows)


def location_text(f):
    return {
        "region-level": "in a region of the jaw",
        "Unspecified": "at a location that could not be determined",
    }.get(f["tooth"], f"at tooth {f['tooth']}")


def fallback_paragraphs(conditions):
    return "\n\n".join(
        f"{i}. The system detected possible {f['finding'].lower()} {location_text(f)} "
        f"(confidence {f['confidence']}%)."
        + (" This is a low-confidence finding that needs extra verification."
           if f["finding"] in REVIEW_CLASSES or f["confidence"] < 50 else "")
        + " It should be evaluated by a dentist."
        for i, f in enumerate(conditions, 1)
    )


def llm_output_is_valid(text, conditions):
    """Reject incomplete output or invented FDI tooth numbers."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) < len(conditions):
        return False, f"too few lines (got {len(lines)}, need {len(conditions)})"
    allowed = {f["tooth"] for f in conditions if f["tooth"].isdigit()}
    for l in lines:
        for num in re.findall(r"(?<![\d.])[1-4][1-8](?![\d.%])", l):
            if num not in allowed:
                return False, f"invented tooth number {num} (allowed: {sorted(allowed)})"
    return True, "ok"


def conditions_paragraphs(conditions):
    items = "\n".join(
        f"{i}. {f['finding']} {location_text(f)} (confidence {f['confidence']}%)"
        + ("; needs review" if f["finding"] in REVIEW_CLASSES else "")
        for i, f in enumerate(conditions, 1)
    )
    prompt = (
        "You are a dental imaging assistant, not a dentist. For every item, write one "
        "short numbered paragraph in plain English. Use only the stated finding, location, and "
        "confidence; do not invent tooth numbers or diagnoses. Mention low confidence or review "
        "when stated, and end with dentist evaluation. Output only the paragraphs.\n\n" + items
    )
    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.2}},
            timeout=OLLAMA_TIMEOUT,
        )
        response.raise_for_status()
        text = response.json().get("response", "").strip()
        ok, reason = llm_output_is_valid(text, conditions) if text else (False, "empty response")
        if ok:
            return text
        print(f"LLM output rejected: {reason}")
        return fallback_paragraphs(conditions)
    except Exception as e:
        print(f"Ollama Connection Error: {e}")
        return fallback_paragraphs(conditions) + "\n\n(Explanatory text unavailable: local LLM did not respond.)"


def generate_report(teeth_boxes, disease_boxes):
    linked = dedupe_findings(link_findings_to_teeth(teeth_boxes, disease_boxes))

    # Nothing detected: no need to call the LLM
    if not linked:
        return ("## Introduction\nThis report was generated by an AI model.\n\n"
                "## Findings\nNo abnormalities were detected by the system in this image.\n\n"
                "## Conclusion\nNo action suggested by the system." + DISCLAIMER)

    conditions, existing = split_findings(linked)

    intro = ("## Introduction\nThis report was generated by an AI model from a panoramic "
             "X-ray and is not a medical diagnosis.")

    if conditions:
        abnormal = conditions_paragraphs(conditions)
        conclusion = conditions_table(conditions)
    else:
        abnormal = "No possible abnormalities were detected."
        conclusion = "No abnormalities requiring action were detected by the system."

    return (
        f"{intro}\n\n"
        f"## Findings\n### Possible abnormalities\n{abnormal}\n\n"
        f"### Existing dental work\n"
        f"These are existing treatments, not diseases; no treatment is suggested for them.\n"
        f"{existing_text(existing)}\n\n"
        f"## Conclusion\n{conclusion}"
        + DISCLAIMER
    )

if __name__ == "__main__":
    print("Server starting at http://127.0.0.1:8080")
    serve(app, host=os.environ.get("HOST", "127.0.0.1"), port=8080)
