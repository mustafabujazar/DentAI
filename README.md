# DentAI

AI-assisted analysis of panoramic dental X-rays. Upload an image and DentAI detects abnormalities, numbers the teeth, and writes a clinical-style report with a locally hosted LLM. Everything runs on your own machine.

> **Disclaimer:** DentAI is a decision-support and educational tool. Its output is not a diagnosis and must be reviewed by a qualified dentist.

University of Petra, Faculty of Information Technology: graduation project.

## Features

- **Tooth numbering:** every visible permanent tooth is labelled with its FDI number.
- **Finding detection:** 11 findings in two groups.
  - Possible abnormalities: caries, periapical lesion, impacted tooth, missing teeth, root piece, retained root, bone loss.
  - Existing treatments (not diseases): filling, crown, root canal treatment, implant.
- **Finding-to-tooth linking:** each finding is assigned to a tooth by bounding-box overlap. Bone loss is reported at region level.
- **Report generation:** a local LLM (Ollama) writes the explanations. The suggested actions are fixed in code, and the LLM output is checked against the detected teeth, with a template fallback.
- **Web app:** doctor accounts, a patient list, drag-and-drop upload, annotated result view, and PDF export.
- **Saved history:** original and annotated images, findings and reports are stored per patient in PostgreSQL.

## How it works

```
X-ray ──► tooth-numbering model ──┐
      ├─► caries model ───────────┼─► link findings to teeth ─► Ollama LLM ─► report (web + PDF)
      └─► 10-class findings model ┘
```

Each model has its own confidence threshold(s), tuned on a validation set.

## Tech stack

Python · Flask + Waitress · Ultralytics YOLO · Ollama · PostgreSQL · ReportLab · HTML/CSS/JavaScript

## Project structure

```
app.py            Flask app: detection, linking, report generation, routes
auth.py           Login, registration, patients API
db.py             PostgreSQL access
schema.sql        Database schema (applied on startup)
pdf_report.py     PDF report builder
templates/        index.html (workspace), login.html
static/           dentai.css, logo-mark.svg
train.py          Training script for the findings model
data.yaml         Dataset config for training
```

## Setup

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Model weights**

Place the three YOLO weight files next to `app.py`:

| File | Purpose |
|---|---|
| `numbering_yolo11n_v2.pt` | Tooth numbering (FDI) |
| `caries_v2_best.pt` | Caries detection (input size 1024) |
| `findings_yolo11s_v2.pt` | 10-class findings detector |

**3. PostgreSQL**

```sql
CREATE USER dentai WITH PASSWORD 'dentai_pass';
CREATE DATABASE dentai OWNER dentai;
```

The tables are created automatically on first start. Change the credentials for anything beyond local use.

**4. Ollama**

```bash
ollama pull qwen2.5:3b
ollama serve
```

**5. Run**

```bash
python app.py
```

Open <http://127.0.0.1:8080>, create a doctor account, add a patient and upload an X-ray.

## Configuration

Set these environment variables to override the defaults:

| Variable | Default |
|---|---|
| `DATABASE_URL` | `postgresql://dentai:dentai_pass@localhost:5432/dentai` |
| `OLLAMA_URL` | `http://127.0.0.1:11434/api/generate` |
| `OLLAMA_MODEL` | `qwen2.5:3b` |
| `OLLAMA_TIMEOUT` | `120` (seconds) |
| `DATA_DIR` | `.` (where `uploads/` and `secret.key` are stored) |
| `HOST` | `127.0.0.1` |

If the LLM is unreachable, the report falls back to fixed template text built from the detections.

## Training

`train.py` and `data.yaml` train the 10-class findings model. Put the dataset in `dataset/` in YOLO format, check that the class order in `data.yaml` matches your labels, then run:

```bash
python train.py
```

After training, copy `runs/findings/weights/best.pt` next to `app.py`, update the filename in `app.py`, and re-tune the per-class thresholds (`OTHER_THRESHOLDS`) for the new model.
