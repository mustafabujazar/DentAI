-- DentAI PostgreSQL schema (keeps the old doctors / patients column names)

CREATE TABLE IF NOT EXISTS doctors (
    doctor_id     INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name          TEXT NOT NULL,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS patients (
    patient_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name       TEXT NOT NULL,
    doctor_id  INTEGER NOT NULL REFERENCES doctors(doctor_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per analyzed X-ray. Files live on disk (/data/uploads/...), DB stores paths.
CREATE TABLE IF NOT EXISTS images (
    image_id       INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    patient_id     INTEGER NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    original_path  TEXT NOT NULL,
    annotated_path TEXT,
    uploaded_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per detected box (tooth numbering boxes + disease boxes).
CREATE TABLE IF NOT EXISTS ai_findings (
    finding_id       INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    image_id         INTEGER NOT NULL REFERENCES images(image_id) ON DELETE CASCADE,
    tooth_number     TEXT,              -- FDI number, 'region-level', or 'Unspecified'
    finding          TEXT NOT NULL,     -- Caries, Filling, Impacted tooth, ...
    confidence_score REAL NOT NULL,     -- in %, same as the app (e.g. 87.5)
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS reports (
    report_id   INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    image_id    INTEGER NOT NULL REFERENCES images(image_id) ON DELETE CASCADE,
    report_text TEXT NOT NULL,          -- the markdown report from the LLM
    pdf_path    TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_images_patient ON images(patient_id);
CREATE INDEX IF NOT EXISTS idx_findings_image ON ai_findings(image_id);
CREATE INDEX IF NOT EXISTS idx_reports_image  ON reports(image_id);
