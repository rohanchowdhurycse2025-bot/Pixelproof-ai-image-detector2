
import io
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from transformers import AutoImageProcessor, AutoModelForImageClassification

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "history.db"

MODEL_ID = "Imagers/imager-1-pro"
MAX_BYTES = 12 * 1024 * 1024

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES

detector = None
processor = None
model_error = None


# --------------------------------------------------
# DATABASE
# --------------------------------------------------

def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                result TEXT NOT NULL,
                ai_probability REAL NOT NULL,
                real_probability REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


# --------------------------------------------------
# LOAD AI MODEL
# --------------------------------------------------

def load_detector():
    global detector, processor, model_error

    if detector is not None:
        return detector

    print("Loading AI detection model...")
    print("Model:", MODEL_ID)
    print("Device:", device)

    try:
        processor = AutoImageProcessor.from_pretrained(
            MODEL_ID
        )

        model = AutoModelForImageClassification.from_pretrained(
            MODEL_ID
        )

        model.to(device)
        model.eval()

        detector = model
        model_error = None

        print("AI detection model loaded successfully!")
        print("Model labels:", model.config.id2label)

        return detector

    except Exception as exc:
        model_error = str(exc)
        app.logger.exception("Model loading failed")
        raise RuntimeError(
            "Could not load AI model: " + model_error
        )


# --------------------------------------------------
# AI IMAGE PREDICTION
# --------------------------------------------------

def predict_image(image):

    model = load_detector()

    image = image.convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model(**inputs)
        probabilities = torch.softmax(
            outputs.logits, dim=-1
        )[0]

    labels = model.config.id2label

    ai_index = None
    real_index = None

    for index in range(len(probabilities)):
        label = str(
            labels.get(index, labels.get(str(index), ""))
        ).lower()

        if any(word in label for word in (
            "ai", "fake", "generated", "synthetic"
        )):
            ai_index = index

        elif any(word in label for word in (
            "real", "authentic", "photo"
        )):
            real_index = index

    if ai_index is None or real_index is None:
        raise RuntimeError(
            "Could not identify AI and Real classes. "
            "Model labels: " + str(labels)
        )

    ai_probability = probabilities[ai_index].item()
    real_probability = probabilities[real_index].item()

    if ai_probability >= 0.65:
        result = "Likely AI-generated"

    elif ai_probability <= 0.35:
        result = "Likely real"

    else:
        result = "Inconclusive"

    return ai_probability, real_probability, result


# --------------------------------------------------
# WEBSITE HOMEPAGE
# --------------------------------------------------

@app.route("/")
def index():
    return render_template(
        "index.html",
        model_id=MODEL_ID
    )


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/api/health")
def health():

    return jsonify({
        "status": "ok",
        "model": MODEL_ID,
        "model_loaded": detector is not None,
        "model_error": model_error,
        "device": str(device)
    })


# --------------------------------------------------
# IMAGE DETECTION API
# --------------------------------------------------

@app.route("/api/detect", methods=["POST"])
def detect():

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload an image."
        }), 400

    file = request.files["image"]

    if not file.filename:
        return jsonify({
            "error": "No image selected."
        }), 400

    extension = (
        file.filename.rsplit(".", 1)[-1].lower()
        if "." in file.filename else ""
    )

    if extension not in {"jpg", "jpeg", "png", "webp"}:
        return jsonify({
            "error": "Unsupported image format."
        }), 400

    raw = file.read(MAX_BYTES + 1)

    if len(raw) > MAX_BYTES:
        return jsonify({
            "error": "Image exceeds 12 MB."
        }), 413

    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
        image = image.convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({
            "error": "Invalid image file."
        }), 400

    try:
        ai_probability, real_probability, result = (
            predict_image(image)
        )

    except Exception as exc:
        app.logger.exception("Image detection failed")

        return jsonify({
            "error": str(exc)
        }), 503

    filename = secure_filename(file.filename) or "image"
    created_at = datetime.now(timezone.utc).isoformat()

    with db() as conn:

        cursor = conn.execute("""
            INSERT INTO scans (
                filename,
                result,
                ai_probability,
                real_probability,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            filename,
            result,
            ai_probability,
            real_probability,
            created_at
        ))

        scan_id = cursor.lastrowid

    return jsonify({
        "id": scan_id,
        "filename": filename,
        "result": result,
        "ai_probability": round(
            ai_probability * 100, 1
        ),
        "real_probability": round(
            real_probability * 100, 1
        ),
        "model": MODEL_ID,
        "note": (
            "Probabilistic estimate, "
            "not forensic proof."
        )
    })


# --------------------------------------------------
# SCAN HISTORY
# --------------------------------------------------

@app.route("/api/history")
def history():

    with db() as conn:
        rows = conn.execute("""
            SELECT *
            FROM scans
            ORDER BY id DESC
            LIMIT 30
        """).fetchall()

    return jsonify([
        {
            "id": row["id"],
            "filename": row["filename"],
            "result": row["result"],
            "ai_probability": round(
                row["ai_probability"] * 100, 1
            ),
            "real_probability": round(
                row["real_probability"] * 100, 1
            ),
            "created_at": row["created_at"]
        }
        for row in rows
    ])


# --------------------------------------------------
# CLEAR HISTORY
# --------------------------------------------------

@app.route("/api/history", methods=["DELETE"])
def clear_history():

    with db() as conn:
        conn.execute("DELETE FROM scans")

    return jsonify({
        "message": "History cleared successfully."
    })


# --------------------------------------------------
# FILE SIZE ERROR
# --------------------------------------------------

@app.errorhandler(413)
def too_large(error):

    return jsonify({
        "error": "Image exceeds the 12 MB limit."
    }), 413


# --------------------------------------------------
# START SERVER
# --------------------------------------------------

if __name__ == "__main__":

    init_db()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
