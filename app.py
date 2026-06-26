from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from flask import Flask, flash, redirect, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from xray_model import XRayDiagnosisModel, collect_training_images


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
TRAINING_DIR = BASE_DIR / "data" / "training"
MODEL_PATH = BASE_DIR / "models" / "xray_diagnosis.joblib"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__)
app.config["SECRET_KEY"] = "replace-this-development-secret"

model = XRayDiagnosisModel(MODEL_PATH)


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def save_upload(field_name: str, target_dir: Path) -> Path | None:
    uploaded = request.files.get(field_name)
    if uploaded is None or uploaded.filename == "":
        return None

    if not allowed_file(uploaded.filename):
        raise ValueError("Supported image formats: JPG, PNG, BMP, WEBP.")

    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = secure_filename(uploaded.filename)
    file_path = target_dir / f"{uuid4().hex}_{safe_name}"
    uploaded.save(file_path)
    return file_path


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    image_url = None

    if request.method == "POST":
        try:
            image_path = save_upload("xray", UPLOAD_DIR)
            if image_path is None:
                flash("Upload an X-ray image for analysis.", "error")
                return redirect(url_for("index"))

            prediction = model.predict(image_path)
            image_url = url_for("uploaded_file", filename=image_path.name)
        except (RuntimeError, ValueError) as exc:
            flash(str(exc), "error")

    return render_template(
        "index.html",
        prediction=prediction,
        image_url=image_url,
        labels=model.labels,
        trained_labels=model.trained_labels,
        is_trained=model.is_trained,
    )


@app.route("/train", methods=["GET", "POST"])
def train():
    report = None

    if request.method == "POST":
        diagnosis = request.form.get("diagnosis", "").strip()
        if not diagnosis:
            flash("Enter the diagnosis label for this training image.", "error")
            return redirect(url_for("train"))

        try:
            image_path = save_upload("training_xray", TRAINING_DIR / diagnosis)
            if image_path is None:
                flash("Upload an image for model training.", "error")
                return redirect(url_for("train"))

            samples = collect_training_images(TRAINING_DIR, ALLOWED_EXTENSIONS)
            report = model.fit(samples)
            flash(f"Model updated. Training images used: {report['samples']}.", "success")
        except (RuntimeError, ValueError) as exc:
            flash(str(exc), "error")

    return render_template(
        "train.html",
        report=report,
        labels=model.labels,
        trained_labels=model.trained_labels,
        is_trained=model.is_trained,
        training_dir=TRAINING_DIR,
    )


@app.route("/train-dataset", methods=["POST"])
def train_dataset():
    samples = collect_training_images(TRAINING_DIR, ALLOWED_EXTENSIONS)
    if not samples:
        flash("No training images found in data/training/<diagnosis>/.", "error")
        return redirect(url_for("train"))

    try:
        report = model.fit(samples)
        flash(
            f"Model trained: {report['samples']} images, {report['classes']} classes.",
            "success",
        )
    except RuntimeError as exc:
        flash(str(exc), "error")

    return redirect(url_for("train"))


@app.route("/uploads/<filename>")
def uploaded_file(filename: str):
    return send_from_directory(UPLOAD_DIR, filename)


if __name__ == "__main__":
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    app.run(debug=True)
