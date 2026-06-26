from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_LABELS = [
    "Normal",
    "Pneumonia",
    "Tuberculosis",
    "COVID-19 changes",
    "Atelectasis",
    "Pleural effusion",
    "Cardiomegaly",
]


@dataclass(frozen=True)
class Prediction:
    diagnosis: str
    confidence: float
    probabilities: list[dict[str, float | str]]


def collect_training_images(
    training_dir: Path,
    allowed_extensions: set[str],
) -> list[tuple[Path, str]]:
    samples: list[tuple[Path, str]] = []
    if not training_dir.exists():
        return samples

    for diagnosis_dir in sorted(training_dir.iterdir()):
        if not diagnosis_dir.is_dir():
            continue

        diagnosis = diagnosis_dir.name
        for image_path in sorted(diagnosis_dir.rglob("*")):
            if image_path.suffix.lower() in allowed_extensions:
                samples.append((image_path, diagnosis))

    return samples


class XRayDiagnosisModel:
    def __init__(self, model_path: Path, labels: Iterable[str] | None = None):
        self.model_path = model_path
        self.default_labels = list(labels or DEFAULT_LABELS)
        self.labels = self.default_labels.copy()
        self.trained_labels: list[str] = []
        self.pipeline: Pipeline | None = None
        self._load()

    @property
    def is_trained(self) -> bool:
        return self.pipeline is not None and len(self.trained_labels) >= 2

    def _load(self) -> None:
        if not self.model_path.exists():
            return

        payload = joblib.load(self.model_path)
        self.pipeline = payload["pipeline"]
        self.labels = payload["labels"]
        self.trained_labels = payload.get("trained_labels", [])

    def _save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "labels": self.labels,
                "trained_labels": self.trained_labels,
            },
            self.model_path,
        )

    def _create_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SGDClassifier(
                        loss="log_loss",
                        penalty="elasticnet",
                        alpha=0.0005,
                        l1_ratio=0.15,
                        random_state=42,
                        max_iter=1000,
                        tol=1e-3,
                    ),
                ),
            ]
        )

    def extract_features(self, image_path: Path) -> np.ndarray:
        image = Image.open(image_path)
        image = ImageOps.exif_transpose(image).convert("L")
        image = ImageOps.autocontrast(image)
        image = image.resize((96, 96), Image.Resampling.BILINEAR)

        pixels = np.asarray(image, dtype=np.float32) / 255.0
        hist, _ = np.histogram(pixels, bins=32, range=(0.0, 1.0), density=True)
        vertical_profile = pixels.mean(axis=0)
        horizontal_profile = pixels.mean(axis=1)
        center_crop = pixels[24:72, 24:72]

        summary = np.array(
            [
                pixels.mean(),
                pixels.std(),
                pixels.min(),
                pixels.max(),
                center_crop.mean(),
                center_crop.std(),
            ],
            dtype=np.float32,
        )

        return np.concatenate(
            [
                pixels.flatten(),
                hist.astype(np.float32),
                vertical_profile.astype(np.float32),
                horizontal_profile.astype(np.float32),
                summary,
            ]
        )

    def fit(self, samples: list[tuple[Path, str]]) -> dict[str, int | list[str]]:
        if not samples:
            raise RuntimeError("No training data found.")

        sample_labels = sorted({label for _, label in samples})
        if len(sample_labels) < 2:
            raise RuntimeError("Training requires images for at least two different diagnoses.")

        x = np.vstack([self.extract_features(path) for path, _ in samples])
        y = np.array([label for _, label in samples])

        self.trained_labels = sample_labels
        self.labels = sorted(set(self.default_labels).union(sample_labels))
        self.pipeline = self._create_pipeline()

        scaler: StandardScaler = self.pipeline.named_steps["scaler"]
        classifier: SGDClassifier = self.pipeline.named_steps["classifier"]
        scaler.fit(x)
        classifier.partial_fit(scaler.transform(x), y, classes=np.array(self.trained_labels))

        self._save()
        return {
            "samples": len(samples),
            "classes": len(sample_labels),
            "labels": self.trained_labels,
        }

    def predict(self, image_path: Path) -> Prediction:
        if not self.is_trained or self.pipeline is None:
            raise RuntimeError(
                "Model is not trained yet. Add images for at least two diagnoses on the training page."
            )

        features = self.extract_features(image_path).reshape(1, -1)

        try:
            probabilities = self.pipeline.predict_proba(features)[0]
            classes = self.pipeline.named_steps["classifier"].classes_
        except NotFittedError as exc:
            raise RuntimeError(
                "The model file exists, but the classifier is not ready for prediction."
            ) from exc

        ranked = sorted(
            [
                {
                    "diagnosis": str(diagnosis),
                    "probability": round(float(probability) * 100, 2),
                }
                for diagnosis, probability in zip(classes, probabilities)
            ],
            key=lambda item: float(item["probability"]),
            reverse=True,
        )
        top = ranked[0]

        return Prediction(
            diagnosis=str(top["diagnosis"]),
            confidence=float(top["probability"]),
            probabilities=ranked,
        )
