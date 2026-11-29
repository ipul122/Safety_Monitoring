"""Memuat model dan menjalankan deteksi objek."""

from collections import Counter
from dataclasses import dataclass

import streamlit as st
from ultralytics import YOLO

from .config import MODEL_IMAGE_SIZE, MODEL_PATH


@dataclass(frozen=True)
class Detection:
    """Satu objek hasil deteksi."""

    name: str  # nama kelas, contoh "helmet"
    score: float  # tingkat keyakinan model, 0-1
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 (piksel)


@st.cache_resource(show_spinner="Memuat model...")
def load_model() -> YOLO:
    """Memuat model ONNX sekali saja, lalu dipakai ulang oleh semua pengguna."""
    return YOLO(str(MODEL_PATH), task="detect")


def detect(model: YOLO, image, confidence: float) -> list[Detection]:
    """Mendeteksi objek pada gambar PIL (RGB) atau frame video (array BGR)."""
    result = model.predict(image, conf=confidence, imgsz=MODEL_IMAGE_SIZE, verbose=False)[0]
    boxes = result.boxes
    return [
        Detection(result.names[int(class_id)], float(score), tuple(box))
        for box, class_id, score in zip(
            boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()
        )
    ]


def count_by_class(detections: list[Detection]) -> Counter:
    """Menghitung jumlah objek tiap kelas."""
    return Counter(d.name for d in detections)
