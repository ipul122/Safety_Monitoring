"""Menggambar kotak dan label deteksi pada gambar."""

import cv2
import numpy as np

from .analysis import SceneAnalysis
from .config import CLASS_COLORS, DEFAULT_CLASS_COLOR, STATUS_COLORS, hex_to_rgb
from .detection import Detection

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _style(image: np.ndarray) -> tuple[int, float, int]:
    """Ketebalan garis, ukuran huruf, dan jarak tepi label sesuai ukuran gambar."""
    longest_side = max(image.shape[:2])
    thickness = max(1, round(longest_side / 800))  # tipis; ikut menebal di gambar besar
    font_scale = max(0.42, longest_side / 1900)
    padding = max(2, round(longest_side / 400))
    return thickness, font_scale, padding


def _draw_label(image, text, x, y, color, font_scale, padding) -> None:
    """Label kecil berlatar warna; tepi bawahnya di `y`, tetap di dalam gambar."""
    (text_width, text_height), baseline = cv2.getTextSize(text, FONT, font_scale, 1)
    height = text_height + baseline + 2 * padding
    top = int(min(max(0, y - height), image.shape[0] - height))
    left = int(min(max(0, x), max(0, image.shape[1] - text_width - 2 * padding)))
    cv2.rectangle(image, (left, top), (left + text_width + 2 * padding, top + height), color, -1)

    is_bright = sum(color) / 3 > 150
    text_color = (20, 23, 31) if is_bright else (255, 255, 255)
    cv2.putText(
        image, text, (left + padding, top + padding + text_height),
        FONT, font_scale, text_color, 1, cv2.LINE_AA,
    )


def _draw_box(image, detection: Detection, color, thickness) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(value) for value in detection.box)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    return x1, y1, x2, y2


def draw_raw(image_rgb: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Hasil mentah model: setiap kotak diberi nama kelas dan skornya."""
    image = np.ascontiguousarray(image_rgb).copy()
    thickness, font_scale, padding = _style(image)
    labels = []
    for detection in detections:
        color = hex_to_rgb(CLASS_COLORS.get(detection.name, DEFAULT_CLASS_COLOR))
        x1, y1, _, _ = _draw_box(image, detection, color, thickness)
        labels.append((f"{detection.name} {detection.score:.2f}", x1, y1, color))
    for text, x, y, color in labels:
        _draw_label(image, text, x, y, color, font_scale, padding)
    return image


def draw_scene(image_rgb: np.ndarray, scene: SceneAnalysis) -> np.ndarray:
    """Hasil analisis: kotak APD, kotak pekerja, dan status tiap pekerja.

    Label pekerja ditaruh di tepi bawah kotaknya (agar tidak menutupi label helm
    di atas kepala) dan diberi warna sesuai statusnya.
    """
    image = np.ascontiguousarray(image_rgb).copy()
    thickness, font_scale, padding = _style(image)
    labels = []  # digambar setelah semua kotak, agar teks tidak tertimpa garis

    for item in scene.equipment:
        color = hex_to_rgb(CLASS_COLORS.get(item.name, DEFAULT_CLASS_COLOR))
        x1, y1, _, _ = _draw_box(image, item, color, thickness)
        labels.append((f"{item.name} {item.score:.2f}", x1, y1, color))

    for worker in scene.workers:
        x1, _, _, y2 = _draw_box(image, worker.detection, hex_to_rgb(CLASS_COLORS["person"]),
                                 thickness)
        status_color = hex_to_rgb(STATUS_COLORS[worker.status])
        labels.append((f"#{worker.number} {worker.short_label}", x1, y2, status_color))

    for text, x, y, color in labels:
        _draw_label(image, text, x, y, color, font_scale, padding)
    return image
