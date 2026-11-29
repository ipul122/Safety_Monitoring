"""Pengaturan dan konstanta aplikasi."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- Model -------------------------------------------------------------------
MODEL_PATH = ROOT / "src" / "safety_monitoring" / "model" / "best.onnx"
# Harus sama dengan `imgsz` saat ekspor ONNX (convert.py), karena input ONNX-nya tetap.
MODEL_IMAGE_SIZE = 640

# Ringkasan hasil evaluasi model (dari notebook pelatihan, data validasi).
MODEL_FACTS = {
    "Arsitektur": "YOLO26s",
    "Parameter": "9,95 juta",
    "mAP50": "85,0%",
    "Precision": "80,3%",
    "Recall": "81,0%",
    "Data latih": "905 gambar",
}

# --- Data contoh -------------------------------------------------------------
IMAGES_DIR = ROOT / "images"
VIDEOS_DIR = ROOT / "videos"
IMAGE_TYPES = ["jpg", "jpeg", "png"]
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv"]

# --- Video -------------------------------------------------------------------
MAX_OUTPUT_SIDE = 1280  # video besar diperkecil agar proses & pemutaran ringan
FALLBACK_VIDEO_FPS = 25  # dipakai jika FPS video tidak terbaca

# --- Analisis ----------------------------------------------------------------
# Helm/rompi dianggap milik seorang pekerja jika minimal sekian bagian
# kotaknya berada di dalam kotak pekerja tersebut.
MIN_INSIDE_RATIO = 0.6

# --- Warna -------------------------------------------------------------------
# Warna kotak per kelas: helm merah, person kuning, vest biru.
CLASS_COLORS = {
    "helmet": "#FF0000",
    "person": "#FFFF00",
    "vest": "#0000FF",
    "no-helmet": "#FF8C00",
    "no-vest": "#C800C8",
}
DEFAULT_CLASS_COLOR = "#00C800"

# Warna status kepatuhan pekerja.
STATUS_COLORS = {
    "complete": "#15803D",  # hijau: APD lengkap
    "incomplete": "#DC2626",  # merah: ada APD yang tidak dipakai
    "uncertain": "#B45309",  # jingga tua: APD belum terlihat jelas
}

# Nama kelas yang ditampilkan di aplikasi, urutan tetap.
CLASS_LABELS = {
    "helmet": "Helm",
    "vest": "Vest",
    "person": "Person",
    "no-helmet": "Tanpa helm",
    "no-vest": "Tanpa vest",
}


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    """'#FF8C00' -> (255, 140, 0)."""
    color = color.lstrip("#")
    return tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))
