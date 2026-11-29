"""Memproses video: deteksi, video hasil bersuara, dan laporan per detik.

Modul ini tidak memakai Streamlit. Kemajuan proses dilaporkan lewat fungsi
`on_progress` yang dikirim oleh aplikasi.
"""

import subprocess
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from .analysis import COMPLETE, INCOMPLETE, UNCERTAIN, SceneAnalysis, analyze_scene
from .config import FALLBACK_VIDEO_FPS, MAX_OUTPUT_SIDE
from .detection import count_by_class, detect
from .drawing import draw_raw, draw_scene

THUMBNAIL_SIDE = 480  # ukuran sisi terpanjang gambar bukti insiden


@dataclass(frozen=True)
class SecondStat:
    """Kondisi terburuk dalam satu detik video."""

    second: int
    workers: int
    complete: int
    incomplete: int
    uncertain: int
    missing_helmet: int
    missing_vest: int


@dataclass(frozen=True)
class Incident:
    """Rentang detik berturut-turut yang berisi pekerja tanpa APD lengkap."""

    start: int
    end: int
    peak_workers: int  # jumlah pekerja tidak lengkap terbanyak dalam rentang ini
    missing: tuple[str, ...]  # perlengkapan yang tidak dipakai, contoh ("rompi",)
    evidence: bytes  # gambar JPEG dari detik terburuk
    evidence_second: int


@dataclass
class VideoReport:
    """Hasil lengkap pemrosesan satu video."""

    video: bytes  # MP4 H.264 berisi kotak deteksi
    has_audio: bool
    is_portrait: bool
    duration: float  # detik yang dianalisis
    seconds: list[SecondStat]
    incidents: list[Incident]
    max_counts: Counter  # jumlah terbanyak tiap kelas dalam satu frame
    observations: int = 0  # total pengamatan pekerja (pekerja x frame yang dideteksi)
    complete_observations: int = 0

    @property
    def compliance(self) -> float | None:
        if not self.observations:
            return None
        return self.complete_observations / self.observations

    @property
    def peak_workers(self) -> int:
        return max((s.workers for s in self.seconds), default=0)


@dataclass
class _Tracker:
    """Mengumpulkan statistik selama video diproses."""

    fps: float
    worst: dict[int, tuple[tuple[int, int], SecondStat]] = field(default_factory=dict)
    evidence: dict[int, bytes] = field(default_factory=dict)
    max_counts: Counter = field(default_factory=Counter)
    observations: int = 0
    complete_observations: int = 0

    def add(self, index: int, scene: SceneAnalysis, counts: Counter, annotated_rgb) -> None:
        second = int(index / self.fps)
        stat = SecondStat(
            second, len(scene.workers), scene.count(COMPLETE), scene.count(INCOMPLETE),
            scene.count(UNCERTAIN), scene.count_missing("helm"), scene.count_missing("rompi"),
        )
        self.max_counts |= counts  # simpan nilai terbesar tiap kelas
        self.observations += stat.workers
        self.complete_observations += stat.complete

        severity = (stat.incomplete, stat.workers)  # makin besar makin buruk
        if second not in self.worst or severity > self.worst[second][0]:
            self.worst[second] = (severity, stat)
            if stat.incomplete:
                self.evidence[second] = _to_jpeg(annotated_rgb)

    def seconds(self) -> list[SecondStat]:
        return [self.worst[s][1] for s in sorted(self.worst)]

    def incidents(self) -> list[Incident]:
        """Menggabungkan detik-detik pelanggaran yang berurutan menjadi insiden."""
        groups: list[list[SecondStat]] = []
        for stat in self.seconds():
            if not stat.incomplete:
                continue
            if groups and stat.second - groups[-1][-1].second <= 1:
                groups[-1].append(stat)
            else:
                groups.append([stat])

        incidents = []
        for group in groups:
            worst = max(group, key=lambda s: (s.incomplete, s.workers))
            missing = []
            if any(s.missing_helmet for s in group):
                missing.append("helm")
            if any(s.missing_vest for s in group):
                missing.append("rompi")
            incidents.append(Incident(
                group[0].second, group[-1].second, worst.incomplete, tuple(missing),
                self.evidence[worst.second], worst.second,
            ))
        return incidents


def _to_jpeg(image_rgb: np.ndarray) -> bytes:
    scale = min(1.0, THUMBNAIL_SIDE / max(image_rgb.shape[:2]))
    small = cv2.resize(image_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", small[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
    return data.tobytes() if ok else b""


def video_info(path: Path) -> dict:
    """Durasi (detik), ukuran, dan FPS sebuah video."""
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or FALLBACK_VIDEO_FPS
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    return {"duration": frames / fps if frames > 0 else 0.0, "width": width,
            "height": height, "fps": fps}


def video_frame(path: Path, at_second: float = 1.0) -> np.ndarray | None:
    """Satu frame (RGB) pada detik tertentu, untuk gambar pratinjau."""
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_MSEC, at_second * 1000)
    success, frame = capture.read()
    capture.release()
    return frame[..., ::-1].copy() if success else None


def _limit_size(frame: np.ndarray) -> np.ndarray:
    """Memperkecil frame jika sisi terpanjangnya melebihi MAX_OUTPUT_SIDE."""
    scale = MAX_OUTPUT_SIDE / max(frame.shape[:2])
    if scale >= 1:
        return frame
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _open_writer(path: Path, frame: np.ndarray, fps: float):
    """Penulis video H.264, format yang bisa diputar langsung di browser."""
    height, width = frame.shape[:2]
    writer = imageio_ffmpeg.write_frames(
        str(path), size=(width, height), fps=fps, codec="libx264", pix_fmt_in="rgb24",
        macro_block_size=2,  # H.264 butuh lebar & tinggi genap
        quality=None, output_params=["-preset", "veryfast", "-crf", "23"],
    )
    writer.send(None)  # wajib sebelum mengirim frame pertama
    return writer


def _add_audio(silent_path: Path, source_path: Path, output_path: Path, duration: float) -> bool:
    """Menggabungkan suara video asli ke video hasil. False jika gagal."""
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-i", str(silent_path), "-i", str(source_path),
        "-map", "0:v:0", "-map", "1:a:0?",  # '?': tidak masalah jika video asli tanpa suara
        "-c:v", "copy", "-c:a", "aac", "-t", f"{duration:.3f}",
        "-movflags", "+faststart",  # agar browser bisa langsung memutar
        str(output_path),
    ]
    return subprocess.run(command, capture_output=True).returncode == 0


def _has_audio_stream(path: Path) -> bool:
    """True jika file video berisi jalur suara."""
    probe = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
        capture_output=True, text=True, errors="ignore",
    )
    return "Audio:" in probe.stderr


ProgressCallback = Callable[[float, float, np.ndarray | None], None]


def process_video(
    source_path: Path,
    work_dir: Path,
    model,
    confidence: float,
    show_analysis: bool,
    detect_fps: int,
    max_seconds: int,
    on_progress: ProgressCallback | None = None,
) -> VideoReport:
    """Memproses video dari awal sampai siap diputar.

    Semua frame ditulis agar video hasil mulus, tetapi deteksi hanya dijalankan
    `detect_fps` kali per detik; kotak terakhir dipakai untuk frame di antaranya.
    `on_progress(bagian_selesai, detik_video, pratinjau_rgb)` dipanggil berkala.
    """
    capture = cv2.VideoCapture(str(source_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or FALLBACK_VIDEO_FPS
    detect_every = max(1, round(fps / detect_fps))
    total_frames = int(max_seconds * fps)
    video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if video_frames > 0:
        total_frames = min(total_frames, video_frames)

    tracker = _Tracker(fps)
    silent_path = work_dir / "tanpa_suara.mp4"
    final_path = work_dir / "hasil.mp4"
    detections: list = []  # hasil deteksi terakhir, dipakai sampai deteksi berikutnya
    scene = analyze_scene(detections)
    writer = None
    frames_written = 0
    is_portrait = False

    try:
        for index in range(total_frames):
            success, frame = capture.read()
            if not success:  # video habis
                break
            frame = _limit_size(frame)  # BGR, untuk model
            frame_rgb = frame[..., ::-1]  # RGB, untuk digambar

            is_detection_frame = index % detect_every == 0
            if is_detection_frame:
                detections = detect(model, frame, confidence)
                scene = analyze_scene(detections)

            if show_analysis:
                annotated = draw_scene(frame_rgb, scene)
            else:
                annotated = draw_raw(frame_rgb, detections)

            if is_detection_frame:
                counts = scene.counts if show_analysis else count_by_class(detections)
                tracker.add(index, scene, counts, annotated)

            if writer is None:
                writer = _open_writer(silent_path, annotated, fps)
                is_portrait = annotated.shape[0] > annotated.shape[1]
            writer.send(np.ascontiguousarray(annotated))
            frames_written += 1

            if on_progress and is_detection_frame:
                show_preview = index % max(1, round(fps)) < detect_every  # sekitar 1x per detik
                on_progress((index + 1) / total_frames, index / fps,
                            annotated if show_preview else None)
    finally:
        capture.release()
        if writer is not None:
            writer.close()

    if frames_written == 0:
        raise ValueError("Video tidak bisa dibaca.")

    duration = frames_written / fps
    merged = _add_audio(silent_path, source_path, final_path, duration)
    result_path = final_path if merged else silent_path
    return VideoReport(
        video=result_path.read_bytes(),
        has_audio=merged and _has_audio_stream(final_path),
        is_portrait=is_portrait,
        duration=duration,
        seconds=tracker.seconds(),
        incidents=tracker.incidents(),
        max_counts=tracker.max_counts,
        observations=tracker.observations,
        complete_observations=tracker.complete_observations,
    )
