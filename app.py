"""Safety Monitoring: aplikasi Streamlit untuk memeriksa pemakaian APD pekerja konstruksi.

Dua mode (dropdown "Mode" di sidebar):
    1. Images : analisis satu foto. Setiap pekerja dinilai lengkap, tidak lengkap,
                atau perlu dicek, lengkap dengan jumlah objek dan laporan CSV.
    2. Video  : seluruh video diproses dulu, lalu diputar mulus beserta suaranya,
                dilengkapi daftar insiden pelanggaran dan linimasa kepatuhan.

Logika ada di folder `safety_app/`; file ini hanya menyusun halaman.

Cara menjalankan:
    streamlit run app.py
"""

import io
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from safety_app import ui
from safety_app.analysis import (
    COMPLETE, INCOMPLETE, STATUS_LABELS, UNCERTAIN, SceneAnalysis, analyze_scene,
)
from safety_app.config import (
    IMAGE_TYPES, IMAGES_DIR, MODEL_FACTS, STATUS_COLORS, VIDEO_TYPES, VIDEOS_DIR,
)
from safety_app.detection import count_by_class, detect, load_model
from safety_app.drawing import draw_raw, draw_scene
from safety_app.video import VideoReport, process_video, video_frame, video_info

MODE_IMAGES = "Images"
MODE_VIDEO = "Video"
MODE_LABELS = {MODE_IMAGES: "🖼️  Images · analisis foto", MODE_VIDEO: "🎬  Video · analisis rekaman"}

SOURCE_SAMPLE = "sample"
SOURCE_UPLOAD = "upload"

STATUS_ORDER = [COMPLETE, UNCERTAIN, INCOMPLETE]  # urutan tumpukan pada grafik


@dataclass(frozen=True)
class Settings:
    """Pilihan pengguna di sidebar."""

    mode: str
    confidence: float
    show_analysis: bool  # True: gambar hasil analisis per pekerja; False: hasil mentah model
    detect_fps: int = 5
    max_seconds: int = 30


@dataclass(frozen=True)
class VideoChoice:
    """Video yang dipilih: contoh dari folder `videos` atau unggahan pengguna."""

    name: str
    key: str  # penanda unik, untuk tahu apakah hasil tersimpan masih cocok
    path: Path | None = None
    upload: object | None = None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def show_sidebar() -> Settings:
    with st.sidebar:
        ui.sidebar_brand()
        mode = st.selectbox("Mode", [MODE_IMAGES, MODE_VIDEO], format_func=MODE_LABELS.get)

        ui.sidebar_label("Deteksi")
        confidence = st.slider(
            "Confidence level", min_value=0.05, max_value=1.0, value=0.15, step=0.05,
            help="Semakin tinggi, semakin ketat: objek lebih sedikit tetapi lebih yakin.",
        )
        show_analysis = st.toggle(
            "Cocokkan helm & vest dengan person", value=True,
            help="Helm/rompi dihubungkan ke pekerja yang memakainya dan setiap pekerja "
            "diberi status. Matikan untuk melihat hasil mentah model pada gambar.",
        )

        detect_fps, max_seconds = 5, 30
        if mode == MODE_VIDEO:
            ui.sidebar_label("Video")
            detect_fps = st.slider(
                "Frame diproses per detik", min_value=1, max_value=30, value=5,
                help="Berapa kali deteksi dijalankan per detik video. Video hasil tetap mulus. "
                "Makin besar, kotak makin akurat mengikuti gerakan tetapi proses makin lama.",
            )
            max_seconds = st.slider(
                "Durasi video diproses (detik)", min_value=10, max_value=300, value=30,
                step=10, help="Dihitung dari awal video. Makin panjang, makin lama menunggu.",
            )

        ui.sidebar_label("Warna kotak")
        ui.legend()
        st.write("")
        with st.expander("Tentang model", icon=":material/info:"):
            ui.model_facts(MODEL_FACTS)
    return Settings(mode, confidence, show_analysis, detect_fps, max_seconds)


# ---------------------------------------------------------------------------
# Bagian yang dipakai kedua mode
# ---------------------------------------------------------------------------
def select_item(state_key: str, value: str) -> None:
    st.session_state[state_key] = value


def gallery(paths: list[Path], state_key: str, thumbnail, describe=None) -> Path:
    """Galeri kartu bergambar; satu kartu dapat dipilih. Mengembalikan path terpilih."""
    names = [path.name for path in paths]
    if st.session_state.get(state_key) not in names:
        st.session_state[state_key] = names[0]

    columns = st.columns(min(len(paths), 4))
    for index, path in enumerate(paths):
        selected = st.session_state[state_key] == path.name
        with columns[index % len(columns)], st.container(border=True):
            st.image(thumbnail(str(path), path.stat().st_mtime), width="stretch")
            label = f"Contoh {path.stem}" if path.stem.isdigit() else path.stem
            st.caption(describe(path) if describe else label)
            st.button(
                "Dipilih" if selected else "Pilih", key=f"{state_key}:{path.name}",
                type="primary" if selected else "secondary",
                icon=":material/check_circle:" if selected else ":material/radio_button_unchecked:",
                width="stretch", on_click=select_item, args=(state_key, path.name),
            )
    return paths[names.index(st.session_state[state_key])]


def sample_files(folder: Path, types: list[str]) -> list[Path]:
    return sorted(path for path in folder.glob("*") if path.suffix[1:].lower() in types)


def source_switch(key: str, sample_label: str, upload_label: str) -> str:
    return st.segmented_control(
        "Sumber", [SOURCE_SAMPLE, SOURCE_UPLOAD], default=SOURCE_SAMPLE, required=True,
        format_func={SOURCE_SAMPLE: sample_label, SOURCE_UPLOAD: upload_label}.get,
        key=key, label_visibility="collapsed",
    )


def compliance_color(value: float | None) -> str:
    if value is None:
        return ui.MUTED
    if value >= 0.999:
        return STATUS_COLORS[COMPLETE]
    return STATUS_COLORS[UNCERTAIN] if value >= 0.5 else STATUS_COLORS[INCOMPLETE]


def to_png(image_rgb: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image_rgb).save(buffer, format="PNG")
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Mode 1: Images
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def image_thumbnail(path: str, modified: float) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.array(ImageOps.fit(image, (400, 225), centering=(0.5, 0.35)))


def choose_image() -> tuple[Image.Image | None, str]:
    """Mengembalikan (gambar, nama file); gambar None jika belum ada yang dipilih."""
    source = source_switch("image_source", ":material/photo_library: Gambar contoh",
                           ":material/upload: Unggah foto")
    if source == SOURCE_UPLOAD:
        uploaded = st.file_uploader("Unggah foto area kerja (JPG/PNG)", type=IMAGE_TYPES)
        if uploaded is None:
            return None, ""
        # exif_transpose: foto dari ponsel diputar sesuai orientasi aslinya
        return ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB"), uploaded.name

    samples = sample_files(IMAGES_DIR, IMAGE_TYPES)
    if not samples:
        return None, ""
    chosen = gallery(samples, "image_choice", image_thumbnail)
    return Image.open(chosen).convert("RGB"), chosen.name


def scene_banner(scene: SceneAnalysis) -> None:
    total = len(scene.workers)
    incomplete, uncertain = scene.count(INCOMPLETE), scene.count(UNCERTAIN)
    if total == 0:
        ui.status_banner("neutral", "Tidak ada pekerja terdeteksi",
                         "Coba gambar lain atau turunkan confidence level di sidebar.")
    elif incomplete:
        parts = [f"{scene.count_missing(item)} pekerja tanpa {item}"
                 for item in ("helm", "rompi") if scene.count_missing(item)]
        ui.status_banner("incomplete",
                         f"{incomplete} dari {total} pekerja tidak memakai APD lengkap",
                         "Ditemukan " + " dan ".join(parts) + ".")
    elif uncertain:
        ui.status_banner("uncertain", f"{uncertain} dari {total} pekerja perlu dicek",
                         "Tidak ada pelanggaran terdeteksi, tetapi helm atau rompi sebagian "
                         "pekerja belum terlihat jelas.")
    else:
        ui.status_banner("complete", "Semua pekerja memakai APD lengkap",
                         f"Helm dan rompi terdeteksi pada {total} dari {total} pekerja.")


def scene_kpis(scene: SceneAnalysis) -> None:
    ui.kpi_cards([
        ("Pekerja", str(len(scene.workers)), "terdeteksi", ui.INK),
        ("Lengkap", str(scene.count(COMPLETE)), "helm dan rompi", STATUS_COLORS[COMPLETE]),
        ("Tidak lengkap", str(scene.count(INCOMPLETE)), "ada APD tidak dipakai",
         STATUS_COLORS[INCOMPLETE]),
        ("Perlu dicek", str(scene.count(UNCERTAIN)), "APD belum terlihat",
         STATUS_COLORS[UNCERTAIN]),
        ("Kepatuhan", ui.format_percent(scene.compliance), "pekerja ber-APD lengkap",
         compliance_color(scene.compliance)),
    ])


def worker_report(scene: SceneAnalysis, file_name: str) -> bytes:
    """Laporan CSV: satu baris per pekerja."""
    state_text = {"worn": "Dipakai", "missing": "Tidak dipakai", "unseen": "Belum terlihat"}
    rows = [{
        "File": file_name,
        "Pekerja": worker.number,
        "Helm": state_text[worker.helmet],
        "Rompi": state_text[worker.vest],
        "Status": STATUS_LABELS[worker.status],
        "Keterangan": worker.summary,
        "Keyakinan person": round(worker.detection.score, 3),
    } for worker in scene.workers]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def image_page(settings: Settings) -> None:
    ui.section("Pilih gambar", "Pakai gambar contoh atau unggah foto area kerja.",
               step="LANGKAH 1")
    image, file_name = choose_image()
    if image is None:
        ui.empty_state("📷", "Belum ada gambar", "Unggah foto JPG atau PNG untuk mulai.")
        return

    started = time.perf_counter()
    detections = detect(load_model(), image, settings.confidence)
    scene = analyze_scene(detections)
    elapsed = time.perf_counter() - started

    original = np.array(image)
    if settings.show_analysis:
        result, counts = draw_scene(original, scene), scene.counts
    else:
        result, counts = draw_raw(original, detections), count_by_class(detections)

    ui.section("Hasil analisis",
               f"{file_name} · dianalisis dalam {ui.format_number(elapsed, 2)} detik",
               step="LANGKAH 2")
    scene_banner(scene)
    scene_kpis(scene)
    st.write("")

    left, right = st.columns([3, 2], gap="large")
    with left:
        tab_result, tab_compare, tab_original = st.tabs([
            ":material/center_focus_strong: Hasil deteksi", ":material/compare: Bandingkan",
            ":material/image: Gambar asli",
        ])
        with tab_result:
            st.image(result, width="stretch")
        with tab_compare:
            before, after = st.columns(2)
            before.image(original, caption="Sebelum", width="stretch")
            after.image(result, caption="Sesudah", width="stretch")
        with tab_original:
            st.image(original, width="stretch")

    with right:
        ui.section("Status per pekerja", "Nomor sesuai label di gambar, urut dari kiri.")
        ui.worker_list(scene.workers)
        ui.section("Jumlah objek", "Hasil analisis" if settings.show_analysis
                   else "Hasil mentah model (pencocokan dimatikan)")
        ui.count_chips(counts)
        st.write("")
        stem = Path(file_name).stem
        download_png, download_csv = st.columns(2)
        download_png.download_button(
            "Gambar hasil", to_png(result), f"hasil_{stem}.png", "image/png",
            icon=":material/download:", width="stretch", on_click="ignore",
        )
        download_csv.download_button(
            "Laporan CSV", worker_report(scene, file_name), f"laporan_{stem}.csv", "text/csv",
            icon=":material/table_view:", width="stretch", on_click="ignore",
            disabled=not scene.workers,
        )


# ---------------------------------------------------------------------------
# Mode 2: Video
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def video_thumbnail(path: str, modified: float) -> np.ndarray:
    frame = video_frame(Path(path), at_second=1.0)
    if frame is None:
        return np.full((225, 400, 3), 40, dtype=np.uint8)
    return np.array(ImageOps.fit(Image.fromarray(frame), (400, 225)))


@st.cache_data(show_spinner=False)
def cached_video_info(path: str, modified: float) -> dict:
    return video_info(Path(path))


def describe_video(path: Path) -> str:
    info = cached_video_info(str(path), path.stat().st_mtime)
    return (f"{path.stem} · {ui.format_time(info['duration'])} · "
            f"{info['width']}×{info['height']}")


def choose_video() -> VideoChoice | None:
    source = source_switch("video_source", ":material/video_library: Video contoh",
                           ":material/upload: Unggah video")
    if source == SOURCE_UPLOAD:
        uploaded = st.file_uploader("Unggah rekaman (MP4, MOV, AVI, MKV)", type=VIDEO_TYPES)
        if uploaded is None:
            return None
        return VideoChoice(uploaded.name, f"upload:{uploaded.file_id}", upload=uploaded)

    samples = sample_files(VIDEOS_DIR, VIDEO_TYPES)
    if not samples:
        return None
    chosen = gallery(samples, "video_choice", video_thumbnail, describe_video)
    return VideoChoice(chosen.stem, f"file:{chosen.name}:{chosen.stat().st_mtime}", path=chosen)


def run_video_analysis(choice: VideoChoice, settings: Settings) -> VideoReport | None:
    """Memproses video sambil menampilkan kemajuan dan pratinjau langsung."""
    started = time.perf_counter()
    with st.status("Menganalisis video...", expanded=True) as status:
        progress = st.progress(0.0, text="Menyiapkan model...")
        preview = st.empty()

        def on_progress(fraction: float, second: float, frame: np.ndarray | None) -> None:
            elapsed = time.perf_counter() - started
            text = f"Detik {ui.format_time(second)} · {fraction:.0%}"
            if fraction > 0.05:
                text += f" · sisa ±{elapsed / fraction * (1 - fraction):.0f} detik"
            progress.progress(min(fraction, 1.0), text=text)
            if frame is not None:
                preview.image(frame, caption="Pratinjau langsung", width=520)

        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                folder = Path(temp_dir)
                path = choice.path
                if path is None:  # unggahan disimpan dulu karena OpenCV butuh file
                    path = folder / f"unggahan{Path(choice.upload.name).suffix}"
                    path.write_bytes(choice.upload.getbuffer())
                report = process_video(
                    path, folder, load_model(), settings.confidence, settings.show_analysis,
                    settings.detect_fps, settings.max_seconds, on_progress,
                )
        except ValueError:
            status.update(label="Video tidak bisa dibaca", state="error", expanded=True)
            st.error("Format video tidak didukung atau file rusak. Coba file lain.")
            return None

        preview.empty()
        status.update(label=f"Analisis selesai dalam {time.perf_counter() - started:.0f} detik",
                      state="complete", expanded=False)
    st.toast("Analisis video selesai", icon="✅")
    return report


def video_banner(report: VideoReport) -> None:
    violation_seconds = sum(1 for s in report.seconds if s.incomplete)
    if report.incidents:
        ui.status_banner(
            "incomplete", f"Pelanggaran APD terjadi di {len(report.incidents)} momen",
            f"{violation_seconds} dari {len(report.seconds)} detik berisi pekerja tanpa APD "
            "lengkap. Putar ulang tiap insiden dari daftar di samping video.",
        )
    elif report.peak_workers == 0:
        ui.status_banner("neutral", "Tidak ada pekerja terdeteksi",
                         "Coba video lain atau turunkan confidence level di sidebar.")
    elif any(s.uncertain for s in report.seconds):
        ui.status_banner("uncertain", "Tidak ada pelanggaran, sebagian APD perlu dicek",
                         "Helm atau rompi sebagian pekerja belum terlihat jelas di beberapa detik.")
    else:
        ui.status_banner("complete", "Tidak ada pelanggaran APD",
                         "Setiap pekerja yang terlihat memakai helm dan rompi.")


def timeline_chart(report: VideoReport) -> alt.Chart:
    rows = [
        {"Detik": stat.second, "Waktu": ui.format_time(stat.second),
         "Status": STATUS_LABELS[status], "Urutan": order, "Pekerja": count}
        for stat in report.seconds
        for order, (status, count) in enumerate(
            ((COMPLETE, stat.complete), (UNCERTAIN, stat.uncertain),
             (INCOMPLETE, stat.incomplete)))
    ]
    bar_width = max(3, min(26, int(900 / max(1, len(report.seconds)))))
    return alt.Chart(pd.DataFrame(rows)).mark_bar(size=bar_width).encode(
        x=alt.X("Detik:Q", title="Detik video",
                scale=alt.Scale(domain=[-0.5, len(report.seconds) - 0.5]),
                axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("Pekerja:Q", stack="zero", title="Jumlah pekerja",
                axis=alt.Axis(tickMinStep=1)),
        color=alt.Color(
            "Status:N", title=None, legend=alt.Legend(orient="top"),
            scale=alt.Scale(domain=[STATUS_LABELS[s] for s in STATUS_ORDER],
                            range=[STATUS_COLORS[s] for s in STATUS_ORDER]),
        ),
        order=alt.Order("Urutan:Q"),
        tooltip=["Waktu", "Status", "Pekerja"],
    ).properties(height=240)


def seconds_report(report: VideoReport, name: str) -> bytes:
    rows = [{
        "Video": name, "Detik": s.second, "Waktu": ui.format_time(s.second),
        "Pekerja": s.workers, "Lengkap": s.complete, "Tidak lengkap": s.incomplete,
        "Perlu dicek": s.uncertain, "Tanpa helm": s.missing_helmet, "Tanpa rompi": s.missing_vest,
    } for s in report.seconds]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def jump_to(second: int) -> None:
    st.session_state["video_start"] = second


def incident_list(report: VideoReport) -> None:
    if not report.incidents:
        ui.empty_state("✅", "Tidak ada insiden", "Tidak ada pekerja tanpa APD lengkap.")
        return
    # Daftar panjang dibuat bisa digulir agar tidak mendorong grafik jauh ke bawah.
    height = 480 if len(report.incidents) > 3 else "content"
    with st.container(height=height, border=False):
        for number, incident in enumerate(report.incidents, start=1):
            with st.container(border=True):
                picture, text = st.columns([2, 3], vertical_alignment="center")
                picture.image(incident.evidence, width="stretch")
                missing = " & ".join(incident.missing) or "APD"
                text.html(
                    f'<div class="sm-incident-title">Insiden {number} · '
                    f'{ui.format_time(incident.start)}–{ui.format_time(incident.end + 1)}</div>'
                    f'<div class="sm-incident-text">Tanpa {missing} · '
                    f'{incident.peak_workers} pekerja</div>'
                )
                text.button(
                    f"Putar {ui.format_time(incident.start)}", key=f"jump:{number}",
                    icon=":material/play_circle:", on_click=jump_to, args=(incident.start,),
                )


def video_results(report: VideoReport, name: str) -> None:
    violation_seconds = sum(1 for s in report.seconds if s.incomplete)
    ui.section("Hasil analisis", f"{name} · {ui.format_time(report.duration)} dianalisis",
               step="LANGKAH 2")
    video_banner(report)
    ui.kpi_cards([
        ("Durasi", ui.format_time(report.duration), "dianalisis", ui.INK),
        ("Pekerja", str(report.peak_workers), "terbanyak dalam 1 detik", ui.INK),
        ("Insiden", str(len(report.incidents)), "rentang pelanggaran",
         STATUS_COLORS[INCOMPLETE] if report.incidents else STATUS_COLORS[COMPLETE]),
        ("Detik pelanggaran", str(violation_seconds), f"dari {len(report.seconds)} detik",
         STATUS_COLORS[INCOMPLETE] if violation_seconds else STATUS_COLORS[COMPLETE]),
        ("Kepatuhan", ui.format_percent(report.compliance), "rata-rata pengamatan",
         compliance_color(report.compliance)),
    ])
    st.write("")

    player, side = st.columns([2, 3] if report.is_portrait else [3, 2], gap="large")
    with player:
        st.video(report.video, format="video/mp4", autoplay=True,
                 start_time=st.session_state.get("video_start", 0))
        if not report.has_audio:
            st.caption("Video asli tidak memiliki suara.")
        download_video, download_csv = st.columns(2)
        download_video.download_button(
            "Video hasil", report.video, f"hasil_{name}.mp4", "video/mp4",
            icon=":material/download:", width="stretch", on_click="ignore",
        )
        download_csv.download_button(
            "Laporan per detik", seconds_report(report, name), f"laporan_{name}.csv",
            "text/csv", icon=":material/table_view:", width="stretch", on_click="ignore",
        )
    with side:
        ui.section("Insiden pelanggaran", "Klik Putar untuk melompat ke momennya.")
        incident_list(report)

    ui.section("Linimasa kepatuhan", "Kondisi terburuk tiap detik: berapa pekerja lengkap, "
               "perlu dicek, dan tidak lengkap.")
    st.altair_chart(timeline_chart(report), width="stretch")
    ui.section("Jumlah objek terbanyak dalam satu frame")
    ui.count_chips(report.max_counts)


def video_page(settings: Settings) -> None:
    ui.section("Pilih video", "Video contoh tersimpan di aplikasi, atau unggah rekaman sendiri.",
               step="LANGKAH 1")
    choice = choose_video()
    if choice is None:
        ui.empty_state("🎬", "Belum ada video", "Unggah rekaman untuk mulai.")
        return

    if choice.path is not None:
        duration = cached_video_info(str(choice.path), choice.path.stat().st_mtime)["duration"]
        planned = min(duration, settings.max_seconds)
        plan = (f"Akan dianalisis {planned:.0f} detik pertama · sekitar "
                f"{planned * settings.detect_fps:.0f} kali deteksi")
    else:
        plan = f"Akan dianalisis maksimal {settings.max_seconds} detik pertama"

    button, caption = st.columns([1, 3], vertical_alignment="center")
    clicked = button.button("Proses video", type="primary", icon=":material/play_arrow:",
                            width="stretch")
    caption.caption(plan + ". Ubah di sidebar.")

    # Hasil disimpan per kombinasi pilihan agar tidak diproses ulang saat halaman dimuat ulang.
    request = (choice.key, settings.confidence, settings.show_analysis,
               settings.detect_fps, settings.max_seconds)
    if clicked:
        report = run_video_analysis(choice, settings)
        if report is not None:
            st.session_state["video_report"] = (request, report)
            st.session_state["video_start"] = 0

    saved = st.session_state.get("video_report")
    if saved is None:
        ui.empty_state("▶️", "Belum ada hasil",
                       "Klik Proses video. Hasilnya diputar setelah proses selesai.")
    elif saved[0] != request:
        st.info("Video atau pengaturan berubah sejak analisis terakhir. "
                "Klik **Proses video** untuk memperbarui hasil.", icon=":material/refresh:")
    else:
        video_results(saved[1], choice.name)


# ---------------------------------------------------------------------------
# Titik masuk
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Safety Monitoring · Deteksi APD", page_icon="🦺",
                       layout="wide", initial_sidebar_state="auto")
    ui.inject_css()
    settings = show_sidebar()
    ui.hero([("85%", "mAP50 validasi"), ("5", "kelas objek"), ("CPU", "ONNX Runtime")])

    if settings.mode == MODE_VIDEO:
        video_page(settings)
    else:
        image_page(settings)
    ui.footer()


main()
