"""Tampilan: CSS dan komponen HTML kecil di atas Streamlit.

Semua komponen di sini hanya menampilkan data; tidak ada logika deteksi.
"""

from base64 import b64encode
from collections import Counter
from html import escape

import streamlit as st

from .analysis import COMPLETE, INCOMPLETE, MISSING, UNCERTAIN, UNSEEN, WORN, Worker
from .config import CLASS_COLORS, CLASS_LABELS, STATUS_COLORS

INK = "#1A1D24"
MUTED = "#5F6673"
NEUTRAL = "#5F6673"

# Ikon helm proyek (Lucide "hard-hat", lisensi ISC). Dipasang lewat CSS karena
# Streamlit membuang <svg> dan gambar data: dari HTML st.html.
_HARD_HAT_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#fff" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M10 10V5a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v5"/>'
    '<path d="M14 6a6 6 0 0 1 6 6v3"/><path d="M4 15v-3a6 6 0 0 1 6-6"/>'
    '<rect x="2" y="15" width="20" height="4" rx="1"/></svg>'
)
_HARD_HAT_URL = f"data:image/svg+xml;base64,{b64encode(_HARD_HAT_SVG.encode()).decode()}"
LOGO_CSS = (
    "<style>.sm-logo, .sm-side-logo { background-image: url('" + _HARD_HAT_URL + "'), "
    "linear-gradient(145deg, #F26B1D, #C2410C); background-repeat: no-repeat; "
    "background-position: center; background-size: 56%, cover; }</style>"
)

CSS = """
<style>
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { padding-top: 2.2rem; max-width: 1380px; }
[data-testid="stImage"] img { border-radius: 12px; }
/* Foto vertikal tidak dibiarkan terlalu tinggi */
[data-testid="stTabs"] [data-testid="stImage"] img {
  max-height: 78vh; width: auto !important; max-width: 100%; margin: 0 auto; display: block;
}
[data-testid="stVideo"] video, video { border-radius: 14px; }

/* ---------- Hero ---------- */
.sm-hero {
  position: relative; overflow: hidden; border-radius: 22px; padding: 30px 34px 38px;
  color: #F5F3EE; display: flex; justify-content: space-between; align-items: center;
  gap: 24px; flex-wrap: wrap;
  background:
    radial-gradient(circle at 88% 15%, rgba(242,107,29,.42), transparent 42%),
    linear-gradient(120deg, #151922 0%, #1E2430 58%, #2B2119 100%);
  box-shadow: 0 18px 40px -24px rgba(21,25,34,.6);
}
.sm-hero::after {
  content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 9px;
  background: repeating-linear-gradient(135deg, #F26B1D 0 16px, #151922 16px 32px);
}
.sm-hero-brand { display: flex; gap: 18px; align-items: center; max-width: 760px; }
.sm-logo {
  width: 62px; height: 62px; border-radius: 18px; flex: none; display: grid; place-items: center;
  background: linear-gradient(145deg, #F26B1D, #C2410C);
  box-shadow: 0 10px 24px -10px rgba(242,107,29,.8);
}
.sm-eyebrow { font-size: .76rem; letter-spacing: .16em; font-weight: 700; color: #F9A15C; }
.sm-title {
  font-family: 'Plus Jakarta Sans', sans-serif; font-size: 2.4rem; font-weight: 700;
  line-height: 1.05; margin: 4px 0 6px; color: #F5F3EE;
}
.sm-subtitle { font-size: 1rem; color: #C9CEDA; line-height: 1.5; }
.sm-hero-stats { display: flex; gap: 10px; flex-wrap: wrap; }
.sm-hero-stat {
  background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14);
  border-radius: 14px; padding: 10px 16px; min-width: 112px;
}
.sm-hero-stat b { display: block; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.45rem; }
.sm-hero-stat span { font-size: .76rem; color: #AEB5C4; }

/* ---------- Judul bagian ---------- */
.sm-section { margin: 22px 0 6px; }
.sm-step {
  font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; color: #C2410C;
  font-size: .78rem; letter-spacing: .14em;
}
.sm-section-title { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.35rem; font-weight: 700; }
.sm-section-caption { color: #5F6673; font-size: .92rem; margin-top: 2px; }

/* ---------- Banner status ---------- */
.sm-banner {
  display: flex; gap: 16px; align-items: center; padding: 18px 22px;
  border-radius: 18px; border: 1px solid; margin: 6px 0 4px;
}
.sm-banner.complete   { background: #E8F5EC; border-color: #B5DEC2; color: #14532D; }
.sm-banner.incomplete { background: #FDECEC; border-color: #F3C1C1; color: #7F1D1D; }
.sm-banner.uncertain  { background: #FDF3E3; border-color: #EFD2A4; color: #78350F; }
.sm-banner.neutral    { background: #EFEDE7; border-color: #DDD7CB; color: #3A3F4B; }
.sm-banner-icon {
  width: 48px; height: 48px; border-radius: 14px; flex: none; display: grid; place-items: center;
  font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 1.5rem;
  color: #fff; background: var(--tone);
}
.sm-banner-title { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.3rem; font-weight: 700; }
.sm-banner-text { font-size: .95rem; margin-top: 2px; }

/* ---------- Kartu angka ---------- */
.sm-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }
.sm-kpi {
  position: relative; overflow: hidden; background: #FFFDF8; border: 1px solid #DDD7CB;
  border-radius: 16px; padding: 14px 16px 14px 20px;
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
}
.sm-kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: var(--tone); }
.sm-kpi-label { font-size: .74rem; letter-spacing: .08em; text-transform: uppercase; color: #5F6673; font-weight: 700; }
.sm-kpi-value {
  font-family: 'Plus Jakarta Sans', sans-serif; font-size: 2.05rem; font-weight: 700;
  line-height: 1.1; color: var(--tone);
}
.sm-kpi-note { font-size: .8rem; color: #5F6673; }

/* ---------- Daftar pekerja ---------- */
.sm-workers { display: flex; flex-direction: column; gap: 10px; }
.sm-worker {
  display: flex; align-items: center; gap: 14px; background: #FFFDF8;
  border: 1px solid #DDD7CB; border-left: 6px solid var(--tone); border-radius: 14px; padding: 12px 14px;
}
.sm-worker-num {
  width: 40px; height: 40px; border-radius: 11px; flex: none; display: grid; place-items: center;
  background: #1A1D24; color: #F5F3EE; font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700;
}
.sm-worker-main { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 6px; }
.sm-worker-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.sm-worker-title { font-weight: 700; }
.sm-worker-sub { font-size: .8rem; color: #5F6673; }
.sm-items { display: flex; gap: 6px; flex-wrap: wrap; }
.sm-item { font-size: .78rem; padding: 2px 9px; border-radius: 999px; font-weight: 600; }
.sm-item.worn    { background: #E8F5EC; color: #166534; }
.sm-item.missing { background: #FDECEC; color: #991B1B; }
.sm-item.unseen  { background: #FDF3E3; color: #92400E; }
.sm-pill {
  font-size: .78rem; font-weight: 700; padding: 5px 11px; border-radius: 999px;
  color: #fff; background: var(--tone); white-space: nowrap;
}
.sm-note { font-size: .8rem; color: #5F6673; margin-top: 8px; }

/* ---------- Chip jumlah objek ---------- */
.sm-chips { display: flex; flex-wrap: wrap; gap: 8px; }
.sm-chip {
  display: inline-flex; align-items: center; gap: 8px; background: #FFFDF8;
  border: 1px solid #DDD7CB; border-radius: 999px; padding: 6px 13px; font-size: .88rem;
}
.sm-chip i { width: 12px; height: 12px; border-radius: 3px; background: var(--c); border: 1px solid rgba(0,0,0,.25); }
.sm-chip b { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.02rem; }

/* ---------- Keadaan kosong & kartu insiden ---------- */
.sm-empty {
  border: 2px dashed #D3CCBD; border-radius: 18px; padding: 34px 24px; text-align: center;
  color: #5F6673; background: rgba(255,253,248,.7);
}
.sm-empty-icon { font-size: 2rem; }
.sm-empty-title { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 1.15rem; color: #1A1D24; margin: 6px 0 2px; }
.sm-incident-title { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 1.02rem; }
.sm-incident-text { font-size: .85rem; color: #5F6673; }

/* ---------- Sidebar ---------- */
.sm-side-brand {
  display: flex; align-items: center; gap: 12px; padding-bottom: 16px;
  border-bottom: 1px solid #323A4B;
}
.sm-side-logo {
  width: 40px; height: 40px; border-radius: 12px; flex: none; display: grid; place-items: center;
  background: linear-gradient(145deg, #F26B1D, #C2410C);
}
.sm-side-name { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 1.08rem; color: #F5F3EE; }
.sm-side-tag { font-size: .76rem; color: #9AA3B5; }
.sm-side-label {
  font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: #F9A15C;
  font-weight: 700; margin-top: 10px;
}
.sm-legend { display: grid; grid-template-columns: 1fr 1fr; gap: 8px 10px; font-size: .84rem; color: #D5D9E2; }
.sm-legend span { display: flex; align-items: center; gap: 8px; }
.sm-legend i { width: 13px; height: 13px; border-radius: 3px; background: var(--c); flex: none; }
.sm-facts { display: grid; grid-template-columns: auto 1fr; gap: 4px 12px; font-size: .84rem; }
.sm-facts span { color: #9AA3B5; }
.sm-facts b { color: #ECE9E2; font-weight: 600; text-align: right; }

/* ---------- Footer ---------- */
.sm-footer {
  margin-top: 36px; padding-top: 16px; border-top: 1px solid #DDD7CB; color: #7A808C;
  font-size: .82rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
}
</style>
"""

STATUS_TEXT = {COMPLETE: "Lengkap", INCOMPLETE: "Tidak lengkap", UNCERTAIN: "Perlu dicek"}
ITEM_MARK = {WORN: "✓", MISSING: "✗", UNSEEN: "?"}


def inject_css() -> None:
    st.html(CSS + LOGO_CSS)


def format_time(seconds: float) -> str:
    """75 -> '01:15'."""
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def format_number(value: float, decimals: int = 1) -> str:
    """Desimal dengan koma, contoh 0.21 -> '0,21'."""
    return f"{value:.{decimals}f}".replace(".", ",")


def format_percent(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.0f}%"


# ---------------------------------------------------------------------------
# Kerangka halaman
# ---------------------------------------------------------------------------
def hero(stats: list[tuple[str, str]]) -> None:
    chips = "".join(
        f'<div class="sm-hero-stat"><b>{escape(value)}</b><span>{escape(label)}</span></div>'
        for value, label in stats
    )
    st.html(f"""
    <div class="sm-hero">
      <div class="sm-hero-brand">
        <div class="sm-logo"></div>
        <div>
          <div class="sm-eyebrow">AI SAFETY COMPLIANCE</div>
          <div class="sm-title">Safety Monitoring</div>
          <div class="sm-subtitle">Periksa pemakaian helm dan rompi pekerja konstruksi dari foto
          atau video. Setiap pekerja dinilai otomatis: lengkap, tidak lengkap, atau perlu dicek.</div>
        </div>
      </div>
      <div class="sm-hero-stats">{chips}</div>
    </div>
    """)


def section(title: str, caption: str = "", step: str = "") -> None:
    step_html = f'<div class="sm-step">{escape(step)}</div>' if step else ""
    caption_html = f'<div class="sm-section-caption">{escape(caption)}</div>' if caption else ""
    st.html(f'<div class="sm-section">{step_html}<div class="sm-section-title">'
            f'{escape(title)}</div>{caption_html}</div>')


def empty_state(icon: str, title: str, text: str) -> None:
    st.html(f'<div class="sm-empty"><div class="sm-empty-icon">{icon}</div>'
            f'<div class="sm-empty-title">{escape(title)}</div><div>{escape(text)}</div></div>')


def footer() -> None:
    st.html('<div class="sm-footer"><span>Safety Monitoring · Capstone Project Modul 4 '
            'Purwadhika</span><span>Model YOLO26s (ONNX) · Alat bantu, bukan pengganti '
            'petugas K3</span></div>')


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def sidebar_brand() -> None:
    st.html(f"""
    <div class="sm-side-brand">
      <div class="sm-side-logo"></div>
      <div><div class="sm-side-name">Safety Monitoring</div>
      <div class="sm-side-tag">Deteksi APD pekerja konstruksi</div></div>
    </div>
    """)


def sidebar_label(text: str) -> None:
    st.html(f'<div class="sm-side-label">{escape(text)}</div>')


def legend() -> None:
    items = "".join(
        f'<span><i style="--c:{CLASS_COLORS[name]}"></i>{escape(label)}</span>'
        for name, label in CLASS_LABELS.items()
    )
    st.html(f'<div class="sm-legend">{items}</div>')


def model_facts(facts: dict[str, str]) -> None:
    rows = "".join(f"<span>{escape(k)}</span><b>{escape(v)}</b>" for k, v in facts.items())
    st.html(f'<div class="sm-facts">{rows}</div>')


# ---------------------------------------------------------------------------
# Hasil analisis
# ---------------------------------------------------------------------------
def status_banner(tone: str, title: str, text: str) -> None:
    """tone: 'complete', 'incomplete', 'uncertain', atau 'neutral'."""
    icon = {"complete": "✓", "incomplete": "!", "uncertain": "?", "neutral": "–"}[tone]
    color = STATUS_COLORS.get(tone, NEUTRAL)
    st.html(f"""
    <div class="sm-banner {tone}" style="--tone:{color}">
      <div class="sm-banner-icon">{icon}</div>
      <div><div class="sm-banner-title">{escape(title)}</div>
      <div class="sm-banner-text">{escape(text)}</div></div>
    </div>
    """)


def kpi_cards(cards: list[tuple[str, str, str, str]]) -> None:
    """cards: (label, nilai, keterangan, warna)."""
    html = "".join(
        f'<div class="sm-kpi" style="--tone:{color}"><div>'
        f'<div class="sm-kpi-label">{escape(label)}</div>'
        f'<div class="sm-kpi-value">{escape(value)}</div>'
        f'<div class="sm-kpi-note">{escape(note)}</div></div></div>'
        for label, value, note, color in cards
    )
    st.html(f'<div class="sm-kpis">{html}</div>')


def worker_list(workers: list[Worker]) -> None:
    if not workers:
        empty_state("🔍", "Belum ada pekerja", "Coba gambar lain atau turunkan confidence.")
        return

    cards = []
    for worker in workers:
        color = STATUS_COLORS[worker.status]
        detail = "" if worker.status == COMPLETE else f"{escape(worker.summary)} · "
        items = "".join(
            f'<span class="sm-item {state}">{ITEM_MARK[state]} {name}</span>'
            for name, state in (("Helm", worker.helmet), ("Rompi", worker.vest))
        )
        cards.append(f"""
        <div class="sm-worker" style="--tone:{color}">
          <div class="sm-worker-num">#{worker.number}</div>
          <div class="sm-worker-main">
            <div class="sm-worker-head">
              <span class="sm-worker-title">Pekerja {worker.number}</span>
              <span class="sm-pill">{STATUS_TEXT[worker.status]}</span>
            </div>
            <div class="sm-items">{items}</div>
            <div class="sm-worker-sub">{detail}keyakinan model
              {worker.detection.score * 100:.0f}%</div>
          </div>
        </div>""")
    st.html(f'<div class="sm-workers">{"".join(cards)}</div>'
            '<div class="sm-note">✓ dipakai · ✗ tidak dipakai · ? belum terlihat jelas</div>')


def count_chips(counts: Counter) -> None:
    """Jumlah objek tiap kelas, urutan tetap, 0 jika tidak ada."""
    chips = "".join(
        f'<span class="sm-chip"><i style="--c:{CLASS_COLORS[name]}"></i>{escape(label)}'
        f'<b>{counts[name]}</b></span>'
        for name, label in CLASS_LABELS.items()
    )
    st.html(f'<div class="sm-chips">{chips}</div>')
