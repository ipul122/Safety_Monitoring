"""Menilai kelengkapan APD tiap pekerja.

Model hanya mendeteksi objek terpisah (person, helmet, vest, no-helmet, no-vest).
Modul ini menghubungkan helm dan rompi ke pekerja yang memakainya, lalu
menentukan status setiap pekerja:

    Lengkap        : helm dan rompi terlihat dipakai.
    Tidak lengkap  : minimal satu APD terdeteksi TIDAK dipakai (no-helmet / no-vest).
    Perlu dicek    : tidak ada pelanggaran, tetapi helm atau rompi belum terlihat.
"""

from collections import Counter
from dataclasses import dataclass

from .config import MIN_INSIDE_RATIO
from .detection import Detection

# Status satu perlengkapan (helm atau rompi)
WORN = "worn"  # terdeteksi dipakai
MISSING = "missing"  # terdeteksi tidak dipakai
UNSEEN = "unseen"  # tidak terdeteksi sama sekali

# Status pekerja
COMPLETE = "complete"
INCOMPLETE = "incomplete"
UNCERTAIN = "uncertain"

STATUS_LABELS = {COMPLETE: "Lengkap", INCOMPLETE: "Tidak lengkap", UNCERTAIN: "Perlu dicek"}

# (kelas dipakai, kelas tidak dipakai, nama perlengkapan)
EQUIPMENT = (
    ("helmet", "no-helmet", "helm"),
    ("vest", "no-vest", "rompi"),
)


@dataclass(frozen=True)
class Worker:
    """Satu pekerja beserta status APD-nya."""

    number: int  # nomor urut dari kiri ke kanan, mulai 1
    detection: Detection  # kotak person
    helmet: str  # WORN / MISSING / UNSEEN
    vest: str

    @property
    def status(self) -> str:
        states = (self.helmet, self.vest)
        if MISSING in states:
            return INCOMPLETE
        if UNSEEN in states:
            return UNCERTAIN
        return COMPLETE

    @property
    def summary(self) -> str:
        """Keterangan singkat, contoh 'Tanpa rompi' atau 'Helm belum terlihat'."""
        missing = [word for word, state in self._items() if state == MISSING]
        unseen = [word for word, state in self._items() if state == UNSEEN]
        if missing:
            return "Tanpa " + " & ".join(missing)
        if unseen:
            return " & ".join(unseen).capitalize() + " belum terlihat"
        return "Lengkap"

    @property
    def short_label(self) -> str:
        """Label pendek untuk ditulis di gambar, contoh 'Tanpa rompi' atau 'Cek helm'."""
        missing = [word for word, state in self._items() if state == MISSING]
        unseen = [word for word, state in self._items() if state == UNSEEN]
        if missing:
            return "Tanpa " + "+".join(missing)
        if unseen:
            return "Cek " + "+".join(unseen)
        return "Lengkap"

    def _items(self) -> list[tuple[str, str]]:
        return [("helm", self.helmet), ("rompi", self.vest)]


@dataclass(frozen=True)
class SceneAnalysis:
    """Hasil analisis satu gambar atau satu frame video."""

    workers: list[Worker]
    equipment: list[Detection]  # helm/rompi yang berhasil dihubungkan ke pekerja

    @property
    def detections(self) -> list[Detection]:
        """Semua objek yang dipakai analisis (pekerja + perlengkapannya)."""
        return [w.detection for w in self.workers] + self.equipment

    @property
    def counts(self) -> Counter:
        return Counter(d.name for d in self.detections)

    def count(self, status: str) -> int:
        return sum(1 for w in self.workers if w.status == status)

    def count_missing(self, item: str) -> int:
        """Jumlah pekerja yang tidak memakai 'helm' atau 'rompi'."""
        attribute = "helmet" if item == "helm" else "vest"
        return sum(1 for w in self.workers if getattr(w, attribute) == MISSING)

    @property
    def compliance(self) -> float | None:
        """Persentase pekerja ber-APD lengkap (0-1). None jika tidak ada pekerja."""
        if not self.workers:
            return None
        return self.count(COMPLETE) / len(self.workers)


# ---------------------------------------------------------------------------
# Langkah-langkah analisis
# ---------------------------------------------------------------------------
def inside_ratio(inner: tuple, outer: tuple) -> float:
    """Berapa bagian kotak `inner` (0-1) yang berada di dalam kotak `outer`."""
    left, top = max(inner[0], outer[0]), max(inner[1], outer[1])
    right, bottom = min(inner[2], outer[2]), min(inner[3], outer[3])
    overlap = max(0.0, right - left) * max(0.0, bottom - top)
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return overlap / area if area > 0 else 0.0


def find_owner(item: Detection, persons: list[Detection]) -> int | None:
    """Indeks pekerja pemilik `item`, atau None jika tidak berada di dalam pekerja mana pun."""
    ratios = [inside_ratio(item.box, person.box) for person in persons]
    if not ratios:
        return None
    best = max(range(len(ratios)), key=ratios.__getitem__)
    return best if ratios[best] >= MIN_INSIDE_RATIO else None


def resolve_conflicts(items: list[Detection]) -> list[Detection]:
    """Jika satu pekerja terdeteksi 'helm' dan 'tanpa helm' sekaligus, ambil skor tertinggi.

    Berlaku juga untuk rompi.
    """
    for worn, missing, _ in EQUIPMENT:
        best_worn = max((i.score for i in items if i.name == worn), default=0.0)
        best_missing = max((i.score for i in items if i.name == missing), default=0.0)
        if best_worn and best_missing:
            loser = missing if best_worn >= best_missing else worn
            items = [i for i in items if i.name != loser]
    return items


def equipment_state(items: list[Detection], worn: str, missing: str) -> str:
    names = {item.name for item in items}
    if worn in names:
        return WORN
    if missing in names:
        return MISSING
    return UNSEEN


def analyze_scene(detections: list[Detection]) -> SceneAnalysis:
    """Menghubungkan helm & rompi ke pekerja, lalu menilai status tiap pekerja.

    Helm/rompi yang tidak berada di dalam pekerja mana pun dibuang, karena
    kemungkinan besar salah deteksi.
    """
    persons = sorted(
        (d for d in detections if d.name == "person"), key=lambda d: d.box[0]
    )  # urut dari kiri ke kanan, agar nomor pekerja mudah diikuti
    owned: list[list[Detection]] = [[] for _ in persons]
    for item in (d for d in detections if d.name != "person"):
        owner = find_owner(item, persons)
        if owner is not None:
            owned[owner].append(item)

    workers, equipment = [], []
    for number, (person, items) in enumerate(zip(persons, owned), start=1):
        items = resolve_conflicts(items)
        equipment.extend(items)
        helmet, vest = (equipment_state(items, worn, missing) for worn, missing, _ in EQUIPMENT)
        workers.append(Worker(number, person, helmet, vest))
    return SceneAnalysis(workers, equipment)
