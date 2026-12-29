"""
Uji pencarian dengan model asli pada modul contoh, plus waktu dan memori.
Pakai: python tests/cek_model_asli.py   (mengunduh model sekitar 240 MB saat pertama kali)
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from tools import rag_tool as rag

# (pertanyaan, halaman yang memuat jawabannya; None = tidak ada di modul)
KASUS = [
    ("Apa beda akselerometer dan giroskop?", 1),
    ("Kenapa sudut dari giroskop lama-lama bergeser?", 1),
    ("Sensor apa saja yang ada di IMU 9-axis?", 1),
    ("What is gyroscope drift?", 1),
    ("Berapa nilai a dan dt di complementary filter?", 2),
    ("How does a complementary filter work?", 2),
    ("Apa itu integral windup?", 3),
    ("How do I prevent integral windup?", 3),
    ("Kenapa bagian derivatif perlu difilter?", 3),
    ("Apa fungsi Kp, Ki, dan Kd?", 3),
    ("Siapa presiden pertama Indonesia?", None),
    ("Bagaimana cara membuat rendang?", None),
    ("What is the capital of France?", None),
    ("Bagaimana cara kerja motor stepper?", None),
    ("Apa itu convolutional neural network?", None),
]

store = rag.RagStore()
contoh = ROOT / "contoh" / "modul-sensor-dan-pid.pdf"
t = time.time()
rag.get_embedder()
assert rag.get_reranker() is not None, "reranker gagal dimuat"
print(f"muat model: {time.time() - t:.1f} s")
print(store.add_pdf(contoh.name, contoh.read_bytes())[1])

benar = 0
waktu = []
for tanya, halaman in KASUS:
    t = time.time()
    hits, rendah = store.search(tanya)
    waktu.append(time.time() - t)
    skor = float(rag.get_reranker().predict([(tanya, hits[0]["text"])])[0])
    ok = rendah if halaman is None else (hits[0]["page"] == halaman and not rendah)
    benar += ok
    print(f"{'OK ' if ok else 'XX '} skor={skor:.3f} hal={hits[0]['page']} harap={halaman}  {tanya}")
print(f"benar {benar}/{len(KASUS)}, median {sorted(waktu)[len(waktu) // 2] * 1000:.0f} ms")
