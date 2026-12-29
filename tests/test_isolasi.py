"""Jalankan: python -m pytest -q. Tidak butuh API key."""
import datetime
import gc
import hashlib
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fpdf import FPDF

sys.path.insert(0, str(Path(__file__).parents[1]))
import quota
from tools import rag_tool as rag


class FakeEmbedder:
    """Bag-of-words sederhana, supaya tes cepat dan tidak mengunduh model."""

    def encode(self, texts):
        out = np.zeros((len(texts), 256))
        for r, t in enumerate(texts):
            for w in rag._tokens(t):
                out[r, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    monkeypatch.setattr(rag, "get_embedder", FakeEmbedder)
    monkeypatch.setattr(rag, "get_reranker", lambda: None)


def pdf(*pages):
    doc = FPDF()
    doc.set_font("Helvetica", size=12)
    for p in pages:
        doc.add_page()
        doc.multi_cell(0, 8, p)
    buf = io.BytesIO()
    doc.output(buf)
    return buf.getvalue()


def test_pengunjung_tidak_bisa_melihat_pdf_orang_lain():
    a, b = rag.RagStore(), rag.RagStore()
    a.add_pdf("a.pdf", pdf("Kode rahasia Alice adalah mangga biru tujuh."))
    b.add_pdf("b.pdf", pdf("Catatan Bob tentang motor servo dan arduino."))
    tool_b = rag.make_search_tool(b)
    out = tool_b.invoke({"query": "kode rahasia Alice"})
    assert "mangga" not in out and "a.pdf" not in out
    assert "mangga" in rag.make_search_tool(a).invoke({"query": "kode rahasia"})


def test_isolasi_saat_dipakai_bersamaan():
    def visitor(i):
        s = rag.RagStore()
        s.add_pdf("m.pdf", pdf(f"Dokumen milik pengunjung nomor{i} tentang sensor."))
        return all(f"nomor{i} " in h["text"] for _ in range(5) for h in s.search("dokumen sensor")[0])

    with ThreadPoolExecutor(8) as ex:
        assert all(ex.map(visitor, range(24)))


def test_hapus_hanya_milik_sendiri():
    a, b = rag.RagStore(), rag.RagStore()
    for s in (a, b):
        s.add_pdf("x.pdf", pdf("Materi kendali PID dan integral windup."))
    a.clear()
    assert a.search("PID") == ([], False)
    assert b.search("PID")[0]


def test_koleksi_terhapus_saat_sesi_berakhir():
    s = rag.RagStore()
    s.add_pdf("x.pdf", pdf("Materi kendali PID dan integral windup."))
    name = s.name
    names = lambda: [c.name for c in rag._get_client().list_collections()]
    assert name in names()
    del s
    gc.collect()
    assert name not in names()


def test_halaman_mulai_dari_satu():
    s = rag.RagStore()
    s.add_pdf("x.pdf", pdf("Halaman pertama membahas sensor.", "Halaman berikutnya membahas aktuator."))
    assert s.search("aktuator")[0][0]["page"] == 2


def test_file_ditolak():
    s = rag.RagStore()
    assert not s.add_pdf("palsu.pdf", b"bukan pdf")[0]
    assert not s.add_pdf("besar.pdf", b"0" * (rag.MAX_FILE_MB * 1024 * 1024 + 1))[0]
    for i in range(rag.MAX_FILES):
        assert s.add_pdf(f"{i}.pdf", pdf("Materi kendali PID dan integral windup."))[0]
    assert not s.add_pdf("lebih.pdf", pdf("Materi kendali PID dan integral windup."))[0]


def test_kuota_harian_dan_reset():
    day = [datetime.date(2027, 1, 1)]
    q = quota.DailyQuota(50, today=lambda: day[0])
    with ThreadPoolExecutor(16) as ex:
        assert sum(ex.map(lambda _: q.take(), range(200))) == 50
    day[0] = datetime.date(2027, 1, 2)
    assert q.take()


def test_api_key_tidak_masuk_environment():
    from agent import build_agent, make_llm
    build_agent(make_llm("kunci-uji-123"), rag.RagStore())
    assert "kunci-uji-123" not in os.environ.values()
