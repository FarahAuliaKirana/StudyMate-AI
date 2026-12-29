"""Tes tampilan dengan model palsu. Dua AppTest = dua pengunjung di satu proses."""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import agent
import quota
from test_isolasi import FakeEmbedder
from tools import rag_tool as rag


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "kunci-server")
    monkeypatch.setattr(rag, "get_embedder", FakeEmbedder)
    monkeypatch.setattr(rag, "get_reranker", lambda: None)
    monkeypatch.setattr(agent, "ask", lambda a, m: f"jawaban untuk: {m[-1]['content']}")
    monkeypatch.setattr(quota, "DAILY", quota.DailyQuota(100))


def visitor():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40)
    at.secrets["GEMINI_API_KEY"] = ""  # jangan membaca secrets.toml asli
    at.run()
    assert not at.exception
    return at


def click(at, label):
    next(b for b in at.button if b.label.startswith(label)).click()
    at.run()
    assert not at.exception
    return at


def test_dua_pengunjung_terpisah():
    a, b = visitor(), visitor()
    click(a, "Pakai contoh modul")
    a.chat_input[0].set_value("pertanyaan rahasia A").run()
    b.run()
    assert a.session_state.store.files and not b.session_state.store.files
    assert not b.session_state.messages
    click(b, "Hapus semua")
    assert a.session_state.store.files


def test_contoh_pertanyaan_dijawab():
    at = click(visitor(), "Dari modul")
    assert [m["role"] for m in at.session_state.messages] == ["user", "assistant"]


def test_jatah_sesi(monkeypatch):
    monkeypatch.setattr(quota, "PER_SESSION", 2)
    at = visitor()
    for i in range(3):
        at.chat_input[0].set_value(f"q{i}").run()
    assert len(at.session_state.messages) == 4
    assert any("Jatah" in w.value for w in at.warning)


def test_jatah_harian_berlaku_lintas_pengunjung(monkeypatch):
    monkeypatch.setattr(quota, "DAILY", quota.DailyQuota(1))
    a, b = visitor(), visitor()
    a.chat_input[0].set_value("satu").run()
    b.chat_input[0].set_value("dua").run()
    assert len(a.session_state.messages) == 2 and not b.session_state.messages


def test_error_tidak_membocorkan_key(monkeypatch):
    def boom(a, m):
        raise RuntimeError("gagal, key=kunci-server")
    monkeypatch.setattr(agent, "ask", boom)
    at = visitor()
    at.chat_input[0].set_value("halo").run()
    assert "kunci-server" not in at.session_state.messages[-1]["content"]


def test_tanpa_key_chat_nonaktif(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    assert visitor().chat_input[0].disabled
