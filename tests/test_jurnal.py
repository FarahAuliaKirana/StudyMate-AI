import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).parents[1]))
from tools import summarize_tool as st

FEED = """<feed xmlns="http://www.w3.org/2005/Atom">
<entry><id>http://arxiv.org/abs/2104.04692v3</id><title>Not All Attention Is All You Need</title>
<summary>salah</summary><published>2021-04-10T00:00:00Z</published><author><name>X</name></author></entry>
<entry><id>http://arxiv.org/abs/1706.03762v7</id><title>Attention Is All
 You Need</title><summary>benar</summary><published>2017-06-12T00:00:00Z</published><author><name>A</name></author></entry>
</feed>"""


class Resp:
    def __init__(self, code, body=""):
        self.status_code, self.content = code, body.encode()

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


@pytest.fixture
def s2_menolak(monkeypatch):
    calls = []

    def get(url, params, timeout):
        calls.append((url, params))
        return Resp(200, FEED) if url == st.ARXIV else Resp(429)
    monkeypatch.setattr(st.requests, "get", get)
    return calls


def test_pindah_ke_arxiv_dan_pilih_judul_yang_tepat(s2_menolak):
    p = st.find_paper("Attention Is All You Need")
    assert p["abstract"] == "benar" and p["year"] == "2017"


def test_judul_mirip_tidak_dianggap_sama(s2_menolak):
    assert st.find_paper("Attention mechanisms for robot arm control") is None


@pytest.mark.parametrize("q", ["https://arxiv.org/abs/1706.03762", "10.48550/arXiv.1706.03762", "https://arxiv.org/pdf/1706.03762v7"])
def test_id_arxiv_dikenali(s2_menolak, q):
    st.find_paper(q)
    assert s2_menolak[-1][1] == {"id_list": "1706.03762"}
