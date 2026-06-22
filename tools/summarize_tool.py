"""
tools/summarize_tool.py

FIX v2:
- LLM tidak lagi diinstansiasi ulang setiap panggilan _summarize_abstract()
  (sebelumnya bisa dipanggil 3x sekaligus saat search 3 paper bersamaan)
- Lazy singleton dengan key tracking (rebuild otomatis kalau API key berubah)
"""

import os
import threading
import requests
from langchain_core.tools import tool


# Lazy singleton LLM untuk summarizer
_SUMMARY_LLM = None
_SUMMARY_LLM_KEY = ""
_SUMMARY_LOCK = threading.Lock()


def _get_summary_llm():
    global _SUMMARY_LLM, _SUMMARY_LLM_KEY
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not api_key:
        return None, "❌ Gagal meringkas: GOOGLE_API_KEY tidak ditemukan."

    if _SUMMARY_LLM is None or api_key != _SUMMARY_LLM_KEY:
        with _SUMMARY_LOCK:
            if _SUMMARY_LLM is None or api_key != _SUMMARY_LLM_KEY:
                from langchain_google_genai import ChatGoogleGenerativeAI
                _SUMMARY_LLM = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    temperature=0.2,
                    google_api_key=api_key
                )
                _SUMMARY_LLM_KEY = api_key

    return _SUMMARY_LLM, None


@tool
def summarize_journal(input_text: str) -> str:
    """
    Ringkas jurnal atau artikel ilmiah.
    Input bisa berupa:
    - Judul jurnal untuk dicari di Semantic Scholar
    - Abstrak jurnal yang ingin diringkas (>300 karakter)
    - DOI (diawali '10.') atau URL paper
    Gunakan tool ini ketika pengguna ingin memahami isi jurnal dengan cepat.
    """
    input_clean = input_text.strip()

    if input_clean.startswith("http") or input_clean.startswith("10."):
        return _fetch_by_doi_or_url(input_clean)

    if len(input_clean) > 300:
        return _summarize_abstract(input_clean)

    return _search_semantic_scholar(input_clean)


def _search_semantic_scholar(query: str) -> str:
    try:
        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {
            "query": query,
            "limit": 3,
            "fields": "title,abstract,authors,year,citationCount,url"
        }
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        if not data.get("data"):
            return (
                f"Tidak ditemukan paper untuk: '{query}'.\n"
                "Coba paste abstraknya langsung, atau cek ejaan judul."
            )

        results = []
        for paper in data["data"]:
            title     = paper.get("title", "Tanpa judul")
            year      = paper.get("year", "?")
            citations = paper.get("citationCount", 0)
            authors   = ", ".join(a.get("name", "") for a in paper.get("authors", [])[:3])
            abstract  = paper.get("abstract") or ""
            paper_url = paper.get("url", "")

            summary = _summarize_abstract(abstract) if abstract else "Abstrak tidak tersedia."

            results.append(
                f"**{title}** ({year})\n"
                f"Penulis: {authors} | Sitasi: {citations}\n"
                f"URL: {paper_url}\n\n"
                f"**Ringkasan:**\n{summary}"
            )

        return ("\n\n" + "─" * 50 + "\n\n").join(results)

    except Exception as e:
        return f"❌ Gagal mengakses Semantic Scholar: {str(e)}. Coba paste abstrak jurnal secara langsung."


def _summarize_abstract(abstract: str) -> str:
    """Ringkas abstrak menggunakan Gemini (singleton LLM)."""
    llm, err = _get_summary_llm()
    if err:
        return err

    prompt = f"""Kamu adalah asisten peneliti senior bidang Mekatronika dan AI.
Ringkas abstrak jurnal berikut menjadi 4 poin utama:
• **Masalah:** (apa problem yang diselesaikan)
• **Metode:** (pendekatan/algoritma yang digunakan)
• **Hasil:** (akurasi, performa, atau pencapaian utama)
• **Kesimpulan:** (implikasi dan kontribusi paper)

Gunakan bahasa Indonesia akademis yang mudah dipahami.

Abstrak:
{abstract}"""

    try:
        response = llm.invoke(prompt)
        return response.content
    except Exception:
        # Fallback: extract kalimat penting dari abstrak
        sentences = [s.strip() for s in abstract.replace(". ", ".\n").split("\n") if s.strip()]
        return "Poin utama (mode backup):\n" + "\n".join(f"• {s}" for s in sentences[:4])


def _fetch_by_doi_or_url(identifier: str) -> str:
    try:
        if identifier.startswith("10."):
            api_url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{identifier}"
        else:
            api_url = f"https://api.semanticscholar.org/graph/v1/paper/URL:{identifier}"

        params = {"fields": "title,abstract,authors,year,citationCount"}
        resp = requests.get(api_url, params=params, timeout=10)
        resp.raise_for_status()
        paper = resp.json()

        title     = paper.get("title", "Tanpa judul")
        abstract  = paper.get("abstract", "")
        year      = paper.get("year", "?")
        citations = paper.get("citationCount", 0)
        authors   = ", ".join(a.get("name", "") for a in paper.get("authors", [])[:3])

        summary = _summarize_abstract(abstract) if abstract else "Abstrak tidak tersedia."

        return (
            f"**{title}** ({year})\n"
            f"Penulis: {authors} | Sitasi: {citations}\n\n"
            f"**Ringkasan:**\n{summary}"
        )
    except Exception as e:
        return f"❌ Gagal mengakses paper: {str(e)}"