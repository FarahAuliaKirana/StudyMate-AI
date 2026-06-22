"""
tools/debug_tool.py

FIX v2:
- LLM tidak lagi diinstansiasi ulang setiap panggilan (lazy singleton per process)
- Tetap ambil API key dari env saat runtime (bukan saat import)
"""

import os
import threading
from typing import List, Literal

from pydantic.v1 import BaseModel, Field
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI


class CodeIssue(BaseModel):
    severity: Literal["error", "warning", "info"] = Field(
        description="Tingkat keparahan dari masalah yang ditemukan."
    )
    title: str = Field(description="Judul singkat masalah (misal: 'Missing Semicolon').")
    explanation: str = Field(description="Penjelasan kenapa baris/blok kode tersebut bermasalah.")
    fix: str = Field(description="Saran perbaikan kode yang konkret atau contoh kode yang benar.")


class DebugResponse(BaseModel):
    language: str = Field(description="Bahasa pemrograman yang terdeteksi (Arduino C++, Python, dll).")
    issues: List[CodeIssue] = Field(description="Daftar potensi masalah yang ditemukan pada kode.")


# Lazy singleton — tidak buat LLM baru setiap panggilan tool
_DEBUG_LLM = None
_DEBUG_LLM_KEY = ""   # track key yang dipakai, rebuild kalau berubah
_DEBUG_LOCK = threading.Lock()


def _get_debug_llm():
    global _DEBUG_LLM, _DEBUG_LLM_KEY
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not api_key:
        return None, "❌ Gagal melakukan debugging: GOOGLE_API_KEY tidak ditemukan."

    if _DEBUG_LLM is None or api_key != _DEBUG_LLM_KEY:
        with _DEBUG_LOCK:
            if _DEBUG_LLM is None or api_key != _DEBUG_LLM_KEY:
                _DEBUG_LLM = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    temperature=0.3,
                    google_api_key=api_key
                )
                _DEBUG_LLM_KEY = api_key

    return _DEBUG_LLM, None


@tool
def debug_code(code_input: str) -> str:
    """
    Analisis dan debug kode Arduino (C++) atau Python yang bermasalah.
    Mendeteksi error, memberikan penjelasan mendalam, dan menyarankan perbaikan.
    Input: kode yang ingin di-debug, bisa disertai pesan error jika ada.
    """
    llm, err = _get_debug_llm()
    if err:
        return err

    structured_llm = llm.with_structured_output(DebugResponse)

    prompt = f"""Kamu adalah Software Engineer Senior dan Pakar Embedded System.
Analisis kode berikut dengan gaya "Mahasiswa Senior": ringkas, to-the-point, dan teknis.

Kode Input:
```
{code_input}
```

Identifikasi semua masalah: syntax error, logic error, potensi bug, dan saran improvement.
Untuk setiap masalah, berikan contoh kode yang sudah diperbaiki.
Gunakan bahasa Indonesia yang santai namun teknis."""

    try:
        analysis: DebugResponse = structured_llm.invoke(prompt)

        result = f"**Bahasa terdeteksi:** {analysis.language.capitalize()}\n\n"

        if not analysis.issues:
            return (
                f"{result}✅ Tidak ditemukan masalah sintaks atau logika dasar.\n\n"
                "**Saran:** Periksa koneksi fisik pin hardware atau library yang terinstall."
            )

        result += f"**Ditemukan {len(analysis.issues)} masalah:**\n\n"
        for i, issue in enumerate(analysis.issues, 1):
            emoji = {"error": "🔴", "warning": "🟡", "info": "🔵"}.get(issue.severity, "⚪")
            result += f"{i}. {emoji} **[{issue.severity.upper()}] {issue.title}**\n"
            result += f"   - *Penjelasan:* {issue.explanation}\n"
            result += f"   - *Perbaikan:* {issue.fix}\n\n"

        return result.strip()

    except Exception as e:
        return f"❌ Gagal melakukan debugging: {str(e)}"