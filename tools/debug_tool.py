"""Analisis kode Arduino / Python dengan keluaran terstruktur."""

import logging
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

log = logging.getLogger("studymate.debug")


class CodeIssue(BaseModel):
    severity: Literal["error", "warning", "info"] = Field(description="Tingkat keparahan masalah.")
    title: str = Field(description="Judul singkat masalah.")
    explanation: str = Field(description="Kenapa bagian kode itu bermasalah.")
    fix: str = Field(description="Contoh kode yang sudah diperbaiki.")


class DebugResponse(BaseModel):
    language: str = Field(description="Bahasa pemrograman yang terdeteksi.")
    issues: list[CodeIssue] = Field(description="Masalah yang ditemukan; kosong kalau tidak ada.")


PROMPT = """Kamu software engineer yang paham embedded system.
Cari syntax error, logic error, dan potensi bug pada kode di bawah. Untuk tiap masalah,
beri contoh kode yang sudah diperbaiki. Jangan mengarang masalah. Ringkas dan teknis.

Kode:
{code}"""

ICON = {"error": "🔴", "warning": "🟡", "info": "🔵"}


def make_debug_tool(llm):
    @tool
    def debug_code(code_input: str) -> str:
        """Analisis kode Arduino (C++) atau Python yang bermasalah. Input: kode, boleh dengan pesan errornya."""
        try:
            res = llm.with_structured_output(DebugResponse).invoke(
                PROMPT.format(code=code_input[:8000])
            )
        except Exception:
            log.exception("Debug gagal")
            return "Analisis kode gagal karena layanan model sedang bermasalah."
        if not res.issues:
            return f"Bahasa: {res.language}. Tidak ditemukan masalah sintaks atau logika dasar."
        lines = [f"Bahasa: {res.language}. Ditemukan {len(res.issues)} masalah:"]
        for i, x in enumerate(res.issues, 1):
            lines.append(f"{i}. {ICON[x.severity]} **{x.title}**\n   {x.explanation}\n   Perbaikan: {x.fix}")
        return "\n".join(lines)

    return debug_code
