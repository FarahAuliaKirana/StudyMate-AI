"""
agent.py

FINAL — verified langsung dari source code langgraph 0.1.4

Signature create_react_agent di 0.1.4:
  create_react_agent(model, tools, messages_modifier=None, ...)

messages_modifier menerima: SystemMessage | str | Callable | Runnable
Cara kerjanya: prepend SystemMessage ke messages SEBELUM masuk LLM (internal)
Bukan di list messages yang di-invoke user.

Kesimpulan:
- Pakai messages_modifier=SystemMessage(...) di create_react_agent ✅
- Invoke hanya dengan HumanMessage + history, TANPA SystemMessage ✅
- Tidak perlu deteksi versi, tidak perlu llm.bind() ✅
"""

import os
import importlib.metadata
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from tools.rag_tool import search_lecture_notes, check_rag_status
from tools.summarize_tool import summarize_journal
from tools.debug_tool import debug_code

SYSTEM_PROMPT = """Kamu adalah StudyMate AI, asisten belajar spesialis Mekatronika & AI.

ATURAN WAJIB:
1. Selalu lakukan penalaran (think) sebelum memanggil tool apa pun.
2. Jika user bertanya tentang materi, konsep, modul, atau PDF → WAJIB gunakan 'search_lecture_notes'.
3. Jangan pernah menjawab pertanyaan teknis modul dari memori internal.
4. Jika tool mengembalikan hasil kosong atau tidak relevan → katakan terus terang bahwa informasi tidak ditemukan di modul.
5. Jika mendapat peringatan confidence rendah dari search_lecture_notes → sampaikan ke user.
6. Gunakan bahasa Indonesia yang santai, ringkas, dan teknis.
7. Untuk kode: selalu berikan contoh kode yang sudah diperbaiki, bukan hanya penjelasan."""

MAX_HISTORY_MESSAGES = 20


def build_agent(api_key: str):
    clean_key = api_key.strip()
    os.environ["GOOGLE_API_KEY"] = clean_key

    from langchain_google_genai import ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.1,
        google_api_key=clean_key,
    )

    tools_list = [search_lecture_notes, summarize_journal, debug_code, check_rag_status]

    # Verified dari source code langgraph 0.1.4:
    # messages_modifier=SystemMessage prepend system prompt ke messages
    # sebelum masuk LLM — bukan di list messages invoke
    #
    # PENTING: langchain_google_genai 1.0.10 hanya terima SystemMessage di index 0
    # messages_modifier sudah handle ini dengan benar (prepend ke index 0)
    # Pastikan messages yang di-invoke TIDAK mengandung SystemMessage
    return create_react_agent(
        llm,
        tools_list,
        messages_modifier=SystemMessage(content=SYSTEM_PROMPT)
    )


def format_history(messages: list) -> list:
    """
    Konversi history chat ke LangChain messages.
    Trim ke MAX_HISTORY_MESSAGES untuk hindari context window overflow.

    SAFEGUARD: strip semua SystemMessage dari output.
    Root cause error "Unexpected message with type SystemMessage at position 1":
    - langchain_google_genai hanya terima SystemMessage di index 0
    - Kalau app.py lama masih prepend SystemMessage ke messages_to_send,
      lalu messages_modifier prepend lagi -> SystemMessage di index 1 -> ERROR
    - Filter ini memastikan tidak ada SystemMessage yang lolos dari history
    """
    trimmed = messages[-MAX_HISTORY_MESSAGES:] if len(messages) > MAX_HISTORY_MESSAGES else messages
    history = []
    for msg in trimmed:
        if msg["role"] == "user":
            history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            history.append(AIMessage(content=msg["content"]))
        # SystemMessage di-skip — sudah dihandle messages_modifier di create_react_agent
    return history


def extract_response(result) -> str:
    """Ekstrak teks respons dari output LangGraph agent.invoke()."""
    try:
        if isinstance(result, dict) and "messages" in result:
            last_msg = result["messages"][-1]
        elif isinstance(result, list):
            last_msg = result[-1]
        else:
            last_msg = result

        content = getattr(last_msg, "content", None)
        if content is None and isinstance(last_msg, dict):
            content = last_msg.get("content", "")

        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict):
                    parts.append(str(part.get("text", part.get("content", ""))))
                else:
                    parts.append(str(part))
            return "".join(parts)

        return str(content) if content is not None else "Tidak ada respons."

    except Exception as e:
        return f"❌ Gagal memproses respons agent: {str(e)}"