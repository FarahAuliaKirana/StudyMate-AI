"""
app.py — StudyMate AI

FIX v3 (lengkap):
- Reset button tidak lagi pakai st.session_state.clear() (race condition)
- System prompt di-inject via agent.py (state_modifier), app.py tetap inject
  sebagai backup untuk LangGraph 0.1.x yang tidak support state_modifier
- st.stop() dihapus agar halaman tetap render walau belum ada API key
- Error message tidak kosong (type(e).__name__ sebagai fallback)
- Traceback dicetak ke console untuk debug
"""

import traceback
import streamlit as st
from agent import build_agent, format_history, extract_response
from tools.rag_tool import load_pdfs, get_loaded_files, clear_all_data
from langchain_core.messages import HumanMessage

st.set_page_config(
    page_title="StudyMate AI",
    page_icon="📚",
    layout="wide"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    code, pre { white-space: pre-wrap !important; word-wrap: break-word !important; line-height: 1.5 !important; }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 0 !important; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%); border-right: 1px solid #2d2d4e; }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    .logo-area { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 16px; padding: 20px; margin-bottom: 20px; text-align: center; }
    .logo-title { font-size: 22px; font-weight: 700; color: white !important; margin: 8px 0 4px; }
    .logo-sub { font-size: 12px; color: rgba(255,255,255,0.75) !important; margin: 0; }
    .api-hint { background: rgba(102,126,234,0.1); border: 1px solid rgba(102,126,234,0.3); border-radius: 10px; padding: 10px 12px; font-size: 11px; color: #a5b4fc !important; margin-bottom: 12px; line-height: 1.5; }
    .api-hint a { color: #818cf8 !important; }
    .file-card { background: rgba(102,126,234,0.15); border: 1px solid rgba(102,126,234,0.3); border-radius: 10px; padding: 8px 12px; margin-bottom: 6px; font-size: 12px; color: #a5b4fc !important; }
    .feature-card { background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1); border-radius: 10px; padding: 10px 14px; margin-bottom: 8px; font-size: 12px; color: #cbd5e1 !important; line-height: 1.5; }
    .feature-card b { color: #a5b4fc !important; }
    .main-header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 20px; padding: 32px 40px; margin-bottom: 24px; }
    .main-header h1 { font-size: 32px; font-weight: 700; margin: 0 0 8px; color: white !important; }
    .main-header p { font-size: 15px; margin: 0; opacity: 0.85; color: white !important; }
    .stats-bar { display: flex; gap: 12px; margin-bottom: 24px; flex-wrap: wrap; }
    .stat-chip { background: #1e1e2e; border: 1px solid #2d2d4e; border-radius: 30px; padding: 6px 16px; font-size: 12px; color: #a5b4fc; display: inline-flex; align-items: center; gap: 6px; }
    .stat-chip.active { background: rgba(102,126,234,0.2); border-color: #667eea; }
    .stButton button { background: #1e1e2e !important; border: 1px solid #2d2d4e !important; border-radius: 12px !important; color: #e2e8f0 !important; font-size: 13px !important; padding: 12px 16px !important; text-align: left !important; width: 100% !important; height: auto !important; white-space: normal !important; }
    .stButton button:hover { background: rgba(102,126,234,0.2) !important; border-color: #667eea !important; color: #a5b4fc !important; }
    [data-testid="stChatMessage"] { background: #1e1e2e !important; border: 1px solid #2d2d4e !important; border-radius: 16px !important; margin-bottom: 12px !important; }
    [data-testid="stChatInput"] textarea { background: #1e1e2e !important; border: 1px solid #2d2d4e !important; border-radius: 14px !important; color: #e2e8f0 !important; }
    [data-testid="stChatInput"] textarea:focus { border-color: #667eea !important; box-shadow: 0 0 0 3px rgba(102,126,234,0.2) !important; }
    .section-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #64748b !important; margin: 16px 0 8px; }
    .example-label { font-size: 13px; color: #64748b; margin-bottom: 12px; font-weight: 500; }
    .stApp { background: #0f0f1a; }
    ::-webkit-scrollbar { width: 4px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #2d2d4e; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ── SESSION STATE ──
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent" not in st.session_state:
    st.session_state.agent = None
if "api_key_valid" not in st.session_state:
    st.session_state.api_key_valid = False
if "current_api_key" not in st.session_state:
    st.session_state.current_api_key = ""

# ── SIDEBAR ──
with st.sidebar:
    st.markdown("""
    <div class="logo-area">
        <div style="font-size:36px">📚</div>
        <p class="logo-title">StudyMate AI</p>
        <p class="logo-sub">Asisten belajar Mekatronika & AI</p>
    </div>
    """, unsafe_allow_html=True)

    # ── API KEY ──
    st.markdown('<p class="section-label">🔑 Google Gemini API Key</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="api-hint">
        Gratis di <a href="https://aistudio.google.com/apikey" target="_blank">aistudio.google.com</a><br>
        Key tidak disimpan — hanya dipakai di sesi ini.
    </div>
    """, unsafe_allow_html=True)

    api_key = st.text_input(
        label="api_key",
        type="password",
        placeholder="AIza...",
        label_visibility="collapsed"
    )

    key_changed = api_key != st.session_state.current_api_key

    if api_key and key_changed:
        with st.spinner("Menyiapkan agent..."):
            try:
                st.session_state.agent = build_agent(api_key)
                st.session_state.api_key_valid = True
                st.session_state.current_api_key = api_key
                st.success("✅ Agent siap!")
            except Exception as e:
                st.error(f"❌ API Key tidak valid: {e}")
                st.session_state.agent = None
                st.session_state.api_key_valid = False
                st.session_state.current_api_key = ""

    if not api_key and st.session_state.api_key_valid:
        st.session_state.agent = None
        st.session_state.api_key_valid = False
        st.session_state.current_api_key = ""

    # ── PDF UPLOAD ──
    st.markdown('<p class="section-label">📄 Upload Modul (Opsional)</p>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        label="pdf",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded:
        if st.button("⚡ Proses PDF", type="primary", use_container_width=True):
            with st.spinner("Membaca & mengindeks PDF..."):
                status_msg, warnings = load_pdfs(uploaded)
            st.success(status_msg)
            for w in warnings:
                if w.startswith("❌"):
                    st.error(w)
                elif w.startswith("⚠️"):
                    st.warning(w)
                else:
                    st.info(w)

    loaded = get_loaded_files()
    if loaded:
        st.markdown('<p class="section-label">✅ Terindeks</p>', unsafe_allow_html=True)
        for f in loaded:
            name = f[:28] + "..." if len(f) > 28 else f
            st.markdown(f'<div class="file-card">📄 {name}</div>', unsafe_allow_html=True)

    # ── KEMAMPUAN ──
    st.markdown('<p class="section-label">💡 Kemampuan</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="feature-card">📖 <b>RAG dari modul</b><br>Tanya isi PDF kuliah yang kamu upload</div>
    <div class="feature-card">🔬 <b>Ringkas jurnal</b><br>Paste judul/DOI/abstrak paper ilmiah</div>
    <div class="feature-card">🐛 <b>Debug kode</b><br>Analisis error kode Arduino & Python</div>
    <div class="feature-card">🤖 <b>Tanya umum</b><br>Pertanyaan AI & Mekatronika</div>
    """, unsafe_allow_html=True)

    # ── TOMBOL RESET ──
    st.markdown("---")
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        if st.button("🗑️ Hapus Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with col_r2:
        if st.button("🧹 Reset Semua", use_container_width=True):
            # [FIX] Tidak pakai st.session_state.clear() — hanya reset yang perlu
            clear_all_data()
            st.session_state.messages = []
            st.success("Semua data PDF dan riwayat dibersihkan.")
            st.rerun()

# ── MAIN AREA ──
st.markdown("""
<div class="main-header">
    <h1>📚 StudyMate AI</h1>
    <p>Tanya dari modul kuliah · Ringkas jurnal ilmiah · Debug kode Arduino & Python</p>
</div>
""", unsafe_allow_html=True)

n_pdf = len(get_loaded_files())
n_msg = len(st.session_state.messages)
agent_status = "✅ Siap" if st.session_state.api_key_valid else "⏳ Butuh API Key"

st.markdown(f"""
<div class="stats-bar">
    <span class="stat-chip {'active' if n_pdf > 0 else ''}">📄 {n_pdf} PDF terindeks</span>
    <span class="stat-chip">💬 {n_msg} pesan</span>
    <span class="stat-chip">🤖 Gemini 2.5 Flash</span>
    <span class="stat-chip {'active' if st.session_state.api_key_valid else ''}">🔗 {agent_status}</span>
</div>
""", unsafe_allow_html=True)

# [FIX] Hapus st.stop() — tampilkan info tapi jangan block render
if not st.session_state.agent:
    st.info("👈 Masukkan **Google Gemini API Key** di sidebar untuk mulai. Gratis di [aistudio.google.com](https://aistudio.google.com/apikey)")

# ── CHAT HISTORY ──
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── EXAMPLE PROMPTS ──
if not st.session_state.messages:
    st.markdown('<p class="example-label">✨ Coba salah satu contoh pertanyaan:</p>', unsafe_allow_html=True)
    examples = [
        ("📖", "Jelaskan apa itu sensor IMU dari modul kuliah"),
        ("🔬", "Ringkas paper: YOLOv8 for Real-Time Object Detection"),
        ("🐛", 'Debug kode ini:\nvoid setup() {\n  Serial.println("test");\n}\nvoid loop() {}'),
        ("🤖", "Apa perbedaan supervised dan unsupervised learning?"),
        ("⚡", "Ringkas paper: Attention Is All You Need"),
        ("🔧", "Debug kode Python ini:\nimport pandas as pd\ndf = pd.read_csv('data.csv)\nprint(df.head())"),
    ]
    col1, col2, col3 = st.columns(3)
    for i, (icon, text) in enumerate(examples):
        col = [col1, col2, col3][i % 3]
        with col:
            label = f"{icon} {text[:50]}..." if len(text) > 50 else f"{icon} {text}"
            if st.button(label, key=f"ex_{i}"):
                st.session_state.messages.append({"role": "user", "content": text})
                st.rerun()

# ── CHAT INPUT — hanya aktif kalau agent sudah siap ──
if st.session_state.agent:
    if prompt := st.chat_input("Tanya dari modul, paste judul jurnal, atau kirim kode yang error..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            message_placeholder = st.empty()

            with st.spinner("🤔 Sedang berpikir..."):
                try:
                    history = format_history(st.session_state.messages[:-1])
                    # System prompt sudah di-inject via llm.bind() di agent.py
                    # JANGAN prepend SystemMessage — tidak support di LangGraph 0.1.x
                    messages_to_send = history + [HumanMessage(content=prompt)]

                    result = st.session_state.agent.invoke({"messages": messages_to_send})
                    response = extract_response(result)

                except Exception as e:
                    err_detail = str(e) or type(e).__name__
                    response = f"❌ Error: {err_detail}"
                    print("=== STUDYMATE ERROR TRACEBACK ===")
                    print(traceback.format_exc())
                    print("=================================")

            message_placeholder.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})
else:
    # Tampilkan chat input tapi disabled dengan placeholder informatif
    st.chat_input("Masukkan API Key dulu di sidebar untuk mulai chat...", disabled=True)