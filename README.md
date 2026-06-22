# StudyMate AI 📚

Asisten belajar berbasis AI untuk mahasiswa Mekatronika dan Kecerdasan Buatan. Dibangun dengan LangChain, Gemini API, dan Streamlit.

## Fitur

| Fitur | Deskripsi | Tech |
|---|---|---|
| 📖 RAG dari PDF | Jawab pertanyaan dari modul kuliah yang diupload | LangChain + ChromaDB |
| 📰 Ringkas jurnal | Ringkas paper dari judul, DOI, URL, atau abstrak | Semantic Scholar API |
| 🐛 Debug kode | Analisis dan perbaiki kode Arduino / Python | LLM (structured output) |

## Arsitektur

```
User Input
    │
    ▼
LangChain Agent (Gemini 2.5 Flash)
    │
    ├─► search_lecture_notes  ──► ChromaDB (PDF embeddings)
    ├─► summarize_journal     ──► Semantic Scholar API
    └─► debug_code            ──► LLM structured output (Pydantic)
```

## Cara pakai lokal

### 1. Clone & install

```bash
git clone https://github.com/username/studymate-ai
cd studymate-ai
pip install -r requirements.txt
```

### 2. Setup API key

Dapatkan Gemini API key gratis di [aistudio.google.com](https://aistudio.google.com), lalu buat file `.env`:

```
GOOGLE_API_KEY=your_api_key_here
```

### 3. Jalankan

```bash
streamlit run app.py
```

Buka browser di `http://localhost:8501`

## Deploy ke Hugging Face Spaces

1. Buat akun di [huggingface.co](https://huggingface.co)
2. New Space → SDK: Streamlit
3. Upload semua file (kecuali `.env`)
4. Di Settings → Secrets, tambahkan `GOOGLE_API_KEY`
5. Selesai — dapat URL publik gratis

## Contoh penggunaan

**Tanya dari modul kuliah:**
```
Upload PDF modul dulu, lalu tanya:
"Jelaskan konsep PID controller dari modul yang saya upload"
"Apa perbedaan sensor accelerometer dan gyroscope?"
```

**Ringkas jurnal:**
```
"Ringkas paper: Attention Is All You Need"
"Ringkas paper dengan DOI: 10.1109/ACCESS.2023.1234567"
```

**Debug kode:**
```
"Kode Arduino ini kenapa error?"
[paste kode]

"Tolong cek kode Python ini:"
[paste kode + pesan error]
```

## Stack

- **LLM**: Google Gemini 2.5 Flash (gratis)
- **Framework**: LangChain 0.2 + LangGraph 0.1.4
- **Vector DB**: ChromaDB (lokal)
- **Embeddings**: HuggingFace `all-MiniLM-L6-v2` (lokal, gratis)
- **UI**: Streamlit

## Dikembangkan oleh

Farah Aulia Kirana — 2026