# StudyMate AI 📚

Asisten belajar untuk mahasiswa Mekatronika dan AI: menjawab dari PDF modul, meringkas paper, dan memeriksa kode Arduino / Python.

Python · LangChain · LangGraph · Gemini · ChromaDB · ONNX Runtime · Streamlit

## Fitur

| Fitur | Cara kerja |
|---|---|
| Tanya dari PDF | Hybrid search (vektor + BM25), reranker, lalu jawaban dengan nama file dan halaman. Kalau hasilnya kurang meyakinkan, agent diminta mengatakannya. |
| Ringkas paper | Judul, DOI, URL, atau abstrak, lewat Semantic Scholar, dengan arXiv sebagai cadangan |
| Periksa kode | Keluaran terstruktur: tingkat masalah, penjelasan, dan perbaikan |

## Arsitektur

```
Pengunjung ──► Streamlit (satu sesi)
                  │
                  ▼
            Agent (LangGraph, Gemini)
                  ├─► search_lecture_notes ──► RagStore milik sesi ini (ChromaDB di memori + BM25)
                  ├─► summarize_journal    ──► Semantic Scholar / arXiv
                  └─► debug_code           ──► keluaran terstruktur (Pydantic)
```

## Data tiap pengunjung terpisah

Versi awal menyimpan semua PDF di satu folder ChromaDB dan menaruh API key di environment proses. Itu aman untuk satu orang di laptop, tapi di internet PDF seseorang bisa muncul di jawaban orang lain. Sekarang:

- tiap sesi punya koleksi ChromaDB, indeks BM25, model, dan agent sendiri
- PDF tidak ditulis ke disk, dan koleksinya dihapus saat sesi dibuang
- API key pengunjung tidak ditulis ke environment atau log
- tes memeriksa isolasi, termasuk dengan banyak pengunjung bersamaan

Embedding dan reranker memakai versi ONNX 8-bit tanpa PyTorch, supaya ringan di server gratis.

PDF yang diunggah tetap dikirim sebagian ke Gemini untuk menjawab, jadi jangan unggah dokumen rahasia.

## Menjalankan di laptop

Butuh Python 3.12 dan [API key Gemini](https://aistudio.google.com/apikey). Key bisa dimasukkan di sidebar, atau lewat environment atau `.streamlit/secrets.toml` dengan nama `GEMINI_API_KEY`.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Dengan Docker:

```bash
docker build -t studymate .
docker run --rm -p 8080:8080 studymate
```

## Tes

```bash
pip install pytest fpdf2
python -m pytest -q
python tests/cek_model_asli.py   # pencarian dengan model asli
```

## Deploy

Lihat [DEPLOY.md](DEPLOY.md).

## Batasan

- PDF hasil scan belum bisa dibaca, karena belum ada OCR.
- Data sesi hilang saat halaman dimuat ulang atau server berhenti.
- Kuota harian dihitung di memori, jadi hanya berlaku untuk satu instance.
