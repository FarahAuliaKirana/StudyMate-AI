# Deploy ke Streamlit Community Cloud

1. Buat API key Gemini khusus demo: https://aistudio.google.com/apikey
2. Buka https://share.streamlit.io, pilih **Create app**, lalu isi:
   - Repository: `FarahAuliaKirana/StudyMate-AI`
   - Branch: `main`
   - Main file path: `app.py`
3. Buka **Advanced settings**. Pilih Python **3.12**, lalu isi **Secrets**:

   ```toml
   GEMINI_API_KEY = "isi-key-di-sini"
   ```

4. Klik **Deploy**. Pertama kali lebih lama karena library dan model (sekitar 240 MB) diunduh dulu.

Jangan menaruh API key di kode atau di commit. File `.streamlit/secrets.toml` sudah diabaikan git.

## Batas pemakaian

10 pertanyaan per sesi dan 150 per hari untuk semua pengunjung. Hitungan harian ada di memori, jadi kembali ke nol kalau aplikasi dimulai ulang. Angkanya bisa diubah di `quota.py`.

## Sebelum link dibagikan

Aplikasi tidur setelah 12 jam tanpa pengunjung. Buka dulu supaya sudah bangun.

Untuk Google Cloud Run, lihat [docs/cloud-run.md](docs/cloud-run.md). Jalur itu belum pernah dicoba.
