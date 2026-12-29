# Deploy StudyMate ke Google Cloud Run

Ganti `PROJECT_ID` dengan ID project kamu. Region yang dipakai: Jakarta (`asia-southeast2`).

## 1. Sekali saja, di browser

1. Aktifkan billing: https://console.cloud.google.com/billing
2. Buat project baru khusus demo ini, lalu hubungkan ke billing tersebut.
3. Pasang peringatan budget di menu **Billing > Budgets & alerts**. Peringatan ini hanya mengirim email, tidak menghentikan biaya.
4. Buat API key Gemini khusus demo: https://aistudio.google.com/apikey

## 2. Siapkan layanan

```powershell
gcloud config set project PROJECT_ID
```
```powershell
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
```

Simpan API key lewat **Secret Manager** di browser dengan nama `gemini-key`, supaya key tidak tercatat di riwayat terminal:
https://console.cloud.google.com/security/secret-manager

## 3. Akun khusus untuk aplikasi

Akun ini hanya boleh membaca satu secret.

```powershell
gcloud iam service-accounts create studymate-run
```
```powershell
gcloud secrets add-iam-policy-binding gemini-key --member="serviceAccount:studymate-run@PROJECT_ID.iam.gserviceaccount.com" --role="roles/secretmanager.secretAccessor"
```

Kalau deploy gagal dengan pesan izin build, beri peran `Cloud Run Builder` (`roles/run.builder`) ke akun `NOMOR_PROJECT-compute@developer.gserviceaccount.com`.

## 4. Deploy

```powershell
gcloud run deploy studymate --source . --region asia-southeast2 --memory 2Gi --cpu 1 --min-instances 0 --max-instances 1 --concurrency 20 --timeout 3600 --session-affinity --service-account studymate-run@PROJECT_ID.iam.gserviceaccount.com --set-secrets GEMINI_API_KEY=gemini-key:latest --allow-unauthenticated
```

`--allow-unauthenticated` membuat aplikasinya bisa dibuka siapa saja yang punya link.

## Kenapa pengaturannya begini

- **`max-instances 1`**: data pengunjung dan hitungan kuota ada di memori satu instance, dan biaya punya batas atas.
- **`min-instances 0`**: tidak ada instance menyala saat tidak ada pengunjung. Akibatnya kunjungan pertama lebih lambat.
- **Kuota pertanyaan**: 10 per sesi dan 150 per hari. Ubah lewat `MAX_QUESTIONS_PER_SESSION` dan `MAX_QUESTIONS_PER_DAY`. Hitungan harian kembali ke nol kalau instance berhenti, jadi batasi juga pemakaian di sisi API key.

## Biaya

- Tab yang dibiarkan terbuka tetap dihitung, karena Streamlit memakai WebSocket.
- Image disimpan di Artifact Registry. Gratis sampai 0,5 GB, selebihnya berbayar per GB per bulan.

## Mematikan

```powershell
gcloud run services delete studymate --region asia-southeast2
```
