# Audit Project — rsboo-serverv2

Tanggal audit: 2026-11-27  
Ruang kerja: `D:\FAL\KULIAH\ACADEMIC\SEMESTER 5\Robotika Kreatf\rsboo-serverv2`  
Scope: Seluruh isi proyek, termasuk kode inti, entry point, server, dan semua file testing.

---

## 1. Ringkasan Proyek

**rsboo-serverv2** adalah asisten virtual rumah sakit berbahasa Indonesia (fiktif: RSUP KitaJaya).  
Arsitektur: pipeline suara `STT → RAG → LLM → TTS + RVC → PCM bytes`.  
Mode operasi: teks-only (`main.py`), suara lokal lewat mikrofon (`laptop_test.py`), dan server WebSocket untuk klien ESP32 (`esp32_server.py`).

---

## 2. Daftar & Peran Seluruh File

### 2.1 Kode Inti (Core)

| File | Fungsi Utama |
|------|--------------|
| `config.py` | Konfigurasi terpusat via Pydantic Settings dari `.env`: LLM (Ollama/9Router), STT, Edge TTS, RVC, ChromaDB, WebSocket, RAG, VAD. Objek `settings` diimpor oleh seluruh modul. |
| `pipeline.py` | Shared pipeline utama. Berisi `transcribe()` (STT), `retrieve_context()` (RAG wrapper), `generate_response()` (LLM), `synthesize_voice()` (TTS+RVC), `process_turn()` (full pipeline async), dan `synthesize_voice_sync()` (wrapper sinkron). Diimpor oleh `esp32_server.py` dan `laptop_test.py`. |
| `esp32_server.py` | WebSocket server (FastAPI + uvicorn) untuk klien ESP32. Terima biner PCM 16-bit 16kHz mono, lakukan VAD (RMS energy), panggil `process_turn()`, kirim balas biner PCM response. Endpoint `GET /ws`, host `0.0.0.0`, port `8080`. |
| `rag/retrieve.py` | Query ChromaDB + sentence-transformers untuk ambil konteks top-k. Fungsi `retrieve_context(query, top_k)` dipakai oleh `pipeline.py`. |
| `rag/build_index.py` | Membangun/index ulang koleksi ChromaDB dari file markdown di `data/`. Melakukan chunking teks, embedding, dan penyimpanan ke vector store. |
| `rag/__init__.py` | Marker package untuk `rag/`. |

### 2.2 Entry Point & Testing

| File | Fungsi Utama | Kategori |
|------|--------------|----------|
| `main.py` | Entry point teks-only: `input()` keyboard → `retrieve_context()` → `generate_response()` → `synthesize_voice_sync()` → playback via `pygame.mixer`. Tidak ada STT. | Entry point / testing |
| `laptop_test.py` | Entry point suara lokal: PyAudio mic (rekam hingga diam, VAD RMS > 500, timeout 1500ms) → `process_turn()` → PyAudio speaker output. Full voice loop. | Entry point / testing |
| `stt-test.py` | Uji STT-only: file WAV (`--file`) atau mikrofon (`--mic`) → teks via `pipeline.transcribe()`. | File testing |
| `tts-test.py` | Uji TTS-only: teks → PCM WAV (`--out`) + opsional playback. | File testing |
| `with-stt.py` | **DEPRECATED**. Pipeline lama (Ollama + Edge TTS + RVC), konfigurasi divergen, tidak digunakan. | Kode lama / deprecated |

### 2.3 Data & Model

| File / Folder | Fungsi Utama |
|---------------|--------------|
| `data/umum.md` | Pengetahuan umum rumah sakit (nama, alamat, telepon, fasilitas, jam pelayanan, hak/kewajiban pasien). Sumber RAG. |
| `data/prosedur.md` | Pengetahuan prosedur rumah sakit. Sumber RAG. |
| `data/jadwal.md` | Pengetahuan jadwal pelayanan. Sumber RAG. |
| `chroma_db/` | Vector store ChromaDB persisten (gitignored). Hasil build dari `rag/build_index.py`. |
| `mi-test.pth` | Model suara RVC (gitignored, file besar). Digunakan `pipeline.py` untuk voice conversion. |
| `tts-test-output.wav` | Hasil keluaran uji TTS (gitignored). Artefak testing. |

### 2.4 Konfigurasi, Environment, dan Lainnya

| File / Folder | Fungsi Utama |
|---------------|--------------|
| `.env` | Rahasia dan override konfigurasi (gitignored, tidak dibaca dalam audit). |
| `.gitignore` | Aturan git ignore (`.env`, `venv/`, `chroma_db/`, `*.pth`, `*.wav`, dll). |
| `venv/` | Virtual environment Python. Berisi semua dependensi proyek. |
| `requirements.txt` | Daftar paket Python dengan versi tertangkap (`pip freeze`). |
| `LAPORAN.md` | Dokumentasi laporan proyek. |
| `TTS_TROUBLESHOOT_SUMMARY.txt` | Catatan troubleshooting TTS. |
| `img/` | Folder aset gambar. |
| `.kilo/` | Konfigurasi agen Kilo. |
| `.git/` | Version control git. |
| `__pycache__/` | Bytecode Python terkompilasi. |

---

## 3. Alur Eksekusi (Pipeline Utama)

### 3.1 Fungsi `process_turn` di `pipeline.py` (baris 219–231)

Ini adalah titik masuk tunggal untuk satu putaran suara penuh. Alur data langkah demi langkah:

1. **Input**: `audio_bytes` — raw PCM 16-bit 16kHz mono.
2. **STT** — `transcribe(audio_bytes)` → mengirim audio ke Google Speech Recognition API (`speech_recognition.Recognizer().recognize_google(..., language="id-ID")`) → hasil teks Indonesia, atau `""` jika gagal/tidak terdengar.
3. **RAG** — `retrieve_context(text)` → mendelegasikan ke `rag/retrieve.py::retrieve_context()` → ChromaDB cosine similarity (top-3) → string konteks gabungan.
4. **LLM** — `generate_response(prompt, context)` → susunan pesan (system prompt + konteks RAG + input user) → dikirim ke Ollama lokal (`http://localhost:11434/v1`, model `qwen2.5:7b`) via OpenAI-compatible client → jawaban teks AI. (9Router dikomentari dan tidak aktif.)
5. **TTS + RVC** — `synthesize_voice(text)` (async):
   - gTTS (`lang="id"`) menghasilkan MP3.
   - pydub + ffmpeg mengonversi MP3 → WAV 16kHz mono.
   - RVC (`rvc_python.infer.RVCInference`, model `mi-test.pth`, device `cuda:0`, pitch shift `+6`, f0 method `pm`) melakukan voice conversion ke suara karakter.
   - soundfile membaca hasil dan mengonversi ke int16 PCM bytes 16kHz mono.
   - Jika model RVC tidak tersedia, fallback ke output gTTS langsung.
6. **Output**: `pcm` bytes — raw PCM 16-bit 16kHz mono siap diputar atau dikirim via jaringan.

### 3.2 Entry Point Tiap Mode

- **`main.py`**: Pengguna ketik teks via `input()` → `retrieve_context()` → `generate_response()` → `synthesize_voice_sync()` → `play_audio()` via `pygame.mixer`. Tidak melibatkan mikrofon atau STT.
- **`laptop_test.py`**: PyAudio buka stream input (mikrofon) → rekam chunk 1024 sampel → deteksi speech via RMS > 500 → henti jika diam berlebihan melebihi 1500ms → kirim buffer ke `process_turn()` → terima `response_pcm` → putar via PyAudio stream output.
- **`esp32_server.py`**: WebSocket klien ESP32 terhubung → terima biner PCM → masuk ke buffer → VAD server-side (RMS > 500 update `last_speech`; jika diam > 1500ms proses buffer) → `process_turn(buffer)` → kirim balas `response_pcm` bytes via WebSocket ke ESP32.

### 3.3 Format Data Server WebSocket (`esp32_server.py`)

- Transport: **WebSocket** (FastAPI + uvicorn).
- Endpoint: `GET /ws`.
- Host/Port: `0.0.0.0:8080` (konfigurable via `settings.ws_host` / `settings.ws_port`).
- Masuk (client → server): binary frame berisi raw **PCM 16-bit 16kHz mono**.
- Keluar (server → client): binary frame berisi raw **PCM 16-bit 16kHz mono** (respons AI yang sudah melewati pipeline TTS+RVC).
- VAD di sisi server: RMS energy threshold `> 500` untuk deteksi speech, silence timeout `1500ms` untuk segmentasi ucapan.

---

## 4. Titik Sambung (Integration Points)

### 4.1 Fungsi yang Menerima Teks User & Menghasilkan Jawaban Teks AI

Di `pipeline.py`:

```python
def generate_response(prompt: str, context: str = "") -> str:
```

- **Parameter input**:
  - `prompt` (`str`): teks pertanyaan user.
  - `context` (`str`, default `""`): konteks hasil RAG dari ChromaDB.
- **Tipe return**: `str` — jawaban teks AI, atau pesan fallback `"Maaf, terjadi kesalahan koneksi ke layanan AI. Coba lagi sebentar."` jika LLM gagal.
- Alur internal: susun `messages` (system prompt → konteks RAG → user prompt) → panggil Ollama OpenAI-compatible client (`http://localhost:11434/v1`) → ambil `resp.choices[0].message.content`.

Fungsi pembantu RAG yang dipakainya:

```python
def retrieve_context(query: str, top_k: int | None = None) -> str:
```
- Lokasi: `rag/retrieve.py` baris 58–60.
- Mengembalikan string konteks gabungan (top-k chunks dari ChromaDB, dipisahkan dengan `"\n\n"`).

### 4.2 Bagian yang Memanggil TTS

Di `pipeline.py`:

```python
async def synthesize_voice(text: str) -> bytes:
```

- Dipanggil oleh `process_turn()` (baris ~230): `pcm = await synthesize_voice(response)`.
- Dipanggil oleh `main.py` via wrapper sinkron `synthesize_voice_sync(text)` (baris 211–213): `return asyncio.run(synthesize_voice(text))`.
- Internal: gTTS → pydub/ffmpeg → RVC (`_rvc.infer_file()`) → soundfile → int16 PCM bytes.

### 4.3 Fungsi STT (untuk referensi migrasi)

```python
def transcribe(audio_bytes: bytes) -> str:
```
- Lokasi: `pipeline.py` baris 83–93 (versi saat ini).
- Input: raw PCM 16-bit 16kHz mono bytes.
- Output: `str` — teks transkripsi, atau `""` jika gagal.
- Implementasi saat ini: `speech_recognition.Recognizer().recognize_google(audio_data, language="id-ID")`.

---

## 5. Dependensi Terpasang di Virtual Environment (`venv`)

Berdasarkan `pip freeze` di `venv`:

| Paket | Versi | Digunakan Oleh |
|-------|-------|----------------|
| `fastapi` | 0.141.1 | `esp32_server.py` (WebSocket server) |
| `uvicorn` | 0.53.0 | `esp32_server.py` (menjalankan server) |
| `httpx` | 0.28.1 | Tersedia di venv, belum dipakai kode saat ini |
| `openai` | 3.28.0 | `pipeline.py` (klien Ollama / 9Router) |
| `pydantic` | 2.13.5 | `config.py` |
| `pydantic-settings` | 2.15.0 | `config.py` |
| `chromadb` | 1.5.9 | `rag/retrieve.py`, `rag/build_index.py` |
| `sentence-transformers` | 3.4.1 | `rag/retrieve.py`, `rag/build_index.py` (embedding) |
| `speech-recognition` / `SpeechRecognition` | 3.17.0 | `pipeline.transcribe()`, `stt-test.py` (STT Google API) |
| `gTTS` | 2.5.4 | `pipeline.synthesize_voice` (TTS baseline) |
| `pydub` | 0.25.1 | `pipeline.py` (konversi MP3 → WAV, butuh `ffmpeg` eksternal) |
| `rvc-python` | 0.1.5 | `pipeline.py` (voice conversion RVC) |
| `soundfile` | 0.14.0 | `pipeline.py` (baca/tulis WAV / PCM) |
| `numpy` | 1.23.5 | `pipeline.py`, `esp32_server.py`, `laptop_test.py` (manipulasi array audio) |
| `pygame` | 2.6.1 | `main.py`, `tts-test.py` (playback audio) |
| `PyAudio` | 0.2.14 | `laptop_test.py` (input mikrofon + output speaker) |

**Catatan penting**: `ffmpeg` adalah dependensi eksternal (bukan paket Python), diperlukan oleh pydub untuk konversi MP3 → WAV. Harus terinstall terpisah dan tersedia di PATH atau di `C:\ffmpeg\bin\ffmpeg.exe`.

---

## 6. Observasi & Catatan

1. **STT saat ini masih tergantung internet** — Google Speech Recognition API (free tier) melalui `speech_recognition`. Tidak ada fallback lokal saat ini.
2. **LLM aktif adalah Ollama lokal** — 9Router (cloud) sudah dikonfigurasi di `config.py` tetapi panggilannya dikomentari di `pipeline.generate_response()`.
3. **RVC membutuhkan GPU** — `settings.rvc_device` default `"cuda:0"`. Jika model `.pth` hilang, pipeline fallback ke output gTTS tanpa konversi suara.
4. **`with-stt.py` adalah kode deprecated** — tidak digunakan oleh entry point mana pun; konfigurasi dan library-nya divergen dari pipeline utama.
5. **Tidak ada `requirements.txt` asli** sebelum audit — dibuat baru berdasarkan `pip freeze` agar reproducible.
6. **WebSocket adalah satu-satunya antarmuka jaringan** antara ESP32 dan server; tidak ada REST API untuk pipeline suara.
7. **Semua file rahasia & model besar (`*.pth`, `.env`, `chroma_db/`, `venv/`) gitignored** — harus disiapkan sendiri saat cloning ulang.

---

Akhir laporan audit.
