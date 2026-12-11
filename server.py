"""Production entry point: FastAPI + Uvicorn server for Faster-Whisper STT + LLM + RAG.

Run directly:
    python server.py

Endpoints:
    GET  /          -> health status
    POST /transcribe -> speech-to-text + RAG/LLM reply
"""
from __future__ import annotations

import io
import os
import sys
import wave
from pathlib import Path

# Ensure torch bundled DLLs (including cuDNN) are discoverable on Windows
# so Faster-Whisper / RVC can use CUDA without manual PATH setup.
_torch_lib_dir = None
for _p in sys.path:
    _cand = os.path.join(_p, "torch", "lib")
    if os.path.isdir(_cand):
        _torch_lib_dir = _cand
        break
if not _torch_lib_dir:
    _cand = os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages", "torch", "lib")
    if os.path.isdir(_cand):
        _torch_lib_dir = _cand
if _torch_lib_dir:
    os.environ["PATH"] = _torch_lib_dir + os.pathsep + os.environ.get("PATH", "")
    # os.add_dll_directory is the Windows-native way to register DLL search paths
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(_torch_lib_dir)
        except Exception:
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
import uvicorn

from config import settings
from pipeline import (
    generate_response,
    get_whisper,
    init_all_models,
    retrieve_context,
    synthesize_voice,
)

from beacon import ServerBeacon

@asynccontextmanager
async def lifespan(app: FastAPI):
    global beacon
    beacon = ServerBeacon(
        service_port=settings.server_port,
        bind_ip=settings.beacon_bind_ip,
        broadcast_ip=settings.beacon_broadcast_ip,
        broadcast_port=settings.beacon_port,
        interval=settings.beacon_interval,
    )
    try:
        await init_all_models()
        print("[Server] Loading Indonesian wordlist for spelling correction...")
        _id_word_list = _load_indonesian_wordlist()
        print(f"[Server] Wordlist loaded: {len(_id_word_list)} words.")
        print(f"[Server] TTS enabled: {settings.enable_tts}")
        if settings.beacon_enabled:
            beacon.start()
            print(
                f"[Beacon] Broadcasting on {beacon.bind_ip}:0 -> "
                f"{beacon.broadcast_ip}:{beacon.broadcast_port} "
                f"(port {settings.server_port})"
            )
        print("[Server] Ready.")
        yield
    finally:
        if beacon:
            beacon.stop()
            print("[Beacon] Stopped.")

app = FastAPI(title="Hospital Assistant Faster-Whisper Server", lifespan=lifespan)

# ---------------------------------------------------------------------------
# Global model instances (loaded at startup)
# ---------------------------------------------------------------------------
_id_word_list: set[str] = set()
LATEST_WAV_BYTES: bytes = b""
beacon: ServerBeacon | None = None


def _load_indonesian_wordlist() -> set[str]:
    """Load Indonesian word frequency list from wordfreq for spelling correction."""
    try:
        from wordfreq import word_frequency
        # wordfreq doesn't expose a full list directly; iterate common words
        # via its internal iterator if available, otherwise fallback to empty.
        words: set[str] = set()
        try:
            from wordfreq import iter_word_list
            for w in iter_word_list("id"):
                words.add(w)
        except Exception:
            pass
        return words
    except Exception as e:
        print(f"[Spelling] wordfreq not available: {e}")
        return set()


def _correct_spelling(text: str) -> str:
    """Simple Indonesian spelling correction using wordfreq + rapidfuzz."""
    if not _id_word_list or not text.strip():
        return text
    try:
        from rapidfuzz import process, fuzz
    except Exception:
        return text

    words = text.split()
    corrected: list[str] = []
    for w in words:
        # Strip punctuation for lookup, keep original for output
        clean = w.strip(".,!?;:\"'()[]{}")
        if not clean:
            corrected.append(w)
            continue
        if clean.lower() in _id_word_list:
            corrected.append(w)
            continue
        match = process.extractOne(clean.lower(), _id_word_list, scorer=fuzz.ratio, score_cutoff=85)
        if match:
            suggestion = match[0]
            # Preserve capitalization
            if clean[0].isupper():
                suggestion = suggestion.capitalize()
            corrected.append(w.replace(clean, suggestion))
        else:
            corrected.append(w)
    return " ".join(corrected)


def _pcm_to_wav_bytes(pcm: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw int16 mono PCM bytes into a WAV container in-memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
async def health() -> dict:
    return {
        "status": "ok",
        "whisper_loaded": get_whisper() is not None,
        "whisper_model": settings.whisper_model_size,
        "enable_tts": settings.enable_tts,
    }


@app.post("/transcribe")
async def transcribe(request: Request) -> JSONResponse:
    # --- Validate device token ---
    token = request.headers.get("X-Device-Token", "")
    if token != settings.device_token:
        raise HTTPException(status_code=401, detail="Invalid device token")

    # --- Read raw WAV bytes ---
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty request body")

    # --- Decode WAV in-memory (wave + numpy, no tempfile/PyAV) ---
    try:
        wav_buf = io.BytesIO(body)
        with wave.open(wav_buf, "rb") as wf:
            n_channels = wf.getnchannels()
            samp_width = wf.getsampwidth()
            frame_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw_frames = wf.readframes(n_frames)

        if samp_width != 2:
            raise HTTPException(status_code=400, detail=f"Expected 16-bit PCM, got {samp_width * 8}-bit")
        if frame_rate != settings.ws_sample_rate:
            raise HTTPException(
                status_code=400,
                detail=f"Expected {settings.ws_sample_rate} Hz, got {frame_rate} Hz",
            )

        samples = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32)
        if n_channels > 1:
            samples = samples.reshape(-1, n_channels).mean(axis=1)
        samples /= 32768.0
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"WAV decode error: {e}")

    # --- Faster-Whisper transcription ---
    whisper = get_whisper()
    if whisper is None:
        raise HTTPException(status_code=503, detail="Whisper model not available")

    try:
        segments, info = whisper.transcribe(
            samples,
            language="id",
            vad_filter=True,
        )
        # Filter out segments with high no-speech probability (anti-hallucination)
        filtered_segments = [
            seg for seg in segments
            if getattr(seg, "no_speech_prob", 0.0) <= 0.6
        ]
        raw_text = " ".join(seg.text for seg in filtered_segments).strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Whisper transcription error: {e}")

    # --- Spelling correction (Indonesian) ---
    corrected_text = _correct_spelling(raw_text)

    # --- Noise / short-utterance / hallucination filter ---
    words = corrected_text.split()
    normalized = corrected_text.lower().strip(".,!? ")
    hallucination_phrases = {"terima kasih", "trimakasih", "terimakasih"}
    if len(words) < 2 or normalized in hallucination_phrases:
        print(f"[IGNORED] Noise / ucapan terlalu pendek / halusinasi: '{corrected_text}'")
        return JSONResponse(
            content={
                "success": True,
                "ignored": True,
                "text": corrected_text,
                "reply": "",
            }
        )

    # --- RAG + LLM ---
    try:
        context = retrieve_context(corrected_text)
        reply = generate_response(corrected_text, context)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG/LLM error: {e}")

    # --- TTS (optional) ---
    global LATEST_WAV_BYTES
    has_audio = False
    if settings.enable_tts:
        try:
            pcm_bytes = await synthesize_voice(reply)
            if pcm_bytes:
                LATEST_WAV_BYTES = _pcm_to_wav_bytes(
                    pcm_bytes, getattr(settings, "ws_sample_rate", 16000)
                )
                print(f"[TTS] Saved WAV: {len(LATEST_WAV_BYTES)} bytes")
                has_audio = True
        except Exception as e:
            print(f"[TTS] Error: {e}")

    return JSONResponse(
        content={
            "success": True,
            "ignored": False,
            "text": corrected_text,
            "raw_text": raw_text,
            "reply": reply,
            "language": "id",
            "has_audio": has_audio,
            "audio_url": f"{str(request.base_url).rstrip('/')}/audio/latest" if has_audio else None,
        }
    )


@app.get("/audio/latest")
async def audio_latest(request: Request) -> Response:
    token = request.headers.get("X-Device-Token", "")
    if token != settings.device_token:
        raise HTTPException(status_code=401, detail="Invalid device token")
    if not LATEST_WAV_BYTES:
        raise HTTPException(status_code=404, detail="No audio available")
    return Response(content=LATEST_WAV_BYTES, media_type="audio/wav")


if __name__ == "__main__":
    uvicorn.run(app, host=settings.server_host, port=settings.server_port)
