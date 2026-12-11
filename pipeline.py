"""Shared pipeline: STT -> RAG -> LLM -> TTS+RVC -> PCM bytes.

Imported by tests and server.py.
RVC model and WhisperModel are loaded once at first use for performance.
"""
from __future__ import annotations

import asyncio
import io
import shutil
import tempfile
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from gtts import gTTS
from openai import OpenAI
from pydub import AudioSegment
from rvc_python.infer import RVCInference

from config import settings
from rag.retrieve import Retriever

ROOT = Path(__file__).resolve().parent

# pydub needs ffmpeg to convert gTTS MP3 -> WAV
_FFMPEG = shutil.which("ffmpeg") or r"C:\ffmpeg\bin\ffmpeg.exe"
AudioSegment.converter = _FFMPEG

# ---------------------------------------------------------------------------
# RVC model (loaded once at first use)
# ---------------------------------------------------------------------------
_rvc: Optional[RVCInference] = None
_rvc_ready = False


def _init_rvc() -> None:
    """Load the RVC model once. Called lazily on first use."""
    global _rvc, _rvc_ready
    if _rvc_ready:
        return
    torch.backends.cudnn.enabled = False
    _rvc = RVCInference(device=settings.rvc_device)
    model_path = ROOT / settings.rvc_model_path
    if model_path.exists():
        _rvc.load_model(str(model_path))
        index_path = settings.rvc_index_path
        _rvc.set_params(
            f0method=settings.rvc_f0_method,
            f0up_key=settings.rvc_pitch_shift,
            index_path=index_path if index_path and (ROOT / index_path).exists() else "",
            index_rate=0.5,
        )
    else:
        print(f"[Warning] RVC model '{settings.rvc_model_path}' not found at {model_path}")
    _rvc_ready = True


# ---------------------------------------------------------------------------
# RAG retriever (loaded once at startup)
# ---------------------------------------------------------------------------
_rag_retriever: Optional[Retriever] = None
_rag_ready = False


def _init_rag() -> None:
    """Load ChromaDB client, collection, and SentenceTransformer once."""
    global _rag_retriever, _rag_ready
    if _rag_ready:
        return
    _rag_retriever = Retriever()
    _rag_retriever._ensure()
    _rag_ready = True


# ---------------------------------------------------------------------------
# WhisperModel (loaded once at first use)
# ---------------------------------------------------------------------------
_whisper: Optional[WhisperModel] = None
_whisper_ready = False


def _init_whisper() -> None:
    """Load the Faster-Whisper model once. Called lazily on first use."""
    global _whisper, _whisper_ready
    if _whisper_ready:
        return
    try:
        _whisper = WhisperModel(
            settings.whisper_model_size,
            device="cuda",
            compute_type="float16",
        )
    except Exception as e:
        print(f"[Whisper] Failed to load model on cuda: {e}")
        try:
            _whisper = WhisperModel(
                settings.whisper_model_size,
                device="cpu",
                compute_type="int8",
            )
        except Exception as e2:
            print(f"[Whisper] Failed to load model on cpu: {e2}")
            _whisper = None
    _whisper_ready = True


def get_whisper() -> Optional[WhisperModel]:
    """Public accessor for the loaded Whisper model (loaded at startup)."""
    _init_whisper()
    return _whisper


# ---------------------------------------------------------------------------
# 9Router LLM client
# ---------------------------------------------------------------------------
def _get_llm_client() -> OpenAI:
    return OpenAI(
        base_url=settings.ninerouter_base_url,
        api_key=settings.ninerouter_api_key or "not-needed",
    )


SYSTEM_PROMPT = (
    "Kamu adalah asisten virtual rumah sakit yang ramah dan membantu. "
    "Gunakan bahasa Indonesia sehari-hari yang natural dan mudah dipahami, "
    "seperti berbicara dengan teman dekat. "
    "Gunakan tanda baca koma (,) untuk jeda napas singkat, "
    "dan akhiri kalimat dengan tanda seru atau tanya agar intonasinya naik. "
    "Jangan gunakan kata gaul yang terkesan dipaksakan. "
    "Hanya jawab pertanyaan tentang rumah sakit, gunakan konteks yang diberikan."
    "Jika ditanya selain urusan rumah sakit, Minta maaf lalu tolak untuk menjawab"
)


# ---------------------------------------------------------------------------
# STT (Faster-Whisper lokal)
# ---------------------------------------------------------------------------
def _pcm_to_float32(audio_bytes: bytes, sample_rate: int = 16000) -> np.ndarray:
    """Convert raw int16 PCM bytes to float32 numpy array (mono)."""
    if not audio_bytes:
        return np.array([], dtype=np.float32)
    samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
    samples /= 32768.0
    return samples


def transcribe(audio_bytes: bytes) -> str:
    """Transcribe PCM 16-bit 16kHz mono audio using local Faster-Whisper.

    Returns the transcribed text in Indonesian, or "" on any error so the
    caller never crashes if Whisper is unavailable.
    """
    if not audio_bytes:
        return ""

    _init_whisper()
    if _whisper is None:
        print("[STT] Whisper model not available.")
        return ""

    try:
        audio = _pcm_to_float32(audio_bytes, settings.ws_sample_rate)
        segments, _info = _whisper.transcribe(
            audio,
            language="id",
            vad_filter=False,
        )
        text = " ".join(seg.text for seg in segments).strip()
        return text
    except Exception as e:
        print(f"[STT] Whisper error: {e}")
        return ""


# ---------------------------------------------------------------------------
# RAG
# ---------------------------------------------------------------------------
def retrieve_context(query: str, top_k: int | None = None) -> str:
    """Retrieve top-k context from ChromaDB for the query (shared retriever)."""
    _init_rag()
    if _rag_retriever is None:
        return ""
    return _rag_retriever.build_context(query, top_k)


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
def generate_response(prompt: str, context: str = "") -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if context:
        messages.append(
            {"role": "system", "content": f"[Konteks rumah sakit]:\n{context}"}
        )
    messages.append({"role": "user", "content": prompt})

    # --- 9Router ---
    # try:
    #     client = _get_llm_client()
    #     resp = client.chat.completions.create(
    #         model=settings.ninerouter_model,
    #         messages=messages,
    #         max_tokens=512,
    #         temperature=0.7,
    #     )
    #     content = resp.choices[0].message.content or ""
    #     if content.strip():
    #         return content
    # except Exception as e:
    #     print(f"[LLM] 9Router error: {e}")

    # --- Local Ollama ---
    try:
        ollama_client = OpenAI(
            base_url=settings.ollama_base_url,
            api_key="not-needed",
        )
        resp = ollama_client.chat.completions.create(
            model=settings.ollama_model,
            messages=messages,
            max_tokens=512,
            temperature=0.7,
        )
        content = resp.choices[0].message.content or ""
        if content.strip():
            return content
    except Exception as e:
        print(f"[LLM] Ollama error: {e}")

    return "Maaf, terjadi kesalahan koneksi ke layanan AI. Coba lagi sebentar."


# ---------------------------------------------------------------------------
# TTS + RVC
# ---------------------------------------------------------------------------
async def synthesize_voice(text: str) -> bytes:
    """Text -> gTTS MP3 -> WAV -> RVC -> 16kHz mono PCM bytes."""
    torch.backends.cudnn.enabled = False
    _init_rvc()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tts_mp3 = tmp / "tts.mp3"
        tts_wav = tmp / "tts.wav"
        rvc_out = tmp / "rvc.wav"

        # gTTS (text -> MP3)
        try:
            tts = gTTS(text, lang="id", slow=False)
            tts.save(str(tts_mp3))
        except Exception as e:
            print(f"[TTS] gTTS error: {e}")
            silence = np.zeros(settings.ws_sample_rate, dtype=np.int16)
            return silence.tobytes()

        # MP3 -> WAV at 16kHz mono (pydub needs ffmpeg; also resamples so
        # playback isn't slow-mo when gTTS source is ~22kHz)
        try:
            sound = AudioSegment.from_mp3(str(tts_mp3))
            sound = sound.set_frame_rate(settings.ws_sample_rate).set_channels(1)
            sound.export(str(tts_wav), format="wav")
        except Exception as e:
            print(f"[TTS] MP3->WAV conversion error: {e}")
            silence = np.zeros(settings.ws_sample_rate, dtype=np.int16)
            return silence.tobytes()

        # RVC conversion
        if _rvc_ready and (ROOT / settings.rvc_model_path).exists():
            try:
                _rvc.infer_file(str(tts_wav), str(rvc_out))
            except Exception as e:
                print(f"[RVC] inference failed ({e}); falling back to raw gTTS audio.")
                rvc_out = tts_wav
        else:
            # Fallback: use TTS output directly
            rvc_out = tts_wav

        # Convert to int16 PCM bytes, resampling RVC output to 16kHz mono.
        # Route through ffmpeg (pydub export) so >8kHz energy is lowpassed;
        # plain np.interp folds it back as aliasing hiss (extra cempreng).
        final_wav = tmp / "final16.wav"
        try:
            seg = AudioSegment.from_file(str(rvc_out)).set_channels(1)
            seg.export(
                str(final_wav),
                format="wav",
                parameters=["-ar", str(settings.ws_sample_rate)],
            )
            rvc_out = final_wav
        except Exception as e:
            print(f"[TTS] ffmpeg resample to 16kHz failed ({e}); decoding as-is.")

        audio, sr = sf.read(str(rvc_out))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)  # mono
        if sr != settings.ws_sample_rate:
            num_samples = int(round(len(audio) * settings.ws_sample_rate / sr))
            audio = np.interp(
                np.linspace(0, len(audio) - 1, num_samples),
                np.arange(len(audio)),
                audio,
            ).astype(np.float64)
        # soundfile reads as float64; convert to int16
        audio = np.clip(audio, -1.0, 1.0)
        pcm = (audio * 32767).astype(np.int16)
        return pcm.tobytes()


def synthesize_voice_sync(text: str) -> bytes:
    """Synchronous wrapper for synthesize_voice."""
    return asyncio.run(synthesize_voice(text))


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
async def process_turn(audio_bytes: bytes) -> bytes:
    """Full pipeline: STT -> RAG -> LLM -> TTS+RVC -> PCM bytes."""
    text = transcribe(audio_bytes)
    if not text.strip():
        return b""

    context = retrieve_context(text)
    response = generate_response(text, context)
    if not response.strip():
        return b""

    pcm = await synthesize_voice(response)
    return pcm


async def init_all_models() -> None:
    """Load and warmup all models at server startup.

    Runs Whisper, RAG, and (optionally) RVC initialization plus one short
    dummy TTS warmup so CUDA/PyTorch memory is allocated before the server
    is ready to accept requests.
    """
    start_all = time.perf_counter()
    torch.backends.cudnn.enabled = False

    t0 = time.perf_counter()
    _init_whisper()
    print(f"[STARTUP] Whisper loaded in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    _init_rag()
    print(f"[STARTUP] RAG loaded in {time.perf_counter() - t0:.1f}s")

    if settings.enable_tts:
        t0 = time.perf_counter()
        _init_rvc()
        print(f"[STARTUP] RVC loaded in {time.perf_counter() - t0:.1f}s")

        # Dummy warmup: synthesize one short word so CUDA memory is allocated
        t0 = time.perf_counter()
        try:
            await synthesize_voice("Tes.")
            print(f"[STARTUP] Warmup done in {time.perf_counter() - t0:.1f}s")
        except Exception as e:
            print(f"[STARTUP] Warmup skipped ({e})")
    else:
        print("[STARTUP] TTS disabled (enable_tts=False); skipping RVC init and warmup")

    print(f"[STARTUP] All models initialized in {time.perf_counter() - start_all:.1f}s")
