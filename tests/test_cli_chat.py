"""CLI chat test: input teks via keyboard -> pipeline -> playback via pygame.

Induk: main.py (dipindahkan dari root).
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pygame

from config import settings
from pipeline import generate_response, retrieve_context, synthesize_voice


def play_audio(pcm: bytes) -> None:
    """Play raw PCM 16-bit 16kHz mono bytes via pygame."""
    import wave
    import io

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(settings.ws_sample_rate)
        wf.writeframes(pcm)
    wav_buf.seek(0)

    pygame.mixer.init()
    pygame.mixer.music.load(wav_buf, "wav")
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)
    pygame.mixer.quit()


def main() -> None:
    print("\n=== AI Voice Assistant (CLI Chat) ===")
    print("Ketik 'exit' untuk keluar.\n")

    while True:
        user_input = input("Anda: ")
        if user_input.lower() in ["exit", "keluar"]:
            print("Sampai jumpa!")
            break
        if not user_input.strip():
            continue

        print("\nAI sedang berpikir...")
        context = retrieve_context(user_input)
        ai_response = generate_response(user_input, context)
        resp = (ai_response or "").strip()
        print(f"AI: {ai_response}\n")

        if not resp or resp == "Maaf, terjadi kesalahan koneksi ke layanan AI. Coba lagi sebentar.":
            print("[SKIP] Tidak ada respons valid untuk diucapkan.\n")
            continue

        print("[1/2] Generate suara dasar + RVC...")
        pcm = asyncio.run(synthesize_voice(resp))

        print("[2/2] Memutar audio...\n")
        play_audio(pcm)


if __name__ == "__main__":
    main()
