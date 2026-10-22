"""WebSocket server for ESP32 deployment.

Receives PCM 16-bit 16kHz mono frames, runs VAD, and streams
pipeline responses back as PCM bytes.
"""
from __future__ import annotations

import asyncio
import time
from typing import Optional

import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.websockets import WebSocket

from config import settings
from pipeline import process_turn

app = FastAPI(title="Hospital Assistant WebSocket Server")


def _rms(chunk: bytes) -> float:
    """Compute RMS energy of a 16-bit PCM chunk."""
    if not chunk:
        return 0.0
    samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples ** 2)))


def _silence_detected(last_speech_time: Optional[float]) -> bool:
    """Return True if silence has persisted past the VAD timeout."""
    if last_speech_time is None:
        return False
    elapsed_ms = (time.time() - last_speech_time) * 1000.0
    return elapsed_ms > settings.vad_silence_timeout_ms


async def handle_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    buffer = bytearray()
    last_speech: Optional[float] = None
    silence_timeout_s = settings.vad_silence_timeout_ms / 1000.0

    try:
        while True:
            data = await websocket.receive_bytes()
            if not data:
                continue

            buffer.extend(data)

            # Update speech detection based on recent chunk energy
            chunk_rms = _rms(data)
            if chunk_rms > 500:  # energy threshold for speech
                last_speech = time.time()
            else:
                if last_speech is not None and _silence_detected(buffer, last_speech):
                    # Process the accumulated audio
                    audio = bytes(buffer)
                    buffer.clear()
                    last_speech = None

                    response_pcm = await process_turn(audio)
                    if response_pcm:
                        await websocket.send_bytes(response_pcm)
    except Exception as e:
        print(f"[WS] Connection closed: {e}")


@app.get("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    await handle_ws(websocket)


if __name__ == "__main__":
    uvicorn.run(app, host=settings.ws_host, port=settings.ws_port)