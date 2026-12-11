# rsboo-serverv2

Hospital Assistant backend: FastAPI + Uvicorn server for Faster-Whisper STT + LLM + RAG (+ optional Edge-TTS/RVC voice). ESP32-S3 nodes on the same LAN can auto-discover the server's IP and service port via a background UDP broadcast beacon.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Configuration (.env)](#configuration-env)
- [UDP Server Beacon (ESP32-S3 Discovery)](#udp-server-beacon-esp32-s3-discovery)
- [Discovery Protocol Specification](#discovery-protocol-specification)
- [API Endpoints](#api-endpoints)
- [Project Structure](#project-structure)
- [Development & Testing](#development--testing)
- [Lifecycle & Safety Notes](#lifecycle--safety-notes)

## Overview

`rsboo-serverv2` is the server side of a voice-enabled hospital assistant. It exposes:

- `GET /` — health status
- `POST /transcribe` — speech-to-text (Faster-Whisper, Indonesian) → RAG context → LLM reply → optional TTS audio
- `GET /audio/latest` — latest synthesized WAV audio

ESP32-S3 clients on the same local network can find the server without hardcoding an IP by listening for UDP broadcast beacons on port `4210`.

## Architecture

```
ESP32-S3 clients  (UDP listener on port 4210)
        │  discover via broadcast beacon
        ▼
┌─────────────────────────────────────────┐
│  ServerBeacon (beacon.py)               │
│  - daemon threading.Thread              │
│  - broadcasts 5-byte packet every 2.0s  │
│  - binds to active LAN IPv4 only        │
└─────────────────────────────────────────┘
        │
┌─────────────────────────────────────────┐
│  FastAPI app (server.py)                │
│  - lifespan: model init → beacon.start  │
│  - /transcribe, /audio/latest, /        │
└─────────────────────────────────────────┘
        │
┌─────────────────────────────────────────┐
│  pipeline.py                            │
│  - Whisper STT → RAG (ChromaDB) → LLM   │
│  - optional gTTS + RVC voice synthesis  │
└─────────────────────────────────────────┘
        │
    config.py  (pydantic-settings, .env)
```

## Quick Start

### Prerequisites

- Python 3.10+
- Windows (project developed/tested on Windows; `os.add_dll_directory` is used for torch CUDA DLLs)
- `ffmpeg` on PATH (or `C:\ffmpeg\bin\ffmpeg.exe`) for gTTS MP3→WAV conversion in `pipeline.py`

### Install

```powershell
# Create and activate venv
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### Run

```powershell
.\venv\Scripts\python.exe server.py
```

The server listens on `settings.server_host` (`0.0.0.0` by default) at `settings.server_port` (`8000` by default). The beacon starts automatically after models load and broadcasts on the detected LAN adapter.

### Verify

```powershell
# Health check
Invoke-RestMethod http://localhost:8000/

# Beacon: listen on UDP 4210 from another host on the same LAN,
# or capture on this host; expect a 5-byte packet aa 55 01 <port>
```

## Configuration (.env)

Configuration is loaded from `.env` via pydantic-settings (`config.py`). Create a `.env` at the project root:

```ini
# --- HTTP server ---
SERVER_HOST=0.0.0.0
SERVER_PORT=8000
DEVICE_TOKEN=esp32-local-token

# --- Whisper STT ---
WHISPER_MODEL_SIZE=small
ENABLE_TTS=true

# --- LLM (9Router / Ollama) ---
NINEROUTER_BASE_URL=
NINEROUTER_API_KEY=
NINEROUTER_MODEL=qwen2.5:7b
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=qwen2.5:7b

# --- RAG (ChromaDB) ---
CHROMA_DB_PATH=./chroma_db
CHROMA_COLLECTION=hospital_knowledge
RAG_EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
RAG_CHUNK_SIZE=300
RAG_CHUNK_OVERLAP=50
RAG_TOP_K=3

# --- Audio ---
WS_SAMPLE_RATE=16000
WS_CHANNELS=1
WS_BITS_PER_SAMPLE=16

# --- RVC voice ---
RVC_MODEL_PATH=Doraemon.pth
RVC_PITCH_SHIFT=0
RVC_F0_METHOD=rmvpe
RVC_INDEX_PATH=
RVC_DEVICE=cuda:0

# --- UDP Beacon (ESP32-S3 discovery) ---
BEACON_ENABLED=true
BEACON_BIND_IP=              # leave empty to auto-detect; or set a specific Wi-Fi adapter IP
BEACON_BROADCAST_IP=255.255.255.255
BEACON_PORT=4210
BEACON_INTERVAL=2.0
```

### Beacon-specific settings

| Setting | Env var | Default | Description |
|---|---|---|---|
| `beacon_enabled` | `BEACON_ENABLED` | `true` | Start the background beacon broadcaster. |
| `beacon_bind_ip` | `BEACON_BIND_IP` | *(auto)* | LAN IPv4 to bind the broadcast socket to. Leave empty to auto-detect the active outbound adapter. |
| `beacon_broadcast_ip` | `BEACON_BROADCAST_IP` | `255.255.255.255` | Destination broadcast address. |
| `beacon_port` | `BEACON_PORT` | `4210` | Destination UDP port for beacons. |
| `beacon_interval` | `BEACON_INTERVAL` | `2.0` | Seconds between broadcasts. |
| `server_port` | `SERVER_PORT` | `8000` | Also advertised as `service_port` in the beacon packet. |

## UDP Server Beacon (ESP32-S3 Discovery)

### Purpose

ESP32-S3 nodes on the same local network need to know this server's IP address and HTTP port without manual configuration. `ServerBeacon` (in `beacon.py`) solves this by repeatedly broadcasting a small binary packet on the LAN.

### How it works

1. At FastAPI lifespan startup, **after** `init_all_models()` completes, a `ServerBeacon` is constructed with `settings.server_port` as the advertised service port.
2. A daemon `threading.Thread` is started. Each cycle:
   - Creates a `SOCK_DGRAM` UDP socket.
   - Sets `SO_BROADCAST` and `SO_REUSEADDR`.
   - Binds to `(bind_ip, 0)` — **bound to a specific LAN IPv4, never left unbound**, so WSL2/Docker/Hyper-V/VPN virtual adapters cannot hijack `255.255.255.255`.
   - Sends the 5-byte packet to `255.255.255.255:4210`.
   - Closes the socket, then sleeps `interval` seconds via `threading.Event.wait()` (interruptible for graceful shutdown).
3. On shutdown (`finally` block in `lifespan`), `beacon.stop()` sets the stop event, joins the thread (5s timeout), and releases the socket.

### Bind IP selection (prevents virtual-adapter leakage)

The bind address is chosen in this priority order:

1. **Explicit override** — `settings.beacon_bind_ip` (env `BEACON_BIND_IP`), if set.
2. **Route lookup** — non-transmitting UDP probe: `connect(("8.8.8.8", 80))` → `getsockname()[0]`. This reveals the active outbound LAN IPv4 without sending any packet, and works on offline routers that have a default gateway.
3. **Fallback** — iterate `socket.gethostbyname_ex(socket.gethostname())[2]`, preferring non-loopback LAN addresses (`192.168.*`, `10.*`) over `127.*` and WSL2/Hyper-V virtual interfaces (`172.16–31.*`).

If all detection fails, falls back to `socket.gethostbyname(socket.gethostname())`.

### Crash safety

Socket creation and `bind()` happen **inside** the run loop (not in `start()`), wrapped in `try/except OSError`. If binding or sending fails (e.g., Wi-Fi adapter down at startup or mid-run), the error is logged, the socket is closed, and the next cycle retries. FastAPI startup and the background thread are never crashed by a network hiccup.

Transient `OSError` send failures are caught and logged per iteration; the beacon thread and main server keep running.

## Discovery Protocol Specification

**Packet** (5 bytes, big-endian):

```
struct.pack("!BBBH", 0xAA, 0x55, 0x01, service_port)
```

| Offset | Size | Field | Value | Meaning |
|--------|------|-------|-------|---------|
| 0 | 1 byte | magic_hi | `0xAA` | |
| 1 | 1 byte | magic_lo | `0x55` | |
| 2 | 1 byte | version | `0x01` | protocol version |
| 3 | 2 bytes | service_port | big-endian uint16 | the HTTP/WebSocket/TCP port the server listens on (from `settings.server_port`) |

**Transmission**
- Destination: `255.255.255.255` (limited broadcast)
- Destination port: `4210` (configurable via `BEACON_PORT`)
- Interval: `2.0` seconds (configurable via `BEACON_INTERVAL`)
- Source: bound to the active LAN adapter IPv4, ephemeral source port (`bind(..., 0)`)

**ESP32-S3 client behavior**
1. Join/listen on UDP port `4210` on the LAN interface.
2. Wait for a 5-byte datagram starting with `0xAA 0x55 0x01`.
3. Read bytes 3–4 as big-endian uint16 → `service_port`.
4. The sender's IP (from `recvfrom`) is the server's LAN address.
5. Connect to `http://<sender-ip>:<service_port>/` for HTTP/WebSocket/TCP traffic.

### Example decode

```python
import struct, socket

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 4210))
data, addr = sock.recvfrom(1024)
magic_hi, magic_lo, version, service_port = struct.unpack("!BBBH", data)
assert (magic_hi, magic_lo, version) == (0xAA, 0x55, 0x01)
print(f"Server discovered at {addr[0]}:{service_port}")
```

## API Endpoints

| Method | Path | Description | Auth |
|--------|------|-------------|------|
| `GET` | `/` | Health status (`status`, `whisper_loaded`, `whisper_model`, `enable_tts`) | None |
| `POST` | `/transcribe` | STT + RAG/LLM reply + optional TTS audio | `X-Device-Token` header |
| `GET` | `/audio/latest` | Latest synthesized WAV audio | `X-Device-Token` header |

`POST /transcribe` expects a raw WAV body (16-bit PCM mono, `ws_sample_rate` Hz) and requires header `X-Device-Token: <settings.device_token>`.

## Project Structure

```
rsboo-serverv2/
├── server.py            # FastAPI app + uvicorn entry point (lifespan wires beacon)
├── beacon.py            # NEW: ServerBeacon UDP broadcast broadcaster
├── config.py            # pydantic-settings configuration (.env)
├── pipeline.py          # STT → RAG → LLM → TTS(+RVC) pipeline
├── requirements.txt     # Python dependencies
├── .env                 # runtime configuration (create from example above)
├── .gitignore
├── tests/               # test scripts (tts, stt, laptop_voice, cli_chat)
├── chroma_db/           # RAG vector store
├── data/                # data directory
├── img/                 # images
├── rag/                 # RAG retrieval module
├── Doraemon.pth                         # RVC model aktif (mi-test.pth = model lama)
├── LAPORAN.md           # project report
├── audit.md             # audit notes
└── .kilo/               # Kilo agent config & plans
    └── plans/
        └── 1796807686982-udp-server-beacon-plan.md
```

## Development & Testing

### Syntax-check changed modules

```powershell
.\venv\Scripts\python.exe -m py_compile server.py config.py beacon.py
```

### Validate beacon detection + packet

```powershell
.\venv\Scripts\python.exe -c "
import config, struct
from beacon import ServerBeacon
b = ServerBeacon(8000)
print('bind_ip =', b.bind_ip)
print('packet  =', b.packet.hex())
print('unpack  =', struct.unpack('!BBBH', b.packet))
"
```

Expected output (example):
```
bind_ip = 192.168.1.15
packet  = aa55011f40
unpack  = (170, 85, 1, 8000)
```

### Run the server

```powershell
.\venv\Scripts\python.exe server.py
```

Look for startup logs:
```
[Server] Ready.
[Beacon] Broadcasting on 192.168.1.15:0 -> 255.255.255.255:4210 (port 8000)
...
[Beacon] Stopped.
```

### Tests

Test scripts live under `tests/` and are run with the venv python. They are standalone scripts (not a pytest suite — `pytest` is not in `requirements.txt`).

## Lifecycle & Safety Notes

- **Beacon starts only after models are ready.** `beacon.start()` is called immediately before `yield` in `lifespan`, following `await init_all_models()`. ESP32-S3 nodes only discover the server once `/transcribe` and `/audio/latest` can serve requests.
- **Graceful shutdown.** `beacon.stop()` runs in the `lifespan` `finally` block, joining the beacon thread with a 5s timeout and closing the socket.
- **Daemon thread.** The beacon thread is `daemon=True`, so it cannot block process exit if shutdown is interrupted.
- **No virtual-adapter hijacking.** The socket is always bound to a specific LAN IPv4 (`bind_ip, 0`), never left bound to `0.0.0.0`/unspecified, preventing WSL2/Docker/Hyper-V/VPN adapters from stealing `255.255.255.255` broadcasts.
- **Additive change.** The beacon is purely additive (no DB schema or model changes). Disable with `BEACON_ENABLED=false` if discovery is not needed.