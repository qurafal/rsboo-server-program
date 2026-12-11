"""Background UDP broadcast beacon for ESP32-S3 local discovery.

Broadcasts a 5-byte big-endian binary packet
    struct.pack("!BBBH", 0xAA, 0x55, 0x01, service_port)
to the LAN broadcast address on UDP port 4210 every 2.0 seconds so ESP32-S3
nodes on the same local network can discover this server's listen IP + port
without manual configuration.
"""
from __future__ import annotations

import socket
import struct
import threading

PACKET_FMT = "!BBBH"
HEADER = (0xAA, 0x55, 0x01)
DEFAULT_BROADCAST_IP = "255.255.255.255"
DEFAULT_BROADCAST_PORT = 4210
DEFAULT_INTERVAL = 2.0


class ServerBeacon:
    """Daemon-threaded UDP broadcast beacon.

    Args:
        service_port: actual HTTP/WebSocket/TCP port the server listens on.
        bind_ip: explicit LAN IPv4 to bind the broadcast socket to
            (env override takes precedence; auto-detected if None).
        broadcast_ip: destination broadcast address.
        broadcast_port: destination UDP port.
        interval: seconds between broadcasts.
    """

    def __init__(
        self,
        service_port: int,
        bind_ip: str | None = None,
        broadcast_ip: str = DEFAULT_BROADCAST_IP,
        broadcast_port: int = DEFAULT_BROADCAST_PORT,
        interval: float = DEFAULT_INTERVAL,
    ) -> None:
        self.service_port = service_port
        self.bind_ip = bind_ip or self._detect_bind_ip()
        self.broadcast_ip = broadcast_ip
        self.broadcast_port = broadcast_port
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.packet = struct.pack(PACKET_FMT, *HEADER, service_port)

    @staticmethod
    def _detect_bind_ip() -> str:
        """Detect the active outbound LAN IPv4 address.

        Priority:
          1. Non-transmitting UDP route lookup:
             connect(("8.8.8.8", 80)) -> getsockname()[0]
             (works on offline routers with a default gateway; no packet sent)
          2. Fallback for offline routers/hotspots with no default gateway:
             iterate gethostbyname_ex(hostname)[2], preferring non-loopback
             LAN addresses (192.168.*, 10.*) over 127.* and WSL2/Hyper-V
             virtual interfaces (172.16-31.*).
        """
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect(("8.8.8.8", 80))
            return probe.getsockname()[0]
        except OSError:
            pass
        finally:
            probe.close()

        try:
            addresses = socket.gethostbyname_ex(socket.gethostname())[2]
        except OSError:
            addresses = []

        for addr in addresses:
            if addr.startswith("127."):
                continue
            parts = addr.split(".")
            if parts[0] == "172":
                try:
                    second = int(parts[1])
                except (ValueError, IndexError):
                    continue
                if 16 <= second <= 31:
                    continue
                return addr
            if addr.startswith(("192.168.", "10.")):
                return addr

        return socket.gethostbyname(socket.gethostname())

    def start(self) -> None:
        """Start the background broadcast thread if not already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="server-beacon"
        )
        self._thread.start()

    def _run(self) -> None:
        target = (self.broadcast_ip, self.broadcast_port)
        while not self._stop.is_set():
            sock = None
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((self.bind_ip, 0))
                sock.sendto(self.packet, target)
            except OSError as exc:
                print(f"[Beacon] error: {exc}")
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
            self._stop.wait(self.interval)

    def stop(self) -> None:
        """Signal shutdown, join the thread, and release the socket."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
