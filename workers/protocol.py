"""Shared framing between the orchestrator and the TTS / avatar workers.

Transport: one Unix stream socket per worker (/opt/tutor/run/<name>.sock), one
client (the orchestrator) at a time.

Frame:  u32 BE header length | header (UTF-8 JSON object) | u32 BE payload length | payload bytes

This file is stdlib-only so every worker environment can import it.

--- TTS worker -----------------------------------------------------------
in   {"op":"synth","id":<turn>,"seq":<n>,"text":str,"lang":"en"|"de","instruct":str,"voice":str}
     {"op":"cancel"}                      drop everything queued / in progress
out  {"ev":"ready","sr":<int>,"voices":[...]}        once after connect
     {"ev":"audio","id","seq"} + PCM16 mono at `sr`  streamed in small chunks
     {"ev":"done","id","seq"}
     {"ev":"error","msg":str}

--- Avatar worker --------------------------------------------------------
in   {"op":"load","character":<path to image or video>}
     {"op":"audio","id":<turn>,"final":bool} + PCM16 mono 16 kHz   speech to render
     {"op":"listen"} + PCM16 mono 16 kHz   user's mic audio (only used by backends that react to it)
     {"op":"flush"}                        user interrupted: drop pending speech, go back to idle
     {"op":"pose","name":"busy"|""}        (FlashHead) look down at the desk while a tool runs / back to normal;
                                           ignored by backends without it, reset by load, kept by flush
out  {"ev":"ready","fps":25,"w":int,"h":int}         after load
     {"ev":"frame","id":<turn>,"idx":<n>} + JPEG     frame n covers audio [n/fps, (n+1)/fps) of that turn
     {"ev":"done","id":<turn>}                       all frames for audio up to `final` were sent
     {"ev":"idle"} + JPEG                            real-time 25 fps while not speaking
     {"ev":"error","msg":str}
Frames for a turn must be produced faster than real time and sent as soon as
they exist; the orchestrator pairs each one with its slice of audio.
"""
import asyncio
import json
import os
import struct
import threading

RUN_DIR = os.environ.get("TUTOR_RUN_DIR", "/opt/tutor/run")


def sock_path(name: str) -> str:
    return os.path.join(RUN_DIR, f"{name}.sock")


def pack(header: dict, payload: bytes = b"") -> bytes:
    h = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack(">I", len(h)) + h + struct.pack(">I", len(payload)) + payload


async def read_frame(reader: asyncio.StreamReader):
    (hl,) = struct.unpack(">I", await reader.readexactly(4))
    header = json.loads(await reader.readexactly(hl))
    (pl,) = struct.unpack(">I", await reader.readexactly(4))
    payload = await reader.readexactly(pl) if pl else b""
    return header, payload


class Conn:
    """Handed to the worker's handler. `send` is safe to call from any thread."""

    def __init__(self, loop, writer):
        self._loop, self._writer = loop, writer
        self.closed = threading.Event()

    def send(self, header: dict, payload: bytes = b""):
        if self.closed.is_set():
            return
        data = pack(header, payload)
        self._loop.call_soon_threadsafe(self._write, data)

    def _write(self, data):
        if not self._writer.is_closing():
            self._writer.write(data)


def serve(name: str, on_connect, on_message, on_disconnect=None):
    """Run a worker. Blocks forever.

    on_connect(conn)                 called when the orchestrator connects
    on_message(conn, header, payload) called on the event-loop thread for every
                                     frame; must return quickly (queue the work
                                     to your own thread)
    on_disconnect(conn)              optional
    """
    os.makedirs(RUN_DIR, exist_ok=True)
    path = sock_path(name)

    async def client(reader, writer):
        conn = Conn(asyncio.get_running_loop(), writer)
        try:
            on_connect(conn)
            while True:
                header, payload = await read_frame(reader)
                on_message(conn, header, payload)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            conn.closed.set()
            if on_disconnect:
                on_disconnect(conn)
            writer.close()

    async def main():
        if os.path.exists(path):
            os.unlink(path)
        server = await asyncio.start_unix_server(client, path=path, limit=1 << 24)
        print(f"[{name}] listening on {path}", flush=True)
        async with server:
            await server.serve_forever()

    asyncio.run(main())


class Client:
    """Orchestrator side (asyncio)."""

    def __init__(self, name: str):
        self.name, self.reader, self.writer = name, None, None

    async def connect(self, timeout=180.0):
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            try:
                self.reader, self.writer = await asyncio.open_unix_connection(sock_path(self.name), limit=1 << 24)
                return
            except (FileNotFoundError, ConnectionRefusedError):
                if asyncio.get_running_loop().time() > deadline:
                    raise TimeoutError(f"worker {self.name} did not come up")
                await asyncio.sleep(0.3)

    def send(self, header: dict, payload: bytes = b""):
        self.writer.write(pack(header, payload))

    async def recv(self):
        return await read_frame(self.reader)

    def close(self):
        if self.writer:
            self.writer.close()
