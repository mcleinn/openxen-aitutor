"""The tutor's brain: one long-lived Claude Code CLI process per call, driven over stream-json.

Keeping the process alive avoids the CLI's start-up cost on every turn (measured 2026-11-24 with
Fable: 0.6-2.0 s to the first word on a warm process). The conversation history lives in the process.
"""
import asyncio
import json
import os
import socket
import time
import urllib.parse
import urllib.request
import uuid

MODELS = ["fable", "opus", "sonnet", "haiku"]
CWD = os.environ.get("TUTOR_LLM_CWD", "/opt/tutor/run/llm")   # empty dir: no project files or CLAUDE.md

_END = object()
FLUSH = "\x00flush"          # ask() yields (FLUSH, tool name) when Claude starts a tool call

# MCP servers the brain may use, by the name they were added under with `claude mcp add` (any scope).
MCP_SERVERS = [n for n in os.environ.get("TUTOR_MCP_SERVERS", "openxen-tutor").split(",") if n.strip()]
# Second address of a server, used when its own does not answer (e.g. the LAN address, with Tailscale as the
# backup when the instrument is somewhere else): TUTOR_MCP_FALLBACK="name=url,name2=url2".
MCP_FALLBACK = dict(x.split("=", 1) for x in os.environ.get("TUTOR_MCP_FALLBACK", "").split(",") if "=" in x)


_reach = {}     # url -> (time checked, reachable)
UNREACHABLE = []   # configured servers left out at the last mcp_file() because they did not answer


def reachable(cfg, timeout=1.5, ttl=20):
    """True unless a network MCP server does not accept connections. The CLI waits for every configured server
    before it answers, so an unreachable one would leave the tutor silent; it is left out instead."""
    url = cfg.get("url") if isinstance(cfg, dict) else None
    if not url:
        return True                         # stdio server: started by the CLI itself
    hit = _reach.get(url)
    if hit and time.monotonic() - hit[0] < ttl:
        return hit[1]
    u = urllib.parse.urlsplit(url)
    try:
        socket.create_connection((u.hostname, u.port or (443 if u.scheme == "https" else 80)), timeout).close()
        ok = True
    except OSError:
        ok = False
        print(f"MCP server {u.hostname}:{u.port} not reachable, the tutor runs without it", flush=True)
    _reach[url] = (time.monotonic(), ok)
    return ok


def mcp_file():
    """Write the wanted servers from ~/.claude.json to run/llm/mcp.json (0600, it holds their tokens).
    Returns (path, [names found]). The CLI gets only these: no claude.ai connectors, no project servers."""
    found = {}
    try:
        with open(os.path.expanduser("~/.claude.json")) as f:
            j = json.load(f)
        scopes = [j.get("mcpServers") or {}] + [(v.get("mcpServers") or {}) for v in (j.get("projects") or {}).values()]
        for name in MCP_SERVERS:
            for sc in scopes:
                if name in sc:
                    found[name] = sc[name]
                    break
    except Exception:
        pass
    for n, c in list(found.items()):
        alt = MCP_FALLBACK.get(n)
        if alt and isinstance(c, dict) and c.get("url") and not reachable(c) and reachable({**c, "url": alt}):
            own = c.get("url")
            print(f"MCP server {n}: {own} not reachable, using {alt}", flush=True)
            found[n] = {**c, "url": alt}
    global UNREACHABLE
    UNREACHABLE = sorted(n for n, c in found.items() if not reachable(c))
    found = {n: c for n, c in found.items() if n not in UNREACHABLE}
    os.makedirs(CWD, exist_ok=True)
    path = os.path.join(CWD, "mcp.json")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"mcpServers": found}, f)
    return path, sorted(found)


def tutor_url(path, server="openxen-tutor"):
    """(url, headers) of a path next to the tutor's MCP endpoint, with its token; None if not configured."""
    try:
        with open(os.path.join(CWD, "mcp.json")) as f:
            cfg = json.load(f)["mcpServers"][server]
    except Exception:
        return None
    url = cfg["url"].rstrip("/")
    return (url[:-4] if url.endswith("/mcp") else url) + path, dict(cfg.get("headers") or {})


def tutor_screen(on_event, stop, server="openxen-tutor"):
    """Read the instrument's live screen stream (GET /screen, server-sent events: the legend of the lit
    colours and the contour chart) and hand every event to on_event(dict) the moment it arrives, until
    stop() is true; reconnects after a second when the stream breaks. Runs in its own thread."""
    import time as _time
    while not stop():
        where = tutor_url("/screen", server)
        if where is None:
            _time.sleep(2)
            continue
        url, headers = where
        try:
            req = urllib.request.Request(url, headers={**headers, "Accept": "text/event-stream"})
            with urllib.request.urlopen(req, timeout=30) as r:
                for raw in r:
                    if stop():
                        return
                    line = raw.decode("utf-8", "replace").strip()
                    if line.startswith("data: "):
                        try:
                            on_event(json.loads(line[6:]))
                        except Exception:
                            pass
        except Exception:
            pass
        _time.sleep(1)


def tutor_lights(timeout=1.0, server="openxen-tutor"):
    """What each lit colour of the instrument means, for the legend on the call page: GET /lights next
    to the tutor's MCP endpoint, with the same headers (its token). None when it cannot be read."""
    try:
        with open(os.path.join(CWD, "mcp.json")) as f:
            cfg = json.load(f)["mcpServers"][server]
        url = cfg["url"].rstrip("/")
        url = (url[:-4] if url.endswith("/mcp") else url) + "/lights"
        req = urllib.request.Request(url, headers=dict(cfg.get("headers") or {}))
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def mcp_tool(name, args, server="openxen-tutor", timeout=6.0):
    """Call one tool of a configured MCP server directly (no brain involved), e.g. to see at call start what
    the instrument is doing. Uses run/llm/mcp.json as written by mcp_file(). Returns the result (parsed JSON
    when it is JSON) or None when the server is missing, unreachable or answers with an error."""
    try:
        with open(os.path.join(CWD, "mcp.json")) as f:
            cfg = json.load(f)["mcpServers"][server]
    except Exception:
        return None
    sid = [None]

    def post(body):
        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
             **(cfg.get("headers") or {})}
        if sid[0]:
            h["Mcp-Session-Id"] = sid[0]
        r = urllib.request.urlopen(urllib.request.Request(cfg["url"], json.dumps(body).encode(), h), timeout=timeout)
        sid[0] = r.headers.get("Mcp-Session-Id") or sid[0]
        b = r.read().decode()
        if not b.strip():
            return None
        if not b.lstrip().startswith("{"):
            b = [l[6:] for l in b.splitlines() if l.startswith("data: ")][-1]
        return json.loads(b)

    try:
        post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "tutor", "version": "1"}}})
        post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        r = post({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": name, "arguments": args}})
        res = (r or {}).get("result") or {}
        if res.get("isError"):
            return None
        txt = (res.get("content") or [{}])[0].get("text", "")
        try:
            v = json.loads(txt)
            return json.loads(v["result"]) if isinstance(v, dict) and isinstance(v.get("result"), str) else v
        except ValueError:
            return txt
    except Exception:
        return None


class Claude:
    def __init__(self, model: str, system_prompt: str):
        self.model, self.system_prompt = model, system_prompt
        self.proc = None
        self._reader = None
        self._outstanding = 0      # results the CLI still owes us
        self._skip = 0             # of those, how many belong to abandoned turns
        self._queue = None         # deltas of the current turn
        self.on_tool = None        # callback(kind "call"|"result", id, name, data, is_error), for the call record

    async def start(self):
        path, names = mcp_file()
        # Built-in tools: only Skill (user skills in ~/.claude/skills). Nothing can prompt in -p mode, so
        # the skill tool and the listed servers' tools are allowed up front.
        self.proc = await asyncio.create_subprocess_exec(
            "claude", "-p", "--model", self.model,
            "--input-format", "stream-json", "--output-format", "stream-json",
            "--include-partial-messages", "--verbose",
            "--tools", "Skill", "--allowedTools", "Skill", *[f"mcp__{n}" for n in names],
            "--strict-mcp-config", "--mcp-config", path,
            "--no-session-persistence", "--system-prompt", self.system_prompt,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, cwd=CWD, limit=1 << 22)
        self._reader = asyncio.create_task(self._read())

    async def _read(self):
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                if self._queue:
                    self._queue.put_nowait(_END)
                return
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            kind = ev.get("type")
            if self.on_tool and kind in ("assistant", "user"):
                try:
                    content = ev.get("message", {}).get("content")
                    for b in content if isinstance(content, list) else []:
                        if b.get("type") == "tool_use":
                            self.on_tool("call", b.get("id"), b.get("name", ""), b.get("input"), False)
                        elif b.get("type") == "tool_result":
                            self.on_tool("result", b.get("tool_use_id"), "", b.get("content"), bool(b.get("is_error")))
                except Exception:
                    pass
            if kind == "stream_event" and self._skip == 0 and self._queue:
                e = ev.get("event", {})
                if e.get("type") == "content_block_start" and e.get("content_block", {}).get("type") == "tool_use":
                    self._queue.put_nowait((FLUSH, e["content_block"].get("name", "").split("__")[-1]))
                elif e.get("type") == "content_block_delta" and e.get("delta", {}).get("type") == "text_delta":
                    self._queue.put_nowait(e["delta"]["text"])
            elif kind == "result":
                self._outstanding = max(0, self._outstanding - 1)
                if self._skip > 0:
                    self._skip -= 1
                elif self._queue:
                    self._queue.put_nowait(_END)

    def _write(self, obj):
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())

    async def ask(self, text: str):
        """Async generator of text deltas. Abandon it (and call interrupt()) to cut the reply short."""
        self._skip = self._outstanding
        self._outstanding += 1
        self._queue = q = asyncio.Queue()
        self._write({"type": "user", "message": {"role": "user", "content": text}})
        await self.proc.stdin.drain()
        while True:
            item = await q.get()
            if item is _END:
                return
            yield item

    def interrupt(self):
        """Stop the reply in progress. What was already said stays in the history."""
        if self.proc and self.proc.returncode is None and self._outstanding:
            self._write({"type": "control_request", "request_id": uuid.uuid4().hex,
                         "request": {"subtype": "interrupt"}})
        self._queue = None

    async def close(self):
        if self._reader:
            self._reader.cancel()
        if self.proc and self.proc.returncode is None:
            try:
                self.proc.stdin.close()
                await asyncio.wait_for(self.proc.wait(), 3)
            except Exception:
                self.proc.kill()
