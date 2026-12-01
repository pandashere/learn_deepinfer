#!/usr/bin/env python3
"""
learn_deepinfer markdown viewer — SGLang source-reading course.

Serves every *.md in the project (lessons/, notes/, docs/, root) to the web UI
and mirrors the reader's position to a state file so agents can answer
questions about "the section I'm looking at".

The right-hand panel embeds the DeepSeek Harness Web GUI in an iframe. Nothing
about DSH is hard-coded beyond one URL:

    LEARN_DEEPINFER_DSH_URL   default: $DSH_WEB_URL, else http://127.0.0.1:3080/

The URL may carry a launch token (the URL `dsh web` prints, e.g.
`http://127.0.0.1:3080/?token=…`). Opening it once inside the panel mints the
browser cookie; afterwards the plain URL works. If a future DSH version changes
its address or authentication, only that env var (or the panel's gear icon)
needs to change — the panel itself is a plain iframe, not an integration.

Usage:  python3 viewer/serve.py [port]      (default 8000, binds 0.0.0.0)
"""

import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent  # project root
STATIC = Path(__file__).resolve().parent / "static"

EXCLUDE_DIRS = {"target", ".git", "node_modules", "viewer", "__pycache__", ".venv"}
GROUP_ORDER = {"lessons": 0, "notes": 1, "docs": 2}
GROUP_LABELS = {"lessons": "Lessons", "notes": "Notes", "docs": "Docs", "": "Project"}

MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".md": "text/markdown; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}

IMAGE_EXTS = (".svg", ".png", ".gif", ".webp", ".jpg", ".jpeg")

H1_RE = re.compile(r"^#\s+(.+?)\s*#*\s*$", re.M)
SERVER_HOST = os.environ.get("LEARN_DEEPINFER_HOST", "0.0.0.0")

VIEW_STATE_PATH = Path(
    os.environ.get("LEARN_DEEPINFER_VIEW_STATE", "/tmp/learn-deepinfer-viewer-state.json")
)


def default_dsh_url():
    """One URL, resolved in one place.

    Precedence: LEARN_DEEPINFER_DSH_URL > DSH_WEB_URL (exported by the harness) >
    the conventional local port. Trailing slash matters for relative redirects.
    """
    url = os.environ.get("LEARN_DEEPINFER_DSH_URL") or os.environ.get("DSH_WEB_URL")
    if not url:
        url = "http://127.0.0.1:3080/"
    url = url.strip()
    if not url.endswith("/"):
        url += "/"
    return url


DSH_URL = default_dsh_url()


def probe_dsh(url, timeout=3.0):
    """Ask the DSH web GUI what state it is in, from the server side.

    Returns a small dict the panel uses to decide whether to show a hint:
    reachable / status / authRequired / frameBlocked / error.
    A token in `url` is honoured because the opener keeps cookies across the
    303 → ./ redirect that `dsh web` performs after a successful handshake.
    """
    import http.cookiejar

    result = {
        "url": url,
        "reachable": False,
        "status": None,
        "authRequired": False,
        "frameBlocked": None,
        "error": None,
    }
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "learn-deepinfer-viewer/1.0",
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            result["reachable"] = True
            result["status"] = response.status
            result["frameBlocked"] = frame_block_reason(response.headers)
    except urllib.error.HTTPError as exc:
        result["reachable"] = True
        result["status"] = exc.code
        result["authRequired"] = exc.code == 401
        result["frameBlocked"] = frame_block_reason(exc.headers)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def frame_block_reason(headers):
    """Detect headers that would stop a cross-origin iframe from rendering.

    Returns None when embedding looks allowed, else a short reason string.
    Kept deliberately coarse: it only feeds a hint in the UI.
    """
    if headers is None:
        return None
    xfo = (headers.get("X-Frame-Options") or "").strip().lower()
    if xfo in {"deny", "sameorigin"}:
        return f"X-Frame-Options: {xfo}"
    csp = headers.get("Content-Security-Policy") or ""
    match = re.search(r"frame-ancestors([^;]*)", csp, re.I)
    if match:
        sources = match.group(1).split()
        if any(source.lower() in {"'none'", "'self'"} for source in sources):
            return "Content-Security-Policy: frame-ancestors " + " ".join(sources)
    return None


def update_view_state(document, heading, scroll_percent):
    payload = {
        "currentDocument": document,
        "currentHeading": heading,
        "scrollPercent": scroll_percent,
        "workspace": str(ROOT),
        "dshUrl": DSH_URL,
        "updatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "writtenAtEpoch": time.time(),
    }
    try:
        VIEW_STATE_PATH.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except OSError:
        pass
    return payload


def read_title(path: Path):
    """First H1 heading of the file, used as the display subtitle."""
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:8192]
    except OSError:
        return None
    match = H1_RE.search(head)
    return match.group(1).strip() if match else None


def iter_markdown():
    """Walk the project, pruning excluded/hidden dirs, yielding *.md paths."""
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(
            d for d in dirnames if d not in EXCLUDE_DIRS and not d.startswith(".")
        )
        for name in sorted(filenames):
            if name.lower().endswith(".md"):
                yield Path(dirpath, name)


def discover():
    """Group all markdown files by their top-level directory."""
    groups = {}
    for path in iter_markdown():
        rel = path.relative_to(ROOT)
        top = rel.parts[0] if len(rel.parts) > 1 else ""
        stat = path.stat()
        groups.setdefault(top, []).append(
            {
                "path": rel.as_posix(),
                "name": rel.stem,
                "title": read_title(path) or rel.stem,
                "mtime": stat.st_mtime,
                "size": stat.st_size,
            }
        )

    ordered = sorted(groups, key=lambda group: (GROUP_ORDER.get(group, 50), group))
    if "" in ordered:  # project-root files go last
        ordered.remove("")
        ordered.append("")

    return {
        "groups": [
            {
                "key": key or "root",
                "label": GROUP_LABELS.get(key, key.capitalize()),
                "files": sorted(groups[key], key=lambda item: item["path"]),
            }
            for key in ordered
        ],
        "total": sum(len(value) for value in groups.values()),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "LearnVllmViewer/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep the log short
        sys.stderr.write("  %s\n" % (fmt % args))

    # ---------- helpers ----------

    def _send(self, code, body, ctype="text/plain; charset=utf-8", cache=False):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False), MIME[".json"])

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 1024 * 1024:
                raise ValueError("request body is too large")
            return json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc)}, 400)
            return None

    def _document(self, value):
        if value is None:
            return None
        if not isinstance(value, str) or not value.lower().endswith(".md"):
            raise ValueError("document must be a project Markdown path or null")
        target = (ROOT / value).resolve()
        if not target.is_relative_to(ROOT) or not target.is_file():
            raise ValueError("document does not exist in this project")
        return target.relative_to(ROOT).as_posix()

    def _serve_path(self, base: Path, rel: str, cache=False):
        target = (base / rel).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            return self._send(404, "not found")
        ctype = MIME.get(target.suffix.lower(), "application/octet-stream")
        self._send(200, target.read_bytes(), ctype, cache=cache)

    # ---------- routes ----------

    def do_GET(self):
        url = urlparse(self.path)
        route = unquote(url.path)

        if route == "/":
            return self._serve_path(STATIC, "index.html")
        if route == "/api/files":  # re-scans the disk on every call
            return self._json(discover())
        if route == "/api/dsh":
            return self._json(
                {
                    "url": DSH_URL,
                    "env": "LEARN_DEEPINFER_DSH_URL / DSH_WEB_URL",
                    "note": (
                        "Panel is a plain iframe. Set the URL once (gear icon) if "
                        "the harness moved; a ?token= launch URL also works."
                    ),
                }
            )
        if route == "/api/dsh/probe":
            query = parse_qs(url.query)
            candidate = (query.get("url", [""])[0] or "").strip() or DSH_URL
            if not re.match(r"^https?://", candidate):
                return self._json({"error": "url must be http(s)"}, 400)
            timeout = 3.0
            try:
                timeout = min(10.0, max(0.2, float(query.get("timeout", ["3"])[0])))
            except ValueError:
                pass
            return self._json(probe_dsh(candidate, timeout=timeout))
        if route == "/api/file":
            rel = parse_qs(url.query).get("path", [""])[0]
            if not rel:
                return self._json({"error": "missing ?path="}, 400)
            if not rel.lower().endswith(".md"):
                return self._json({"error": "only .md files are served"}, 403)
            return self._serve_path(ROOT, rel)
        if route == "/favicon.ico":
            return self._send(204, b"")
        # Course figures: SVGs (static + animated) live next to the chapters.
        if route.lower().endswith(IMAGE_EXTS):
            return self._serve_path(ROOT, route.lstrip("/"), cache=True)
        return self._serve_path(STATIC, route.lstrip("/"), cache=True)

    def do_POST(self):
        route = unquote(urlparse(self.path).path)
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            return self._json({"error": "Content-Type must be application/json"}, 415)
        body = self._read_json()
        if body is None:
            return
        if route == "/api/view":
            try:
                document = self._document(body.get("document"))
                heading = body.get("heading")
                if heading is not None and not isinstance(heading, str):
                    raise ValueError("heading must be a string or null")
                scroll = body.get("scrollPercent")
                scroll = (
                    max(0, min(100, round(float(scroll)))) if scroll is not None else None
                )
            except (TypeError, ValueError) as exc:
                return self._json({"error": str(exc)}, 400)
            return self._json(
                {"ok": True, "view": update_view_state(document, heading, scroll)}
            )
        return self._json({"error": "not found"}, 404)


def lan_ip():
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))  # UDP: no traffic is actually sent
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except OSError:
        return "127.0.0.1"


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = ThreadingHTTPServer((SERVER_HOST, port), Handler)
    print("learn_deepinfer markdown viewer · SGLang source-reading course")
    print(f"  local:   http://localhost:{port}")
    if SERVER_HOST not in {"127.0.0.1", "localhost", "::1"}:
        print(f"  lan/wsl: http://{lan_ip()}:{port}")
    print(f"  root:    {ROOT}")
    print(f"  dsh:     {DSH_URL}  (iframe in the right panel)")
    print("watching for *.md changes — no restart needed. Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
