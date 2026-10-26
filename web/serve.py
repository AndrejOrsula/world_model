#!/usr/bin/env python3
"""Serve a built demo directory with safe paths and the correct WASM MIME type."""

from __future__ import annotations

import argparse
import os
import stat
import sys
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath


def normalize_base_path(value: str) -> str:
    if not isinstance(value, str) or not value.startswith("/"):
        raise ValueError("base path must start with '/'")
    parts = value.split("/")
    if value.startswith("//") or any(part in {".", ".."} for part in parts) or any(
        char in value for char in ("\\", "\x00", "?", "#", "%")
    ):
        raise ValueError("base path contains an unsafe component")
    normalized = "/".join(part for part in parts if part)
    return "/" if not normalized else f"/{normalized}/"


def resolve_request_path(root: Path, url_path: str, base_path: str = "/") -> Path | None:
    """Map a URL path under root; return None for traversal, symlinks, or bad prefixes."""
    try:
        base = normalize_base_path(base_path)
    except ValueError:
        return None
    parsed_path = urllib.parse.urlsplit(url_path).path
    try:
        decoded = urllib.parse.unquote(parsed_path, errors="strict")
    except (UnicodeDecodeError, ValueError):
        return None
    if "\x00" in decoded or "\\" in decoded:
        return None
    if base != "/":
        if not decoded.startswith(base):
            return None
        decoded = decoded[len(base):]
    relative = PurePosixPath(decoded.lstrip("/"))
    if relative.is_absolute() or any(part in {"..", "."} for part in relative.parts):
        return None
    if root.is_symlink():
        return None
    root = root.resolve()
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            return None
    resolved = current.resolve(strict=False)
    if resolved != root and root not in resolved.parents:
        return None
    if decoded.endswith("/") or not relative.parts:
        current /= "index.html"
        if current.is_symlink():
            return None
    return current


class StaticHandler(SimpleHTTPRequestHandler):
    server_version = "WorldModelDemo/1"
    sys_version = ""

    def __init__(self, *args, root: Path, base_path: str, **kwargs):
        self.root = root
        self.base_path = base_path
        super().__init__(*args, directory=str(root), **kwargs)

    def translate_path(self, path: str) -> str:
        candidate = resolve_request_path(self.root, path, self.base_path)
        return str(candidate) if candidate is not None else str(self.root / ".invalid-request")

    def send_head(self):
        request_path = urllib.parse.urlsplit(self.path).path
        base = normalize_base_path(self.base_path)
        if base != "/" and request_path == base[:-1]:
            self.send_response(308)
            self.send_header("Location", base)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        candidate = resolve_request_path(self.root, self.path, base)
        if candidate is None:
            self.send_error(404, "File not found")
            return None
        try:
            resolved = candidate.resolve(strict=True)
            if resolved != self.root and self.root not in resolved.parents:
                raise OSError("outside served directory")
            descriptor = os.open(resolved, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                os.close(descriptor)
                self.send_error(404, "File not found")
                return None
            stream = os.fdopen(descriptor, "rb")
        except (OSError, RuntimeError):
            self.send_error(404, "File not found")
            return None
        self.send_response(200)
        self.send_header("Content-type", self.guess_type(str(resolved)))
        self.send_header("Content-Length", str(info.st_size))
        self.send_header("Last-Modified", self.date_time_string(info.st_mtime))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        return stream

    def guess_type(self, path: str) -> str:
        if path.lower().endswith(".wasm"):
            return "application/wasm"
        return super().guess_type(path)

    def list_directory(self, path):
        self.send_error(404, "Directory listing is disabled")
        return None


def serve(root: Path, host: str = "127.0.0.1", port: int = 8000, base_path: str = "/") -> None:
    root = root.expanduser()
    if root.is_symlink():
        raise ValueError(f"served root must not be a symlink: {root}")
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"served root must be a regular directory: {root}")
    base_path = normalize_base_path(base_path)
    handler = lambda *args, **kwargs: StaticHandler(*args, root=root, base_path=base_path, **kwargs)
    server = ThreadingHTTPServer((host, port), handler)
    print(f"Serving {root} at http://{host}:{server.server_port}{base_path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Server stopped", flush=True)
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "dist")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--base-path", default="/", help="optional deployment prefix, such as /demo/")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    try:
        serve(args.root, args.host, args.port, args.base_path)
    except (OSError, ValueError) as exc:
        print(f"web server failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
