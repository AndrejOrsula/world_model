"""Digest-keyed cache of verified downloads in the runner's tool cache.

A cache entry is named by the SHA-256 its caller pins and holds exactly those bytes. Every use
re-hashes the entry; a mismatching entry or a symlink in its place is removed and replaced by a
verified download, and any other non-regular file there is refused. Entries are written through
a temporary file in the cache directory and renamed into place, so an interrupted write never
leaves a partial file under a digest name. Callers receive the verified bytes and extract or
install them into job-local directories, so a cache hit never shares an executable between jobs.
Downloads go through ``bounded_fetch``, which streams the body against a byte cap
that each caller sets to the pinned artifact's size or a documented generous bound, so a wrong or
hostile response is abandoned as soon as it is too long instead of being buffered whole before the
digest check. The module uses the standard library only.
"""

import os
import tempfile
import urllib.request
from pathlib import Path

from .hashing import sha256_bytes

CHUNK_BYTES = 1024 * 1024


def tool_cache(name, environ=None):
    """Return ``$RUNNER_TOOL_CACHE/<name>``, or ``None`` when the runner has no tool cache."""
    root = (os.environ if environ is None else environ).get("RUNNER_TOOL_CACHE")
    return Path(root) / name if root else None


def bounded_fetch(url, max_bytes, *, timeout, user_agent=None, opener=urllib.request.urlopen):
    """Return the body of ``url``, refusing one longer than ``max_bytes`` bytes.

    A declared ``Content-Length`` above the cap is refused before the body is read; otherwise the
    body is read in chunks of at most ``CHUNK_BYTES`` and never more than ``max_bytes + 1`` bytes
    in total, so an oversized body raises ``RuntimeError`` as soon as the first byte past the cap
    arrives, without reading the rest. ``timeout`` (seconds) bounds the connection and every read,
    as for ``urllib.request.urlopen``; ``user_agent``, when given, is sent as ``User-Agent``.
    ``opener`` is ``urlopen`` or a test double with its signature.
    """
    # A negative cap would make the first ``read`` size negative, which reads the whole body.
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
        raise ValueError(f"download cap must be a nonnegative integer, got {max_bytes!r}")
    headers = {"User-Agent": user_agent} if user_agent else {}
    request = urllib.request.Request(url, headers=headers)
    with opener(request, timeout=timeout) as response:
        declared = (response.headers.get("Content-Length") or "").strip()
        if declared.isascii() and declared.isdigit() and int(declared) > max_bytes:
            raise RuntimeError(f"download declares {int(declared)} bytes, above the {max_bytes}-byte cap: {url}")
        chunks, size = [], 0
        while True:
            chunk = response.read(min(CHUNK_BYTES, max_bytes + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
            if size > max_bytes:
                raise RuntimeError(f"download exceeds the {max_bytes}-byte cap: {url}")
    return b"".join(chunks)


def write_atomically(path, data, mode=0o644):
    """Write ``data`` to ``path`` through a temporary sibling and an atomic rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def verified_bytes(url, expected_sha256, cache, fetcher, *, what, suffix=""):
    """Return ``(data, origin)`` for ``url``, whose bytes must hash to ``expected_sha256``.

    ``origin`` is ``"cache"`` for a verified entry of ``cache`` and ``"download"`` otherwise;
    ``cache`` may be ``None``. A download that does not match raises ``RuntimeError`` naming
    ``what`` and is neither returned nor cached.
    """
    entry = Path(cache) / f"{expected_sha256}{suffix}" if cache is not None else None
    if entry is not None:
        if entry.is_symlink():
            entry.unlink()
        elif entry.exists() and not entry.is_file():
            raise RuntimeError(f"refusing a non-regular cache entry: {entry}")
        elif entry.is_file():
            data = entry.read_bytes()
            if sha256_bytes(data) == expected_sha256:
                return data, "cache"
            entry.unlink()
    data = fetcher(url)
    actual = sha256_bytes(data)
    if actual != expected_sha256:
        raise RuntimeError(f"{what} digest mismatch: {actual}")
    if entry is not None:
        write_atomically(entry, data)
    return data, "download"
