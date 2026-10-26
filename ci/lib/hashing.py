"""SHA-256 digests of files and byte strings for CI provenance."""

import hashlib

CHUNK_BYTES = 1024 * 1024


def sha256_file(path):
    """Return the hexadecimal SHA-256 of a file, read in ``CHUNK_BYTES`` blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data):
    """Return the hexadecimal SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()
