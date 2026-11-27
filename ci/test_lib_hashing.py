#!/usr/bin/env python3
"""Unit coverage for the shared SHA-256 helpers in ci/lib."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lib import hashing

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


class HashingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_empty_file_and_bytes(self):
        path = self.root / "empty"
        path.write_bytes(b"")
        self.assertEqual(hashing.sha256_file(path), EMPTY_SHA256)
        self.assertEqual(hashing.sha256_file(str(path)), EMPTY_SHA256)
        self.assertEqual(hashing.sha256_bytes(b""), EMPTY_SHA256)
        self.assertEqual(hashing.sha256_bytes(b"abc"),
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_multi_chunk_file_matches_one_shot_digest(self):
        data = bytes(range(256)) * (2 * hashing.CHUNK_BYTES // 256) + b"tail"
        path = self.root / "large"
        path.write_bytes(data)
        self.assertGreater(len(data), 2 * hashing.CHUNK_BYTES)
        self.assertEqual(hashing.sha256_file(path), hashlib.sha256(data).hexdigest())

    def test_chunk_boundaries_do_not_change_the_digest(self):
        data = b"0123456789abcdef" * 7 + b"xyz"
        path = self.root / "small"
        path.write_bytes(data)
        for chunk in (1, 7, 16, len(data), len(data) + 1):
            with self.subTest(chunk=chunk), mock.patch.object(hashing, "CHUNK_BYTES", chunk):
                self.assertEqual(hashing.sha256_file(path), hashlib.sha256(data).hexdigest())

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            hashing.sha256_file(self.root / "missing")


if __name__ == "__main__":
    unittest.main(verbosity=2)
