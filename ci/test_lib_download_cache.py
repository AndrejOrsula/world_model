#!/usr/bin/env python3
"""Synthetic coverage for the digest-keyed download cache shared by the CI tool installers."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lib import download_cache

PAYLOAD = b"pinned release archive"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
URL = "https://example.invalid/tool.tar.gz"


class Fetcher:
    def __init__(self, data=PAYLOAD):
        self.data, self.calls = data, []

    def __call__(self, url):
        self.calls.append(url)
        return self.data


class Response:
    """An HTTP response double that counts the body bytes the caller consumed."""

    def __init__(self, body, headers=None):
        self.body, self.headers, self.consumed, self.closed = body, headers or {}, 0, False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def read(self, amount):
        chunk = self.body[self.consumed:self.consumed + amount]
        self.consumed += len(chunk)
        return chunk


class Opener:
    def __init__(self, response):
        self.response, self.requests = response, []

    def __call__(self, request, *, timeout):
        self.requests.append((request.full_url, request.get_header("User-agent"), timeout))
        return self.response


class BoundedFetchTests(unittest.TestCase):
    def fetch(self, response, max_bytes, **kwargs):
        opener = Opener(response)
        data = download_cache.bounded_fetch(URL, max_bytes, timeout=7, opener=opener, **kwargs)
        return data, opener

    def test_body_of_exactly_the_cap_is_returned(self):
        for chunk in (download_cache.CHUNK_BYTES, 4):
            with self.subTest(chunk=chunk), mock.patch.object(download_cache, "CHUNK_BYTES", chunk):
                response = Response(PAYLOAD, {"Content-Length": str(len(PAYLOAD))})
                data, opener = self.fetch(response, len(PAYLOAD), user_agent="agent/1")
                self.assertEqual(data, PAYLOAD)
                self.assertEqual(opener.requests, [(URL, "agent/1", 7)])
                self.assertTrue(response.closed)

    def test_invalid_cap_is_rejected_before_opening(self):
        for cap in (-1, -2, 1.5, True, None):
            with self.subTest(cap=cap):
                response = Response(PAYLOAD)
                opener = Opener(response)
                with self.assertRaisesRegex(ValueError, "nonnegative integer"):
                    download_cache.bounded_fetch(URL, cap, timeout=7, opener=opener)
                self.assertEqual(opener.requests, [])
                self.assertEqual(response.consumed, 0)

    def test_one_byte_over_the_cap_is_rejected_without_reading_the_rest(self):
        for chunk in (download_cache.CHUNK_BYTES, 4):
            with self.subTest(chunk=chunk), mock.patch.object(download_cache, "CHUNK_BYTES", chunk):
                response = Response(PAYLOAD + b"!" + b"rest" * 4096)
                with self.assertRaisesRegex(RuntimeError, f"exceeds the {len(PAYLOAD)}-byte cap: "):
                    self.fetch(response, len(PAYLOAD))
                self.assertEqual(response.consumed, len(PAYLOAD) + 1)
                self.assertTrue(response.closed)

    def test_declared_length_over_the_cap_is_rejected_before_reading(self):
        response = Response(PAYLOAD + b"!", {"Content-Length": str(len(PAYLOAD) + 1)})
        with self.assertRaisesRegex(RuntimeError, f"declares {len(PAYLOAD) + 1} bytes"):
            self.fetch(response, len(PAYLOAD))
        self.assertEqual(response.consumed, 0)

    def test_unparsable_declared_length_falls_back_to_the_streamed_cap(self):
        for declared in ("", "\u00b2", "-1", "12 34"):
            with self.subTest(declared=declared):
                data, _ = self.fetch(Response(PAYLOAD, {"Content-Length": declared}), len(PAYLOAD))
                self.assertEqual(data, PAYLOAD)
                response = Response(PAYLOAD + b"!", {"Content-Length": declared})
                with self.assertRaisesRegex(RuntimeError, "exceeds the"):
                    self.fetch(response, len(PAYLOAD))
                self.assertEqual(response.consumed, len(PAYLOAD) + 1)

    def test_without_a_user_agent_no_header_is_sent(self):
        data, opener = self.fetch(Response(PAYLOAD), len(PAYLOAD) + 10)
        self.assertEqual(data, PAYLOAD)
        self.assertEqual(opener.requests, [(URL, None, 7)])

    def test_digest_mismatch_within_the_cap_is_still_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache"
            response = Response(PAYLOAD.upper())
            def fetcher(url):
                return download_cache.bounded_fetch(url, len(PAYLOAD), timeout=7, opener=Opener(response))
            with self.assertRaisesRegex(RuntimeError, "tool 1.0 archive digest mismatch: "):
                download_cache.verified_bytes(URL, DIGEST, cache, fetcher, what="tool 1.0 archive")
            self.assertEqual(response.consumed, len(PAYLOAD))
            self.assertFalse(cache.exists() and any(cache.iterdir()))


class DownloadCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.cache = Path(self.temporary.name) / "cache"
        self.entry = self.cache / f"{DIGEST}.archive"

    def tearDown(self):
        self.temporary.cleanup()

    def fetch(self, fetcher, cache="default"):
        return download_cache.verified_bytes(URL, DIGEST, self.cache if cache == "default" else cache, fetcher,
                                             what="tool 1.0 archive", suffix=".archive")

    def test_download_is_cached_and_the_next_use_reads_the_cache(self):
        fetcher = Fetcher()
        self.assertEqual(self.fetch(fetcher), (PAYLOAD, "download"))
        self.assertEqual(self.entry.read_bytes(), PAYLOAD)
        self.assertEqual(self.fetch(fetcher), (PAYLOAD, "cache"))
        self.assertEqual(fetcher.calls, [URL])
        self.assertEqual([path.name for path in self.cache.iterdir()], [self.entry.name])

    def test_tampered_entry_is_replaced_by_a_verified_download(self):
        self.cache.mkdir()
        self.entry.write_bytes(b"tampered")
        self.assertEqual(self.fetch(Fetcher()), (PAYLOAD, "download"))
        self.assertEqual(self.entry.read_bytes(), PAYLOAD)

    def test_symlink_entry_is_replaced_without_touching_its_target(self):
        self.cache.mkdir()
        target = Path(self.temporary.name) / "elsewhere"
        target.write_bytes(PAYLOAD)
        self.entry.symlink_to(target)
        self.assertEqual(self.fetch(Fetcher()), (PAYLOAD, "download"))
        self.assertFalse(self.entry.is_symlink())
        self.assertEqual(target.read_bytes(), PAYLOAD)

    def test_non_regular_entry_is_refused(self):
        self.entry.mkdir(parents=True)
        fetcher = Fetcher()
        with self.assertRaisesRegex(RuntimeError, "non-regular cache entry"):
            self.fetch(fetcher)
        self.assertEqual(fetcher.calls, [])

    def test_mismatching_download_is_neither_returned_nor_cached(self):
        with self.assertRaisesRegex(RuntimeError, "tool 1.0 archive digest mismatch: "):
            self.fetch(Fetcher(b"other bytes"))
        self.assertFalse(self.cache.exists() and any(self.cache.iterdir()))

    def test_without_a_cache_every_use_downloads(self):
        fetcher = Fetcher()
        self.assertEqual(self.fetch(fetcher, cache=None), (PAYLOAD, "download"))
        self.assertEqual(self.fetch(fetcher, cache=None), (PAYLOAD, "download"))
        self.assertEqual(len(fetcher.calls), 2)

    def test_tool_cache_follows_the_runner_tool_cache(self):
        self.assertEqual(download_cache.tool_cache("x", {"RUNNER_TOOL_CACHE": "/runner/_tool"}),
                         Path("/runner/_tool/x"))
        self.assertIsNone(download_cache.tool_cache("x", {}))
        self.assertIsNone(download_cache.tool_cache("x", {"RUNNER_TOOL_CACHE": ""}))

    def test_atomic_write_leaves_no_temporary_on_failure(self):
        path = self.cache / "out.bin"
        download_cache.write_atomically(path, b"one", 0o755)
        self.assertEqual(path.read_bytes(), b"one")
        self.assertEqual(path.stat().st_mode & 0o777, 0o755)
        with self.assertRaises(TypeError):
            download_cache.write_atomically(path, object())
        self.assertEqual(path.read_bytes(), b"one")
        self.assertEqual(sorted(entry.name for entry in self.cache.iterdir()), ["out.bin"])


if __name__ == "__main__":
    unittest.main()
