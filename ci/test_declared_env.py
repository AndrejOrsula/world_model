"""Check the compiler environment used by web demo builds."""

from __future__ import annotations

import unittest

import declared_env


class TestDeclaredEnvironment(unittest.TestCase):
    def test_host_rustflags_wrappers_and_preload_are_overridden(self) -> None:
        host = {
            "LD_PRELOAD": "/opt/libcarb.so",
            "RUSTFLAGS": "-Ctarget-cpu=native -Clink-arg=-fuse-ld=mold",
            "CARGO_ENCODED_RUSTFLAGS": "-Ctarget-cpu=native",
            "RUSTC_WRAPPER": "sccache",
            "CARGO_INCREMENTAL": "1",
            "PATH": "/usr/bin",
        }
        env = declared_env.declared_environment(host)
        self.assertNotIn("LD_PRELOAD", env)
        self.assertEqual(env["RUSTFLAGS"], "")
        self.assertEqual(env["CARGO_ENCODED_RUSTFLAGS"], "")
        self.assertEqual(env["RUSTC_WRAPPER"], "")
        self.assertEqual(env["CARGO_INCREMENTAL"], "0")
        self.assertEqual(env["CARGO_BUILD_JOBS"], "2")
        self.assertEqual(env["PATH"], "/usr/bin")
        self.assertEqual(host["RUSTC_WRAPPER"], "sccache", "input mapping must not mutate")

    def test_caller_may_choose_build_jobs_only(self) -> None:
        env = declared_env.declared_environment({"CARGO_BUILD_JOBS": "8"})
        self.assertEqual(env["CARGO_BUILD_JOBS"], "8")
        self.assertEqual(declared_env.declared_environment({"CARGO_BUILD_JOBS": ""})["CARGO_BUILD_JOBS"], "2")


if __name__ == "__main__":
    unittest.main()
