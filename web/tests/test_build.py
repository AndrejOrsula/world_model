import hashlib
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build
import serve


class DistributionTests(unittest.TestCase):
    def make_distribution(self, root: Path) -> Path:
        outputs = {destination for _source, destination in build.SITE_FILES}
        outputs.update(f"model/{name}" for name in build.MODEL_FILES)
        outputs.update(("pkg/world_model_web.js", "pkg/world_model_web_bg.wasm"))
        for relative in outputs:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if relative == "index.html":
                content = (f'<meta http-equiv="Content-Security-Policy" content="{build.CSP}">'
                           '<script type="module" src="./app.js"></script><link href="./styles.css">').encode()
            elif relative == "styles.css":
                content = b"body { color: #123; }"
            elif relative == "demo-kit/tokens.css":
                content = b"@font-face { src: url('../assets/Inter4.woff2'); }"
            else:
                content = ("artifact:" + relative).encode()
            path.write_bytes(content)
        hashes = {relative: hashlib.sha256((root / relative).read_bytes()).hexdigest()
                  for relative in outputs}
        (root / "provenance.json").write_text(json.dumps({
            "schema": build.SCHEMA,
            "build": {
                "cargo_jobs": 2,
                "locked": True,
                "mode": "release",
                "wasm_target": build.WASM_TARGET,
                "versions": {"cargo": "cargo 1.99.1", "rustc": "rustc 1.99.1"},
                "wasm_bindgen": {
                    "version": build.WASM_BINDGEN_VERSION,
                    "sha256": build.WASM_BINDGEN_BINARY_SHA256,
                    "origin": "cache",
                },
            },
            "sources": {"fixture": "0" * 64},
            "outputs": hashes,
        }), encoding="utf-8")
        return root

    def test_distribution_requires_complete_hashed_inventory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_distribution(Path(temporary) / "dist")
            self.assertEqual(len(build.validate_distribution(root, check_sources=False)["outputs"]),
                             len(build.SITE_FILES) + len(build.MODEL_FILES) + 2)
            (root / "app.js").write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(build.BuildError, "hash mismatch: app.js"):
                build.validate_distribution(root, check_sources=False)

    def test_distribution_rejects_symlinked_output_and_extra_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_distribution(Path(temporary) / "dist")
            (root / "unlisted.js").write_text("extra", encoding="utf-8")
            with self.assertRaisesRegex(build.BuildError, "unlisted"):
                build.validate_distribution(root, check_sources=False)
            (root / "unlisted.js").unlink()
            (root / "app.js").unlink()
            (root / "app.js").symlink_to(root / "index.html")
            with self.assertRaisesRegex(build.BuildError, "symlink"):
                build.validate_distribution(root, check_sources=False)

    def test_native_starter_provenance_binds_quality_and_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in build.MODEL_FILES:
                (root / name).write_bytes(("starter:" + name).encode())
            (root / "manifest.json").write_text('{"schema":"inference-v1"}', encoding="utf-8")
            (root / "trainer.json").write_text('{"schema":"trainer-v1"}', encoding="utf-8")
            artifacts = [
                {"path": name, "sha256": build.sha256_file(root / name),
                 "bytes": (root / name).stat().st_size}
                for name in build.MODEL_FILES if name != "provenance.json"
            ]
            provenance = {
                "schema": 1,
                "generator": "world_model_web::training_data::generate_batch",
                "generator_version": build.STARTER_GENERATOR_VERSION,
                "training_seed": 1,
                "training_updates": 2,
                "episodes_per_update": 3,
                "transitions_per_episode": 4,
                "model_config": "small-dynamics",
                "recipe": build.STARTER_RECIPE,
                "deterministic_replay": True,
                "checkpoint_roundtrip": True,
                "minimum_relative_improvement_h1_h4_h8": 0.15,
                "minimum_action_response_sign_accuracy_h4": 0.95,
                "held_out": {
                    "horizons": [
                        {"horizon": horizon, "rmse": 0.85, "persistence_rmse": 1.0,
                         "relative_improvement": 0.15}
                        for horizon in (1, 4, 8)
                    ],
                    "action_response_sign_accuracy_h4": 92 / 96,
                    "action_response_sign_matches_h4": 92,
                    "action_response_sign_cases_h4": 96,
                    "action_response_expected_cases_h4": 96,
                },
                "artifacts": artifacts,
            }
            (root / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
            build.validate_starter(root)
            provenance["recipe"] = "dynamics_controlled_reconstruction_kl_v1"
            (root / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
            with self.assertRaisesRegex(build.BuildError, "qualified v3 training recipe"):
                build.validate_starter(root)
            provenance["recipe"] = build.STARTER_RECIPE
            provenance["generator_version"] = 1
            (root / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
            with self.assertRaisesRegex(build.BuildError, "generator version 3"):
                build.validate_starter(root)
            provenance["generator_version"] = build.STARTER_GENERATOR_VERSION
            provenance["held_out"]["horizons"][1].update({"rmse": -0.15, "relative_improvement": 1.15})
            (root / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
            with self.assertRaisesRegex(build.BuildError, "invalid position RMSE"):
                build.validate_starter(root)
            provenance["held_out"]["horizons"][1].update({"rmse": 0.851, "relative_improvement": 0.149})
            (root / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
            with self.assertRaisesRegex(build.BuildError, "4-step"):
                build.validate_starter(root)

    def test_static_local_assets_must_be_relative(self):
        with tempfile.TemporaryDirectory() as temporary:
            site = Path(temporary)
            (site / "index.html").write_text(
                f'<meta http-equiv="Content-Security-Policy" content="{build.CSP}"><script src="/app.js"></script>',
                encoding="utf-8")
            (site / "styles.css").write_text("body {}", encoding="utf-8")
            (site / "demo-kit").mkdir()
            (site / "demo-kit/tokens.css").write_text("body {}", encoding="utf-8")
            with self.assertRaisesRegex(build.BuildError, "root-relative"):
                build._validate_relative_runtime_refs(site)

    def test_static_shell_requires_csp_and_external_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            site = Path(temporary)
            (site / "index.html").write_text(
                '<meta http-equiv="Content-Security-Policy" content="default-src \'self\'">',
                encoding="utf-8")
            with self.assertRaisesRegex(build.BuildError, "required Content-Security-Policy"):
                build._validate_relative_runtime_refs(site)

    def test_demo_kit_manifest_binds_assets_and_font_license(self):
        with tempfile.TemporaryDirectory() as temporary:
            site = Path(temporary)
            (site / "demo-kit").mkdir()
            (site / "assets").mkdir()
            assets = {
                "theme.js": site / "demo-kit/theme.js",
                "tokens.css": site / "demo-kit/tokens.css",
                "Inter4.woff2": site / "assets/Inter4.woff2",
            }
            for name, path in assets.items():
                path.write_bytes(("asset:" + name).encode())
            license_path = site / "assets/OFL-Inter.txt"
            license_path.write_text("SIL OFL", encoding="utf-8")
            source_files = {
                name: {
                    "source": build.DEMO_KIT_FILE_SOURCES[name],
                    "source_sha256": build.sha256_file(path),
                    "sha256": build.sha256_file(path),
                    "bytes": path.stat().st_size,
                    **({"attribution": "Andrej Orsula", "license": "Apache-2.0 OR MIT"}
                       if name != "Inter4.woff2" else {}),
                }
                for name, path in assets.items()
            }
            source_files["Inter4.woff2"].update({
                "license": "SIL Open Font License 1.1; see ../assets/OFL-Inter.txt",
                "license_sha256": build.sha256_file(license_path),
            })
            (site / "demo-kit/MANIFEST.json").write_text(json.dumps({
                "contract_version": 1,
                "source": build.DEMO_KIT_SOURCE,
                "source_files": source_files,
            }), encoding="utf-8")
            build.validate_demo_kit(site)
            manifest_path = site / "demo-kit/MANIFEST.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["source_files"] = None
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(build.BuildError, "must list source files"):
                build.validate_demo_kit(site)
            manifest["source_files"] = source_files
            theme_source = source_files["theme.js"]
            manifest["source_files"]["theme.js"] = None
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(build.BuildError, "does not bind theme.js source or bytes"):
                build.validate_demo_kit(site)
            manifest["source_files"]["theme.js"] = theme_source
            for bad_source in (
                "://malformed",
                "http://andrejorsula.github.io/demo-kit/v1/",
                "https://example.test/demo-kit/v1/",
            ):
                manifest["source"] = bad_source
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.subTest(source=bad_source), self.assertRaisesRegex(
                    build.BuildError, "contract version 1 and its source"
                ):
                    build.validate_demo_kit(site)
            manifest["source"] = build.DEMO_KIT_SOURCE
            for bad_source in (
                "://malformed",
                "http://andrejorsula.github.io/demo-kit/v1/theme.js",
                "https://example.test/theme.js",
            ):
                manifest["source_files"]["theme.js"]["source"] = bad_source
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.subTest(asset_source=bad_source), self.assertRaisesRegex(
                    build.BuildError, "does not bind theme.js source or bytes"
                ):
                    build.validate_demo_kit(site)
            manifest["source_files"]["theme.js"]["source"] = build.DEMO_KIT_FILE_SOURCES["theme.js"]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            build.validate_demo_kit(site)
            manifest["source_files"]["theme.js"]["bytes"] += 1
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(build.BuildError, "does not bind theme.js source or bytes"):
                build.validate_demo_kit(site)
            manifest["source_files"]["theme.js"]["bytes"] = assets["theme.js"].stat().st_size
            manifest["source_files"]["theme.js"]["source_sha256"] = "bad"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(build.BuildError, "valid source digest for theme.js"):
                build.validate_demo_kit(site)
            manifest["source_files"]["theme.js"]["source_sha256"] = build.sha256_file(assets["theme.js"])
            manifest["source_files"]["Inter4.woff2"]["license_sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(build.BuildError, "font license provenance"):
                build.validate_demo_kit(site)
            manifest["source_files"]["Inter4.woff2"]["license_sha256"] = build.sha256_file(license_path)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            build.validate_demo_kit(site)
            (site / "assets/Inter4.woff2").write_bytes(b"changed")
            with self.assertRaisesRegex(build.BuildError, "does not bind Inter4"):
                build.validate_demo_kit(site)

    def test_wasm_bindgen_candidates_use_portable_caches(self):
        with patch.dict(os.environ, {"RUNNER_TOOL_CACHE": "/runner/cache"}, clear=False):
            candidates = build._wasm_bindgen_candidates()
        self.assertEqual(candidates, [
            Path("/runner/cache/world-model-browser-tools/wasm-bindgen")
            / f"wasm-bindgen-{build.WASM_BINDGEN_VERSION}-x86_64-unknown-linux-musl/wasm-bindgen",
            Path.home() / f".cache/trunk/wasm-bindgen-{build.WASM_BINDGEN_VERSION}/wasm-bindgen",
        ])

    def test_build_environment_clears_host_flags_and_fixes_job_count(self):
        with patch.dict(os.environ, {
            "LD_PRELOAD": "/tmp/host.so",
            "RUSTFLAGS": "-C target-cpu=native",
            "RUSTC_WRAPPER": "/tmp/wrapper",
            "RUSTC_WORKSPACE_WRAPPER": "/tmp/workspace-wrapper",
            "CARGO_BUILD_JOBS": "16",
        }, clear=False):
            environment = build._declared_environment()
        self.assertNotIn("LD_PRELOAD", environment)
        self.assertEqual(environment["RUSTFLAGS"], "")
        self.assertEqual(environment["CARGO_ENCODED_RUSTFLAGS"], "")
        self.assertEqual(environment["RUSTC_WRAPPER"], "")
        self.assertEqual(environment["RUSTC_WORKSPACE_WRAPPER"], "")
        self.assertEqual(environment["CARGO_INCREMENTAL"], "0")
        self.assertEqual(environment["CARGO_BUILD_JOBS"], "2")

    def test_wasm_build_remaps_cargo_home_and_staged_workspace_paths(self):
        workspace = Path("/srv/stage/workspace")
        environment = build._wasm_build_environment(
            {"CARGO_HOME": "/srv/cargo-home", "RUSTFLAGS": ""},
            workspace,
            Path("/opt/rust-a"),
        )
        self.assertEqual(environment["CARGO_ENCODED_RUSTFLAGS"].split("\x1f"), [
            f"--remap-path-prefix={Path('/srv/cargo-home').resolve()}=/cargo",
            "--remap-path-prefix=/opt/rust-a=/rust",
            "--remap-path-prefix=/srv/stage/workspace=/world_model/web/model",
            "--remap-path-prefix=/srv/stage/workspace/world_model=/world_model",
        ])
        self.assertEqual(environment["RUSTFLAGS"], "")
        with patch.dict(os.environ, {"HOME": "/srv/home"}, clear=False):
            fallback = build._wasm_build_environment({}, workspace, Path("/opt/rust-b"))
        self.assertIn(f"--remap-path-prefix={Path('/srv/home/.cargo').resolve()}=/cargo",
                      fallback["CARGO_ENCODED_RUSTFLAGS"].split("\x1f"))
        fallback_flags = fallback["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")
        self.assertIn("--remap-path-prefix=/opt/rust-b=/rust", fallback_flags)
        self.assertNotIn("--remap-path-prefix=/opt/rust-a=/rust", fallback_flags)

    def test_rust_sysroot_uses_declared_compiler_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            env = {"RUSTC": "/toolchain/bin/rustc", "PATH": "/toolchain/bin"}
            with patch.object(build.subprocess, "run", return_value=SimpleNamespace(stdout=temporary)) as run:
                self.assertEqual(build._rust_sysroot(env), Path(temporary).resolve())
        self.assertEqual(run.call_args.args[0], ["/toolchain/bin/rustc", "--print", "sysroot"])
        self.assertEqual(run.call_args.kwargs["cwd"], build.ROOT)
        self.assertIs(run.call_args.kwargs["env"], env)

    def test_staged_workspace_holds_world_model_inside_its_root(self):
        inputs = build.source_inputs()
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary) / "workspace"
            manifest = build.stage_cargo_workspace(inputs, workspace)
            self.assertEqual(manifest, workspace / "Cargo.toml")
            text = manifest.read_text(encoding="utf-8")
            self.assertIn('world_model = { path = "world_model", ', text)
            self.assertIn('\n[workspace]\nexclude = ["world_model"]\n', text)
            self.assertNotIn('"../.."', text)
            original = inputs["web/model/Cargo.toml"].read_text(encoding="utf-8")
            self.assertEqual(text.replace('\nexclude = ["world_model"]', "").replace(
                'path = "world_model"', 'path = "../.."'), original)
            expected = {"Cargo.toml", "Cargo.lock", "world_model/Cargo.toml"}
            expected.update(name.removeprefix("web/model/") for name in inputs
                            if name.startswith("web/model/src/"))
            expected.update(f"world_model/{name}" for name in inputs if name.startswith("src/"))
            staged = {path.relative_to(workspace).as_posix()
                      for path in workspace.rglob("*") if path.is_file()}
            self.assertEqual(staged, expected)
            for name in ("Cargo.lock", "world_model/Cargo.toml", "world_model/src/lib.rs"):
                source = {"Cargo.lock": "web/model/Cargo.lock",
                          "world_model/Cargo.toml": "Cargo.toml"}.get(name, "src/lib.rs")
                self.assertEqual((workspace / name).read_bytes(), inputs[source].read_bytes())

    def test_staged_workspace_refuses_an_unexpected_model_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "Cargo.toml"
            inputs = {"web/model/Cargo.toml": manifest}
            for text in ('[package]\n\n[dependencies]\nworld_model = { path = "../..", x = 1 }\n',
                         '[workspace]\n\n[dependencies]\nworld_model = { path = "../../..", x = 1 }\n'):
                manifest.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(build.BuildError, "exactly once"):
                    build.stage_cargo_workspace(inputs, root / "workspace")
            self.assertFalse((root / "workspace").exists())

    def test_wasm_commands_select_library_and_suppress_typescript(self):
        target_dir = Path("/tmp/wasm-target")
        cargo = build._cargo_wasm_command(Path("/tmp/stage/Cargo.toml"), target_dir)
        self.assertEqual(cargo[:6], ["cargo", "build", "--locked", "--release", "--lib", "--target"])
        self.assertIn(build.WASM_TARGET, cargo)
        self.assertEqual(cargo[cargo.index("--manifest-path") + 1], "/tmp/stage/Cargo.toml")
        self.assertEqual(cargo[cargo.index("--target-dir") + 1], "/tmp/wasm-target")

        bindgen = build._wasm_bindgen_command(
            Path("/tools/wasm-bindgen"), Path("/tmp/pkg"), Path("/tmp/model.wasm")
        )
        self.assertEqual(bindgen, [
            "/tools/wasm-bindgen", "--target", "web", "--no-typescript", "--out-dir", "/tmp/pkg",
            "--out-name", "world_model_web", "/tmp/model.wasm",
        ])


class RepositoryHelperTests(unittest.TestCase):
    def test_build_helpers_import_from_the_repository_root(self):
        # build.py imports these as `ci.*` with only the repository root on sys.path.
        code = ("import sys; sys.path.insert(0, sys.argv[1]); "
                "import ci.declared_env, ci.lib.download_cache, ci.lib.hashing")
        result = subprocess.run([sys.executable, "-I", "-c", code, str(build.ROOT)],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)


class ServerPathTests(unittest.TestCase):
    def test_base_prefix_and_encoded_traversal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "index.html").write_text("ok", encoding="utf-8")
            self.assertEqual(serve.resolve_request_path(root, "/demo/", "/demo/"), root / "index.html")
            self.assertIsNone(serve.resolve_request_path(root, "/demo/%2e%2e/secret", "/demo/"))
            self.assertIsNone(serve.resolve_request_path(root, "/secret", "/demo/"))

    def test_symlink_path_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            root = parent / "dist"
            root.mkdir()
            outside = parent / "outside.txt"
            outside.write_text("secret", encoding="utf-8")
            (root / "link.txt").symlink_to(outside)
            self.assertIsNone(serve.resolve_request_path(root, "/link.txt"))

    def test_build_output_rejects_symlinked_ancestor(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            actual = parent / "actual"
            actual.mkdir()
            alias = parent / "alias"
            alias.symlink_to(actual, target_is_directory=True)
            with self.assertRaisesRegex(build.BuildError, "output path traverses a symlink"):
                build._reject_symlink_ancestors(alias / "dist")

    def test_wasm_mime_type(self):
        self.assertEqual(serve.StaticHandler.guess_type(object.__new__(serve.StaticHandler), "model.wasm"),
                         "application/wasm")

    def test_http_server_serves_subpath_and_wasm_mime_without_traversal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "index.html").write_text("demo", encoding="utf-8")
            (root / "model.wasm").write_bytes(b"wasm")
            handler = lambda *args, **kwargs: serve.StaticHandler(
                *args, root=root, base_path="/demo/", **kwargs
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                connection.request("GET", "/demo/model.wasm")
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader("Content-Type"), "application/wasm")
                self.assertEqual(response.read(), b"wasm")
                connection.close()
                connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                connection.request("GET", "/demo/%2e%2e/secret")
                self.assertEqual(connection.getresponse().status, 404)
                connection.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
