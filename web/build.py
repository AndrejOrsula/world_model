#!/usr/bin/env python3
"""Build and validate the static, subpath-safe WASM demo distribution."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
SITE = WEB / "site"
MODEL = WEB / "model"
STARTER = MODEL / "startermodel"
LOCK = MODEL / "Cargo.lock"
SCHEMA = "world-model-web-build-v1"
DEMO_KIT_SOURCE = "https://andrejorsula.github.io/demo-kit/v1/"
DEMO_KIT_FILE_SOURCES = {
    "theme.js": f"{DEMO_KIT_SOURCE}theme.js",
    "tokens.css": f"{DEMO_KIT_SOURCE}tokens.css",
    "Inter4.woff2": "https://andrejorsula.github.io/fonts/Inter4.woff2",
}
STARTER_GENERATOR_VERSION = 3
STARTER_RECIPE = "dynamics_controlled_reconstruction_kl_v1_gantry_displacement_dm_start_conditioned_free_bits_0.1_balance_1.0_scale_0.2"
CSP = ("default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; style-src 'self'; "
       "img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'")
MODEL_FILES = (
    "manifest.json",
    "weights.bin",
    "trainer.json",
    "optimizer.bin",
    "provenance.json",
)
SITE_FILES = (
    ("index.html", "index.html"),
    ("styles.css", "styles.css"),
    ("app.js", "app.js"),
    ("render.js", "render.js"),
    ("client.js", "client.js"),
    ("protocol.js", "protocol.js"),
    ("worker.js", "worker.js"),
    ("assets/favicon.svg", "assets/favicon.svg"),
    ("assets/Inter4.woff2", "assets/Inter4.woff2"),
    ("assets/OFL-Inter.txt", "assets/OFL-Inter.txt"),
    ("demo-kit/theme.js", "demo-kit/theme.js"),
    ("demo-kit/tokens.css", "demo-kit/tokens.css"),
    ("demo-kit/MANIFEST.json", "demo-kit/MANIFEST.json"),
)
WASM_TARGET = "wasm32-unknown-unknown"
WASM_BINDGEN_VERSION = "0.2.130"
WASM_BINDGEN_ARCHIVE_SHA256 = "9687f3bb551b9f66f37ed32a40d7913a00f7962db653054e56857bc306c3227f"
WASM_BINDGEN_BINARY_SHA256 = "ca4df773020dae87d92b9eadb2b85412bea7a9cf6318ab9999dd119fd9f46931"
WASM_BINDGEN_ARCHIVE_BYTES = 11_860_397
WASM_BINDGEN_URL = (
    "https://github.com/wasm-bindgen/wasm-bindgen/releases/download/0.2.130/"
    "wasm-bindgen-0.2.130-x86_64-unknown-linux-musl.tar.gz"
)
WASM_BINDGEN_MEMBER = "wasm-bindgen-0.2.130-x86_64-unknown-linux-musl/wasm-bindgen"


class BuildError(RuntimeError):
    """An actionable input, tool, or output error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_regular_file(path: Path, *, label: str) -> Path:
    if path.is_symlink():
        raise BuildError(f"{label} must not be a symlink: {path}")
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError as exc:
        raise BuildError(f"required {label} is missing: {path}") from exc
    if not stat.S_ISREG(mode):
        raise BuildError(f"{label} must be a regular file: {path}")
    if path.stat().st_size == 0:
        raise BuildError(f"required {label} is empty: {path}")
    return path


def source_inputs() -> dict[str, Path]:
    """Return the exact source and trained-model files bound by the build manifest."""
    inputs: dict[str, Path] = {}
    for source, _destination in SITE_FILES:
        path = safe_regular_file(SITE / source, label="site asset")
        inputs[f"site/{source}"] = path
    for name in MODEL_FILES:
        path = safe_regular_file(STARTER / name, label="native trained starter artifact")
        inputs[f"model/startermodel/{name}"] = path
    for crate, base in (("web/model", MODEL), ("", ROOT)):
        manifest = safe_regular_file(base / "Cargo.toml", label=f"{crate or 'root'} Cargo.toml")
        inputs[f"{crate + '/' if crate else ''}Cargo.toml"] = manifest
    for relative in ("Cargo.lock", "web/model/Cargo.lock"):
        path = ROOT / relative
        inputs[relative] = safe_regular_file(path, label="locked Cargo graph")
    for relative in ("web/build.py", "web/serve.py", "web/package.json", "web/package-lock.json"):
        path = ROOT / relative
        inputs[relative] = safe_regular_file(path, label="web build input")
    for relative in (
        "ci/declared_env.py",
        "ci/lib/download_cache.py",
        "ci/lib/hashing.py",
        "rust-toolchain.toml",
        ".cargo/config.toml",
    ):
        path = ROOT / relative
        inputs[relative] = safe_regular_file(path, label="build environment input")
    for crate_dir, label in ((ROOT / "src", "src"), (MODEL / "src", "web/model/src")):
        if not crate_dir.is_dir() or crate_dir.is_symlink():
            raise BuildError(f"Rust source directory is missing or unsafe: {crate_dir}")
        for path in sorted(crate_dir.rglob("*")):
            if path.is_symlink():
                raise BuildError(f"Rust build input must not be a symlink: {path}")
            if path.is_file():
                inputs[f"{label}/{path.relative_to(crate_dir).as_posix()}"] = safe_regular_file(
                    path, label="Rust build input"
                )
    validate_demo_kit()
    validate_starter()
    return inputs


def source_hashes(inputs: dict[str, Path]) -> dict[str, str]:
    return {name: sha256_file(path) for name, path in sorted(inputs.items())}


def _safe_relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise BuildError(f"unsafe distribution path: {name!r}")
    return path


def _inside_without_symlinks(root: Path, relative: str) -> Path:
    path = _safe_relative(relative)
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise BuildError(f"distribution path traverses a symlink: {current}")
    resolved_root = root.resolve()
    resolved = current.resolve(strict=False)
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise BuildError(f"distribution path escapes output directory: {relative}")
    return current


def _reject_symlink_ancestors(path: Path) -> None:
    """Reject symlinks in the output path, including ancestors above its leaf."""
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise BuildError(f"output path traverses a symlink: {current}")


def _load_json(path: Path, label: str) -> dict:
    try:
        value = json.loads(safe_regular_file(path, label=label).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BuildError(f"{label} is not valid UTF-8 JSON: {path}") from exc
    if not isinstance(value, dict):
        raise BuildError(f"{label} must be a JSON object: {path}")
    return value


def _validate_demo_kit_asset(name: str, path: Path, entry: object) -> None:
    path = safe_regular_file(path, label="portfolio demo-kit asset")
    if (
        not isinstance(entry, dict)
        or entry.get("source") != DEMO_KIT_FILE_SOURCES[name]
        or entry.get("sha256") != sha256_file(path)
        or entry.get("bytes") != path.stat().st_size
    ):
        raise BuildError(f"demo-kit provenance does not bind {name} source or bytes")
    if name == "Inter4.woff2":
        return
    digest = entry.get("source_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise BuildError(f"demo-kit provenance has no valid source digest for {name}")


def _validate_demo_kit_font_license(site: Path, entry: dict) -> None:
    license_path = safe_regular_file(site / "assets/OFL-Inter.txt", label="Inter font license")
    if (
        entry.get("license") != "SIL Open Font License 1.1; see ../assets/OFL-Inter.txt"
        or entry.get("license_sha256") != sha256_file(license_path)
    ):
        raise BuildError("demo-kit font license provenance does not match the included license")


def validate_demo_kit(site: Path = SITE) -> None:
    manifest = _load_json(site / "demo-kit/MANIFEST.json", "portfolio demo-kit provenance")
    if manifest.get("contract_version") != 1 or manifest.get("source") != DEMO_KIT_SOURCE:
        raise BuildError("demo-kit provenance must identify contract version 1 and its source")
    files = manifest.get("source_files")
    if not isinstance(files, dict):
        raise BuildError("demo-kit provenance must list source files")
    expected = {
        "theme.js": site / "demo-kit/theme.js",
        "tokens.css": site / "demo-kit/tokens.css",
        "Inter4.woff2": site / "assets/Inter4.woff2",
    }
    for name, path in expected.items():
        _validate_demo_kit_asset(name, path, files.get(name))
    _validate_demo_kit_font_license(site, files["Inter4.woff2"])


def validate_starter(directory: Path = STARTER) -> dict[str, str]:
    """Require all five nonempty files from the native starter trainer."""
    paths = {name: safe_regular_file(directory / name, label="native trained starter artifact")
             for name in MODEL_FILES}
    manifest = _load_json(paths["manifest.json"], "starter inference manifest")
    trainer = _load_json(paths["trainer.json"], "starter trainer metadata")
    provenance = _load_json(paths["provenance.json"], "starter training provenance")
    if not manifest or not trainer or not provenance:
        raise BuildError("starter manifest, trainer metadata, and provenance must not be empty objects")
    if isinstance(provenance.get("schema"), bool) or provenance.get("schema") != 1:
        raise BuildError("starter training provenance must use schema 1")
    generator = provenance.get("generator")
    if not isinstance(generator, str) or not generator:
        raise BuildError("starter provenance must name its native generator")
    generator_version = provenance.get("generator_version")
    if (generator != "world_model_web::training_data::generate_batch"
            or isinstance(generator_version, bool)
            or generator_version != STARTER_GENERATOR_VERSION):
        raise BuildError(f"starter provenance does not identify synthetic gantry generator version {STARTER_GENERATOR_VERSION}")
    for key in ("training_seed", "training_updates", "episodes_per_update", "transitions_per_episode"):
        value = provenance.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise BuildError(f"starter provenance must include a positive integer {key}")
    replay = provenance.get("deterministic_replay")
    roundtrip = provenance.get("checkpoint_roundtrip")
    if replay is not True or roundtrip is not True:
        raise BuildError("starter provenance must confirm deterministic replay and checkpoint roundtrip")
    held_out = provenance.get("held_out")
    if not isinstance(held_out, dict):
        raise BuildError("starter provenance must include held_out metrics")
    horizons = held_out.get("horizons")
    if not isinstance(horizons, list):
        raise BuildError("starter held_out.horizons must be an array")
    if any(not isinstance(item, dict) or isinstance(item.get("horizon"), bool)
           or not isinstance(item.get("horizon"), int) for item in horizons):
        raise BuildError("starter held_out.horizons contains an invalid horizon entry")
    by_horizon = {item.get("horizon"): item for item in horizons if isinstance(item, dict)}
    if len(by_horizon) != len(horizons):
        raise BuildError("starter held_out.horizons contains duplicate entries")
    for horizon in (1, 4, 8):
        item = by_horizon.get(horizon)
        improvement = item.get("relative_improvement") if item else None
        rmse = item.get("rmse") if item else None
        persistence_rmse = item.get("persistence_rmse") if item else None
        if (any(isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) for value in (rmse, persistence_rmse))
                or rmse < 0 or persistence_rmse <= 0):
            raise BuildError(f"starter has invalid position RMSE metrics at horizon {horizon}")
        expected_improvement = 1.0 - rmse / persistence_rmse
        if (isinstance(improvement, bool) or not isinstance(improvement, (int, float))
                or not math.isfinite(improvement)
                or not math.isclose(improvement, expected_improvement, rel_tol=1e-5, abs_tol=1e-6)):
            raise BuildError(f"starter has inconsistent relative improvement at horizon {horizon}")
        if (isinstance(improvement, bool) or not isinstance(improvement, (int, float))
                or not math.isfinite(improvement) or improvement < 0.15):
            raise BuildError(f"starter failed the recorded {horizon}-step held-out threshold of 15%")
    action_accuracy = held_out.get("action_response_sign_accuracy_h4")
    action_matches = held_out.get("action_response_sign_matches_h4")
    action_cases = held_out.get("action_response_sign_cases_h4")
    expected_cases = held_out.get("action_response_expected_cases_h4")
    if (expected_cases != 96 or action_cases != expected_cases
            or isinstance(action_matches, bool) or not isinstance(action_matches, int)
            or not 0 <= action_matches <= expected_cases):
        raise BuildError("starter must report all 96 valid h4 action-response sign cases")
    if (isinstance(action_accuracy, bool) or not isinstance(action_accuracy, (int, float))
            or not math.isfinite(action_accuracy)
            or not math.isclose(action_accuracy, action_matches / action_cases,
                                rel_tol=0.0, abs_tol=1e-6)):
        raise BuildError("starter h4 action-response accuracy does not match its sign counts")
    if (isinstance(action_accuracy, bool) or not isinstance(action_accuracy, (int, float))
            or not math.isfinite(action_accuracy) or action_accuracy < 0.95):
        raise BuildError("starter failed the recorded h4 action-response sign threshold of 95%")
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    if provenance.get("recipe") != STARTER_RECIPE:
        raise BuildError("starter provenance does not identify the qualified v3 training recipe")
    if not isinstance(provenance.get("model_config"), str) or not provenance["model_config"]:
        raise BuildError("starter provenance must record its resolved model configuration")
    if provenance.get("minimum_relative_improvement_h1_h4_h8") != 0.15:
        raise BuildError("starter provenance must preserve the 15% h1/h4/h8 threshold")
    if provenance.get("minimum_action_response_sign_accuracy_h4") != 0.95:
        raise BuildError("starter provenance must preserve the 95% h4 action-response threshold")
    artifacts = provenance.get("artifacts")
    if not isinstance(artifacts, list):
        raise BuildError("starter provenance must include an artifact hash list")
    artifact_map = {}
    for entry in artifacts:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise BuildError("starter provenance contains a malformed artifact entry")
        if entry["path"] in artifact_map:
            raise BuildError(f"starter provenance repeats artifact {entry['path']}")
        artifact_map[entry["path"]] = entry
    expected_artifacts = set(MODEL_FILES) - {"provenance.json"}
    if set(artifact_map) != expected_artifacts:
        raise BuildError("starter provenance artifact list does not match the four model files")
    for name, path in paths.items():
        if name == "provenance.json":
            continue
        entry = artifact_map.get(name)
        if (not isinstance(entry, dict) or entry.get("sha256") != hashes[name]
                or entry.get("bytes") != path.stat().st_size):
            raise BuildError(f"starter provenance does not bind {name} to its actual bytes")
    return hashes


def _validate_relative_runtime_refs(site: Path = SITE) -> None:
    """Reject root-relative local script/style/font/worker references in the static shell."""
    html = (site / "index.html").read_text(encoding="utf-8")
    csp = re.findall(r'<meta\s+http-equiv=["\']Content-Security-Policy["\']\s+content="([^"]+)',
                     html, flags=re.IGNORECASE)
    if csp != [CSP]:
        raise BuildError("static shell must contain the required Content-Security-Policy meta")
    if re.search(r"<(?:script|style)(?:\s[^>]*)?>\s*[^\s<][\s\S]*?</(?:script|style)",
                 html, flags=re.IGNORECASE):
        raise BuildError("static shell must not contain inline script or style blocks")
    if re.search(r"\sstyle\s*=|\son[a-z]+\s*=", html, flags=re.IGNORECASE):
        raise BuildError("static shell must not contain inline styles or event handlers")
    css = (site / "styles.css").read_text(encoding="utf-8")
    kit_css = (site / "demo-kit/tokens.css").read_text(encoding="utf-8")
    refs = re.findall(r"(?:src|href)=[\"']([^\"']+)[\"']", html, flags=re.IGNORECASE)
    local_extensions = (".js", ".css", ".svg", ".woff", ".woff2", ".wasm")
    for reference in refs:
        if reference.startswith("/") and reference.lower().split("?", 1)[0].endswith(local_extensions):
            raise BuildError(f"root-relative local asset reference is not subpath safe: {reference}")
    for stylesheet in (css, kit_css):
        for reference in re.findall(r"url\(\s*['\"]?([^'\")]+)", stylesheet, flags=re.IGNORECASE):
            if reference.strip().startswith("/"):
                raise BuildError(f"root-relative CSS asset reference is not subpath safe: {reference.strip()}")


def _declared_environment() -> dict[str, str]:
    sys.path.insert(0, str(ROOT))
    try:
        from ci.declared_env import declared_environment
    except ImportError as exc:
        raise BuildError(f"could not load the repository's declared build environment: {exc}") from exc
    env = declared_environment()
    env["CARGO_BUILD_JOBS"] = "2"
    return env


# `web/model/Cargo.toml` text the staged workspace rewrites; each must occur exactly once.
MODEL_DEPENDENCY = 'world_model = { path = "../..", '
MODEL_WORKSPACE = "\n[workspace]\n"


def stage_cargo_workspace(inputs: dict[str, Path], workspace: Path) -> Path:
    """Copy the WASM crate and ``world_model`` from ``inputs`` into one Cargo workspace.

    Cargo mixes a path dependency's source path into ``-C metadata``: relative to the workspace
    root when the dependency lies inside it, absolute otherwise. ``web/model`` depends on the
    repository root, outside its own workspace, so the WASM bytes followed the checkout path even
    with every path remapped. The staged workspace keeps ``world_model`` at ``world_model/``,
    excluded from membership, so any checkout path builds the same bytes.
    Returns the staged manifest.
    """
    text = inputs["web/model/Cargo.toml"].read_text(encoding="utf-8")
    for marker in (MODEL_DEPENDENCY, MODEL_WORKSPACE):
        if text.count(marker) != 1:
            raise BuildError(f"web/model/Cargo.toml must contain {marker.strip()!r} exactly once")
    text = text.replace(MODEL_DEPENDENCY, 'world_model = { path = "world_model", ').replace(
        MODEL_WORKSPACE, '\n[workspace]\nexclude = ["world_model"]\n'
    )
    copies = {"Cargo.lock": inputs["web/model/Cargo.lock"],
              "world_model/Cargo.toml": inputs["Cargo.toml"]}
    for name, path in inputs.items():
        if name.startswith("web/model/src/"):
            copies[name.removeprefix("web/model/")] = path
        elif name.startswith("src/"):
            copies[f"world_model/{name}"] = path
    workspace.mkdir()
    (workspace / "Cargo.toml").write_text(text, encoding="utf-8")
    for name, path in sorted(copies.items()):
        destination = workspace / _safe_relative(name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(safe_regular_file(path, label="Rust build input"), destination)
    return workspace / "Cargo.toml"


def _rust_sysroot(env: dict[str, str]) -> Path:
    rustc = env.get("RUSTC") or shutil.which("rustc", path=env.get("PATH"))
    if not rustc:
        raise BuildError("rustc must be on PATH")
    result = subprocess.run(
        [rustc, "--print", "sysroot"], cwd=ROOT, env=env, check=True,
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    value = result.stdout.strip()
    if not value:
        raise BuildError("rustc --print sysroot returned no path")
    sysroot = Path(value).expanduser().resolve()
    if not sysroot.is_dir():
        raise BuildError("rustc --print sysroot did not return a directory")
    return sysroot


def _wasm_build_environment(
    env: dict[str, str], workspace: Path, rust_sysroot: Path
) -> dict[str, str]:
    """``env`` with host paths remapped out of the WASM, so every host builds the same bytes.

    Panic locations embed source paths. Cargo passes workspace-relative paths for the staged
    crates (``src/…``, ``world_model/src/…``) and absolute ones for registry crates, so without
    remapping the public artifact would carry the builder's Cargo home. The workspace prefixes
    catch any absolute staged path rustc still embeds; rustc applies the last matching prefix,
    so ``world_model/`` comes after its parent. Only the WASM target sees these flags: with
    ``--target``, Cargo does not pass them to build scripts.
    """
    cargo_home = Path(env.get("CARGO_HOME") or Path.home() / ".cargo").expanduser().resolve()
    flags = [
        f"--remap-path-prefix={cargo_home}=/cargo",
        f"--remap-path-prefix={rust_sysroot.resolve()}=/rust",
        f"--remap-path-prefix={workspace}=/world_model/web/model",
        f"--remap-path-prefix={workspace / 'world_model'}=/world_model",
    ]
    return {**env, "CARGO_ENCODED_RUSTFLAGS": "\x1f".join(flags)}


def _cargo_wasm_command(manifest: Path, target_dir: Path) -> list[str]:
    return [
        "cargo", "build", "--locked", "--release", "--lib", "--target", WASM_TARGET,
        "--manifest-path", str(manifest), "--target-dir", str(target_dir),
    ]


def _wasm_bindgen_command(tool: Path, package_dir: Path, wasm: Path) -> list[str]:
    return [
        str(tool), "--target", "web", "--no-typescript", "--out-dir", str(package_dir),
        "--out-name", "world_model_web", str(wasm),
    ]


def _wasm_bindgen_candidates() -> list[Path]:
    candidates = []
    runner_cache = os.environ.get("RUNNER_TOOL_CACHE")
    if runner_cache:
        candidates.append(
            Path(runner_cache)
            / "world-model-browser-tools/wasm-bindgen"
            / f"wasm-bindgen-{WASM_BINDGEN_VERSION}-x86_64-unknown-linux-musl/wasm-bindgen"
        )
    home = Path.home()
    candidates.append(home / f".cache/trunk/wasm-bindgen-{WASM_BINDGEN_VERSION}/wasm-bindgen")
    return candidates


def _pinned_tool(path: Path) -> Path | None:
    try:
        path = path.resolve(strict=True)
        if not path.is_file() or not os.access(path, os.X_OK):
            return None
        if sha256_file(path) != WASM_BINDGEN_BINARY_SHA256:
            return None
        result = subprocess.run([str(path), "--version"], check=True, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.stdout.strip() != f"wasm-bindgen {WASM_BINDGEN_VERSION}":
            return None
        return path
    except (OSError, subprocess.CalledProcessError):
        return None


def _download_pinned_tool() -> Path:
    """Fetch the pinned public archive through the repository's verified download cache."""
    sys.path.insert(0, str(ROOT))
    try:
        from ci.lib.download_cache import bounded_fetch, tool_cache, verified_bytes, write_atomically
    except ImportError as exc:
        raise BuildError(f"could not load the repository's verified download cache: {exc}") from exc
    cache = tool_cache("world-model-browser-tools")
    if cache is None:
        cache = Path.home() / ".cache/world-model-browser-tools"
    archive_cache = cache / f"{WASM_BINDGEN_ARCHIVE_SHA256}.tar.gz"
    _data, _origin = verified_bytes(
        WASM_BINDGEN_URL,
        WASM_BINDGEN_ARCHIVE_SHA256,
        cache,
        lambda url: bounded_fetch(url, WASM_BINDGEN_ARCHIVE_BYTES, timeout=60),
        what=f"wasm-bindgen {WASM_BINDGEN_VERSION} archive",
        suffix=".tar.gz",
    )
    try:
        with tarfile.open(archive_cache, "r:gz") as archive:
            member = archive.getmember(WASM_BINDGEN_MEMBER)
            if not member.isfile() or member.issym() or member.islnk():
                raise BuildError("pinned wasm-bindgen archive executable is not a regular file")
            stream = archive.extractfile(member)
            if stream is None:
                raise BuildError("pinned wasm-bindgen archive has no executable payload")
            binary = stream.read()
    except (tarfile.TarError, KeyError, OSError) as exc:
        raise BuildError(f"could not read pinned wasm-bindgen archive: {exc}") from exc
    if hashlib.sha256(binary).hexdigest() != WASM_BINDGEN_BINARY_SHA256:
        raise BuildError("pinned wasm-bindgen executable digest did not match the approved binary")
    destination = cache / f"wasm-bindgen-{WASM_BINDGEN_VERSION}-pinned"
    write_atomically(destination, binary, mode=0o755)
    return destination


def find_wasm_bindgen(allow_download: bool = True) -> tuple[Path, str]:
    override = os.environ.get("WASM_BINDGEN")
    if override:
        tool = _pinned_tool(Path(override).expanduser())
        if tool is None:
            raise BuildError(f"WASM_BINDGEN is not the pinned {WASM_BINDGEN_VERSION} executable: {override}")
        return tool, "environment"
    for candidate in _wasm_bindgen_candidates():
        tool = _pinned_tool(candidate)
        if tool is not None:
            return tool, "cache"
    if not allow_download:
        raise BuildError(
            f"wasm-bindgen {WASM_BINDGEN_VERSION} with the pinned digest was not found; "
            "set WASM_BINDGEN or allow the pinned archive download"
        )
    tool = _pinned_tool(_download_pinned_tool())
    if tool is None:
        raise BuildError(f"downloaded wasm-bindgen did not match version {WASM_BINDGEN_VERSION}")
    return tool, "download-cache"


def _copy_declared(stage: Path) -> None:
    for source, destination in SITE_FILES:
        src = safe_regular_file(SITE / source, label="site asset")
        dst = stage / destination
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    model_out = stage / "model"
    model_out.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        shutil.copyfile(safe_regular_file(STARTER / name, label="native trained starter artifact"),
                        model_out / name)


def _output_hashes(stage: Path) -> dict[str, str]:
    files = sorted(path for path in stage.rglob("*") if path.is_file())
    if any(path.is_symlink() for path in stage.rglob("*")):
        raise BuildError("staged distribution contains a symlink")
    result = {}
    for path in files:
        relative = path.relative_to(stage).as_posix()
        if relative != "provenance.json":
            result[relative] = sha256_file(path)
    return result


def _build_manifest(stage: Path, inputs: dict[str, Path], wasm_tool: Path, tool_origin: str) -> dict:
    env = _declared_environment()
    cargo = shutil.which("cargo", path=env.get("PATH"))
    rustc = shutil.which("rustc", path=env.get("PATH"))
    if cargo is None or rustc is None:
        raise BuildError("cargo and rustc must be on PATH")
    versions = {}
    for name, command in (("cargo", [cargo, "--version"]), ("rustc", [rustc, "--version"])):
        result = subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, env=env)
        versions[name] = result.stdout.strip()
    return {
        "schema": SCHEMA,
        "build": {
            "cargo_jobs": 2,
            "locked": True,
            "mode": "release",
            "wasm_target": WASM_TARGET,
            "versions": versions,
            "wasm_bindgen": {
                "version": WASM_BINDGEN_VERSION,
                "sha256": sha256_file(wasm_tool),
                "origin": tool_origin,
            },
        },
        "sources": source_hashes(inputs),
        "outputs": _output_hashes(stage),
    }


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def _old_owned_files(out_dir: Path) -> set[str]:
    manifest_path = out_dir / "provenance.json"
    if not out_dir.exists():
        return set()
    if out_dir.is_symlink() or not out_dir.is_dir():
        raise BuildError(f"output path must be a regular directory: {out_dir}")
    if not manifest_path.exists():
        existing = [path for path in out_dir.rglob("*") if path.is_file() or path.is_symlink()]
        if existing:
            raise BuildError(f"refusing to overwrite unowned output directory: {out_dir}")
        return set()
    manifest = validate_distribution(out_dir, check_sources=False)
    owned = {"provenance.json"}
    for name in manifest["outputs"]:
        _safe_relative(name)
        owned.add(name)
    return owned


def _promote(stage: Path, out_dir: Path, outputs: set[str]) -> None:
    old_owned = _old_owned_files(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix=".world-model-build-backup-", dir=out_dir.parent))
    changed: list[str] = []
    try:
        for relative in sorted(outputs):
            source = _inside_without_symlinks(stage, relative)
            if not source.is_file():
                raise BuildError(f"staged output is missing: {relative}")
            destination = _inside_without_symlinks(out_dir, relative)
            if destination.exists():
                if relative not in old_owned:
                    raise BuildError(f"refusing to overwrite unowned output file: {destination}")
                if not destination.is_file():
                    raise BuildError(f"existing managed output is not a regular file: {destination}")
                saved = backup / relative
                saved.parent.mkdir(parents=True, exist_ok=True)
                os.replace(destination, saved)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, destination)
            changed.append(relative)
    except BaseException:
        for relative in reversed(changed):
            destination = _inside_without_symlinks(out_dir, relative)
            destination.unlink(missing_ok=True)
        for relative in old_owned:
            saved = backup / relative
            if saved.is_file():
                destination = _inside_without_symlinks(out_dir, relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(saved, destination)
        raise
    finally:
        shutil.rmtree(backup)


def validate_distribution(out_dir: Path, *, check_sources: bool = True) -> dict:
    _reject_symlink_ancestors(out_dir)
    if out_dir.is_symlink() or not out_dir.is_dir():
        raise BuildError(f"distribution directory is missing or unsafe: {out_dir}")
    manifest = _load_json(out_dir / "provenance.json", "build manifest")
    if manifest.get("schema") != SCHEMA:
        raise BuildError(f"unsupported build manifest schema in {out_dir / 'provenance.json'}")
    build_info = manifest.get("build")
    if (not isinstance(build_info, dict) or build_info.get("cargo_jobs") != 2
            or build_info.get("locked") is not True or build_info.get("mode") != "release"
            or build_info.get("wasm_target") != WASM_TARGET):
        raise BuildError("build manifest has invalid compiler mode or target metadata")
    versions = build_info.get("versions")
    if (not isinstance(versions, dict) or any(not isinstance(versions.get(name), str)
                                               or not versions[name] for name in ("cargo", "rustc"))):
        raise BuildError("build manifest must record cargo and rustc versions")
    bindgen = build_info.get("wasm_bindgen")
    if (not isinstance(bindgen, dict) or bindgen.get("version") != WASM_BINDGEN_VERSION
            or bindgen.get("sha256") != WASM_BINDGEN_BINARY_SHA256
            or bindgen.get("origin") not in {"cache", "download-cache", "explicit", "environment"}):
        raise BuildError("build manifest does not identify the pinned wasm-bindgen executable")
    sources = manifest.get("sources")
    if (not isinstance(sources, dict) or not sources
            or any(not isinstance(name, str) or not isinstance(digest, str)
                   or not re.fullmatch(r"[0-9a-f]{64}", digest) for name, digest in sources.items())):
        raise BuildError("build manifest must contain valid source SHA-256 entries")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        raise BuildError("build manifest outputs must be a nonempty object")
    expected = {destination for _source, destination in SITE_FILES}
    expected.update(f"model/{name}" for name in MODEL_FILES)
    expected.update(("pkg/world_model_web.js", "pkg/world_model_web_bg.wasm"))
    if set(outputs) != expected:
        raise BuildError("build manifest output inventory does not match the declared demo distribution")
    expected_files = expected | {"provenance.json"}
    actual_files = set()
    for path in out_dir.rglob("*"):
        if path.is_symlink():
            raise BuildError(f"distribution contains a symlink: {path.relative_to(out_dir)}")
        if path.is_file():
            actual_files.add(path.relative_to(out_dir).as_posix())
    if actual_files != expected_files:
        extra = sorted(actual_files - expected_files)
        missing = sorted(expected_files - actual_files)
        raise BuildError(f"distribution file inventory differs; extra={extra}, missing={missing}")
    for name, digest in outputs.items():
        path = _inside_without_symlinks(out_dir, name)
        safe_regular_file(path, label="distribution output")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise BuildError(f"build manifest has invalid SHA-256 for {name}")
        if sha256_file(path) != digest:
            raise BuildError(f"distribution output hash mismatch: {name}")
    if check_sources:
        current = source_hashes(source_inputs())
        if manifest.get("sources") != current:
            raise BuildError("build source hashes do not match the current site, model, or locked Rust sources")
    _validate_relative_runtime_refs(out_dir)
    return manifest


def build(out_dir: Path, *, wasm_bindgen: Path | None = None, allow_download: bool = True) -> dict:
    inputs = source_inputs()
    _validate_relative_runtime_refs()
    if not LOCK.is_file() or LOCK.is_symlink():
        raise BuildError(f"locked model graph is not ready; expected regular file {LOCK}")
    env = _declared_environment()
    if env.get("CARGO_BUILD_JOBS") != "2":
        raise BuildError("web WASM builds require exactly two Cargo jobs")
    rust_sysroot = _rust_sysroot(env)
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "amd64"}:
        raise BuildError("the pinned wasm-bindgen build tool requires Linux x86_64")
    out_dir = out_dir.expanduser().absolute()
    _reject_symlink_ancestors(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    _old_owned_files(out_dir)
    if wasm_bindgen is None:
        tool, tool_origin = find_wasm_bindgen(allow_download)
    else:
        tool = _pinned_tool(wasm_bindgen)
        if tool is None:
            raise BuildError(f"wasm-bindgen path is not the pinned {WASM_BINDGEN_VERSION} executable: {wasm_bindgen}")
        tool_origin = "explicit"
    stage = Path(tempfile.mkdtemp(prefix=".world-model-web-stage-", dir=out_dir.parent))
    sources = None
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", "/tmp/world-model-web-target")).expanduser().absolute()
    try:
        sources = Path(tempfile.mkdtemp(prefix="world-model-web-sources-")).resolve()
        workspace = sources / "workspace"
        command = _cargo_wasm_command(stage_cargo_workspace(inputs, workspace), target_dir)
        print("Building locked production WASM with two Cargo jobs", flush=True)
        # The checkout stays the working directory, so its toolchain file and Cargo config apply.
        subprocess.run(
            command, cwd=ROOT, env=_wasm_build_environment(env, workspace, rust_sysroot), check=True
        )
        wasm = target_dir / WASM_TARGET / "release/world_model_web.wasm"
        safe_regular_file(wasm, label="release WASM artifact")
        pkg = stage / "pkg"
        pkg.mkdir(parents=True)
        subprocess.run(_wasm_bindgen_command(tool, pkg, wasm), cwd=ROOT, env=env, check=True)
        _copy_declared(stage)
        # wasm-bindgen can produce additional helper files when crate features change. Refuse them
        # instead of publishing files outside this package's declared outputs.
        produced = {path.name for path in pkg.iterdir()}
        if produced != {"world_model_web.js", "world_model_web_bg.wasm"}:
            raise BuildError(f"unexpected wasm-bindgen output set: {sorted(produced)}")
        for name in ("world_model_web.js", "world_model_web_bg.wasm"):
            safe_regular_file(pkg / name, label="wasm-bindgen output")
        manifest = _build_manifest(stage, inputs, tool, tool_origin)
        _write_json(stage / "provenance.json", manifest)
        all_outputs = set(manifest["outputs"]) | {"provenance.json"}
        _promote(stage, out_dir, all_outputs)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if sources is not None:
            shutil.rmtree(sources, ignore_errors=True)
    return validate_distribution(out_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=WEB / "dist",
                        help="distribution directory (default: web/dist)")
    parser.add_argument("--check", action="store_true",
                        help="validate an existing distribution without compiling")
    parser.add_argument("--wasm-bindgen", type=Path,
                        help=f"path to the exact pinned wasm-bindgen {WASM_BINDGEN_VERSION} executable")
    parser.add_argument("--no-download", action="store_true",
                        help="fail when the pinned wasm-bindgen executable is not cached")
    args = parser.parse_args(argv)
    try:
        if args.check:
            manifest = validate_distribution(args.out_dir.expanduser().absolute())
            print(f"Static distribution valid: {len(manifest['outputs'])} hashed files")
        else:
            manifest = build(args.out_dir, wasm_bindgen=args.wasm_bindgen,
                             allow_download=not args.no_download)
            print(f"Static distribution built: {len(manifest['outputs'])} hashed files at {args.out_dir}")
        return 0
    except (BuildError, OSError, subprocess.CalledProcessError) as exc:
        print(f"web build failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
