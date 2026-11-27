# Inference fixture written by Burn 0.22.0

`manifest.json` and `weights.safetensors` are a checkpoint saved by `world_model` built against
Burn 0.22.0. Burn 0.22.1 accepts Burn 0.22.0 inference snapshots because the `recorded_oracles`
test loads these exact files unchanged and reproduces the keyed-noise inference outputs bit for bit
on single-threaded Flex. It pins both file SHA-256 values and golden outputs by floating-point
class. Keep the files and outputs unchanged when updating Burn; together they are the compatibility
evidence for accepting this producer version.

These evidence files are not build output; do not rewrite them. They were written by:

```sh
WORLD_MODEL_WRITE_INFERENCE_FIXTURE=1 cargo +1.99.1 test --locked --no-default-features --features flex,checkpoint --test recorded_oracles -- --ignored --exact inference_fixture::write_inference_fixture --test-threads=1 --nocapture
```

The generator now lives in `tests/recorded_oracles/inference_fixture.rs` and runs as the
`recorded_oracles` test target.

The command must run under the producer this directory names, Burn 0.22.0: the generator writes
into `tests/fixtures/inference/burn-<BURN_VERSION>/`, named after the Burn the build links, so
under another Burn it creates that release's directory instead. Without
`WORLD_MODEL_WRITE_INFERENCE_FIXTURE=1` it writes nothing. It prints each file's size and SHA-256
and the saved model's report. The manifest's `model_revision` is drawn per process, so even a
rerun under Burn 0.22.0 writes a different `manifest.json`, which fails the digest pinned in
`tests/recorded_oracles/inference_fixture.rs`.
