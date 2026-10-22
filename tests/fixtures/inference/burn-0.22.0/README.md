# Inference fixture written by Burn 0.22.0

`manifest.json` and `weights.safetensors` are the checkpoint parts returned by
`Model::save_checkpoint` for a small keyed-initialized dynamics model built with Burn 0.22.0.
The recorded regression test loads these files unchanged and reproduces the outputs
bit for bit on single-threaded Flex. This is the compatibility evidence for accepting
Burn 0.22.0 inference checkpoints in later Burn versions.

The test pins both files' SHA-256 and compares outputs with goldens keyed by
floating-point class. Treat the files as immutable reference data. The manifest's
`model_revision` is drawn per process, so regenerating it changes the manifest and
fails the pinned digest.
