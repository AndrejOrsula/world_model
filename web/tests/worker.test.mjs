import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";

const workerSource = readFileSync(new URL("../site/worker.js", import.meta.url), "utf8");
const starterBytesSource = workerSource.match(/async function starterBytes\(\) \{[\s\S]*?\n\}/)?.[0];
assert.ok(starterBytesSource, "worker exposes its starterBytes implementation");
assert.match(workerSource, /await next\.load_starter\(starter\.manifest, starter\.weights, starter\.trainer, starter\.optimizer\)/,
  "worker passes starterBytes output to the WASM loader");

const workerContext = {};
const starterBytes = runInNewContext(`(${starterBytesSource})`, workerContext);
const starterRoot = new URL("../model/startermodel/", import.meta.url);
const files = new Map(["manifest.json", "weights.bin", "trainer.json", "optimizer.bin"].map((name) => [
  name,
  readFileSync(new URL(name, starterRoot)),
]));
const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");

function fixtureFetch(overrides = {}) {
  return async (url) => {
    const name = String(url).slice("./model/".length);
    const bytes = files.get(name);
    const status = overrides[name];
    return {
      ok: status === undefined || status < 400,
      status: status ?? 200,
      json: async () => JSON.parse(bytes.toString("utf8")),
      text: async () => bytes.toString("utf8"),
      arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    };
  };
}

test("starter loader preserves paired manifest bytes and binary artifacts", async () => {
  workerContext.fetch = fixtureFetch();
  const loaded = await starterBytes();
  const manifestBytes = Buffer.from(loaded.manifest, "utf8");
  const expectedManifestHash = JSON.parse(files.get("trainer.json").toString("utf8")).inference_manifest_sha256;

  assert.equal(digest(files.get("manifest.json")), expectedManifestHash);
  assert.equal(digest(manifestBytes), expectedManifestHash);
  assert.equal(loaded.manifest, files.get("manifest.json").toString("utf8"));
  assert.equal(loaded.trainer, files.get("trainer.json").toString("utf8"));
  assert.deepEqual(Buffer.from(loaded.weights), files.get("weights.bin"));
  assert.deepEqual(Buffer.from(loaded.optimizer), files.get("optimizer.bin"));
});

test("starter loader rejects failed HTTP responses", async () => {
  await assert.rejects(
    (workerContext.fetch = fixtureFetch({ "trainer.json": 503 }), starterBytes()),
    /Starter model fetch failed \(503\)/,
  );
});

test("every worker status after the WASM model loads carries its protocol schema", () => {
  const statusSource = workerSource.match(/function status\(state, message, error\) \{[\s\S]*?\n\}/)?.[0];
  assert.ok(statusSource, "worker exposes its status implementation");
  const createLab = workerSource.match(/async function createLab\b[\s\S]*?\n\}/)?.[0];
  assert.ok(createLab, "worker exposes its model initializer");
  const firstReady = createLab.indexOf('status("ready",');
  assert.ok(firstReady >= 0, "worker reports the initialized model as ready");
  assert.match(createLab.slice(0, firstReady), /protocolSchema = wasm\.protocol_schema\(\);/,
    "worker records the WASM protocol schema before its first ready status");
  const posted = [];
  const context = { scope: { postMessage: (message) => posted.push(message) }, SCHEMA: 1, trained: true, updates: 3,
    protocolSchema: undefined };
  const status = runInNewContext(`(${statusSource})`, context);
  status("loading", "Loading the browser model");
  context.protocolSchema = 1;
  status("ready", "Teaching complete");
  status("ready", "Teaching canceled");
  assert.equal("protocolSchema" in posted[0], false);
  assert.deepEqual(posted.slice(1).map((message) => message.protocolSchema), [1, 1]);
});
