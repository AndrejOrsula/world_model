import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { createClient } from "../site/client.js";
import {
  LatestForecastQueue,
  isCurrentReply,
  validateForecastRequest,
  validateForecastResult,
  validateTeachSteps,
} from "../site/protocol.js";

const request = () => ({ schema: 2, seed: 2, start: [0, 0, 0, 0], horizon: 2, command: [0.5, -0.5], payload: 0.5 });
const fixture = JSON.parse(readFileSync(new URL("./fixtures/protocol-v2.json", import.meta.url), "utf8"));
const result = () => ({
  schema: 2, backend: "flex", trained: true, updates: 4, seed: 2, horizon: 2,
  history: [[0, 0, 0, 0]], initial: [0, 0, 0, 0], model: { family: "dynamics", trained: true, updates: 4 },
  branches: ["coast", "command", "brake"].map((id) => ({
    id, actions: [[0, 0], [0, 0]], predicted: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    truth: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], error: [0, 0], rmse: 0, persistenceRmse: 0,
  })),
});

class FakeWorker {
  listeners = new Map();
  sent = [];
  terminated = false;
  addEventListener(type, callback) { this.listeners.set(type, callback); }
  postMessage(message) { this.sent.push(message); }
  terminate() { this.terminated = true; }
  emit(data) { this.listeners.get("message")?.({ data }); }
  emitReady() { this.emit({ schema: 2, protocolSchema: 2, type: "status", state: "ready", trained: true, updates: 4 }); }
}

function fakeClient(options = {}) {
  const fake = new FakeWorker();
  const client = createClient({ workerFactory: () => fake, ...options });
  fake.emitReady();
  return { client, fake };
}

test("validates finite bounded forecast and teaching inputs", () => {
  assert.equal(validateForecastRequest(request()).horizon, 2);
  for (const mutate of [
    (value) => { value.seed = -1; },
    (value) => { value.seed = 2 ** 32; },
    (value) => { value.start[0] = Number.NaN; },
    (value) => { value.start[0] = 0.61; },
    (value) => { value.start[1] = -0.36; },
    (value) => { value.start[3] = 1.51; },
    (value) => { delete value.start[0]; },
    (value) => { value.horizon = 0; },
    (value) => { value.horizon = 25; },
    (value) => { value.command[1] = Infinity; },
    (value) => { delete value.command[0]; },
    (value) => { value.payload = -0.1; },
    (value) => { value.payload = 2.01; },
    (value) => { value.thrust = [0, 0]; },
    (value) => { value.extra = "unexpected"; },
  ]) {
    const invalid = request();
    mutate(invalid);
    assert.throws(() => validateForecastRequest(invalid));
  }
  for (const [seed, horizon, payload, sign] of [[0, 1, 0, -1], [0xffff_ffff, 24, 2, 1]]) {
    const start = [0.6, 0.35, 1.5, 1.5].map((limit) => sign * limit);
    const valid = { ...request(), seed, horizon, payload, start, command: [-1, 1] };
    assert.equal(validateForecastRequest(valid), valid);
  }
  assert.equal(validateTeachSteps(1), 1);
  assert.equal(validateTeachSteps(200), 200);
  assert.throws(() => validateTeachSteps(0));
  assert.throws(() => validateTeachSteps(201));
});

test("forecast messages require a schema-2 record", () => {
  for (const invalid of [null, Object.assign([], request()), { ...request(), schema: 1 }]) {
    assert.throws(() => validateForecastRequest(invalid), {
      code: "invalid_request", message: "request schema must be 2",
    });
  }
});

test("shared Rust and JavaScript protocol fixture satisfies both contracts", () => {
  assert.equal(validateForecastRequest(fixture.request), fixture.request);
  assert.equal(validateForecastResult(fixture.response, fixture.request), fixture.response);
});

test("forecast results reject malformed or non-finite branch data", () => {
  for (const change of [
    (reply) => { reply.branches[0] = null; },
    (reply) => { reply.branches[1].predicted[0][0] = Number.NaN; },
    (reply) => { delete reply.branches[0].predicted[1][0]; },
    (reply) => { reply.branches[0].rmse = -1; },
    (reply) => { reply.branches[0].persistenceRmse = Infinity; },
  ]) {
    const reply = result();
    change(reply);
    assert.throws(() => validateForecastResult(reply), {
      code: "invalid_response", message: "forecast result contains invalid or non-finite branch data",
    });
  }
});

test("forecast headers validate history, counters and the request they answer", () => {
  const valid = result();
  valid.seed = 0;
  valid.updates = 0;
  valid.model.updates = -1;
  assert.equal(validateForecastResult(valid), valid);

  const headerError = { code: "invalid_response", message: "forecast result has invalid horizon or branches" };
  for (const fields of [
    { history: [] }, { history: Array(1) }, { updates: -1 }, { model: null }, { horizon: 0 },
    { trained: "yes" }, { model: { ...valid.model, updates: 1.5 } },
  ]) {
    assert.throws(() => validateForecastResult({ ...valid, ...fields }), headerError);
  }
  for (const mismatched of [{ ...request(), seed: 3 }, { ...request(), horizon: 3 }]) {
    assert.throws(() => validateForecastResult(result(), mismatched), headerError);
  }
});

test("forecast branch order is free, but each required ID must occur exactly once", () => {
  const valid = result();
  valid.branches.reverse();
  assert.equal(validateForecastResult(valid), valid);

  const invalid = [
    [["coast", "coast", "brake"], "forecast result contains invalid or non-finite branch data"],
    [["other", "command", "brake"], "forecast result omits a required branch"],
    [["coast", "command"], "forecast result has invalid horizon or branches"],
  ];
  for (const [ids, message] of invalid) {
    const reply = result();
    reply.branches = ids.map((id, index) => ({ ...reply.branches[index], id }));
    assert.throws(() => validateForecastResult(reply), { code: "invalid_response", message });
  }
});

test("one-slot forecast queue keeps only latest and can cancel by generation", () => {
  const queue = new LatestForecastQueue();
  const first = { id: 1, generation: 0 };
  const second = { id: 2, generation: 0 };
  const third = { id: 3, generation: 1 };
  assert.equal(queue.enqueue(first), null);
  assert.equal(queue.enqueue(second), first);
  assert.equal(queue.cancel(1), null);
  assert.equal(queue.enqueue(third), second);
  assert.equal(queue.cancel(1), third);
  assert.equal(queue.take(), null);
});

test("reply identity rejects stale generations and unrelated request ids", () => {
  const active = { id: 8, generation: 3 };
  assert.equal(isCurrentReply({ schema: 2, id: 8, generation: 3 }, active), true);
  assert.equal(isCurrentReply({ schema: 2, id: 8, generation: 2 }, active), false);
  assert.equal(isCurrentReply({ schema: 2, id: 9, generation: 3 }, active), false);
});

test("client resolves only matching replies and ignores a late reply after reset", async () => {
  const { client, fake } = fakeClient();
  const forecast = client.forecast(request());
  await Promise.resolve();
  const forecastCall = fake.sent.at(-1);
  fake.emit({ schema: 2, id: forecastCall.id, generation: forecastCall.generation, ok: true, result: result() });
  assert.equal((await forecast).branches.length, 3);

  const stale = client.forecast(request());
  await Promise.resolve();
  const staleCall = fake.sent.at(-1);
  const rejected = assert.rejects(stale, { name: "AbortError" });
  const reset = client.resetModel({ trained: true });
  await Promise.resolve();
  const resetCall = fake.sent.at(-1);
  fake.emit({ schema: 2, id: staleCall.id, generation: staleCall.generation, ok: true, result: result() });
  fake.emit({ schema: 2, id: resetCall.id, generation: resetCall.generation, ok: true, result: { trained: true, updates: 4 } });
  await Promise.all([rejected, reset]);
  client.dispose();
  assert.equal(fake.terminated, true);
});

test("requests waiting on startup retain their generation across reset", async () => {
  const fake = new FakeWorker();
  const client = createClient({ workerFactory: () => fake });
  const forecast = client.forecast(request());
  const reset = client.resetModel({ trained: true });
  const staleRejection = assert.rejects(forecast, { name: "AbortError" });
  fake.emitReady();
  await staleRejection;
  await Promise.resolve();
  const resetCall = fake.sent.at(-1);
  assert.equal(resetCall.type, "reset");
  assert.equal(resetCall.generation, 1);
  fake.emit({ schema: 2, id: resetCall.id, generation: resetCall.generation, ok: true, result: { trained: true, updates: 4 } });
  await reset;
  client.dispose();
});

test("cancel targets active teaching work and completed updates remain reported", async () => {
  const progress = [];
  const { client, fake } = fakeClient({ onProgress: (event) => progress.push(event) });
  const teaching = client.teach({ steps: 3 });
  await Promise.resolve();
  const call = fake.sent.at(-1);
  fake.emit({ schema: 2, type: "progress", id: call.id, generation: call.generation, step: 1, total: 3 });
  assert.deepEqual(progress, [{ step: 1, total: 3 }]);
  assert.equal(client.cancel(), true);
  assert.equal(fake.sent.at(-1).type, "cancel");
  fake.emit({ schema: 2, id: call.id, generation: call.generation, ok: false, canceled: true, error: { code: "canceled", message: "Teaching canceled after 1 updates" } });
  await assert.rejects(teaching, /Teaching canceled after 1 updates/);
  client.dispose();
});

test("worker failure terminates transport and rejects pending work", async () => {
  const { client, fake } = fakeClient();
  const forecast = client.forecast(request());
  await Promise.resolve();
  fake.listeners.get("error")?.({ message: "simulated worker crash" });
  await assert.rejects(forecast, /simulated worker crash/);
  assert.equal(fake.terminated, true);
  await assert.rejects(client.resetModel({ trained: true }), /Worker stopped/);
  client.dispose();
});

test("client rejects a worker whose WASM protocol schema differs", async () => {
  const fake = new FakeWorker();
  const client = createClient({ workerFactory: () => fake });
  const ready = assert.rejects(client.ready, /protocol schemas do not match/);
  fake.emit({ schema: 2, protocolSchema: 1, type: "status", state: "ready", trained: false, updates: 0 });
  await ready;
  assert.equal(fake.terminated, true);
  client.dispose();
});

test("an overlapping teach request is rejected as busy and posts no second update run", async () => {
  const { client, fake } = fakeClient();
  const teachCalls = () => fake.sent.filter((message) => message.type === "teach");
  const first = client.teach({ steps: 2 });
  await assert.rejects(client.teach({ steps: 2 }), { code: "busy" });
  await Promise.resolve();
  assert.equal(teachCalls().length, 1);
  const call = teachCalls()[0];
  await assert.rejects(client.teach({ steps: 1 }), { code: "busy" });
  assert.equal(teachCalls().length, 1);
  fake.emit({ schema: 2, id: call.id, generation: call.generation, ok: true, result: { trained: true, updates: 6 } });
  assert.deepEqual(await first, { trained: true, updates: 6 });

  const second = client.teach({ steps: 1 });
  await Promise.resolve();
  assert.equal(teachCalls().length, 2);
  const next = teachCalls()[1];
  assert.notEqual(next.id, call.id);
  fake.emit({ schema: 2, id: next.id, generation: next.generation, ok: true, result: { trained: true, updates: 7 } });
  assert.deepEqual(await second, { trained: true, updates: 7 });
  client.dispose();
});

test("cancel before a teaching request is posted prevents the update run", async () => {
  const { client, fake } = fakeClient();
  const teaching = client.teach({ steps: 2 });
  assert.equal(client.cancel(), true);
  await assert.rejects(teaching, { name: "AbortError" });
  assert.equal(fake.sent.some((message) => message.type === "teach"), false);
  client.dispose();
});
