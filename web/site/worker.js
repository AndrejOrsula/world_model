import {
  LatestForecastQueue,
  SCHEMA,
  validateForecastRequest,
  validateTeachSteps,
} from "./protocol.js";

const scope = self;
const forecasts = new LatestForecastQueue();
let lab = null;
let trained = false;
let updates = 0;
let current = null;
let activeTeach = false;
let queuedTeach = null;
let resetQueued = false;
let serial = Promise.resolve();
// The loaded WASM model's protocol schema; every status after it is known carries it.
let protocolSchema;

function reply(message, payload = {}) {
  scope.postMessage({ schema: SCHEMA, id: message.id, generation: message.generation, ...payload });
}

function errorReply(message, error) {
  reply(message, { ok: false, error: { code: error?.code || "worker_error", message: String(error?.message || error) } });
}

function status(state, message, error) {
  scope.postMessage({ schema: SCHEMA, type: "status", state, message, trained, updates,
    ...(protocolSchema === undefined ? {} : { protocolSchema }), ...(error ? { error } : {}) });
}

function parseJSON(value) {
  return typeof value === "string" ? JSON.parse(value) : value;
}

function assertDescription(value) {
  if (!value || value.backend !== "flex" || typeof value.trained !== "boolean" ||
      !Number.isSafeInteger(value.updates) || value.updates < 0 || value.model?.family !== "dynamics") {
    throw new Error("WASM model returned an invalid description");
  }
  return value;
}

async function starterBytes() {
  const paths = ["manifest.json", "weights.bin", "trainer.json", "optimizer.bin"];
  const responses = await Promise.all(paths.map((name) => fetch(`./model/${name}`)));
  for (const response of responses) {
    if (!response.ok) throw new Error(`Starter model fetch failed (${response.status})`);
  }
  const [manifest, weights, trainer, optimizer] = await Promise.all([
    responses[0].text(), responses[1].arrayBuffer().then((buffer) => new Uint8Array(buffer)),
    responses[2].text(), responses[3].arrayBuffer().then((buffer) => new Uint8Array(buffer)),
  ]);
  return { manifest, weights, trainer, optimizer };
}

async function createLab(loadStarter = true) {
  status("loading", "Loading the browser model");
  const wasm = await import("./pkg/world_model_web.js");
  if (typeof wasm.default === "function") {
    await wasm.default(new URL("./pkg/world_model_web_bg.wasm", import.meta.url));
  }
  if (typeof wasm.protocol_schema !== "function" || wasm.protocol_schema() !== SCHEMA) {
    throw new Error("WASM model protocol schema does not match the browser worker");
  }
  protocolSchema = wasm.protocol_schema();
  if (typeof wasm.Lab !== "function") throw new Error("WASM module does not export Lab");
  const next = new wasm.Lab(1);
  if (loadStarter) {
    const starter = await starterBytes();
    await next.load_starter(starter.manifest, starter.weights, starter.trainer, starter.optimizer);
  }
  const description = assertDescription(parseJSON(await next.describe()));
  lab = next;
  trained = Boolean(description.trained);
  updates = Number.isInteger(description.updates) ? description.updates : 0;
  status("ready", "Starter model ready");
}

function sendCanceled(message, reason = "canceled") {
  reply(message, { ok: false, canceled: true, error: { code: "canceled", message: reason } });
}

function schedule() {
  serial = serial.then(async () => {
    if (current || !lab) return;
    const item = forecasts.take();
    if (!item) return;
    current = item;
    try {
      if (item.cancelled) return sendCanceled(item, "Forecast canceled");
      const result = parseJSON(await lab.forecast(JSON.stringify(item.payload)));
      if (!item.cancelled) reply(item, { ok: true, result });
      else sendCanceled(item, "Forecast canceled");
    } catch (error) {
      errorReply(item, error);
    } finally {
      current = null;
      schedule();
    }
  }).catch((error) => status("error", "Worker queue failed", { code: "worker_error", message: String(error) }));
}

// Preserve a single operation lane while allowing incoming messages during training yields.
function queueForecast(message) {
  if (activeTeach || queuedTeach || resetQueued || current?.type === "reset") {
    errorReply(message, Object.assign(new Error("Forecast unavailable while model work is active"), { code: "busy" }));
    return;
  }
  const replaced = forecasts.enqueue({ ...message, payload: message.payload, cancelled: false });
  if (replaced) sendCanceled(replaced, "Superseded by a newer forecast");
  schedule();
}

async function runTrain(message, steps) {
  const task = queuedTeach || { ...message, cancelled: false };
  queuedTeach = null;
  current = task;
  const completed = [];
  status("training", "Teaching the model");
  try {
    for (let step = 0; step < steps; step += 1) {
      if (task.cancelled) break;
      const update = parseJSON(await lab.train_step());
      if (update?.ok === false || update?.error) throw new Error(update.error?.message || update.error || "Training update failed");
      if (!update || update.trained !== true || !Number.isSafeInteger(update.updates) || update.updates !== updates + 1) {
        throw new Error("WASM training returned invalid update progress");
      }
      updates = update.updates;
      trained = true;
      if (!Number.isFinite(update.reconstructionLoss) || !Number.isFinite(update.klLoss)) {
        throw new Error("WASM training returned non-finite loss after an update");
      }
      completed.push(update);
      scope.postMessage({ schema: SCHEMA, type: "progress", id: task.id, generation: task.generation, step: completed.length, total: steps });
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    if (task.cancelled) sendCanceled(task, `Teaching canceled after ${completed.length} updates`);
    else reply(task, { ok: true, result: { updates, completed } });
    status("ready", task.cancelled ? "Teaching canceled" : "Teaching complete");
  } catch (error) {
    errorReply(task, error);
    status("error", "Teaching failed", { code: error?.code || "training_error", message: String(error?.message || error) });
  } finally {
    current = null;
    activeTeach = false;
    schedule();
  }
}

function queueTeach(message) {
  if (resetQueued || current?.type === "reset") {
    errorReply(message, Object.assign(new Error("Teaching unavailable during model reset"), { code: "busy" }));
    return;
  }
  if (activeTeach) {
    errorReply(message, Object.assign(new Error("A teaching run is already active"), { code: "busy" }));
    return;
  }
  let steps;
  try { steps = validateTeachSteps(message.payload?.steps); }
  catch (error) { errorReply(message, error); return; }
  activeTeach = true;
  queuedTeach = { ...message, cancelled: false };
  serial = serial.then(() => runTrain(message, steps)).catch((error) => {
    activeTeach = false;
    errorReply(message, error);
  });
}

async function runReset(message) {
  const queued = forecasts.cancel(message.generation - 1);
  if (queued) sendCanceled(queued, "Model reset");
  current = { ...message, cancelled: false };
  try {
    const wasTrained = message.payload?.trained === true;
    await createLab(wasTrained);
    reply(message, { ok: true, result: { trained, updates } });
  } catch (error) {
    errorReply(message, error);
    status("error", "Model reset failed", { code: error?.code || "load_error", message: String(error?.message || error) });
  } finally {
    current = null;
    resetQueued = false;
    schedule();
  }
}

function queueReset(message) {
  if (resetQueued) {
    errorReply(message, Object.assign(new Error("A model reset is already active"), { code: "busy" }));
    return;
  }
  resetQueued = true;
  if (current) current.cancelled = true;
  if (queuedTeach) queuedTeach.cancelled = true;
  for (const generation of [message.generation - 1, message.generation]) {
    const queued = forecasts.cancel(generation);
    if (queued) sendCanceled(queued, "Model reset");
  }
  serial = serial.then(() => runReset(message)).catch((error) => errorReply(message, error));
}

function onMessage(event) {
  const message = event.data;
  if (!message || message.schema !== SCHEMA || !Number.isSafeInteger(message.id) ||
      !Number.isSafeInteger(message.generation) || message.generation < 0 || typeof message.type !== "string") return;
  if (message.type === "cancel") {
    if (current?.id === message.payload?.id && current.generation === message.generation) current.cancelled = true;
    if (queuedTeach?.id === message.payload?.id && queuedTeach.generation === message.generation) queuedTeach.cancelled = true;
    return;
  }
  if (message.type === "forecast") {
    try { validateForecastRequest(message.payload); }
    catch (error) { errorReply(message, error); return; }
    queueForecast(message);
  } else if (message.type === "teach") {
    queueTeach(message);
  } else if (message.type === "reset") {
    queueReset(message);
  } else {
    errorReply(message, Object.assign(new Error("Unknown worker request type"), { code: "invalid_request" }));
  }
}

scope.addEventListener("message", onMessage);
void createLab().catch((error) => status("error", "Could not load the starter model", { code: "load_error", message: String(error?.message || error) }));
