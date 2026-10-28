import {
  LIMITS,
  SCHEMA,
  isCurrentReply,
  protocolError,
  validateForecastRequest,
  validateForecastResult,
  validateTeachSteps,
} from "./protocol.js";

function abortError(message) {
  return Object.assign(new Error(message), { name: "AbortError", code: "canceled" });
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

export function createClient({ onStatus = () => {}, onProgress = () => {}, workerFactory } = {}) {
  const createWorker = workerFactory || (() => new Worker(new URL("./worker.js", import.meta.url), { type: "module" }));
  const worker = createWorker();
  const boot = deferred();
  const pending = new Map();
  let generation = 0;
  let nextId = 1;
  let teachId = null;
  let teachRequested = false;
  let teachCancelRequested = false;
  let disposed = false;
  let workerStopped = false;
  let bootSettled = false;
  let lastStatus = { trained: false, updates: 0 };

  function report(status) {
    if (typeof status?.trained === "boolean" && Number.isSafeInteger(status.updates) && status.updates >= 0) {
      lastStatus = { trained: status.trained, updates: status.updates };
    }
    try { onStatus(status); } catch { /* Callbacks cannot break protocol handling. */ }
  }

  function clearPending(reason) {
    for (const entry of pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(reason);
    }
    pending.clear();
    teachId = null;
    teachRequested = false;
    teachCancelRequested = false;
  }

  function failWorker(message, error = protocolError(message, "worker_timeout")) {
    if (disposed) return;
    workerStopped = true;
    worker.terminate();
    clearPending(error);
    if (!bootSettled) {
      bootSettled = true;
      boot.reject(error);
    }
    report({ state: "error", message, ...lastStatus, error: { code: error.code || "worker_error", message } });
  }

  const bootTimer = setTimeout(() => failWorker("Starter model load timed out"), LIMITS.bootTimeoutMs);

  function armTimeout(id, timeout, message) {
    const entry = pending.get(id);
    if (!entry) return;
    clearTimeout(entry.timer);
    entry.timer = setTimeout(() => failWorker(message, protocolError(message, "worker_timeout")), timeout);
  }

  function request(type, payload, timeout, requestGeneration = generation) {
    if (disposed || workerStopped) return Promise.reject(abortError(disposed ? "Client disposed" : "Worker stopped; create a new client to retry"));
    const id = nextId++;
    return new Promise((resolve, reject) => {
      if (type === "teach") teachId = id;
      pending.set(id, { id, generation: requestGeneration, resolve, reject, timer: null, type });
      armTimeout(id, timeout, `${type} timed out; worker stopped`);
      worker.postMessage({ schema: SCHEMA, id, generation: requestGeneration, type, payload });
    });
  }

  worker.addEventListener("message", (event) => {
    const message = event.data;
    if (!message || message.schema !== SCHEMA) return;
    if (message.type === "status") {
      if (message.state === "ready" && message.protocolSchema !== SCHEMA) {
        failWorker("Worker and WASM protocol schemas do not match");
        return;
      }
      report(message);
      if (message.state === "ready" && !bootSettled) {
        clearTimeout(bootTimer);
        bootSettled = true;
        boot.resolve(message);
      } else if (message.state === "error" && !bootSettled) {
        clearTimeout(bootTimer);
        bootSettled = true;
        boot.reject(Object.assign(new Error(message.error?.message || message.message || "Model load failed"), { code: message.error?.code || "load_error" }));
      }
      return;
    }
    if (message.type === "progress") {
      const entry = pending.get(message.id);
      if (!entry || !isCurrentReply(message, entry) || entry.generation !== generation) return;
      armTimeout(message.id, LIMITS.teachIdleTimeoutMs, "Teaching stalled; worker stopped");
      try { onProgress({ step: message.step, total: message.total, ...(message.message ? { message: message.message } : {}) }); } catch { /* Keep worker protocol isolated. */ }
      return;
    }
    const entry = pending.get(message.id);
    if (!entry || !isCurrentReply(message, entry) || entry.generation !== generation) return;
    pending.delete(message.id);
    clearTimeout(entry.timer);
    if (teachId === message.id) teachId = null;
    if (entry.type === "teach") {
      teachRequested = false;
      teachCancelRequested = false;
    }
    if (message.ok !== true) {
      entry.reject(Object.assign(new Error(message.error?.message || "Worker request failed"), { code: message.error?.code || "worker_error", canceled: message.canceled === true }));
      return;
    }
    try {
      entry.resolve(entry.type === "forecast" ? validateForecastResult(message.result) : message.result);
    } catch (error) {
      entry.reject(error);
    }
  });

  worker.addEventListener("error", (event) => failWorker(event.message || "Worker crashed"));
  worker.addEventListener("messageerror", () => failWorker("Worker sent an unreadable message"));

  function forecast(request) {
    try { validateForecastRequest(request); } catch (error) { return Promise.reject(error); }
    return requestCall("forecast", request, LIMITS.forecastTimeoutMs);
  }

  function requestCall(type, payload, timeout) {
    const requestGeneration = generation;
    return boot.promise.then(() => {
      if (requestGeneration !== generation) throw abortError("Request invalidated by model reset");
      return request(type, payload, timeout, requestGeneration);
    });
  }

  function teach({ steps }) {
    try { validateTeachSteps(steps); } catch (error) { return Promise.reject(error); }
    if (teachRequested) return Promise.reject(Object.assign(new Error("A teaching run is already active"), { code: "busy" }));
    const requestGeneration = generation;
    teachRequested = true;
    teachCancelRequested = false;
    return boot.promise.then(() => {
      if (requestGeneration !== generation) throw abortError("Teaching invalidated by model reset");
      if (teachCancelRequested) throw abortError("Teaching canceled before it started");
      return request("teach", { steps }, LIMITS.teachIdleTimeoutMs, requestGeneration);
    }).catch((error) => {
      teachRequested = false;
      teachId = null;
      teachCancelRequested = false;
      throw error;
    });
  }

  function cancel() {
    if (!teachRequested || disposed) return false;
    if (teachId === null) {
      teachCancelRequested = true;
      return true;
    }
    const id = teachId;
    worker.postMessage({ schema: SCHEMA, id: nextId++, generation, type: "cancel", payload: { id } });
    return true;
  }

  function resetModel({ trained = true } = {}) {
    if (disposed) return Promise.reject(abortError("Client disposed"));
    if (workerStopped) return Promise.reject(abortError("Worker stopped; create a new client to retry"));
    generation += 1;
    const requestGeneration = generation;
    clearPending(abortError("Request invalidated by model reset"));
    teachRequested = false;
    return boot.promise.then(() => request("reset", { trained: trained === true }, LIMITS.bootTimeoutMs, requestGeneration));
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    clearTimeout(bootTimer);
    worker.terminate();
    clearPending(abortError("Client disposed"));
    if (!bootSettled) {
      bootSettled = true;
      boot.reject(abortError("Client disposed"));
    }
  }

  return { ready: boot.promise, forecast, teach, cancel, resetModel, dispose };
}
