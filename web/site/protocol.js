export const SCHEMA = 2;

// XY gantry plant bounds; they mirror web/model/src/simulator.rs.
export const GANTRY = Object.freeze({
  travel: Object.freeze([0.6, 0.35]),
  velocityLimit: 1.5,
  payload: Object.freeze([0, 2]),
});

export const LIMITS = Object.freeze({
  maxHorizon: 24,
  maxTeachSteps: 200,
  maxRequestBytes: 16 * 1024,
  forecastTimeoutMs: 20_000,
  bootTimeoutMs: 60_000,
  teachIdleTimeoutMs: 30_000,
});

export const BRANCH_IDS = Object.freeze(["coast", "command", "brake"]);

export function protocolError(message, code = "invalid_request") {
  const error = new Error(message);
  error.code = code;
  return error;
}

function finite(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function finiteVector(value, length) {
  return Array.isArray(value) && value.length === length && Array.from(value).every(finite);
}

function vector(value, length, label, min, max) {
  if (!Array.isArray(value) || value.length !== length ||
      Array.from(value).some((entry) => !finite(entry) || entry < min || entry > max)) {
    throw protocolError(`${label} must contain ${length} finite values in [${min}, ${max}]`);
  }
}

export function validateForecastRequest(request) {
  if (!request || typeof request !== "object" || Array.isArray(request) || request.schema !== SCHEMA) {
    throw protocolError(`request schema must be ${SCHEMA}`);
  }
  const fields = new Set(["schema", "seed", "start", "horizon", "command", "payload"]);
  if (Object.keys(request).some((field) => !fields.has(field))) {
    throw protocolError("request contains unknown fields");
  }
  if (!Number.isInteger(request.seed) || request.seed < 0 || request.seed > 0xffff_ffff) {
    throw protocolError("seed must be an unsigned 32-bit integer");
  }
  if (!Array.isArray(request.start) || request.start.length !== 4 ||
      Array.from(request.start).some((entry, index) => !finite(entry) ||
        Math.abs(entry) > (index < 2 ? GANTRY.travel[index] : GANTRY.velocityLimit))) {
    throw protocolError("start must place x within ±0.6 m, y within ±0.35 m and velocities within ±1.5 m/s");
  }
  if (!Number.isInteger(request.horizon) || request.horizon < 1 || request.horizon > LIMITS.maxHorizon) {
    throw protocolError(`horizon must be an integer in [1, ${LIMITS.maxHorizon}]`);
  }
  vector(request.command, 2, "command", -1, 1);
  if (!finite(request.payload) || request.payload < GANTRY.payload[0] || request.payload > GANTRY.payload[1]) {
    throw protocolError("payload must be finite and in [0, 2] kg");
  }
  if (new TextEncoder().encode(JSON.stringify(request)).byteLength > LIMITS.maxRequestBytes) {
    throw protocolError(`request must be at most ${LIMITS.maxRequestBytes} bytes`);
  }
  return request;
}

export function validateTeachSteps(steps) {
  if (!Number.isInteger(steps) || steps < 1 || steps > LIMITS.maxTeachSteps) {
    throw protocolError(`steps must be an integer in [1, ${LIMITS.maxTeachSteps}]`);
  }
  return steps;
}

export function validateForecastResult(result, request) {
  if (!result || typeof result !== "object" || Array.isArray(result) || result.schema !== SCHEMA) {
    throw protocolError(`forecast result schema must be ${SCHEMA}`, "invalid_response");
  }
  const { branches, horizon } = result;
  if (!Number.isInteger(horizon) || horizon < 1 || horizon > LIMITS.maxHorizon ||
      (request && (horizon !== request.horizon || result.seed !== request.seed)) ||
      typeof result.backend !== "string" || !Number.isInteger(result.seed) ||
      typeof result.trained !== "boolean" || !Number.isInteger(result.updates) ||
      result.seed < 0 || result.seed > 0xffff_ffff || result.updates < 0 ||
      !Array.isArray(result.history) || result.history.length < 1 ||
      !Array.from(result.history).every((row) => finiteVector(row, 4)) ||
      !finiteVector(result.initial, 4) || !result.model || result.model.family !== "dynamics" ||
      typeof result.model.trained !== "boolean" || !Number.isInteger(result.model.updates) ||
      !Array.isArray(branches) || branches.length !== 3) {
    throw protocolError("forecast result has invalid horizon or branches", "invalid_response");
  }
  const branchIds = new Set();
  for (const branch of branches) {
    if (!branch || typeof branch.id !== "string" || !Array.isArray(branch.actions) ||
        branchIds.has(branch.id) ||
        branch.actions.length !== horizon || !Array.from(branch.actions).every((action) => finiteVector(action, 2)) ||
        !Array.isArray(branch.predicted) || !Array.isArray(branch.truth) ||
        !Array.isArray(branch.error) || branch.predicted.length !== horizon + 1 ||
        branch.truth.length !== horizon + 1 || branch.error.length !== horizon ||
        ![branch.rmse, branch.persistenceRmse].every((value) => finite(value) && value >= 0) ||
        !Array.from(branch.predicted).every((row) => finiteVector(row, 4)) ||
        !Array.from(branch.truth).every((row) => finiteVector(row, 4)) ||
        !Array.from(branch.error).every(finite)) {
      throw protocolError("forecast result contains invalid or non-finite branch data", "invalid_response");
    }
    branchIds.add(branch.id);
  }
  if (!branches.every((branch) => BRANCH_IDS.includes(branch.id)) ||
      !BRANCH_IDS.every((id) => branchIds.has(id))) {
    throw protocolError("forecast result omits a required branch", "invalid_response");
  }
  return result;
}

export function isCurrentReply(reply, request) {
  return reply?.schema === SCHEMA && reply?.id === request.id && reply?.generation === request.generation;
}

// Single pending slot used by the worker; active work is never interrupted by a forecast.
export class LatestForecastQueue {
  #pending = null;

  enqueue(item) {
    const replaced = this.#pending;
    this.#pending = item;
    return replaced;
  }

  take() {
    const item = this.#pending;
    this.#pending = null;
    return item;
  }

  cancel(generation) {
    if (this.#pending?.generation !== generation) return null;
    const item = this.#pending;
    this.#pending = null;
    return item;
  }
}
