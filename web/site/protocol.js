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

function hasProtocolSchema(value) {
  return typeof value === "object" && !Array.isArray(value) && value?.schema === SCHEMA;
}

function finite(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function finiteVector(value, length) {
  return Array.isArray(value) && value.length === length && Array.from(value).every(finite);
}

// Rows are dense finite vectors. History can have any positive number of rows.
function finiteRows(rows, width, length = null) {
  return Array.isArray(rows) && rows.length > 0 && (length === null || rows.length === length) &&
    Array.from(rows).every((row) => finiteVector(row, width));
}

function integerInRange(value, min, max) {
  return Number.isInteger(value) && value >= min && value <= max;
}

function finiteInRange(value, min, max) {
  return finite(value) && value >= min && value <= max;
}

function validGantryStart(start) {
  return Array.isArray(start) && start.length === 4 && Array.from(start).every((entry, index) =>
    finite(entry) && Math.abs(entry) <= (index < 2 ? GANTRY.travel[index] : GANTRY.velocityLimit));
}

function vector(value, length, label, min, max) {
  if (!Array.isArray(value) || value.length !== length ||
      Array.from(value).some((entry) => !finiteInRange(entry, min, max))) {
    throw protocolError(`${label} must contain ${length} finite values in [${min}, ${max}]`);
  }
}

export function validateForecastRequest(request) {
  if (!hasProtocolSchema(request)) {
    throw protocolError(`request schema must be ${SCHEMA}`);
  }
  const fields = new Set(["schema", "seed", "start", "horizon", "command", "payload"]);
  if (Object.keys(request).some((field) => !fields.has(field))) {
    throw protocolError("request contains unknown fields");
  }
  if (!integerInRange(request.seed, 0, 0xffff_ffff)) {
    throw protocolError("seed must be an unsigned 32-bit integer");
  }
  if (!validGantryStart(request.start)) {
    throw protocolError("start must place x within ±0.6 m, y within ±0.35 m and velocities within ±1.5 m/s");
  }
  if (!integerInRange(request.horizon, 1, LIMITS.maxHorizon)) {
    throw protocolError(`horizon must be an integer in [1, ${LIMITS.maxHorizon}]`);
  }
  vector(request.command, 2, "command", -1, 1);
  if (!finiteInRange(request.payload, ...GANTRY.payload)) {
    throw protocolError("payload must be finite and in [0, 2] kg");
  }
  if (new TextEncoder().encode(JSON.stringify(request)).byteLength > LIMITS.maxRequestBytes) {
    throw protocolError(`request must be at most ${LIMITS.maxRequestBytes} bytes`);
  }
  return request;
}

export function validateTeachSteps(steps) {
  if (!integerInRange(steps, 1, LIMITS.maxTeachSteps)) {
    throw protocolError(`steps must be an integer in [1, ${LIMITS.maxTeachSteps}]`);
  }
  return steps;
}

function hasTrainingStatus(value) {
  return typeof value.trained === "boolean" && Number.isInteger(value.updates);
}

function validForecastMetadata(result) {
  return typeof result.backend === "string" && integerInRange(result.seed, 0, 0xffff_ffff) &&
    hasTrainingStatus(result) && result.updates >= 0 &&
    result.model?.family === "dynamics" && hasTrainingStatus(result.model);
}

function validForecastHeader(result, request) {
  const { horizon, branches } = result;
  return integerInRange(horizon, 1, LIMITS.maxHorizon) &&
    (!request || (horizon === request.horizon && result.seed === request.seed)) &&
    validForecastMetadata(result) && finiteRows(result.history, 4) && finiteVector(result.initial, 4) &&
    Array.isArray(branches) && branches.length === BRANCH_IDS.length;
}

function validBranchData(branch, horizon) {
  return finiteRows(branch.actions, 2, horizon) && finiteRows(branch.predicted, 4, horizon + 1) &&
    finiteRows(branch.truth, 4, horizon + 1) && finiteVector(branch.error, horizon) &&
    [branch.rmse, branch.persistenceRmse].every((value) => finite(value) && value >= 0);
}

export function validateForecastResult(result, request) {
  if (!hasProtocolSchema(result)) {
    throw protocolError(`forecast result schema must be ${SCHEMA}`, "invalid_response");
  }
  const { branches, horizon } = result;
  if (!validForecastHeader(result, request)) {
    throw protocolError("forecast result has invalid horizon or branches", "invalid_response");
  }
  const branchIds = new Set();
  for (const branch of branches) {
    if (typeof branch?.id !== "string" || branchIds.has(branch.id) || !validBranchData(branch, horizon)) {
      throw protocolError("forecast result contains invalid or non-finite branch data", "invalid_response");
    }
    branchIds.add(branch.id);
  }
  if (!BRANCH_IDS.every((id) => branchIds.has(id))) {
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
