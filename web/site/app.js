import { drawArena, drawErrorChart } from "./render.js";
import { GANTRY, SCHEMA, validateForecastResult } from "./protocol.js";

const MAX_SEED = 0xffff_ffff;
const MIN_HORIZON = 1;
const MAX_HORIZON = 24;
const MAX_SHARE_LENGTH = 4096;
const BRANCH_LABELS = { coast: "Motors off", command: "Motor command", brake: "Brake" };
const CONTROL_PERIOD_S = 0.05;
const SEEDED_SPEED = 0.6;
const [TRAVEL_X, TRAVEL_Y] = GANTRY.travel;
const PRESETS = {
  pick: { seed: 17, x: -0.42, y: -0.2, vx: 0, vy: 0, tx: 0.8, ty: 0.6, magnitude: 0.7, horizon: 16, payload: 0.4 },
  heavy: { seed: 284, x: 0.3, y: 0.18, vx: -0.5, vy: 0.2, tx: -0.6, ty: -0.8, magnitude: 0.9, horizon: 20, payload: 1.8 },
  "end-stop": { seed: 9021, x: 0.38, y: 0.22, vx: 0.7, vy: 0.4, tx: 0.9, ty: 0.44, magnitude: 0.8, horizon: 18, payload: 1.0 },
};
const byId = (id) => document.getElementById(id);
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const asNumber = (input, fallback) => Number.isFinite(Number(input.value)) ? Number(input.value) : fallback;
const format = (value, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : "—";
const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;

const el = {
  canvas: byId("arena"), arenaEmpty: byId("arena-empty"), arenaTick: byId("arena-tick"),
  arenaDescription: byId("arena-description"),
  chart: byId("error-chart"), status: byId("model-status"), statusCopy: byId("status-copy"), retry: byId("retry-button"),
  run: byId("run-forecast"), share: byId("share-button"), export: byId("export-button"), runHint: byId("run-hint"),
  timeline: byId("timeline-scrubber"), timelineCount: byId("timeline-count"), play: byId("play-toggle"), stepBack: byId("step-back"), stepForward: byId("step-forward"),
  seed: byId("seed-input"), x: byId("position-x"), y: byId("position-y"), vx: byId("velocity-x"), vy: byId("velocity-y"),
  commandX: 0.86, commandY: 0.51, magnitude: byId("command-magnitude"), pad: byId("command-pad"), padVector: byId("pad-vector"),
  commandDirectionValue: byId("command-direction-value"),
  horizon: byId("horizon"), payload: byId("payload"),
  backend: byId("backend-value"), updates: byId("updates-value"), rmse: byId("rmse-value"), persistence: byId("persistence-value"),
  trained: byId("trained-badge"), metricFootnote: byId("metric-footnote"), errorSummary: byId("error-summary"),
  teach: byId("teach-button"), teachSteps: byId("teach-steps"), cancel: byId("cancel-train"), progress: byId("training-progress"), progressFill: byId("progress-fill"), progressCopy: byId("progress-copy"),
  restore: byId("restore-starter"), resetUntrained: byId("reset-untrained"), trainNote: byId("train-note"), commandAnnouncement: byId("command-announcement"),
};

let client = null;
let forecastResult = null;
let lastRequest = null;
let currentStep = 0;
let generation = 0;
let scenarioRevision = 0;
let requestTimer = null;
let playback = null;
let busy = false;
let lastStatus = null;
let cancelCompletion = null;
let cancelStatusWaiter = null;
let padPointer = null;

function scenario() {
  const seedValue = clamp(Math.trunc(asNumber(el.seed, 17)), 0, MAX_SEED);
  el.seed.value = String(seedValue);
  const magnitude = clamp(asNumber(el.magnitude, 0.7), 0, 1);
  const horizon = clamp(Math.trunc(asNumber(el.horizon, 16)), MIN_HORIZON, MAX_HORIZON);
  const payload = clamp(asNumber(el.payload, 0.4), GANTRY.payload[0], GANTRY.payload[1]);
  const tx = el.commandX * magnitude;
  const ty = el.commandY * magnitude;
  return {
    schema: SCHEMA,
    seed: seedValue,
    start: [clamp(asNumber(el.x, -0.42), -TRAVEL_X, TRAVEL_X), clamp(asNumber(el.y, -0.2), -TRAVEL_Y, TRAVEL_Y),
      clamp(asNumber(el.vx, 0), -GANTRY.velocityLimit, GANTRY.velocityLimit), clamp(asNumber(el.vy, 0), -GANTRY.velocityLimit, GANTRY.velocityLimit)],
    horizon,
    command: [tx, ty],
    payload,
  };
}

function initialStateFromSeed(seed) {
  let state = (seed >>> 0) || 0x6d2b79f5;
  const random = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
  const signed = (limit) => Number(((random() * 2 - 1) * limit).toFixed(2));
  return { x: signed(0.8 * TRAVEL_X), y: signed(0.8 * TRAVEL_Y), vx: signed(SEEDED_SPEED), vy: signed(SEEDED_SPEED) };
}

function applySeededState(seed) {
  const start = initialStateFromSeed(seed);
  el.x.value = String(start.x); el.y.value = String(start.y);
  el.vx.value = String(start.vx); el.vy.value = String(start.vy);
  updateValues();
}

function setStatus(state, message) {
  el.status.dataset.state = state;
  el.statusCopy.textContent = message;
  el.retry.hidden = state !== "error";
}

function statusFromWorker(status) {
  if (!status || typeof status !== "object") return;
  lastStatus = status;
  if (status.state === "loading") setStatus("loading", status.message || "Loading the world model…");
  else if (status.state === "ready") setStatus("ready", status.message || "World model ready. Try a different motor command.");
  else if (status.state === "training") setStatus("training", status.message || "Updating the model…");
  else if (status.state === "error") setStatus("error", status.message || "The world model is unavailable right now. Try again.");
  if (["ready", "training"].includes(status.state) && typeof status.trained === "boolean") {
    setModelStatus(status.trained, Number.isSafeInteger(status.updates) ? status.updates : null);
  }
}

function setModelStatus(trained, updates) {
  el.trained.textContent = trained ? "Trained model" : "Untrained";
  el.trained.dataset.trained = String(trained);
  if (Number.isSafeInteger(updates) && updates >= 0) el.updates.textContent = updates.toLocaleString();
  el.trainNote.textContent = trained
    ? "This model has been trained. Updates shown come from the worker."
    : "This model has fresh, untrained weights. Forecasts are not evidence of learned quality.";
}

function setReady(enabled) {
  el.run.disabled = !enabled || busy;
  el.teach.disabled = !enabled || busy;
  el.restore.disabled = !enabled || busy;
  el.resetUntrained.disabled = !enabled || busy;
  el.share.disabled = !enabled || !forecastResult;
  el.export.disabled = !enabled || !forecastResult;
}

function render() {
  const theme = window.demoTheme?.() || document.documentElement.dataset.theme || "dark";
  const hasData = drawArena(el.canvas, forecastResult, currentStep, theme, { payload: lastRequest?.payload ?? asNumber(el.payload, 0.4) });
  if (forecastResult && hasData) {
    el.arenaEmpty.hidden = true;
    el.timeline.max = String(forecastResult.horizon);
    el.timeline.value = String(currentStep);
    el.timeline.disabled = false;
    el.play.disabled = false;
    el.stepBack.disabled = currentStep <= 0;
    el.stepForward.disabled = currentStep >= forecastResult.horizon;
    el.timelineCount.textContent = `${String(currentStep).padStart(2, "0")} / ${String(forecastResult.horizon).padStart(2, "0")}`;
    el.arenaTick.textContent = `T+${(currentStep * CONTROL_PERIOD_S).toFixed(2)} s`;
    el.play.setAttribute("aria-label", playback ? "Pause timeline" : "Play timeline");
    el.play.firstElementChild.textContent = playback ? "Ⅱ" : "▶";
    el.runHint.textContent = `Showing ${forecastResult.backend} forecast · seed ${forecastResult.seed}.`;
    el.arenaDescription.textContent = `Step ${currentStep} of ${forecastResult.horizon}, ${format(currentStep * CONTROL_PERIOD_S)} seconds. Shared measured tool position ${format(forecastResult.initial[0])} m, ${format(forecastResult.initial[1])} m. ${forecastResult.branches.map((branch) => {
      const predicted = branch.predicted[Math.min(currentStep, branch.predicted.length - 1)];
      const truth = branch.truth[Math.min(currentStep, branch.truth.length - 1)];
      return `${BRANCH_LABELS[branch.id]}: dynamics model predicts ${format(predicted[0])} m, ${format(predicted[1])} m; simulated robot reaches ${format(truth[0])} m, ${format(truth[1])} m.`;
    }).join(" ")}`;
  } else {
    el.timeline.disabled = true;
    el.play.disabled = true;
    el.stepBack.disabled = true;
    el.stepForward.disabled = true;
    el.timelineCount.textContent = "—";
    el.arenaTick.textContent = "T+0.00 s";
    el.errorSummary.textContent = "Awaiting forecast";
    el.backend.textContent = "—";
    el.rmse.textContent = "—";
    el.persistence.textContent = "—";
    if (lastStatus && ["ready", "training"].includes(lastStatus.state) && typeof lastStatus.trained === "boolean") setModelStatus(lastStatus.trained, lastStatus.updates);
    else { el.updates.textContent = "—"; el.trained.textContent = "Loading"; }
    el.metricFootnote.textContent = "Metrics appear only after a real model response.";
    el.runHint.textContent = "Run a forecast to compare the model with the simulated robot.";
  }
  const errors = drawErrorChart(el.chart, forecastResult);
  const chartDescription = el.chart.querySelector("#chart-description");
  if (forecastResult) {
    const model = forecastResult.branches.reduce((sum, branch) => sum + branch.rmse, 0) / forecastResult.branches.length;
    const baseline = forecastResult.branches.reduce((sum, branch) => sum + branch.persistenceRmse, 0) / forecastResult.branches.length;
    el.backend.textContent = forecastResult.backend;
    el.updates.textContent = forecastResult.updates.toLocaleString();
    el.rmse.textContent = format(model, 3);
    el.persistence.textContent = format(baseline, 3);
    el.errorSummary.textContent = errors ? `Mean state error · ${forecastResult.horizon} steps` : "No error data";
    chartDescription.textContent = errors
      ? `Mean Euclidean error across x, y, vx and vy for three branches over ${forecastResult.horizon} future steps. At step ${forecastResult.horizon}, the dynamics model mean is ${format(errors.model.at(-1), 3)} and the state-hold persistence mean is ${format(errors.persistence.at(-1), 3)}.`
      : "The worker response did not include usable state-error data.";
    el.metricFootnote.textContent = forecastResult.trained
      ? "RMSE values average the three worker-reported branch results over this horizon."
      : "Forecast uses fresh weights. The worker-reported errors describe this run only.";
    setModelStatus(forecastResult.trained, forecastResult.updates);
    setReady(Boolean(client) && el.status.dataset.state !== "error");
  } else {
    chartDescription.textContent = "Run a forecast to compare dynamics model state-vector error with a baseline that holds the observed starting state fixed.";
  }
}

function applyStatus(status) {
  statusFromWorker(status);
  if (status?.state === "ready" && cancelStatusWaiter) {
    const resolve = cancelStatusWaiter;
    cancelStatusWaiter = null;
    resolve(status);
  }
  if (status?.state === "ready") setReady(true);
  if (status?.state === "error") setReady(false);
}

async function connect() {
  const myGeneration = ++generation;
  busy = false;
  el.cancel.hidden = true;
  el.cancel.disabled = false;
  el.cancel.textContent = "Cancel";
  cancelCompletion = null;
  cancelStatusWaiter = null;
  clearTrainingProgress();
  if (client) client.dispose();
  client = null;
  lastStatus = null;
  forecastResult = null;
  currentStep = 0;
  stopPlayback();
  render();
  setReady(false);
  el.arenaEmpty.hidden = false;
  el.arenaEmpty.lastElementChild.textContent = "Preparing the arena…";
  setStatus("loading", "Loading the world model…");
  try {
    const { createClient } = await import("./client.js");
    if (myGeneration !== generation) return;
    const nextClient = createClient({ onStatus: applyStatus, onProgress: showProgress });
    client = nextClient;
    await nextClient.ready;
    if (myGeneration !== generation) { nextClient.dispose(); return; }
    if (lastStatus?.state !== "error") setStatus("ready", "World model ready. Try a different push.");
    setReady(true);
    el.arenaEmpty.hidden = true;
    await requestForecast();
  } catch (error) {
    if (myGeneration !== generation) return;
    console.error("world_model worker initialization failed", error);
    setStatus("error", "The world model is unavailable right now. Check the model files, then try again.");
    el.arenaEmpty.lastElementChild.textContent = "Model unavailable. Use Try again to reload.";
    el.arenaEmpty.hidden = false;
    setReady(false);
  }
}

async function requestForecast() {
  if (!client || busy) return;
  clearTimeout(requestTimer);
  const request = scenario();
  const myGeneration = generation;
  const myRevision = scenarioRevision;
  busy = true;
  setReady(false);
  el.run.querySelector("span:first-child").textContent = "Calculating…";
  el.arenaEmpty.hidden = false;
  el.arenaEmpty.lastElementChild.textContent = "Calculating the new scenario…";
  setStatus("loading", "Comparing three futures…");
  if (forecastResult) el.runHint.textContent = "Updating scenario; readout still shows the last completed forecast.";
  try {
    const result = await client.forecast(request);
    if (myGeneration !== generation) return;
    if (myRevision !== scenarioRevision) return;
    forecastResult = validateForecastResult(result, request);
    lastRequest = request;
    currentStep = 0;
    el.arenaEmpty.hidden = true;
    setStatus("ready", forecastResult.trained ? "Trained world model ready. Futures share the same observed state." : "Untrained model loaded. Results shown are real, but not evidence of learned forecasts.");
    render();
  } catch (error) {
    if (myGeneration !== generation) return;
    if (myRevision !== scenarioRevision) return;
    console.error("world_model forecast failed", error);
    forecastResult = null;
    render();
    el.arenaEmpty.hidden = false;
    el.arenaEmpty.lastElementChild.textContent = "Forecast failed. Adjust the scenario or try again.";
    setStatus("error", "The forecast failed. Check the worker status, then try again.");
    el.errorSummary.textContent = "Forecast unavailable";
    setReady(false);
  } finally {
    if (myGeneration === generation) {
      busy = false;
      el.run.querySelector("span:first-child").textContent = "Fork futures";
      setReady(Boolean(client) && el.status.dataset.state !== "error");
      if (myRevision !== scenarioRevision && el.status.dataset.state !== "error") requestTimer = setTimeout(requestForecast, 0);
    }
  }
}

function showProgress(progress) {
  if (!progress || typeof progress !== "object") return;
  const step = Number.isFinite(progress.step) ? progress.step : 0;
  const total = Number.isFinite(progress.total) ? progress.total : 0;
  const fraction = total > 0 ? clamp(step / total, 0, 1) : 0;
  el.progress.hidden = false;
  el.progressFill.value = Math.round(fraction * 100);
  el.progressCopy.textContent = progress.message || (total ? `Update ${Math.min(step, total)} of ${total}` : "Updating model…");
}

function clearTrainingProgress() {
  el.progress.hidden = true;
  el.progressFill.value = 0;
  el.progressCopy.textContent = "Ready when you are";
}

function scheduleForecast() {
  scenarioRevision += 1;
  clearTimeout(requestTimer);
  if (client && forecastResult) {
    el.share.disabled = true;
    el.export.disabled = true;
    el.runHint.textContent = "Scenario changed; the readout shows the last completed forecast until the new one arrives.";
  }
  if (!client || busy || el.status.dataset.state === "error") return;
  requestTimer = setTimeout(() => requestForecast(), 170);
}

function updateValues() {
  byId("position-x-value").value = format(asNumber(el.x, 0), 2);
  byId("position-y-value").value = format(asNumber(el.y, 0), 2);
  byId("velocity-x-value").value = format(asNumber(el.vx, 0), 2);
  byId("velocity-y-value").value = format(asNumber(el.vy, 0), 2);
  const horizon = Math.trunc(asNumber(el.horizon, 16));
  byId("horizon-value").value = String(horizon);
  byId("horizon-seconds").value = (horizon * CONTROL_PERIOD_S).toFixed(2);
  byId("payload-value").value = format(asNumber(el.payload, 0.4), 1);
  byId("command-value").value = format(asNumber(el.magnitude, 0.7), 2);
  const angle = Math.atan2(-el.commandY, el.commandX);
  el.padVector.setAttribute("transform", `rotate(${angle * 180 / Math.PI} 50 50)`);
  el.commandDirectionValue.value = `${el.commandX >= 0 ? "+" : ""}${format(el.commandX, 2)} x, ${el.commandY >= 0 ? "+" : ""}${format(el.commandY, 2)} y`;
}

function markCustom() {
  document.querySelectorAll("[data-preset]").forEach((button) => {
    button.classList.remove("is-active"); button.setAttribute("aria-pressed", "false");
  });
}

function changeControl() {
  markCustom();
  updateValues();
  scheduleForecast();
}

function setScenario(values, preset = "custom") {
  el.seed.value = String(values.seed);
  el.x.value = String(values.x); el.y.value = String(values.y);
  el.vx.value = String(values.vx); el.vy.value = String(values.vy);
  el.magnitude.value = String(values.magnitude);
  el.horizon.value = String(values.horizon); el.payload.value = String(values.payload);
  const directionLength = Math.hypot(values.tx, values.ty) || 1;
  el.commandX = values.tx / directionLength; el.commandY = values.ty / directionLength;
  document.querySelectorAll("[data-preset]").forEach((button) => {
    const selected = button.dataset.preset === preset;
    button.classList.toggle("is-active", selected); button.setAttribute("aria-pressed", String(selected));
  });
  updateValues();
  scheduleForecast();
}

function encodeScenario(request) {
  const compact = { s: request.seed, p: request.start.slice(0, 2), v: request.start.slice(2), h: request.horizon, m: request.payload, q: [el.commandX, el.commandY, asNumber(el.magnitude, 0.7)] };
  return `#scenario=${encodeURIComponent(btoa(JSON.stringify(compact)).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, ""))}`;
}

function restoreScenarioFromHash() {
  const match = location.hash.match(/^#scenario=([A-Za-z0-9_%-]+)$/);
  if (!match || match[1].length > MAX_SHARE_LENGTH) return false;
  try {
    const encoded = decodeURIComponent(match[1]).replaceAll("-", "+").replaceAll("_", "/");
    const decoded = JSON.parse(atob(encoded));
    if (!decoded || !Number.isSafeInteger(decoded.s) || decoded.s < 0 || decoded.s > MAX_SEED
        || !Array.isArray(decoded.p) || decoded.p.length !== 2 || !decoded.p.every(Number.isFinite)
        || !Array.isArray(decoded.v) || decoded.v.length !== 2 || !decoded.v.every(Number.isFinite)
        || !Number.isInteger(decoded.h) || decoded.h < MIN_HORIZON || decoded.h > MAX_HORIZON
        || !Number.isFinite(decoded.m) || decoded.m < GANTRY.payload[0] || decoded.m > GANTRY.payload[1]
        || !Array.isArray(decoded.q) || decoded.q.length !== 3 || !decoded.q.every(Number.isFinite)
        || decoded.q[0] < -1 || decoded.q[0] > 1 || decoded.q[1] < -1 || decoded.q[1] > 1
        || Math.hypot(decoded.q[0], decoded.q[1]) < .99 || Math.hypot(decoded.q[0], decoded.q[1]) > 1.01
        || decoded.q[2] < 0 || decoded.q[2] > 1) return false;
    const v = GANTRY.velocityLimit;
    setScenario({ seed: decoded.s, x: clamp(decoded.p[0], -TRAVEL_X, TRAVEL_X), y: clamp(decoded.p[1], -TRAVEL_Y, TRAVEL_Y), vx: clamp(decoded.v[0], -v, v), vy: clamp(decoded.v[1], -v, v), tx: decoded.q[0], ty: decoded.q[1], magnitude: decoded.q[2], horizon: decoded.h, payload: decoded.m });
    return true;
  } catch { return false; }
}

function handleCommandPointer(event) {
  const rect = el.pad.getBoundingClientRect();
  const dx = (event.clientX - (rect.left + rect.width / 2)) / (rect.width / 2);
  const dy = -(event.clientY - (rect.top + rect.height / 2)) / (rect.height / 2);
  const length = Math.hypot(dx, dy);
  if (length > 0.04) {
    el.commandX = dx / length; el.commandY = dy / length;
    el.commandAnnouncement.textContent = `Command direction ${format(el.commandX, 2)} x, ${format(el.commandY, 2)} y.`;
    changeControl();
  }
}

function stopPlayback() {
  if (playback) clearInterval(playback);
  playback = null;
  if (el.play) { el.play.setAttribute("aria-label", "Play timeline"); if (el.play.firstElementChild) el.play.firstElementChild.textContent = "▶"; }
}

function setStep(step) {
  if (!forecastResult) return;
  currentStep = clamp(Math.trunc(step), 0, forecastResult.horizon);
  render();
  if (playback && currentStep >= forecastResult.horizon) stopPlayback();
}

function togglePlayback() {
  if (!forecastResult) return;
  if (playback) { stopPlayback(); render(); return; }
  if (currentStep >= forecastResult.horizon) currentStep = 0;
  const period = reducedMotion ? 900 : 480;
  playback = setInterval(() => setStep(currentStep + 1), period);
  render();
}

async function copyShare() {
  const url = new URL(location.href);
  url.hash = encodeScenario(scenario());
  const text = url.toString();
  if (text.length > MAX_SHARE_LENGTH) { setStatus("error", "This scenario link is too long to share."); return; }
  try {
    await navigator.clipboard.writeText(text);
    el.runHint.textContent = "Scenario link copied. It recreates the controls and seed.";
  } catch {
    history.replaceState(null, "", url);
    el.runHint.textContent = "Scenario link is in the address bar. Copy it to share.";
  }
}

function exportForecast() {
  if (!forecastResult) return;
  const documentData = { schema: SCHEMA, scenario: scenario(), forecast: forecastResult };
  const blob = new Blob([`${JSON.stringify(documentData, null, 2)}\n`], { type: "application/json" });
  const link = document.createElement("a");
  const objectUrl = URL.createObjectURL(blob);
  link.href = objectUrl; link.download = `world-model-seed-${forecastResult.seed}.json`;
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

async function teach() {
  if (!client || busy) return;
  const myGeneration = generation;
  busy = true;
  stopPlayback();
  setReady(false);
  el.cancel.hidden = false;
  el.progress.hidden = false;
  el.progressFill.value = 0;
  el.progressCopy.textContent = "Starting real optimizer updates…";
  setStatus("training", "Training the dynamics model on freshly simulated gantry pick-and-place moves…");
  try {
    const steps = clamp(Math.trunc(asNumber(el.teachSteps, 10)), 1, 20);
    const outcome = await client.teach({ steps });
    if (myGeneration !== generation) return;
    if (outcome && Number.isSafeInteger(outcome.updates) && outcome.updates >= 0) el.updates.textContent = outcome.updates.toLocaleString();
    el.progressFill.value = 100;
    el.progressCopy.textContent = "Training complete. Forecasting the same scenario…";
    lastStatus = null;
    setStatus("ready", "Training finished. Comparing the updated model…");
    busy = false;
    await requestForecast();
    if (myGeneration !== generation) return;
    el.trainNote.textContent = "Training outcome and update count came from the worker.";
  } catch (error) {
    if (error?.canceled || error?.name === "AbortError") {
      if (error?.canceled && cancelCompletion) {
        await cancelCompletion;
        if (myGeneration !== generation) return;
        busy = false;
        await requestForecast();
        if (myGeneration !== generation) return;
      }
      if (el.status.dataset.state !== "error") {
        setStatus("ready", "Training cancelled. Completed updates remain in the model.");
      }
      el.progressCopy.textContent = "Cancelled. Completed updates are kept.";
    } else {
      if (myGeneration !== generation) return;
      console.error("world_model training failed", error);
      setStatus("error", "Training stopped before completion. Try again or restore the starter.");
      el.progressCopy.textContent = error?.message || "Training failed.";
    }
  } finally {
    if (myGeneration === generation) {
      busy = false;
      el.cancel.hidden = true;
      el.cancel.disabled = false;
      el.cancel.textContent = "Cancel";
      cancelCompletion = null;
      cancelStatusWaiter = null;
      setReady(Boolean(client) && el.status.dataset.state !== "error");
    }
  }
}

async function resetModel(trained) {
  if (!client || busy) return;
  busy = true;
  setReady(false);
  stopPlayback();
  setStatus("loading", trained ? "Restoring the trained starter…" : "Resetting to fresh untrained weights…");
  try {
    await client.resetModel({ trained });
    clearTrainingProgress();
    const result = await client.forecast(scenario());
    const replayRequest = scenario();
    forecastResult = validateForecastResult(result, replayRequest);
    lastRequest = replayRequest;
    currentStep = 0;
    setStatus("ready", trained ? "Trained starter restored." : "Model reset. This model is untrained.");
    render();
  } catch (error) {
    console.error("world_model reset failed", error);
    setStatus("error", "The model could not be reset. Reload the worker and try again.");
  } finally {
    busy = false;
    setReady(Boolean(client) && el.status.dataset.state !== "error");
  }
}

document.querySelectorAll("[data-preset]").forEach((button) => button.addEventListener("click", () => setScenario(PRESETS[button.dataset.preset], button.dataset.preset)));
[el.x, el.y, el.vx, el.vy, el.magnitude, el.horizon, el.payload].forEach((control) => {
  control.addEventListener("input", changeControl);
  control.addEventListener("change", changeControl);
});
el.seed.addEventListener("input", () => {
  const seed = clamp(Math.trunc(asNumber(el.seed, 17)), 0, MAX_SEED);
  el.seed.value = String(seed);
  applySeededState(seed);
  changeControl();
});
el.seed.addEventListener("change", () => {
  const seed = clamp(Math.trunc(asNumber(el.seed, 17)), 0, MAX_SEED);
  el.seed.value = String(seed);
  applySeededState(seed);
  changeControl();
});
el.pad.addEventListener("pointerdown", (event) => { padPointer = event.pointerId; el.pad.setPointerCapture(event.pointerId); handleCommandPointer(event); });
el.pad.addEventListener("pointermove", (event) => { if (event.pointerId === padPointer) handleCommandPointer(event); });
el.pad.addEventListener("pointerup", (event) => { if (event.pointerId === padPointer) padPointer = null; });
el.pad.addEventListener("pointercancel", () => { padPointer = null; });
el.pad.addEventListener("keydown", (event) => {
  const delta = event.shiftKey ? 0.12 : 0.05;
  if (!["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(event.key)) return;
  event.preventDefault();
  if (event.key === "ArrowUp") el.commandY += delta;
  if (event.key === "ArrowDown") el.commandY -= delta;
  if (event.key === "ArrowRight") el.commandX += delta;
  if (event.key === "ArrowLeft") el.commandX -= delta;
  const length = Math.hypot(el.commandX, el.commandY) || 1;
  el.commandX /= length; el.commandY /= length;
  el.commandAnnouncement.textContent = `Command direction ${format(el.commandX, 2)} x, ${format(el.commandY, 2)} y.`;
  changeControl();
});
el.run.addEventListener("click", requestForecast);
el.retry.addEventListener("click", connect);
el.share.addEventListener("click", copyShare);
el.export.addEventListener("click", exportForecast);
byId("reset-view").addEventListener("click", () => { currentStep = 0; render(); el.canvas.scrollIntoView?.({ behavior: reducedMotion ? "instant" : "smooth", block: "nearest" }); });
el.play.addEventListener("click", togglePlayback);
el.stepBack.addEventListener("click", () => setStep(currentStep - 1));
el.stepForward.addEventListener("click", () => setStep(currentStep + 1));
el.timeline.addEventListener("input", () => { stopPlayback(); setStep(asNumber(el.timeline, 0)); });
el.teach.addEventListener("click", teach);
el.cancel.addEventListener("click", () => {
  if (!client?.cancel()) return;
  el.cancel.disabled = true;
  el.cancel.textContent = "Canceling…";
  el.progressCopy.textContent = "Canceling after the current update…";
  setStatus("training", "Finishing the current optimizer update…");
  cancelCompletion = new Promise((resolve) => { cancelStatusWaiter = resolve; });
});
el.restore.addEventListener("click", () => resetModel(true));
el.resetUntrained.addEventListener("click", () => resetModel(false));
window.addEventListener("resize", () => render());
window.addEventListener("demo-theme", () => render());
window.addEventListener("hashchange", () => { if (restoreScenarioFromHash()) scheduleForecast(); });

updateValues();
if (!restoreScenarioFromHash()) setScenario(PRESETS.pick, "pick");
connect();
