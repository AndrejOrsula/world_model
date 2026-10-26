import { drawArena, drawErrorChart } from "./render.js";

const MAX_SEED = 0xffff_ffff;
const MIN_HORIZON = 1;
const MAX_HORIZON = 24;
const MAX_SHARE_LENGTH = 4096;
const BRANCH_LABELS = { coast: "Coast", thrust: "Thrust", brake: "Reverse thrust" };
const PRESETS = {
  gentle: { seed: 17, tx: 0.72, ty: 0.42, magnitude: 0.35, horizon: 8, drag: 0.9 },
  crosswind: { seed: 284, tx: -0.8, ty: 0.6, magnitude: 0.48, horizon: 18, drag: 0.82 },
  "near-zero": { seed: 9021, tx: 0.9, ty: -0.22, magnitude: 0.22, horizon: 8, drag: 0.96, velocityLimit: 0.12 },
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
  thrustX: 0.86, thrustY: 0.51, magnitude: byId("thrust-magnitude"), pad: byId("thrust-pad"), padVector: byId("pad-vector"),
  thrustDirectionValue: byId("thrust-direction-value"),
  horizon: byId("horizon"), drag: byId("drag"),
  backend: byId("backend-value"), updates: byId("updates-value"), rmse: byId("rmse-value"), persistence: byId("persistence-value"),
  trained: byId("trained-badge"), metricFootnote: byId("metric-footnote"), errorSummary: byId("error-summary"),
  teach: byId("teach-button"), teachSteps: byId("teach-steps"), cancel: byId("cancel-train"), progress: byId("training-progress"), progressFill: byId("progress-fill"), progressCopy: byId("progress-copy"),
  restore: byId("restore-starter"), resetUntrained: byId("reset-untrained"), trainNote: byId("train-note"), thrustAnnouncement: byId("thrust-announcement"),
};

let client = null;
let forecastResult = null;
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
  const magnitude = clamp(asNumber(el.magnitude, 0.35), 0, 0.8);
  const horizon = clamp(Math.trunc(asNumber(el.horizon, 8)), MIN_HORIZON, MAX_HORIZON);
  const drag = clamp(asNumber(el.drag, 0.9), 0.75, 0.98);
  const tx = el.thrustX * magnitude;
  const ty = el.thrustY * magnitude;
  return {
    schema: 1,
    seed: seedValue,
    start: [clamp(asNumber(el.x, -0.2), -2, 2), clamp(asNumber(el.y, 0.1), -2, 2), clamp(asNumber(el.vx, 0.68), -1.5, 1.5), clamp(asNumber(el.vy, 0.34), -1.5, 1.5)],
    horizon,
    thrust: [tx, ty],
    drag,
  };
}

function initialStateFromSeed(seed, velocityLimit = 0.85) {
  let state = (seed >>> 0) || 0x6d2b79f5;
  const random = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
  const signed = (limit) => Number(((random() * 2 - 1) * limit).toFixed(2));
  return { x: signed(1.2), y: signed(1.2), vx: signed(velocityLimit), vy: signed(velocityLimit) };
}

function applySeededState(seed, velocityLimit = 0.85) {
  const start = initialStateFromSeed(seed, velocityLimit);
  el.x.value = String(start.x); el.y.value = String(start.y);
  el.vx.value = String(start.vx); el.vy.value = String(start.vy);
  updateValues();
}

function validateResponse(data, request) {
  const row = (value) => Array.isArray(value) && value.length === 4 && value.every(Number.isFinite);
  if (!data || data.schema !== 1 || typeof data.backend !== "string" || typeof data.trained !== "boolean"
      || !Number.isSafeInteger(data.updates) || data.updates < 0 || data.horizon !== request.horizon
      || data.seed !== request.seed || !Array.isArray(data.history) || !data.history.every(row)
      || !row(data.initial) || !Array.isArray(data.branches) || data.branches.length !== 3) {
    throw new TypeError("The model worker returned an invalid forecast response.");
  }
  const ids = new Set();
  for (const branch of data.branches) {
    if (!branch || !["coast", "thrust", "brake"].includes(branch.id) || ids.has(branch.id)
        || !Array.isArray(branch.actions) || branch.actions.length !== request.horizon || !branch.actions.every((action) => Array.isArray(action) && action.length === 2 && action.every(Number.isFinite))
        || !Array.isArray(branch.predicted) || branch.predicted.length !== request.horizon + 1 || !branch.predicted.every(row)
        || !Array.isArray(branch.truth) || branch.truth.length !== request.horizon + 1 || !branch.truth.every(row)
        || !Array.isArray(branch.error) || branch.error.length !== request.horizon || !branch.error.every(Number.isFinite)
        || !Number.isFinite(branch.rmse) || branch.rmse < 0 || !Number.isFinite(branch.persistenceRmse) || branch.persistenceRmse < 0) {
      throw new TypeError("The model worker returned an invalid forecast branch.");
    }
    ids.add(branch.id);
  }
  if (!["coast", "thrust", "brake"].every((id) => ids.has(id))) throw new TypeError("The model worker omitted a forecast branch.");
  return data;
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
  else if (status.state === "ready") setStatus("ready", status.message || "World model ready. Try a different push.");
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
  const hasData = drawArena(el.canvas, forecastResult, currentStep, theme);
  if (forecastResult && hasData) {
    el.arenaEmpty.hidden = true;
    el.timeline.max = String(forecastResult.horizon);
    el.timeline.value = String(currentStep);
    el.timeline.disabled = false;
    el.play.disabled = false;
    el.stepBack.disabled = currentStep <= 0;
    el.stepForward.disabled = currentStep >= forecastResult.horizon;
    el.timelineCount.textContent = `${String(currentStep).padStart(2, "0")} / ${String(forecastResult.horizon).padStart(2, "0")}`;
    el.arenaTick.textContent = `T+${String(currentStep).padStart(2, "0")}`;
    el.play.setAttribute("aria-label", playback ? "Pause timeline" : "Play timeline");
    el.play.firstElementChild.textContent = playback ? "Ⅱ" : "▶";
    el.runHint.textContent = `Showing ${forecastResult.backend} forecast · seed ${forecastResult.seed}.`;
    el.arenaDescription.textContent = `Step ${currentStep} of ${forecastResult.horizon}. Shared observed starting position ${format(forecastResult.initial[0])}, ${format(forecastResult.initial[1])}. ${forecastResult.branches.map((branch) => {
      const predicted = branch.predicted[Math.min(currentStep, branch.predicted.length - 1)];
      const truth = branch.truth[Math.min(currentStep, branch.truth.length - 1)];
      return `${BRANCH_LABELS[branch.id]}: dynamics model predicts ${format(predicted[0])}, ${format(predicted[1])}; simulator ground truth is ${format(truth[0])}, ${format(truth[1])}.`;
    }).join(" ")}`;
  } else {
    el.timeline.disabled = true;
    el.play.disabled = true;
    el.stepBack.disabled = true;
    el.stepForward.disabled = true;
    el.timelineCount.textContent = "—";
    el.arenaTick.textContent = "T+00";
    el.errorSummary.textContent = "Awaiting forecast";
    el.backend.textContent = "—";
    el.rmse.textContent = "—";
    el.persistence.textContent = "—";
    if (lastStatus && ["ready", "training"].includes(lastStatus.state) && typeof lastStatus.trained === "boolean") setModelStatus(lastStatus.trained, lastStatus.updates);
    else { el.updates.textContent = "—"; el.trained.textContent = "Loading"; }
    el.metricFootnote.textContent = "Metrics appear only after a real model response.";
    el.runHint.textContent = "Run a forecast to compare the model with the simulator.";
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
    forecastResult = validateResponse(result, request);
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
  el.progressFill.style.width = `${Math.round(fraction * 100)}%`;
  el.progressCopy.textContent = progress.message || (total ? `Update ${Math.min(step, total)} of ${total}` : "Updating model…");
}

function clearTrainingProgress() {
  el.progress.hidden = true;
  el.progressFill.style.width = "0%";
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
  byId("horizon-value").value = String(Math.trunc(asNumber(el.horizon, 8)));
  byId("drag-value").value = format(asNumber(el.drag, 0.9), 2);
  byId("thrust-value").value = format(asNumber(el.magnitude, 0.35), 2);
  const angle = Math.atan2(-el.thrustY, el.thrustX);
  const scale = Math.hypot(el.thrustX, el.thrustY) * 0.9;
  el.padVector.style.transform = `rotate(${angle}rad) scaleX(${scale})`;
  el.thrustDirectionValue.value = `${el.thrustX >= 0 ? "+" : ""}${format(el.thrustX, 2)} x, ${el.thrustY >= 0 ? "+" : ""}${format(el.thrustY, 2)} y`;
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
  if ([values.x, values.y, values.vx, values.vy].every(Number.isFinite)) {
    el.x.value = String(values.x); el.y.value = String(values.y);
    el.vx.value = String(values.vx); el.vy.value = String(values.vy);
  } else applySeededState(values.seed, values.velocityLimit ?? 0.85);
  el.magnitude.value = String(values.magnitude);
  el.horizon.value = String(values.horizon); el.drag.value = String(values.drag);
  const directionLength = Math.hypot(values.tx, values.ty) || 1;
  el.thrustX = values.tx / directionLength; el.thrustY = values.ty / directionLength;
  document.querySelectorAll("[data-preset]").forEach((button) => {
    const selected = button.dataset.preset === preset;
    button.classList.toggle("is-active", selected); button.setAttribute("aria-pressed", String(selected));
  });
  updateValues();
  scheduleForecast();
}

function encodeScenario(request) {
  const compact = { s: request.seed, p: request.start.slice(0, 2), v: request.start.slice(2), h: request.horizon, d: request.drag, q: [el.thrustX, el.thrustY, asNumber(el.magnitude, 0.35)] };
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
        || !Number.isFinite(decoded.d) || decoded.d < .75 || decoded.d > .98
        || !Array.isArray(decoded.q) || decoded.q.length !== 3 || !decoded.q.every(Number.isFinite)
        || decoded.q[0] < -1 || decoded.q[0] > 1 || decoded.q[1] < -1 || decoded.q[1] > 1
        || Math.hypot(decoded.q[0], decoded.q[1]) < .99 || Math.hypot(decoded.q[0], decoded.q[1]) > 1.01
        || decoded.q[2] < 0 || decoded.q[2] > .8) return false;
    setScenario({ seed: decoded.s, x: clamp(decoded.p[0], -2, 2), y: clamp(decoded.p[1], -2, 2), vx: clamp(decoded.v[0], -1.5, 1.5), vy: clamp(decoded.v[1], -1.5, 1.5), tx: decoded.q[0], ty: decoded.q[1], magnitude: decoded.q[2], horizon: decoded.h, drag: decoded.d });
    return true;
  } catch { return false; }
}

function handleThrustPointer(event) {
  const rect = el.pad.getBoundingClientRect();
  const dx = (event.clientX - (rect.left + rect.width / 2)) / (rect.width / 2);
  const dy = -(event.clientY - (rect.top + rect.height / 2)) / (rect.height / 2);
  const length = Math.hypot(dx, dy);
  if (length > 0.04) {
    el.thrustX = dx / length; el.thrustY = dy / length;
    el.thrustAnnouncement.textContent = `Thrust direction ${format(el.thrustX, 2)} x, ${format(el.thrustY, 2)} y.`;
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
  const documentData = { schema: 1, scenario: scenario(), forecast: forecastResult };
  const blob = new Blob([`${JSON.stringify(documentData, null, 2)}\n`], { type: "application/json" });
  const link = document.createElement("a");
  const objectUrl = URL.createObjectURL(blob);
  link.href = objectUrl; link.download = `world-model-seed-${forecastResult.seed}.json`;
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

async function teach() {
  if (!client || busy) return;
  busy = true;
  stopPlayback();
  setReady(false);
  el.cancel.hidden = false;
  el.progress.hidden = false;
  el.progressFill.style.width = "0%";
  el.progressCopy.textContent = "Starting real optimizer updates…";
  setStatus("training", "Training the dynamics model with synthetic glider experience…");
  try {
    const steps = clamp(Math.trunc(asNumber(el.teachSteps, 10)), 1, 20);
    const outcome = await client.teach({ steps });
    if (outcome && Number.isSafeInteger(outcome.updates) && outcome.updates >= 0) el.updates.textContent = outcome.updates.toLocaleString();
    el.progressFill.style.width = "100%";
    el.progressCopy.textContent = "Training complete. Forecasting the same scenario…";
    lastStatus = null;
    setStatus("ready", "Training finished. Comparing the updated model…");
    busy = false;
    await requestForecast();
    el.trainNote.textContent = "Training outcome and update count came from the worker.";
  } catch (error) {
    if (error?.canceled || error?.name === "AbortError") {
      if (error?.canceled && cancelCompletion) {
        await cancelCompletion;
        busy = false;
        await requestForecast();
      }
      if (el.status.dataset.state !== "error") {
        setStatus("ready", "Training cancelled. Completed updates remain in the model.");
      }
      el.progressCopy.textContent = "Cancelled. Completed updates are kept.";
    } else {
      console.error("world_model training failed", error);
      setStatus("error", "Training stopped before completion. Try again or restore the starter.");
      el.progressCopy.textContent = error?.message || "Training failed.";
    }
  } finally {
    busy = false;
    el.cancel.hidden = true;
    el.cancel.disabled = false;
    el.cancel.textContent = "Cancel";
    cancelCompletion = null;
    cancelStatusWaiter = null;
    setReady(Boolean(client) && el.status.dataset.state !== "error");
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
    forecastResult = validateResponse(result, scenario());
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
[el.x, el.y, el.vx, el.vy, el.magnitude, el.horizon, el.drag].forEach((control) => {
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
el.pad.addEventListener("pointerdown", (event) => { padPointer = event.pointerId; el.pad.setPointerCapture(event.pointerId); handleThrustPointer(event); });
el.pad.addEventListener("pointermove", (event) => { if (event.pointerId === padPointer) handleThrustPointer(event); });
el.pad.addEventListener("pointerup", (event) => { if (event.pointerId === padPointer) padPointer = null; });
el.pad.addEventListener("pointercancel", () => { padPointer = null; });
el.pad.addEventListener("keydown", (event) => {
  const delta = event.shiftKey ? 0.12 : 0.05;
  if (!["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(event.key)) return;
  event.preventDefault();
  if (event.key === "ArrowUp") el.thrustY += delta;
  if (event.key === "ArrowDown") el.thrustY -= delta;
  if (event.key === "ArrowRight") el.thrustX += delta;
  if (event.key === "ArrowLeft") el.thrustX -= delta;
  const length = Math.hypot(el.thrustX, el.thrustY) || 1;
  el.thrustX /= length; el.thrustY /= length;
  el.thrustAnnouncement.textContent = `Thrust direction ${format(el.thrustX, 2)} x, ${format(el.thrustY, 2)} y.`;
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
if (!restoreScenarioFromHash()) applySeededState(17);
connect();
