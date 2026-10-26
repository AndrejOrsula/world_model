const DARK_PALETTE = {
  observed: "#70c6b0",
  coast: "#b2bdc5",
  thrust: "#efb552",
  brake: "#ec766c",
  persistence: "#a5a0b5",
  text: "#dce7e2",
};
const LIGHT_PALETTE = {
  observed: "#28735f",
  coast: "#596974",
  thrust: "#93620a",
  brake: "#a94742",
  persistence: "#746d88",
  text: "#263638",
};

const finiteRow = (row) => Array.isArray(row) && row.length >= 2 && Number.isFinite(row[0]) && Number.isFinite(row[1]);
const colorFor = (id, palette) => id === "coast" ? palette.coast : id === "brake" ? palette.brake : palette.thrust;

function canvasSize(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const width = Math.max(1, Math.round(rect.width * dpr));
  const height = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext("2d");
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { context, width: rect.width, height: rect.height };
}

function collectPoints(result) {
  const points = [];
  for (const row of result?.history || []) if (finiteRow(row)) points.push(row);
  for (const branch of result?.branches || []) {
    for (const row of branch.predicted || []) if (finiteRow(row)) points.push(row);
    for (const row of branch.truth || []) if (finiteRow(row)) points.push(row);
  }
  if (!points.length && finiteRow(result?.initial)) points.push(result.initial);
  return points;
}

function project(points, width, height) {
  const xs = points.map((row) => row[0]);
  const ys = points.map((row) => row[1]);
  let minX = Math.min(...xs), maxX = Math.max(...xs);
  let minY = Math.min(...ys), maxY = Math.max(...ys);
  const spanX = Math.max(maxX - minX, 1.7);
  const spanY = Math.max(maxY - minY, 1.3);
  const scale = Math.min((width - 66) / spanX, (height - 48) / spanY);
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  return ([x, y]) => [width / 2 + (x - cx) * scale, height / 2 - (y - cy) * scale];
}

function strokePath(ctx, rows, at, color, dash, width, alpha = 1) {
  if (!Array.isArray(rows) || rows.length < 2 || !rows.every(finiteRow)) return;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.setLineDash(dash);
  ctx.beginPath();
  rows.forEach((row, index) => {
    const [x, y] = at(row);
    if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();
}

function dot(ctx, point, at, color, radius, halo = false) {
  if (!finiteRow(point)) return;
  const [x, y] = at(point);
  ctx.save();
  if (halo) {
    ctx.beginPath(); ctx.arc(x, y, radius + 5, 0, Math.PI * 2);
    ctx.fillStyle = `${color}35`; ctx.fill();
  }
  ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fillStyle = color; ctx.fill();
  ctx.restore();
}

/** Draws only values returned by the worker, with model and simulator paths styled separately. */
export function drawArena(canvas, result, step = 0, theme = "dark") {
  const { context: ctx, width, height } = canvasSize(canvas);
  ctx.clearRect(0, 0, width, height);
  const palette = theme === "light" ? LIGHT_PALETTE : DARK_PALETTE;
  const points = collectPoints(result);
  if (!points.length || !result?.branches?.length) return false;
  const at = project(points, width, height);
  const history = result.history || [];

  if (history.length > 1) strokePath(ctx, history, at, palette.observed, [1, 5], 2.1, .92);
  for (const branch of result.branches) {
    const color = colorFor(branch.id, palette);
    strokePath(ctx, branch.truth, at, color, [], 1.8, .82);
    strokePath(ctx, branch.predicted, at, color, [6, 5], 2, .96);
    const truth = branch.truth?.[Math.min(step, (branch.truth?.length || 1) - 1)];
    const predicted = branch.predicted?.[Math.min(step, (branch.predicted?.length || 1) - 1)];
    dot(ctx, truth, at, color, 2.6);
    dot(ctx, predicted, at, color, 3.4, true);
  }
  const origin = result.initial || history.at(-1);
  dot(ctx, origin, at, palette.observed, 4.1, true);
  const [ox, oy] = at(origin);
  ctx.save();
  ctx.strokeStyle = theme === "light" ? "rgba(28,45,43,.4)" : "rgba(235,245,240,.4)";
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 4]);
  ctx.beginPath(); ctx.arc(ox, oy, 10, 0, Math.PI * 2); ctx.stroke();
  ctx.restore();
  return true;
}

function chartPath(values, max, x0, y0, width, height) {
  if (!values.length) return "";
  const denominator = Math.max(1, values.length - 1);
  return values.map((value, index) => {
    const x = x0 + (index / denominator) * width;
    const y = y0 + height - (Math.max(0, Math.min(max, value)) / max) * height;
    return `${index ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
}

/** Error curves aggregate worker state-vector error and a baseline that holds the initial state fixed. */
export function drawErrorChart(svg, result) {
  const modelPath = svg.querySelector("#model-path");
  const persistencePath = svg.querySelector("#persistence-path");
  const empty = svg.querySelector("#chart-empty");
  const scaleMaxLabel = svg.querySelector("#error-scale-max");
  const branches = result?.branches || [];
  const usable = branches.filter((branch) => Array.isArray(branch.error) && branch.error.every(Number.isFinite)
    && Array.isArray(branch.truth) && branch.truth.length === branch.error.length + 1);
  const start = result?.initial;
  if (!usable.length || !finiteRow(start)) {
    modelPath.setAttribute("d", ""); persistencePath.setAttribute("d", ""); scaleMaxLabel.textContent = "—"; empty.toggleAttribute("hidden", false);
    return null;
  }
  const count = Math.min(...usable.map((branch) => branch.error.length));
  if (!count) { empty.toggleAttribute("hidden", false); return null; }
  const model = Array.from({ length: count }, (_, index) => usable.reduce((sum, branch) => sum + branch.error[index], 0) / usable.length);
  const persistence = Array.from({ length: count }, (_, index) => {
    const step = index + 1;
    return usable.reduce((sum, branch) => {
      const actual = branch.truth[step];
      return sum + Math.hypot(actual[0] - start[0], actual[1] - start[1], actual[2] - start[2], actual[3] - start[3]);
    }, 0) / usable.length;
  });
  const max = Math.max(...model, ...persistence, .01) * 1.12;
  scaleMaxLabel.textContent = max.toFixed(2);
  const x0 = 48, y0 = 24, width = 656, height = 144;
  modelPath.setAttribute("d", chartPath(model, max, x0, y0, width, height));
  persistencePath.setAttribute("d", chartPath(persistence, max, x0, y0, width, height));
  empty.toggleAttribute("hidden", true);
  return { model, persistence };
}

export function themePalette(theme = "dark") { return { ...(theme === "light" ? LIGHT_PALETTE : DARK_PALETTE) }; }
