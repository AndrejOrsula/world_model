const DARK_PALETTE = {
  observed: "#70c6b0",
  coast: "#b2bdc5",
  command: "#efb552",
  brake: "#ec766c",
  persistence: "#a5a0b5",
  text: "#dce7e2",
};
const LIGHT_PALETTE = {
  observed: "#28735f",
  coast: "#596974",
  command: "#93620a",
  brake: "#a94742",
  persistence: "#746d88",
  text: "#263638",
};

const finiteRow = (row) => Array.isArray(row) && row.length >= 2 && Number.isFinite(row[0]) && Number.isFinite(row[1]);
const colorFor = (id, palette) => id === "coast" ? palette.coast : id === "brake" ? palette.brake : palette.command;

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

// Gantry geometry in metres; travel mirrors web/model/src/simulator.rs.
const TRAVEL = [0.6, 0.35];
const RAIL_OFFSET = 0.075;
const MARGIN = 0.15;
const HEAD = 0.055;

const MACHINE = {
  dark: { plate: "#1c2422", rail: "#5d6b68", beam: "#8b9895", stop: "#ec766c", grid: "rgba(220,231,226,.07)", envelope: "rgba(220,231,226,.28)", head: "#dce7e2", payload: "#c99a5b" },
  light: { plate: "#eef1ee", rail: "#93a09c", beam: "#6f7d79", stop: "#a94742", grid: "rgba(38,54,56,.08)", envelope: "rgba(38,54,56,.32)", head: "#263638", payload: "#9a6a2c" },
};

/** Fixed top-down projection of the machine: the workspace never rescales between forecasts. */
function project(width, height) {
  const spanX = 2 * (TRAVEL[0] + MARGIN);
  const spanY = 2 * (TRAVEL[1] + MARGIN);
  const scale = Math.min((width - 24) / spanX, (height - 24) / spanY);
  const at = ([x, y]) => [width / 2 + x * scale, height / 2 - y * scale];
  at.scale = scale;
  return at;
}

function rect(ctx, at, x0, y0, x1, y1, fill, stroke = null, radius = 2) {
  const [ax, ay] = at([x0, y1]);
  const [bx, by] = at([x1, y0]);
  ctx.beginPath();
  ctx.roundRect(ax, ay, bx - ax, by - ay, radius);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.stroke(); }
}

function drawMachine(ctx, at, machine) {
  const [tx, ty] = TRAVEL;
  const railY = ty + RAIL_OFFSET;
  ctx.save();
  rect(ctx, at, -tx - MARGIN + 0.02, -railY - 0.06, tx + MARGIN - 0.02, railY + 0.06, machine.plate, null, 10);
  ctx.lineWidth = 1;
  for (let x = -0.6; x <= 0.6001; x += 0.1) {
    ctx.strokeStyle = machine.grid; ctx.beginPath();
    const [gx, top] = at([x, ty]); const [, bottom] = at([x, -ty]);
    ctx.moveTo(gx, top); ctx.lineTo(gx, bottom); ctx.stroke();
  }
  for (let y = -0.3; y <= 0.3001; y += 0.1) {
    ctx.strokeStyle = machine.grid; ctx.beginPath();
    const [left, gy] = at([-tx, y]); const [right] = at([tx, y]);
    ctx.moveTo(left, gy); ctx.lineTo(right, gy); ctx.stroke();
  }
  ctx.setLineDash([4, 4]);
  rect(ctx, at, -tx, -ty, tx, ty, null, machine.envelope, 1);
  ctx.setLineDash([]);
  for (const sign of [-1, 1]) {
    rect(ctx, at, -tx - 0.07, sign * railY - 0.012, tx + 0.07, sign * railY + 0.012, machine.rail, null, 3);
    for (const end of [-1, 1]) {
      const x = end * (tx + 0.045);
      rect(ctx, at, x - 0.012, sign * railY - 0.028, x + 0.012, sign * railY + 0.028, machine.stop, null, 2);
    }
  }
  ctx.restore();
}

function drawRobot(ctx, at, machine, pose, payload, ghost = false) {
  if (!finiteRow(pose)) return;
  const [x, y] = pose;
  const [, ty] = TRAVEL;
  const railY = ty + RAIL_OFFSET;
  ctx.save();
  if (ghost) { ctx.globalAlpha = .9; ctx.setLineDash([3, 3]); ctx.lineWidth = 1.4; }
  const fill = ghost ? null : machine.beam;
  const stroke = ghost ? machine.head : null;
  rect(ctx, at, x - 0.022, -railY - 0.02, x + 0.022, railY + 0.02, fill, stroke, 3);
  if (!ghost) {
    for (const sign of [-1, 1]) rect(ctx, at, x - 0.045, sign * railY - 0.03, x + 0.045, sign * railY + 0.03, machine.rail, null, 4);
    for (const sign of [-1, 1]) {
      const stopY = sign * (ty + 0.03);
      rect(ctx, at, x - 0.03, stopY - 0.008, x + 0.03, stopY + 0.008, machine.stop, null, 2);
    }
  }
  rect(ctx, at, x - HEAD, y - HEAD, x + HEAD, y + HEAD, ghost ? null : machine.head, ghost ? machine.head : null, 6);
  if (!ghost && payload > 0) {
    const side = 0.012 + 0.016 * Math.sqrt(payload);
    rect(ctx, at, x - side, y - side, x + side, y + side, machine.payload, null, 3);
  }
  ctx.restore();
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

const rowAt = (rows, step) => rows?.[Math.min(step, (rows?.length || 1) - 1)];

/**
 * Draws the gantry robot top-down with worker values only: tool-head paths per branch (dashed
 * model prediction, solid simulated robot), the simulated robot at the timeline step under the
 * motor command, and an outlined ghost where the model predicts that tool head.
 */
export function drawArena(canvas, result, step = 0, theme = "dark", scene = {}) {
  const { context: ctx, width, height } = canvasSize(canvas);
  ctx.clearRect(0, 0, width, height);
  const palette = theme === "light" ? LIGHT_PALETTE : DARK_PALETTE;
  const machine = theme === "light" ? MACHINE.light : MACHINE.dark;
  const at = project(width, height);
  drawMachine(ctx, at, machine);
  const origin = result?.initial || result?.history?.at(-1);
  if (!result?.branches?.length || !finiteRow(origin)) return false;
  const history = result.history || [];
  if (history.length > 1) strokePath(ctx, history, at, palette.observed, [1, 5], 2.1, .92);
  for (const branch of result.branches) {
    const color = colorFor(branch.id, palette);
    strokePath(ctx, branch.truth, at, color, [], 1.8, .82);
    strokePath(ctx, branch.predicted, at, color, [6, 5], 2, .96);
    dot(ctx, rowAt(branch.truth, step), at, color, 2.6);
    dot(ctx, rowAt(branch.predicted, step), at, color, 3.4, true);
  }
  const commanded = result.branches.find((branch) => branch.id === "command") || result.branches[0];
  const payload = Number.isFinite(scene.payload) ? scene.payload : 0;
  drawRobot(ctx, at, machine, rowAt(commanded.truth, step), payload);
  drawRobot(ctx, at, machine, rowAt(commanded.predicted, step), payload, true);
  dot(ctx, origin, at, palette.observed, 4.1, true);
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
