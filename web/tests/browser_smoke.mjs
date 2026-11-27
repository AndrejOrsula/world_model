// Browser smoke test for a built demo: node web/tests/browser_smoke.mjs DIST
//
// Serves DIST under /world_model/ and drives it in headless Chrome. Set CHROME to a Chrome
// executable; otherwise Playwright uses the installed Chrome channel.
import { createServer } from "node:http";
import { createReadStream, existsSync, statSync } from "node:fs";
import { extname, normalize, resolve, sep } from "node:path";
import { chromium } from "playwright-core";

const [distArg] = process.argv.slice(2);
if (!distArg || process.argv.length !== 3) throw new Error("usage: browser_smoke.mjs DIST");
const dist = resolve(distArg);
if (!statSync(dist).isDirectory()) throw new Error("DIST must be a directory");

const basePath = "/world_model/";
const mime = new Map([[".html", "text/html; charset=utf-8"], [".js", "text/javascript; charset=utf-8"],
  [".css", "text/css; charset=utf-8"], [".wasm", "application/wasm"], [".json", "application/json"],
  [".svg", "image/svg+xml"], [".woff2", "font/woff2"], [".bin", "application/octet-stream"]]);
const server = createServer((request, response) => {
  let pathname;
  try { pathname = decodeURIComponent(new URL(request.url, "http://127.0.0.1").pathname); }
  catch { response.writeHead(400).end("bad path"); return; }
  if (!pathname.startsWith(basePath)) { response.writeHead(404).end("not found"); return; }
  const filename = resolve(dist, normalize(pathname.slice(basePath.length) || "index.html"));
  if (filename !== dist && !filename.startsWith(dist + sep)) { response.writeHead(403).end("outside dist"); return; }
  if (!existsSync(filename) || !statSync(filename).isFile()) { response.writeHead(404).end("not found"); return; }
  response.writeHead(200, { "content-type": mime.get(extname(filename)) || "application/octet-stream",
    "cache-control": "no-store", "content-length": statSync(filename).size });
  createReadStream(filename).pipe(response);
});
await new Promise((resolveListen, reject) => {
  server.once("error", reject);
  server.listen(0, "127.0.0.1", resolveListen);
});
const pageUrl = `http://127.0.0.1:${server.address().port}${basePath}`;

const check = (condition, message) => {
  if (!condition) throw new Error(`check failed: ${message}`);
  console.log(`ok - ${message}`);
};
const updates = async (page) => Number((await page.locator("#updates-value").innerText()).replace(/\D/g, ""));
// Wait until the page is ready and no forecast request is in flight, then return how many
// forecast requests it has posted, so a later reply can be matched to a later request.
const idle = async (page) => {
  await page.waitForFunction(() => document.querySelector("#model-status")?.dataset.state === "ready"
    && window.__demoIdle(), null, { timeout: 60_000 });
  return page.evaluate(() => window.__demoPosted());
};
// The reply to the first forecast request posted at or after `marker`.
const nextForecast = async (page, marker) => {
  await page.waitForFunction((m) => window.__demoForecasts.some((f) => f.order >= m), marker, { timeout: 60_000 });
  return page.evaluate((m) => window.__demoForecasts.filter((f) => f.order >= m)
    .reduce((a, b) => (b.order < a.order ? b : a)), marker);
};
const runForecast = async (page) => {
  const marker = await idle(page);
  await page.locator("#run-forecast").click();
  return nextForecast(page, marker);
};
const setRange = (page, selector, value) => page.locator(selector).evaluate((element, next) => {
  element.value = String(next);
  element.dispatchEvent(new Event("input", { bubbles: true }));
  element.dispatchEvent(new Event("change", { bubbles: true }));
}, value);

const browser = await chromium.launch({
  headless: true,
  ...(process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: "chrome" }),
  args: ["--disable-dev-shm-usage"],
});
const errors = [];
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => { if (message.type() === "error") errors.push(message.text()); });
  page.on("requestfailed", (request) => errors.push(`request failed: ${request.url()}`));
  page.on("response", (response) => {
    if (response.status() >= 400) errors.push(`HTTP ${response.status()} for ${response.url()}`);
  });
  // Record each forecast request the page sends to its worker, in posting order, with the reply's
  // branches.
  await page.addInitScript(() => {
    const forecasts = [];
    const pending = new Map();
    let posted = 0;
    Object.defineProperty(window, "__demoForecasts", { value: forecasts });
    Object.defineProperty(window, "__demoPosted", { value: () => posted });
    Object.defineProperty(window, "__demoIdle", { value: () => pending.size === 0 });
    const NativeWorker = window.Worker;
    window.Worker = class ObservedWorker extends NativeWorker {
      constructor(...args) {
        super(...args);
        this.addEventListener("message", ({ data }) => {
          const key = `${data?.generation}:${data?.id}`;
          const sent = pending.get(key);
          if (!sent) return;
          pending.delete(key);
          if (data?.ok !== true || !Array.isArray(data?.result?.branches)) return;
          forecasts.push({ request: sent.request, order: sent.order,
            branches: data.result.branches.map(({ id, predicted, error }) => ({ id, predicted, error })) });
        });
      }
      postMessage(message, ...args) {
        if (message?.type === "forecast" && message.payload) {
          pending.set(`${message.generation}:${message.id}`, { request: message.payload, order: posted++ });
        }
        return super.postMessage(message, ...args);
      }
    };
  });

  await page.goto(pageUrl, { waitUntil: "networkidle", timeout: 60_000 });
  await page.waitForFunction(() => {
    const state = document.querySelector("#model-status")?.dataset.state;
    return state === "error" || (state === "ready" && window.__demoForecasts.length > 0 && window.__demoIdle());
  }, null, { timeout: 60_000 });
  check(await page.locator("#model-status").getAttribute("data-state") === "ready", "the starter model loads");
  check(/flex/i.test(await page.locator("#backend-value").innerText()), "the page reports the Flex backend");
  const starterUpdates = await updates(page);
  check(starterUpdates > 0, `the trained starter reports ${starterUpdates} updates`);

  const horizon = Number(await page.locator("#horizon").inputValue());
  const first = await runForecast(page);
  check(first.branches.length === 3 && first.branches.every((branch) => branch.error.length === horizon),
    `three forecast branches each have ${horizon} points`);
  const rmse = Number((await page.locator("#rmse-value").innerText()).trim());
  check(Number.isFinite(rmse) && rmse > 0, `the forecast error is finite and positive (${rmse})`);
  check(JSON.stringify((await runForecast(page)).branches) === JSON.stringify(first.branches),
    "the same request repeats the same forecast");

  await setRange(page, "#horizon", 7);
  const shorter = await runForecast(page);
  check(shorter.branches.every((branch) => branch.error.length === 7), "changing the horizon changes the forecast");
  await setRange(page, "#horizon", horizon);
  await runForecast(page);

  await page.locator("#share-button").click();
  await page.waitForFunction(() => /copied|address bar/.test(document.querySelector("#run-hint")?.textContent || ""),
    null, { timeout: 10_000 });
  check(true, "sharing offers a scenario link");

  await page.locator("#teach-steps").selectOption("5");
  await idle(page);
  await page.locator("#teach-button").click();
  await page.waitForFunction((expected) => {
    const value = Number((document.querySelector("#updates-value")?.textContent || "").replace(/\D/g, ""));
    return value >= expected && document.querySelector("#model-status")?.dataset.state === "ready";
  }, starterUpdates + 5, { timeout: 120_000 });
  const trained = await runForecast(page);
  check(JSON.stringify(trained.request) === JSON.stringify(first.request)
    && JSON.stringify(trained.branches) !== JSON.stringify(first.branches),
  "five browser training updates change the forecast");

  const beforeRestore = await idle(page);
  await page.locator("#restore-starter").click();
  await page.waitForFunction((expected) => {
    const value = Number((document.querySelector("#updates-value")?.textContent || "").replace(/\D/g, ""));
    return value === expected && document.querySelector("#model-status")?.dataset.state === "ready";
  }, starterUpdates, { timeout: 60_000 });
  const restored = await nextForecast(page, beforeRestore);
  check(JSON.stringify(restored.branches) === JSON.stringify(first.branches),
    "restoring the starter reproduces its forecast exactly");

  await idle(page);
  check(errors.length === 0, `no page errors${errors.length ? `: ${errors.slice(0, 5).join("; ")}` : ""}`);
} finally {
  await browser.close();
  server.close();
}
