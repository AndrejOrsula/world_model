import assert from "node:assert/strict";
import test from "node:test";

import { drawErrorChart } from "../site/render.js";

test("eight worker error points render as one move and seven line segments", () => {
  const elements = new Map();
  for (const selector of ["#model-path", "#persistence-path", "#chart-empty", "#error-scale-max"]) {
    elements.set(selector, {
      attributes: {},
      textContent: "",
      setAttribute(name, value) { this.attributes[name] = value; },
      toggleAttribute(name, force) {
        if (force) this.attributes[name] = "";
        else delete this.attributes[name];
      },
      hasAttribute(name) { return Object.hasOwn(this.attributes, name); },
    });
  }
  const svg = { querySelector(selector) { return elements.get(selector); } };
  const truth = Array.from({ length: 9 }, (_, index) => [index, index / 2, 0, 0]);
  const branches = ["coast", "command", "brake"].map((id) => ({
    id,
    error: Array.from({ length: 8 }, (_, index) => (index + 1) / 10),
    truth,
  }));

  const curves = drawErrorChart(svg, { initial: [0, 0, 0, 0], branches });
  const path = elements.get("#model-path").attributes.d;

  assert.equal(curves.model.length, 8);
  assert.equal(path.match(/M/g)?.length, 1);
  assert.equal(path.match(/L/g)?.length, 7);
  assert.equal(elements.get("#chart-empty").hasAttribute("hidden"), true);
  assert.equal(drawErrorChart(svg, null), null);
  assert.equal(elements.get("#chart-empty").hasAttribute("hidden"), false);
});
