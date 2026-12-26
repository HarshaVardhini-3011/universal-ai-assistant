import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  extractPageMap,
  HEADING_SELECTOR,
  INTERACTIVE_SELECTOR,
} from "../dist/extractor.js";
import { isPageMap } from "../dist/types.js";

function makeEl(tag, attrs = {}, text = "") {
  return {
    tagName: tag.toUpperCase(),
    textContent: text,
    parentElement: null,
    isConnected: true,
    getAttribute(n) {
      return Object.prototype.hasOwnProperty.call(attrs, n) ? attrs[n] : null;
    },
    hasAttribute(n) {
      return Object.prototype.hasOwnProperty.call(attrs, n);
    },
    getBoundingClientRect() {
      return { x: 10, y: 10, width: 80, height: 24 };
    },
  };
}

describe("Stage 6.1 dynamic custom interactive element selector", () => {
  it("matches valid JS-interactive controls while excluding decorative elements", () => {
    // Valid interactive selectors MUST be included in INTERACTIVE_SELECTOR.
    assert.equal(INTERACTIVE_SELECTOR.includes("a[href]"), true);
    assert.equal(INTERACTIVE_SELECTOR.includes("a[onclick]"), true);
    assert.equal(INTERACTIVE_SELECTOR.includes('a[tabindex]:not([tabindex="-1"])'), true);
    assert.equal(INTERACTIVE_SELECTOR.includes("[onclick]"), true);
    assert.equal(INTERACTIVE_SELECTOR.includes('[role="button"]'), true);

    // Decorative plain 'a' or 'span' (like quotes.toscrape.com/js <a class="tag">) MUST NOT match bare 'a' or '.tag'.
    const tokens = INTERACTIVE_SELECTOR.split(",").map((s) => s.trim());
    assert.equal(tokens.includes("a"), false);
    assert.equal(tokens.includes(".tag"), false);
    assert.equal(tokens.includes("span"), false);
  });

  it("extracts accessible names for custom interactive chips while keeping schema strict", () => {
    const jsLink = makeEl("a", { onclick: "filterTag('life')" }, "life");
    const focusLink = makeEl("a", { tabindex: "0", "aria-label": "Filter humor" }, "humor");
    const doc = {
      title: "Dynamic Chips",
      location: { href: "https://example.org/dynamic" },
      querySelectorAll(sel) {
        if (sel === HEADING_SELECTOR) return [];
        if (sel === "label[for]") return [];
        if (sel === INTERACTIVE_SELECTOR) return [jsLink, focusLink];
        return [];
      },
      getElementById() { return null; },
    };

    const pm = extractPageMap(doc, { now: () => "2026-12-26T15:30:00Z" });
    assert.equal(isPageMap(pm), true);
    assert.equal(pm.elements.length, 2);
    assert.equal(pm.elements[0].role, "link");
    assert.equal(pm.elements[0].name, "life");
    assert.equal(pm.elements[1].role, "link");
    assert.equal(pm.elements[1].name, "Filter humor");
  });
});
