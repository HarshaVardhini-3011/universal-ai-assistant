import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { extractPageMap } from "../dist/extractor.js";
import { isPageMap } from "../dist/types.js";

function makeNode(tagName, textContent, parentElement = null, querySelectorAll = () => []) {
  return {
    tagName,
    textContent,
    parentElement,
    getAttribute() {
      return null;
    },
    hasAttribute() {
      return false;
    },
    getBoundingClientRect() {
      return { x: 10, y: 10, width: 200, height: 32 };
    },
    querySelectorAll,
  };
}

function makeDetailDoc(containerText, h1Text = "Sample Book", h1ParentTag = "DIV", h1Count = 1) {
  const container = makeNode(h1ParentTag, containerText);
  const h1s = Array.from({ length: h1Count }, () => makeNode("H1", h1Text, container));
  return {
    title: `${h1Text} | Store`,
    location: { href: "https://store.example/item/1" },
    querySelectorAll(selector) {
      if (selector === "h1") return h1s;
      if (selector.startsWith("h1")) return h1s;
      if (selector.startsWith("label")) return [];
      return [];
    },
    defaultView: {
      getComputedStyle() {
        return { display: "block", visibility: "visible", opacity: "1" };
      },
    },
  };
}

describe("Stage 6.3.2 detail-page price extraction and PageMap guards", () => {
  it("extracts a single unambiguous static price next to a unique visible h1", () => {
    const pm = extractPageMap(
      makeDetailDoc("Sample Book £51.77 In stock (22 available)"),
      { now: () => "2026-12-26T00:00:00Z" },
    );
    assert.equal(pm.page_subject, "Sample Book");
    assert.equal(pm.page_price, "£51.77");
    assert.equal(isPageMap(pm), true);
  });

  it("refuses conflicting prices, nav-scoped h1s, and multiple h1s", () => {
    const conflicting = extractPageMap(
      makeDetailDoc("Sample Book Was $50.00 Now $39.99"),
      { now: () => "2026-12-26T00:00:00Z" },
    );
    assert.equal(conflicting.page_price, undefined);

    const navScoped = extractPageMap(
      makeDetailDoc("Sample Book $12.00", "Sample Book", "HEADER"),
      { now: () => "2026-12-26T00:00:00Z" },
    );
    assert.equal(navScoped.page_price, undefined);

    const multiH1 = extractPageMap(
      makeDetailDoc("Sample Book $12.00", "Sample Book", "DIV", 2),
      { now: () => "2026-12-26T00:00:00Z" },
    );
    assert.equal(multiH1.page_price, undefined);
  });

  it("validates optional page_subject and page_price strictly in isPageMap", () => {
    const base = {
      url: "https://store.example/item/1",
      title: "Sample",
      captured_at: "2026-12-26T00:00:00Z",
      headings: [],
      elements: [],
      truncated: false,
    };
    assert.equal(isPageMap({ ...base, page_subject: "Item", page_price: "$12.50" }), true);
    assert.equal(isPageMap({ ...base, page_subject: null, page_price: null }), true);
    assert.equal(isPageMap({ ...base, page_price: 12.5 }), false);
  });
});
