import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  extractPageMap,
  HEADING_SELECTOR,
  INTERACTIVE_SELECTOR,
} from "../dist/extractor.js";
import { isPageMap } from "../dist/types.js";

describe("Stage 5.2 sidebar and navigation context scoping", () => {
  it("prevents links inside aside/nav/ul from inheriting sibling labels while keeping card context", () => {
    const aside = {
      tagName: "ASIDE",
      textContent: "Travel Mystery Poetry",
      parentElement: null,
      getAttribute() { return null; },
      hasAttribute() { return false; },
    };
    const ul = {
      tagName: "UL",
      textContent: "Travel Mystery",
      parentElement: aside,
      getAttribute() { return null; },
      hasAttribute() { return false; },
      querySelectorAll(sel) {
        if (sel === "a") return [travelLink, mysteryLink];
        return [];
      },
    };
    const liTravel = {
      tagName: "LI",
      textContent: "Travel",
      parentElement: ul,
      getAttribute() { return null; },
      hasAttribute() { return false; },
      querySelectorAll() { return []; },
    };
    const travelLink = {
      tagName: "A",
      textContent: "Travel",
      parentElement: liTravel,
      isConnected: true,
      getAttribute(n) { return n === "href" ? "/travel" : null; },
      hasAttribute() { return false; },
      getBoundingClientRect() { return { x: 10, y: 10, width: 80, height: 20 }; },
    };
    const mysteryLink = {
      tagName: "A",
      textContent: "Mystery",
      parentElement: liTravel,
      isConnected: true,
      getAttribute(n) { return n === "href" ? "/mystery" : null; },
      hasAttribute() { return false; },
      getBoundingClientRect() { return { x: 10, y: 40, width: 80, height: 20 }; },
    };

    const heading = {
      tagName: "H3",
      textContent: "Sapiens",
      getAttribute() { return null; },
      hasAttribute() { return false; },
    };
    const card = {
      tagName: "ARTICLE",
      textContent: "Sapiens £54.23 Add to basket",
      parentElement: null,
      getAttribute() { return null; },
      hasAttribute() { return false; },
      querySelectorAll(sel) {
        if (sel.includes("h1")) return [heading];
        if (sel.includes("button")) return [cardBtn];
        return [];
      },
    };
    const cardBtn = {
      tagName: "BUTTON",
      textContent: "Add to basket",
      parentElement: card,
      isConnected: true,
      getAttribute() { return null; },
      hasAttribute() { return false; },
      getBoundingClientRect() { return { x: 200, y: 100, width: 120, height: 34 }; },
    };

    const doc = {
      title: "Catalog",
      location: { href: "https://books.example/" },
      querySelectorAll(sel) {
        if (sel === HEADING_SELECTOR) return [];
        if (sel === "label[for]") return [];
        if (sel === INTERACTIVE_SELECTOR) return [travelLink, mysteryLink, cardBtn];
        return [];
      },
      getElementById() { return null; },
    };

    const pm = extractPageMap(doc, { now: () => "2026-12-26T06:00:00Z" });
    assert.equal(isPageMap(pm), true);
    assert.equal("context" in pm.elements[0], false);
    assert.equal("context" in pm.elements[1], false);
    assert.equal(pm.elements[2].context, "Sapiens");
    assert.equal(pm.elements[2].price, "£54.23");
  });
});
