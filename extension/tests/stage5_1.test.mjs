import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  extractPageMap,
  HEADING_SELECTOR,
  INTERACTIVE_SELECTOR,
} from "../dist/extractor.js";
import { isPageMap } from "../dist/types.js";

function makeCardMock(titleText, priceText, btnText) {
  const heading = {
    tagName: "H3",
    textContent: titleText,
    getAttribute() { return null; },
    hasAttribute() { return false; },
  };
  const card = {
    tagName: "ARTICLE",
    textContent: `${titleText} ${priceText} ${btnText}`,
    parentElement: null,
    getAttribute() { return null; },
    hasAttribute() { return false; },
    querySelectorAll(sel) {
      if (sel.includes("h1")) return [heading];
      if (sel.includes("button")) return [btn];
      return [];
    },
  };
  const btn = {
    tagName: "BUTTON",
    textContent: btnText,
    parentElement: card,
    isConnected: true,
    getAttribute() { return null; },
    hasAttribute() { return false; },
    getBoundingClientRect() { return { x: 10, y: 10, width: 120, height: 34 }; },
  };
  return btn;
}

describe("Stage 5.1 PageMap contextual intelligence", () => {
  it("extracts card context and price for repeated Add to cart buttons universally", () => {
    const b1 = makeCardMock("Sauce Labs Backpack", "$29.99", "Add to cart");
    const b2 = makeCardMock("A Light in the Attic", "£51.77", "Add to basket");
    const pw = {
      tagName: "INPUT",
      textContent: "",
      parentElement: b1.parentElement,
      isConnected: true,
      value: "Secret!99",
      getAttribute(n) { return n === "type" ? "password" : null; },
      hasAttribute() { return false; },
      getBoundingClientRect() { return { x: 10, y: 60, width: 120, height: 30 }; },
    };

    const doc = {
      title: "Shop",
      location: { href: "https://shop.example/" },
      querySelectorAll(sel) {
        if (sel === HEADING_SELECTOR) return [];
        if (sel === "label[for]") return [];
        if (sel === INTERACTIVE_SELECTOR) return [b1, b2, pw];
        return [];
      },
      getElementById() { return null; },
    };

    const pm = extractPageMap(doc, { now: () => "2026-12-25T16:00:00Z" });
    assert.equal(isPageMap(pm), true);
    assert.equal(pm.elements[0].context, "Sauce Labs Backpack");
    assert.equal(pm.elements[0].price, "$29.99");
    assert.equal(pm.elements[1].context, "A Light in the Attic");
    assert.equal(pm.elements[1].price, "£51.77");
    // Sensitive input must NEVER receive value, context, or price.
    assert.equal(pm.elements[2].sensitive, true);
    assert.equal("value" in pm.elements[2], false);
    assert.equal("context" in pm.elements[2], false);
    assert.equal("price" in pm.elements[2], false);
  });

  it("validates optional context and price fields strictly in isPageMap", () => {
    const valid = {
      url: "https://shop.example/",
      title: "Shop",
      captured_at: "2026-12-25T16:00:00Z",
      headings: [],
      elements: [
        {
          id: "e1",
          tag: "button",
          role: "button",
          name: "Add to cart",
          input_type: null,
          sensitive: false,
          context: "Backpack",
          price: "$29.99",
          bbox: { x: 0, y: 0, width: 100, height: 30 },
        },
      ],
      truncated: false,
    };
    assert.equal(isPageMap(valid), true);

    const invalid = structuredClone(valid);
    invalid.elements[0].price = 29.99;
    assert.equal(isPageMap(invalid), false);
  });
});
