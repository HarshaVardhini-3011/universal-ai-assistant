import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { extractPageMap } from "../dist/extractor.js";
import { isInteractiveElement } from "../dist/types.js";

function makeEl(tagName, attrs = {}, textContent = "", rect = { x: 10, y: 10, width: 80, height: 24 }) {
  const el = {
    tagName,
    textContent,
    parentElement: null,
    getAttribute(name) {
      return Object.prototype.hasOwnProperty.call(attrs, name) ? attrs[name] : null;
    },
    hasAttribute(name) {
      return Object.prototype.hasOwnProperty.call(attrs, name);
    },
    getBoundingClientRect() {
      return rect;
    },
  };
  return el;
}

describe("Stage 6.3.1 is_external link extraction and schema guards", () => {
  it("flags cross-origin links with is_external=true and omits it on same-origin/javascript links", () => {
    const extLink = makeEl("A", { href: "https://www.iana.org/domains/example" }, "Learn more");
    const sameLink = makeEl("A", { href: "/docs/intro" }, "Docs");
    const absSameLink = makeEl("A", { href: "https://example.com/about" }, "About");
    const jsLink = makeEl("A", { href: "javascript:void(0)", onclick: "noop()" }, "Action");

    const doc = {
      title: "Example",
      location: { href: "https://example.com/" },
      querySelectorAll(selector) {
        if (selector.startsWith("h1")) return [];
        if (selector.startsWith("label")) return [];
        return [extLink, sameLink, absSameLink, jsLink];
      },
      defaultView: {
        getComputedStyle() {
          return { display: "block", visibility: "visible", opacity: "1" };
        },
      },
    };

    const pm = extractPageMap(doc, { now: () => "2026-12-26T00:00:00Z" });
    assert.equal(pm.elements.length, 4);
    assert.equal(pm.elements[0].is_external, true);
    assert.equal(pm.elements[1].is_external, undefined);
    assert.equal(pm.elements[2].is_external, undefined);
    assert.equal(pm.elements[3].is_external, undefined);
  });

  it("validates optional is_external strictly as boolean or null", () => {
    const base = {
      id: "e1",
      tag: "a",
      role: "link",
      name: "Docs",
      input_type: null,
      sensitive: false,
      bbox: { x: 0, y: 0, width: 50, height: 20 },
    };
    assert.equal(isInteractiveElement({ ...base, is_external: true }), true);
    assert.equal(isInteractiveElement({ ...base, is_external: null }), true);
    assert.equal(isInteractiveElement({ ...base, is_external: "yes" }), false);
  });
});
