import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  createDebouncedObserver,
  extractPageMap,
  HEADING_SELECTOR,
  INTERACTIVE_SELECTOR,
  isSensitiveField,
} from "../dist/extractor.js";
import { isPageMap, isPageMapMessageResponse } from "../dist/types.js";

function makeElement(tagName, opts = {}) {
  const attrs = opts.attrs ?? {};
  const el = {
    tagName: tagName.toUpperCase(),
    textContent: opts.textContent ?? "",
    parentElement: opts.parentElement ?? null,
    getAttribute(name) {
      return Object.prototype.hasOwnProperty.call(attrs, name) ? attrs[name] : null;
    },
    hasAttribute(name) {
      return Object.prototype.hasOwnProperty.call(attrs, name);
    },
    getBoundingClientRect() {
      return opts.rect ?? { x: 10.4, y: 20.6, width: 120.2, height: 32.9 };
    },
  };
  if (opts.value !== undefined) {
    el.value = opts.value;
  }
  if (opts.checked !== undefined) {
    el.checked = opts.checked;
  }
  if (opts.selectedOptions !== undefined) {
    el.selectedOptions = opts.selectedOptions;
  }
  return el;
}

function makeDoc({ title = "Test Page", url = "https://example.com/", headings = [], labels = [], elements = [], byId = {} }) {
  return {
    title,
    location: { href: url },
    querySelectorAll(selector) {
      if (selector === HEADING_SELECTOR) {
        return headings;
      }
      if (selector === "label[for]") {
        return labels;
      }
      if (selector === INTERACTIVE_SELECTOR) {
        return elements;
      }
      return [];
    },
    getElementById(id) {
      return byId[id] ?? null;
    },
  };
}

const FIXED_NOW = () => "2026-12-25T08:19:14.000Z";

describe("sensitive field detection", () => {
  it("flags password, OTP/2FA, and payment/card fields", () => {
    const cases = [
      makeElement("input", { attrs: { type: "password" } }),
      makeElement("input", { attrs: { type: "text", autocomplete: "new-password" } }),
      makeElement("input", { attrs: { type: "text", name: "user_password" } }),
      makeElement("input", { attrs: { type: "text", autocomplete: "one-time-code" } }),
      makeElement("input", { attrs: { type: "tel", name: "otp_code" } }),
      makeElement("input", { attrs: { type: "text", "aria-label": "Verification code" } }),
      makeElement("input", { attrs: { type: "text", id: "twoFa", "aria-label": "2FA token" } }),
      makeElement("input", { attrs: { type: "text", autocomplete: "billing cc-number" } }),
      makeElement("input", { attrs: { type: "text", name: "cardNumber" } }),
      makeElement("input", { attrs: { type: "text", name: "billing_cvv" } }),
      makeElement("input", { attrs: { type: "text", name: "cc-csc" } }),
      makeElement("input", { attrs: { type: "text", placeholder: "Expiration date" } }),
      makeElement("input", { attrs: { type: "text", name: "iban" } }),
    ];

    for (const el of cases) {
      const type = el.getAttribute("type") ?? "text";
      assert.equal(
        isSensitiveField(el, type, ""),
        true,
        `expected sensitive for ${el.getAttribute("name") ?? el.getAttribute("autocomplete") ?? el.getAttribute("aria-label") ?? el.getAttribute("placeholder") ?? type}`,
      );
    }
  });

  it("does not falsely flag non-sensitive lookalike fields", () => {
    const cases = [
      makeElement("input", { attrs: { type: "text", name: "passenger_name" } }),
      makeElement("input", { attrs: { type: "text", name: "experience" } }),
      makeElement("input", { attrs: { type: "search", placeholder: "Search docs" } }),
      makeElement("input", { attrs: { type: "email", name: "email" } }),
    ];

    for (const el of cases) {
      const type = el.getAttribute("type") ?? "text";
      assert.equal(isSensitiveField(el, type, ""), false);
    }
  });
});

describe("extractPageMap", () => {
  it("extracts headings, interactive elements, accessible names, and rounded bboxes", () => {
    const labelForEmail = makeElement("label", {
      attrs: { for: "email-input" },
      textContent: "  Work Email  ",
    });
    const refLabel = makeElement("span", {
      attrs: { id: "search-lbl" },
      textContent: "Site search",
    });
    const wrappingLabel = makeElement("label", {
      textContent: "Subscribe",
    });

    const emailInput = makeElement("input", {
      attrs: { id: "email-input", type: "email" },
      value: "alice@example.com",
    });
    const searchInput = makeElement("input", {
      attrs: { type: "search", "aria-labelledby": "search-lbl" },
      value: "hello",
    });
    const checkbox = makeElement("input", {
      attrs: { type: "checkbox" },
      parentElement: wrappingLabel,
      checked: true,
    });
    const select = makeElement("select", {
      attrs: { "aria-label": "Country" },
      selectedOptions: [{ text: "India", value: "IN" }],
    });
    const button = makeElement("button", { textContent: "Submit form" });
    const link = makeElement("a", {
      attrs: { href: "/docs", role: "link" },
      textContent: "Documentation",
    });
    const customTab = makeElement("div", {
      attrs: { role: "tab", "aria-label": "Overview" },
    });
    const hiddenEl = makeElement("button", {
      attrs: { hidden: "" },
      textContent: "Hidden",
    });
    const zeroSizeEl = makeElement("button", {
      textContent: "Zero",
      rect: { x: 0, y: 0, width: 0, height: 10 },
    });
    const ariaHiddenEl = makeElement("button", {
      attrs: { "aria-hidden": "true" },
      textContent: "Aria Hidden",
    });
    const styleHiddenEl = makeElement("button", {
      textContent: "Display None",
    });

    const headings = [
      makeElement("h1", { textContent: "Main Title" }),
      makeElement("h2", { textContent: "Section" }),
      makeElement("h3", { textContent: "Subsection" }),
      makeElement("h4", { textContent: "Ignored level 4" }),
      makeElement("h2", { attrs: { "aria-hidden": "true" }, textContent: "Hidden H2" }),
    ];

    const doc = makeDoc({
      title: "Demo Page",
      url: "https://example.com/demo",
      headings,
      labels: [labelForEmail],
      byId: { "search-lbl": refLabel },
      elements: [
        emailInput,
        searchInput,
        checkbox,
        select,
        button,
        link,
        customTab,
        hiddenEl,
        zeroSizeEl,
        ariaHiddenEl,
        styleHiddenEl,
        button, // duplicate should be skipped
      ],
    });

    const pageMap = extractPageMap(doc, {
      now: FIXED_NOW,
      getComputedStyle: (el) =>
        el === styleHiddenEl
          ? { display: "none", visibility: "visible", opacity: "1" }
          : { display: "block", visibility: "visible", opacity: "1" },
    });

    assert.equal(isPageMap(pageMap), true);
    assert.equal(pageMap.title, "Demo Page");
    assert.equal(pageMap.url, "https://example.com/demo");
    assert.equal(pageMap.captured_at, "2026-12-25T08:19:14.000Z");
    assert.equal(pageMap.truncated, false);
    assert.deepEqual(pageMap.headings, [
      { level: 1, text: "Main Title" },
      { level: 2, text: "Section" },
      { level: 3, text: "Subsection" },
    ]);

    assert.equal(pageMap.elements.length, 7);
    assert.deepEqual(pageMap.elements[0], {
      id: "e1",
      tag: "input",
      role: "textbox",
      name: "Work Email",
      input_type: "email",
      sensitive: false,
      value: "alice@example.com",
      bbox: { x: 10, y: 21, width: 120, height: 33 },
    });
    assert.equal(pageMap.elements[1].role, "searchbox");
    assert.equal(pageMap.elements[1].name, "Site search");
    assert.equal(pageMap.elements[1].value, "hello");
    assert.equal(pageMap.elements[2].role, "checkbox");
    assert.equal(pageMap.elements[2].name, "Subscribe");
    assert.equal(pageMap.elements[2].value, "checked");
    assert.equal(pageMap.elements[3].role, "combobox");
    assert.equal(pageMap.elements[3].value, "India");
    assert.equal(pageMap.elements[4].id, "e5");
    assert.equal(pageMap.elements[4].role, "button");
    assert.equal("value" in pageMap.elements[4], false);
    assert.equal(pageMap.elements[5].role, "link");
    assert.equal(pageMap.elements[6].role, "tab");
    assert.equal(pageMap.elements[6].name, "Overview");
  });

  it("completely omits value from password, OTP, and payment/card fields", () => {
    const passwordEl = makeElement("input", {
      attrs: { type: "password", name: "pw" },
      value: "super-secret-password",
    });
    const otpEl = makeElement("input", {
      attrs: { type: "text", autocomplete: "one-time-code" },
      value: "123456",
    });
    const cardEl = makeElement("input", {
      attrs: { type: "text", autocomplete: "cc-number" },
      value: "4111 1111 1111 1111",
    });
    const cvvEl = makeElement("input", {
      attrs: { type: "text", name: "cvv" },
      value: "999",
    });

    const doc = makeDoc({ elements: [passwordEl, otpEl, cardEl, cvvEl] });
    const pageMap = extractPageMap(doc, { now: FIXED_NOW });

    assert.equal(isPageMap(pageMap), true);
    assert.equal(pageMap.elements.length, 4);
    for (const el of pageMap.elements) {
      assert.equal(el.sensitive, true);
      assert.equal("value" in el, false);
    }

    const serialized = JSON.stringify(pageMap);
    assert.equal(serialized.includes("super-secret-password"), false);
    assert.equal(serialized.includes("123456"), false);
    assert.equal(serialized.includes("4111"), false);
    assert.equal(serialized.includes("999"), false);
  });

  it("truncates when caps are exceeded and sets truncated=true", () => {
    const headings = [
      makeElement("h1", { textContent: "One" }),
      makeElement("h2", { textContent: "Two" }),
    ];
    const elements = [
      makeElement("button", { textContent: "A" }),
      makeElement("button", { textContent: "B" }),
      makeElement("button", { textContent: "C" }),
    ];
    const doc = makeDoc({ headings, elements });

    const pageMap = extractPageMap(doc, {
      maxHeadings: 1,
      maxElements: 2,
      now: FIXED_NOW,
    });

    assert.equal(pageMap.headings.length, 1);
    assert.equal(pageMap.elements.length, 2);
    assert.equal(pageMap.truncated, true);
  });
});

describe("debounced MutationObserver", () => {
  it("collapses rapid mutations into one refresh call after debounce delay", () => {
    let triggerMutation = null;
    let disconnected = false;
    let observedTarget = null;
    let refreshCount = 0;
    let nextHandle = 1;
    const timers = new Map();

    const handle = createDebouncedObserver(
      "fake-root",
      () => {
        refreshCount += 1;
      },
      {
        delayMs: 250,
        observerFactory: (cb) => {
          triggerMutation = cb;
          return {
            observe(target) {
              observedTarget = target;
            },
            disconnect() {
              disconnected = true;
            },
          };
        },
        setTimeoutFn: (fn, ms) => {
          assert.equal(ms, 250);
          const id = nextHandle++;
          timers.set(id, fn);
          return id;
        },
        clearTimeoutFn: (id) => {
          timers.delete(id);
        },
      },
    );

    assert.equal(observedTarget, "fake-root");
    triggerMutation();
    triggerMutation();
    triggerMutation();

    assert.equal(timers.size, 1);
    assert.equal(refreshCount, 0);

    const [[pendingId, pendingFn]] = [...timers.entries()];
    timers.delete(pendingId);
    pendingFn();
    assert.equal(refreshCount, 1);

    triggerMutation();
    handle.disconnect();
    assert.equal(disconnected, true);
    assert.equal(timers.size, 0);
  });
});

describe("PageMap runtime type guards", () => {
  it("rejects sensitive elements that carry a value property", () => {
    const invalid = {
      ok: true,
      page_map: {
        url: "https://example.com",
        title: "Test",
        captured_at: "2026-12-25T08:19:14.000Z",
        headings: [],
        elements: [
          {
            id: "e1",
            tag: "input",
            role: "textbox",
            name: "Password",
            input_type: "password",
            sensitive: true,
            value: "leaked",
            bbox: { x: 0, y: 0, width: 100, height: 30 },
          },
        ],
        truncated: false,
      },
    };

    assert.equal(isPageMapMessageResponse(invalid), false);
    assert.equal(isPageMap(invalid.page_map), false);
  });

  it("accepts valid ok and error responses", () => {
    assert.equal(isPageMapMessageResponse({ ok: false, error: "blocked" }), true);
    assert.equal(
      isPageMapMessageResponse({
        ok: true,
        page_map: {
          url: "https://example.com",
          title: "Safe",
          captured_at: "2026-12-25T08:19:14.000Z",
          headings: [],
          elements: [],
          truncated: false,
        },
      }),
      true,
    );
  });
});
