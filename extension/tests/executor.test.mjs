import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { executeAction } from "../dist/executor.js";
import {
  extractPageMapWithRefs,
  HEADING_SELECTOR,
  INTERACTIVE_SELECTOR,
} from "../dist/extractor.js";
import { isActionRequest, isActionResult } from "../dist/types.js";

function makeElement(tagName, opts = {}) {
  const attrs = opts.attrs ?? {};
  const calls = {
    clicked: 0,
    focused: 0,
    scrolled: [],
    events: [],
  };
  const el = {
    tagName: tagName.toUpperCase(),
    textContent: opts.textContent ?? "",
    parentElement: opts.parentElement ?? null,
    isConnected: opts.isConnected ?? true,
    disabled: opts.disabled ?? false,
    readOnly: opts.readOnly ?? false,
    style: opts.style ?? { outline: "", outlineOffset: "" },
    calls,
    getAttribute(name) {
      return Object.prototype.hasOwnProperty.call(attrs, name) ? attrs[name] : null;
    },
    hasAttribute(name) {
      return Object.prototype.hasOwnProperty.call(attrs, name);
    },
    getBoundingClientRect() {
      return opts.rect ?? { x: 10, y: 20, width: 120, height: 32 };
    },
    click() {
      calls.clicked += 1;
    },
    focus() {
      calls.focused += 1;
    },
    scrollIntoView(arg) {
      calls.scrolled.push(arg);
    },
    dispatchEvent(event) {
      calls.events.push(event.type);
      return true;
    },
  };
  if (opts.value !== undefined) {
    el.value = opts.value;
  }
  if (opts.options !== undefined) {
    el.options = opts.options;
  }
  return el;
}

function makeDoc({ title = "Action Test", url = "https://example.com/app", elements = [], labels = [] }) {
  return {
    title,
    location: { href: url },
    querySelectorAll(selector) {
      if (selector === HEADING_SELECTOR) {
        return [];
      }
      if (selector === "label[for]") {
        return labels;
      }
      if (selector === INTERACTIVE_SELECTOR) {
        return elements;
      }
      return [];
    },
    getElementById() {
      return null;
    },
  };
}

function makeClock() {
  let tick = 0;
  return () => `2026-12-25T08:30:0${tick++}.000Z`;
}

describe("action execution", () => {
  it("highlights temporarily and restores original inline outline", () => {
    const btn = makeElement("button", {
      textContent: "Save",
      style: { outline: "1px dotted blue", outlineOffset: "4px" },
    });
    const doc = makeDoc({ elements: [btn] });
    const now = makeClock();
    const snapshot = extractPageMapWithRefs(doc, { now });

    let scheduledFn = null;
    let scheduledMs = 0;

    const result = executeAction(
      { action: "highlight", target_id: "e1", duration_ms: 800 },
      snapshot,
      doc,
      {
        now,
        setTimeoutFn: (fn, ms) => {
          scheduledFn = fn;
          scheduledMs = ms;
          return 1;
        },
        clearTimeoutFn: () => {},
      },
    );

    assert.equal(isActionResult(result), true);
    assert.equal(result.ok, true);
    assert.equal(result.target_id, "e1");
    assert.equal(btn.style.outline, "2px solid #f59e0b");
    assert.equal(scheduledMs, 800);
    assert.notEqual(result.page_map.captured_at, snapshot.pageMap.captured_at);

    scheduledFn();
    assert.equal(btn.style.outline, "1px dotted blue");
    assert.equal(btn.style.outlineOffset, "4px");
  });

  it("scrolls target element into view and scrolls viewport", () => {
    const btn = makeElement("button", { textContent: "Next" });
    const doc = makeDoc({ elements: [btn] });
    const now = makeClock();
    const snapshot = extractPageMapWithRefs(doc, { now });

    const scrollByCalls = [];
    const scrollToCalls = [];
    const win = {
      innerHeight: 500,
      scrollBy: (opts) => scrollByCalls.push(opts),
      scrollTo: (opts) => scrollToCalls.push(opts),
    };

    const elRes = executeAction({ action: "scroll", target_id: "e1" }, snapshot, doc, {
      now,
      windowLike: win,
    });
    assert.equal(elRes.ok, true);
    assert.equal(btn.calls.scrolled.length, 1);

    const vpDown = executeAction(
      { action: "scroll", direction: "down", amount: 300 },
      snapshot,
      doc,
      { now, windowLike: win },
    );
    assert.equal(vpDown.ok, true);
    assert.equal(vpDown.target_id, undefined);
    assert.deepEqual(scrollByCalls[0], { top: 300, behavior: "instant" });

    const vpTop = executeAction({ action: "scroll", direction: "top" }, snapshot, doc, {
      now,
      windowLike: win,
    });
    assert.equal(vpTop.ok, true);
    assert.deepEqual(scrollToCalls[0], { top: 0, behavior: "instant" });
  });

  it("clicks enabled elements and rejects disabled elements", () => {
    const okBtn = makeElement("button", { textContent: "Go" });
    const disabledBtn = makeElement("button", { textContent: "Locked", disabled: true });
    const doc = makeDoc({ elements: [okBtn, disabledBtn] });
    const now = makeClock();
    const snapshot = extractPageMapWithRefs(doc, { now });

    const okRes = executeAction({ action: "click", target_id: "e1" }, snapshot, doc, { now });
    assert.equal(okRes.ok, true);
    assert.equal(okBtn.calls.clicked, 1);
    assert.equal(okBtn.calls.focused, 1);

    const errRes = executeAction({ action: "click", target_id: "e2" }, snapshot, doc, { now });
    assert.equal(errRes.ok, false);
    assert.match(errRes.error, /disabled/i);
    assert.equal(disabledBtn.calls.clicked, 0);
  });

  it("types into non-sensitive inputs and strictly blocks password/OTP/card fields", () => {
    const search = makeElement("input", { attrs: { type: "text" }, value: "old" });
    const password = makeElement("input", { attrs: { type: "password" }, value: "" });
    const otp = makeElement("input", {
      attrs: { type: "text", autocomplete: "one-time-code" },
      value: "",
    });
    const cardLabel = makeElement("label", {
      attrs: { for: "card-num" },
      textContent: "Credit card number",
    });
    const card = makeElement("input", {
      attrs: { id: "card-num", type: "text" },
      value: "",
    });

    const doc = makeDoc({ elements: [search, password, otp, card], labels: [cardLabel] });
    const now = makeClock();
    const snapshot = extractPageMapWithRefs(doc, { now });

    const okReplace = executeAction(
      { action: "type", target_id: "e1", text: "hello" },
      snapshot,
      doc,
      { now },
    );
    assert.equal(okReplace.ok, true);
    assert.equal(search.value, "hello");
    assert.deepEqual(search.calls.events, ["input", "change"]);

    const okAppend = executeAction(
      { action: "type", target_id: "e1", text: " world", clear: false },
      snapshot,
      doc,
      { now },
    );
    assert.equal(okAppend.ok, true);
    assert.equal(search.value, "hello world");

    for (const [id, secret, el] of [
      ["e2", "my-secret-pw", password],
      ["e3", "654321", otp],
      ["e4", "4111111111111111", card],
    ]) {
      const blocked = executeAction(
        { action: "type", target_id: id, text: secret },
        snapshot,
        doc,
        { now },
      );
      assert.equal(blocked.ok, false);
      assert.match(blocked.error, /sensitive/i);
      assert.equal(blocked.error.includes(secret), false);
      assert.equal(el.value, "");
    }
  });

  it("selects options by value or label and rejects invalid/disabled options", () => {
    const optUS = { value: "US", text: "United States", disabled: false, selected: false };
    const optIN = { value: "IN", text: "India", disabled: false, selected: false };
    const optXX = { value: "XX", text: "Disabled Country", disabled: true, selected: false };
    const select = makeElement("select", {
      attrs: { "aria-label": "Country" },
      options: [optUS, optIN, optXX],
      value: "US",
    });
    const doc = makeDoc({ elements: [select] });
    const now = makeClock();
    const snapshot = extractPageMapWithRefs(doc, { now });

    const byLabel = executeAction(
      { action: "select", target_id: "e1", value: "india" },
      snapshot,
      doc,
      { now },
    );
    assert.equal(byLabel.ok, true);
    assert.equal(select.value, "IN");
    assert.equal(optIN.selected, true);

    const disabledOpt = executeAction(
      { action: "select", target_id: "e1", value: "XX" },
      snapshot,
      doc,
      { now },
    );
    assert.equal(disabledOpt.ok, false);
    assert.match(disabledOpt.error, /disabled/i);

    const missingOpt = executeAction(
      { action: "select", target_id: "e1", value: "Mars" },
      snapshot,
      doc,
      { now },
    );
    assert.equal(missingOpt.ok, false);
    assert.match(missingOpt.error, /not found/i);
  });

  it("enforces scheme and same-origin guards on navigate and handles back/forward", () => {
    const doc = makeDoc({ url: "https://example.com/start" });
    const now = makeClock();
    const snapshot = extractPageMapWithRefs(doc, { now });

    const events = [];
    const nav = {
      assign: (url) => events.push(["assign", url]),
      back: () => events.push(["back"]),
      forward: () => events.push(["forward"]),
    };

    const sameOrigin = executeAction(
      { action: "navigate", target: "url", url: "/next" },
      snapshot,
      doc,
      { now, navigation: nav },
    );
    assert.equal(sameOrigin.ok, true);
    assert.deepEqual(events[0], ["assign", "https://example.com/next"]);

    const blockedCross = executeAction(
      { action: "navigate", target: "url", url: "https://other.example/x" },
      snapshot,
      doc,
      { now, navigation: nav },
    );
    assert.equal(blockedCross.ok, false);
    assert.match(blockedCross.error, /cross-origin/i);

    const allowedCross = executeAction(
      {
        action: "navigate",
        target: "url",
        url: "https://other.example/x",
        allow_cross_origin: true,
      },
      snapshot,
      doc,
      { now, navigation: nav },
    );
    assert.equal(allowedCross.ok, true);
    assert.deepEqual(events[1], ["assign", "https://other.example/x"]);

    const blockedJs = executeAction(
      {
        action: "navigate",
        target: "url",
        url: "javascript:alert(1)",
        allow_cross_origin: true,
      },
      snapshot,
      doc,
      { now, navigation: nav },
    );
    assert.equal(blockedJs.ok, false);
    assert.match(blockedJs.error, /scheme/i);

    assert.equal(
      executeAction({ action: "navigate", target: "back" }, snapshot, doc, {
        now,
        navigation: nav,
      }).ok,
      true,
    );
    assert.equal(
      executeAction({ action: "navigate", target: "forward" }, snapshot, doc, {
        now,
        navigation: nav,
      }).ok,
      true,
    );
    assert.deepEqual(events.slice(2), [["back"], ["forward"]]);
  });
});

describe("stale-ID handling and fresh PageMap guarantee", () => {
  it("rejects unknown, detached, and newly hidden IDs while returning fresh page_map", () => {
    const detachedBtn = makeElement("button", { textContent: "Gone" });
    const hiddenBtn = makeElement("button", { textContent: "Vanished" });
    const doc = makeDoc({ elements: [detachedBtn, hiddenBtn] });
    const now = makeClock();
    const snapshot = extractPageMapWithRefs(doc, { now });

    // Mutate DOM state after snapshot was taken.
    detachedBtn.isConnected = false;
    hiddenBtn.getBoundingClientRect = () => ({ x: 0, y: 0, width: 0, height: 0 });

    const updatedSnapshots = [];
    const unknownRes = executeAction({ action: "click", target_id: "e99" }, snapshot, doc, {
      now,
      onSnapshot: (s) => updatedSnapshots.push(s),
    });
    assert.equal(unknownRes.ok, false);
    assert.match(unknownRes.error, /unknown|stale/i);
    assert.equal(unknownRes.target_id, "e99");
    assert.equal(unknownRes.page_map.elements.length, 0);

    const detachedRes = executeAction({ action: "click", target_id: "e1" }, snapshot, doc, {
      now,
      onSnapshot: (s) => updatedSnapshots.push(s),
    });
    assert.equal(detachedRes.ok, false);
    assert.match(detachedRes.error, /stale|detached/i);

    const hiddenRes = executeAction({ action: "click", target_id: "e2" }, snapshot, doc, {
      now,
      onSnapshot: (s) => updatedSnapshots.push(s),
    });
    assert.equal(hiddenRes.ok, false);
    assert.match(hiddenRes.error, /visible/i);

    assert.equal(updatedSnapshots.length, 3);
    assert.notEqual(unknownRes.page_map.captured_at, snapshot.pageMap.captured_at);
  });
});

describe("action schema runtime guards", () => {
  it("validates ActionRequest and ActionResult strictly", () => {
    assert.equal(isActionRequest({ action: "click", target_id: "e1" }), true);
    assert.equal(isActionRequest({ action: "click", target_id: "e1", extra: 1 }), false);
    assert.equal(isActionRequest({ action: "scroll" }), false);
    assert.equal(
      isActionRequest({ action: "navigate", target: "url", url: "javascript:void(0)" }),
      false,
    );
    assert.equal(isActionRequest({ action: "type", target_id: "e1" }), false);

    const pageMap = {
      url: "https://example.com/",
      title: "T",
      captured_at: "2026-12-25T08:30:00Z",
      headings: [],
      elements: [],
      truncated: false,
    };

    assert.equal(isActionResult({ ok: true, action: "click", target_id: "e1", page_map: pageMap }), true);
    assert.equal(
      isActionResult({ ok: true, action: "click", error: "nope", page_map: pageMap }),
      false,
    );
    assert.equal(isActionResult({ ok: false, action: "click", page_map: pageMap }), false);
    assert.equal(
      isActionResult({ ok: false, action: "click", error: "failed", page_map: pageMap }),
      true,
    );
  });
});
