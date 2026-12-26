import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { runAgentStepAsync } from "../dist/api.js";
import {
  extractPageMapWithRefs,
  HEADING_SELECTOR,
  INTERACTIVE_SELECTOR,
} from "../dist/extractor.js";
import { isAgentJobCreated, isAgentJobStatus, isAgentStepResponse } from "../dist/types.js";

function makeElement(tagName, opts = {}) {
  const attrs = opts.attrs ?? {};
  return {
    tagName: tagName.toUpperCase(),
    textContent: opts.textContent ?? "",
    parentElement: opts.parentElement ?? null,
    isConnected: true,
    value: opts.value,
    getAttribute(name) {
      return Object.prototype.hasOwnProperty.call(attrs, name) ? attrs[name] : null;
    },
    hasAttribute(name) {
      return Object.prototype.hasOwnProperty.call(attrs, name);
    },
    getBoundingClientRect() {
      return opts.rect ?? { x: 10, y: 20, width: 120, height: 32 };
    },
  };
}

describe("S4-DEF-01 accessible names for input buttons", () => {
  it("extracts value for submit/button/reset inputs while preserving ARIA precedence", () => {
    const submitBtn = makeElement("input", {
      attrs: { type: "submit", value: "Login" },
    });
    const ariaOverride = makeElement("input", {
      attrs: { type: "submit", value: "Raw Value", "aria-label": "Sign In Now" },
    });
    const buttonInput = makeElement("input", {
      attrs: { type: "button", value: "Cancel" },
    });
    const resetInput = makeElement("input", {
      attrs: { type: "reset", value: "Clear Form" },
    });
    const pwInput = makeElement("input", {
      attrs: { type: "password", value: "SecretPw!99" },
    });

    const doc = {
      title: "Login Test",
      location: { href: "https://example.org/login" },
      querySelectorAll(sel) {
        if (sel === HEADING_SELECTOR) return [];
        if (sel === "label[for]") return [];
        if (sel === INTERACTIVE_SELECTOR) {
          return [submitBtn, ariaOverride, buttonInput, resetInput, pwInput];
        }
        return [];
      },
      getElementById() {
        return null;
      },
    };

    const { pageMap } = extractPageMapWithRefs(doc, { now: () => "2026-12-25T15:00:00Z" });
    assert.equal(pageMap.elements[0].name, "Login");
    assert.equal(pageMap.elements[1].name, "Sign In Now");
    assert.equal(pageMap.elements[2].name, "Cancel");
    assert.equal(pageMap.elements[3].name, "Clear Form");
    // Password field must NEVER use value as accessible name or include value.
    assert.equal(pageMap.elements[4].name, "");
    assert.equal(pageMap.elements[4].sensitive, true);
    assert.equal("value" in pageMap.elements[4], false);
  });
});

describe("Guide mode and async job polling", () => {
  it("validates Guide mode responses strictly and rejects planned_action", () => {
    assert.equal(
      isAgentStepResponse({
        intent: "guide",
        status: "guide",
        step: 1,
        max_steps: 8,
        guide_steps: [{ step_number: 1, target_id: "e1", instruction: "Click Login." }],
      }),
      true,
    );

    assert.equal(
      isAgentStepResponse({
        intent: "guide",
        status: "guide",
        step: 1,
        max_steps: 8,
        guide_steps: [{ step_number: 1, instruction: "Click Login." }],
        planned_action: {
          action: { action: "click", target_id: "e1" },
          reason: "forbidden",
          requires_confirmation: false,
        },
      }),
      false,
    );

    assert.equal(isAgentJobCreated({ job_id: "abc123", status: "pending" }), true);
    assert.equal(isAgentJobStatus({ job_id: "abc123", status: "running" }), true);
  });

  it("submits async job, polls pending -> completed, and returns result", async () => {
    let polls = 0;
    const fakeFetch = async (url, init) => {
      if (init.method === "POST" && String(url).endsWith("/agent/step/async")) {
        return new Response(JSON.stringify({ job_id: "job1", status: "pending" }), {
          status: 202,
          headers: { "Content-Type": "application/json" },
        });
      }
      polls += 1;
      if (polls === 1) {
        return new Response(JSON.stringify({ job_id: "job1", status: "running" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          job_id: "job1",
          status: "completed",
          result: {
            intent: "guide",
            status: "guide",
            step: 1,
            max_steps: 8,
            guide_steps: [{ step_number: 1, target_id: "e1", instruction: "Click Login (e1)." }],
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };

    const res = await runAgentStepAsync(
      {
        goal: "Guide me to login",
        mode: "guide",
        page_map: {
          url: "https://example.org/",
          title: "T",
          captured_at: "2026-12-25T15:00:00Z",
          headings: [],
          elements: [],
          truncated: false,
        },
      },
      "http://127.0.0.1:8000",
      fakeFetch,
      { pollIntervalMs: 1, sleepFn: async () => {} },
    );

    assert.equal(polls, 2);
    assert.equal(res.status, "guide");
    assert.equal(res.guide_steps[0].target_id, "e1");
  });
});
