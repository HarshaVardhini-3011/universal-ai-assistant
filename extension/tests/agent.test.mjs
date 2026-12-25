import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { isSafeCitationUrl, sendAgentStep } from "../dist/api.js";
import { isAgentStepResponse } from "../dist/types.js";

const SAMPLE_PAGE_MAP = {
  url: "https://example.com/",
  title: "Example",
  captured_at: "2026-12-25T09:30:00Z",
  headings: [],
  elements: [],
  truncated: false,
};

describe("isAgentStepResponse", () => {
  it("accepts valid act, confirm, answer, clarify, and stop payloads", () => {
    assert.equal(
      isAgentStepResponse({
        intent: "navigate_or_act",
        status: "act",
        step: 1,
        max_steps: 8,
        planned_action: {
          action: { action: "click", target_id: "e1" },
          reason: "Open next page",
          requires_confirmation: false,
        },
      }),
      true,
    );

    assert.equal(
      isAgentStepResponse({
        intent: "navigate_or_act",
        status: "confirm",
        step: 1,
        max_steps: 8,
        planned_action: {
          action: { action: "click", target_id: "e2" },
          reason: "Delete account",
          requires_confirmation: true,
          confirmation_prompt: "Confirm delete?",
        },
      }),
      true,
    );

    assert.equal(
      isAgentStepResponse({
        intent: "ask_site",
        status: "answer",
        step: 1,
        max_steps: 8,
        final_answer: {
          answer: "Refunds within 30 days. [1]",
          abstained: false,
          confidence: 0.78,
          citations: [{ id: 1, url: "https://example.com/refunds", title: "Refunds" }],
        },
      }),
      true,
    );

    assert.equal(
      isAgentStepResponse({
        intent: "clarify",
        status: "clarify",
        step: 1,
        max_steps: 8,
        clarification_question: "Which item did you mean?",
      }),
      true,
    );

    assert.equal(
      isAgentStepResponse({
        intent: "navigate_or_act",
        status: "stop",
        step: 8,
        max_steps: 8,
        error: "Reached maximum allowed steps (8)",
      }),
      true,
    );
  });

  it("rejects malformed or inconsistent payloads", () => {
    assert.equal(
      isAgentStepResponse({
        intent: "navigate_or_act",
        status: "act",
        step: 1,
        max_steps: 8,
      }),
      false,
    );

    assert.equal(
      isAgentStepResponse({
        intent: "navigate_or_act",
        status: "confirm",
        step: 1,
        max_steps: 8,
        planned_action: {
          action: { action: "click", target_id: "e1" },
          reason: "Delete",
          requires_confirmation: false,
        },
      }),
      false,
    );

    assert.equal(
      isAgentStepResponse({
        intent: "ask_site",
        status: "answer",
        step: 1,
        max_steps: 8,
        extra: true,
        final_answer: {
          answer: "Hi",
          abstained: false,
          confidence: 0.5,
          citations: [],
        },
      }),
      false,
    );
  });
});

describe("sendAgentStep and citation safety", () => {
  it("posts AgentRequest to /agent/step and validates response", async () => {
    let capturedUrl = "";
    let capturedMethod = "";
    const fakeFetch = async (url, init) => {
      capturedUrl = String(url);
      capturedMethod = init.method;
      return new Response(
        JSON.stringify({
          intent: "ask_site",
          status: "answer",
          step: 1,
          max_steps: 8,
          final_answer: {
            answer: "I could not find this on the site",
            abstained: true,
            confidence: 0.1,
            citations: [],
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };

    const res = await sendAgentStep(
      { goal: "What is the refund policy?", page_map: SAMPLE_PAGE_MAP },
      "http://127.0.0.1:8000",
      fakeFetch,
    );
    assert.equal(capturedUrl, "http://127.0.0.1:8000/agent/step");
    assert.equal(capturedMethod, "POST");
    assert.equal(res.status, "answer");
    assert.equal(res.final_answer.abstained, true);
  });

  it("surfaces backend detail on non-2xx and rejects invalid response shapes", async () => {
    const errFetch = async () =>
      new Response(JSON.stringify({ detail: "Ollama is offline" }), {
        status: 503,
        headers: { "Content-Type": "application/json" },
      });
    await assert.rejects(
      () => sendAgentStep({ goal: "Click Next", page_map: SAMPLE_PAGE_MAP }, "http://127.0.0.1:8000", errFetch),
      /503.*Ollama is offline/,
    );

    const badShapeFetch = async () =>
      new Response(JSON.stringify({ status: "bogus" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    await assert.rejects(
      () => sendAgentStep({ goal: "Click Next", page_map: SAMPLE_PAGE_MAP }, "http://127.0.0.1:8000", badShapeFetch),
      /invalid AgentStepResponse/i,
    );
  });

  it("allows only http and https citation URLs", () => {
    assert.equal(isSafeCitationUrl("https://example.com/docs"), true);
    assert.equal(isSafeCitationUrl("http://127.0.0.1:8000/page"), true);
    assert.equal(isSafeCitationUrl("javascript:alert(1)"), false);
    assert.equal(isSafeCitationUrl("data:text/html,hi"), false);
    assert.equal(isSafeCitationUrl("not a url"), false);
  });
});
