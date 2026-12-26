import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { isAgentStepResponse, isConversationContext } from "../dist/types.js";

describe("Stage 6.2 ConversationContext strict type guards", () => {
  it("validates bounded ConversationContext and updated_context payloads", () => {
    const ctx = {
      session_origin: "https://shop.example",
      active_task: "Inspect backpack",
      visited_pages: [
        { url: "https://shop.example/", title: "Home", origin: "https://shop.example" },
      ],
      completed_steps: ["click: Add Backpack"],
      last_entity: {
        name: "Sauce Labs Backpack",
        role: "button",
        price: "$29.99",
        source_url: "https://shop.example/inventory",
      },
      pending_clarification: null,
      last_answer_summary: "Price is $29.99",
      last_interrupted_step: null,
    };
    assert.equal(isConversationContext(ctx), true);

    const resp = {
      intent: "ask_site",
      status: "answer",
      step: 1,
      max_steps: 8,
      final_answer: {
        answer: "The displayed price for 'Sauce Labs Backpack' is $29.99.",
        abstained: false,
        confidence: 1.0,
        citations: [],
      },
      updated_context: ctx,
    };
    assert.equal(isAgentStepResponse(resp), true);
  });

  it("rejects unknown fields and oversized visited_pages", () => {
    assert.equal(isConversationContext({ extra: true }), false);
    const tooManyPages = Array.from({ length: 11 }, (_, i) => ({
      url: `https://shop.example/p${i}`,
      title: `P${i}`,
      origin: "https://shop.example",
    }));
    assert.equal(isConversationContext({ visited_pages: tooManyPages }), false);
  });
});
