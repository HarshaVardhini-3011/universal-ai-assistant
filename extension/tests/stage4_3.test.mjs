import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { runAgentStepAsync } from "../dist/api.js";
import { isAgentJobCreated, isAgentJobStatus } from "../dist/types.js";

const SAMPLE_PAGE_MAP = {
  url: "https://example.org/",
  title: "T",
  captured_at: "2026-12-25T16:00:00Z",
  headings: [],
  elements: [],
  truncated: false,
};

describe("Stage 4.3 idempotency and interrupted job handling", () => {
  it("accepts reused and interrupted/needs_reconciliation fields strictly", () => {
    assert.equal(isAgentJobCreated({ job_id: "j1", status: "pending", reused: true }), true);
    assert.equal(isAgentJobCreated({ job_id: "j1", status: "pending", reused: "yes" }), false);
    assert.equal(
      isAgentJobStatus({
        job_id: "j1",
        status: "interrupted",
        error: "Backend restarted",
        needs_reconciliation: true,
      }),
      true,
    );
    assert.equal(
      isAgentJobStatus({
        job_id: "j1",
        status: "interrupted",
        needs_reconciliation: "true",
      }),
      false,
    );
  });

  it("sends Idempotency-Key header and fails loudly on interrupted jobs", async () => {
    let capturedKey = null;
    const fakeFetch = async (url, init) => {
      if (init.method === "POST") {
        capturedKey = init.headers["Idempotency-Key"];
        return new Response(
          JSON.stringify({ job_id: "j-int", status: "pending", reused: false }),
          { status: 202, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(
        JSON.stringify({
          job_id: "j-int",
          status: "interrupted",
          error: "Backend restarted; reconcile page state before retrying.",
          needs_reconciliation: true,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };

    await assert.rejects(
      () =>
        runAgentStepAsync(
          { goal: "Click button", page_map: SAMPLE_PAGE_MAP },
          "http://127.0.0.1:8000",
          fakeFetch,
          { idempotencyKey: "fixed-key-123", pollIntervalMs: 1, sleepFn: async () => {} },
        ),
      /reconcile/i,
    );
    assert.equal(capturedKey, "fixed-key-123");
  });
});
