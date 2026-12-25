import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { checkHealth, sendEcho } from "../dist/api.js";
import { isEchoResponse, isHealthResponse } from "../dist/types.js";

describe("schema type guards", () => {
  it("validates HealthResponse strictly", () => {
    assert.equal(isHealthResponse({ status: "ok" }), true);
    assert.equal(isHealthResponse({ status: "error" }), false);
    assert.equal(isHealthResponse({ status: "ok", extra: true }), false);
    assert.equal(isHealthResponse(null), false);
    assert.equal(isHealthResponse([]), false);
  });

  it("validates EchoResponse strictly", () => {
    assert.equal(isEchoResponse({ reply: "Echo: hi" }), true);
    assert.equal(isEchoResponse({ reply: 42 }), false);
    assert.equal(isEchoResponse({ reply: "hi", extra: 1 }), false);
    assert.equal(isEchoResponse({}), false);
    assert.equal(isEchoResponse("Echo: hi"), false);
  });
});

describe("api client", () => {
  it("sends POST /echo with JSON EchoRequest and parses EchoResponse", async () => {
    let capturedUrl = "";
    let capturedInit = undefined;

    const fakeFetch = async (url, init) => {
      capturedUrl = String(url);
      capturedInit = init;
      return new Response(JSON.stringify({ reply: "Echo: hello" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    };

    const result = await sendEcho("  hello  ", "http://127.0.0.1:8000", fakeFetch);

    assert.equal(capturedUrl, "http://127.0.0.1:8000/echo");
    assert.equal(capturedInit.method, "POST");
    assert.equal(capturedInit.headers["Content-Type"], "application/json");
    assert.equal(capturedInit.body, JSON.stringify({ message: "hello" }));
    assert.deepEqual(result, { reply: "Echo: hello" });
  });

  it("rejects empty or whitespace-only messages before calling fetch", async () => {
    let called = false;
    const fakeFetch = async () => {
      called = true;
      return new Response("{}", { status: 200 });
    };

    await assert.rejects(() => sendEcho("   ", "http://127.0.0.1:8000", fakeFetch), /empty/i);
    assert.equal(called, false);
  });

  it("throws on non-2xx responses", async () => {
    const fakeFetch = async () => new Response("bad request", { status: 422 });

    await assert.rejects(
      () => sendEcho("hi", "http://127.0.0.1:8000", fakeFetch),
      /status 422/,
    );
  });

  it("throws on invalid EchoResponse schema", async () => {
    const fakeFetch = async () =>
      new Response(JSON.stringify({ wrong: "shape" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });

    await assert.rejects(
      () => sendEcho("hi", "http://127.0.0.1:8000", fakeFetch),
      /invalid EchoResponse/i,
    );
  });

  it("checks GET /health and validates HealthResponse", async () => {
    const fakeFetch = async (url, init) => {
      assert.equal(String(url), "http://127.0.0.1:8000/health");
      assert.equal(init.method, "GET");
      return new Response(JSON.stringify({ status: "ok" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    };

    const result = await checkHealth("http://127.0.0.1:8000", fakeFetch);
    assert.deepEqual(result, { status: "ok" });
  });
});
