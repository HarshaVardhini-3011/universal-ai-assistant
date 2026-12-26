import {
  type AgentRequest,
  type AgentStepResponse,
  type EchoRequest,
  type EchoResponse,
  type HealthResponse,
  isAgentJobCreated,
  isAgentJobStatus,
  isAgentStepResponse,
  isEchoResponse,
  isHealthResponse,
} from "./types.js";

export const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000";

export function isSafeCitationUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

export async function checkHealth(
  baseUrl: string = DEFAULT_BACKEND_URL,
  fetchFn: typeof fetch = fetch,
): Promise<HealthResponse> {
  const response = await fetchFn(`${baseUrl}/health`, {
    method: "GET",
  });

  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}`);
  }

  const data: unknown = await response.json();
  if (!isHealthResponse(data)) {
    throw new Error("Backend returned an invalid HealthResponse payload");
  }

  return data;
}

export async function sendEcho(
  message: string,
  baseUrl: string = DEFAULT_BACKEND_URL,
  fetchFn: typeof fetch = fetch,
): Promise<EchoResponse> {
  const trimmed = message.trim();
  if (trimmed.length === 0) {
    throw new Error("Message must not be empty");
  }

  const payload: EchoRequest = { message: trimmed };
  const response = await fetchFn(`${baseUrl}/echo`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    throw new Error(`Echo request failed with status ${response.status}`);
  }

  const data: unknown = await response.json();
  if (!isEchoResponse(data)) {
    throw new Error("Backend returned an invalid EchoResponse payload");
  }

  return data;
}

export interface AsyncPollOptions {
  pollIntervalMs?: number;
  maxWaitMs?: number;
  idempotencyKey?: string;
  signal?: AbortSignal;
  sleepFn?: (ms: number, signal?: AbortSignal) => Promise<void>;
}

function generateIdempotencyKey(): string {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return `step-${globalThis.crypto.randomUUID()}`;
  }
  return `step-${Date.now()}-${Math.random().toString(36).slice(2, 12)}`;
}

function defaultSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = globalThis.setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = (): void => {
      globalThis.clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export async function runAgentStepAsync(
  request: AgentRequest,
  baseUrl: string = DEFAULT_BACKEND_URL,
  fetchFn: typeof fetch = fetch,
  options: AsyncPollOptions = {},
): Promise<AgentStepResponse> {
  if (request.goal.trim().length === 0) {
    throw new Error("Goal must not be empty");
  }
  const pollIntervalMs = options.pollIntervalMs ?? 400;
  const maxWaitMs = options.maxWaitMs ?? 150_000;
  const sleepFn = options.sleepFn ?? defaultSleep;
  const idempotencyKey = options.idempotencyKey ?? generateIdempotencyKey();
  const startTime = Date.now();

  const fetchInit: RequestInit = {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Idempotency-Key": idempotencyKey,
    },
    body: JSON.stringify(request),
  };
  if (options.signal !== undefined) {
    fetchInit.signal = options.signal;
  }

  const createResp = await fetchFn(`${baseUrl}/agent/step/async`, fetchInit);
  if (!createResp.ok) {
    throw new Error(`Failed to submit async agent job (status ${createResp.status})`);
  }

  const createdData: unknown = await createResp.json();
  if (!isAgentJobCreated(createdData)) {
    throw new Error("Backend returned an invalid AgentJobCreated payload");
  }

  const jobId = createdData.job_id;
  while (Date.now() - startTime < maxWaitMs) {
    if (options.signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
    const pollInit: RequestInit = { method: "GET" };
    if (options.signal !== undefined) {
      pollInit.signal = options.signal;
    }
    const pollResp = await fetchFn(`${baseUrl}/agent/jobs/${encodeURIComponent(jobId)}`, pollInit);
    if (!pollResp.ok) {
      throw new Error(`Agent job poll failed with status ${pollResp.status}`);
    }
    const statusData: unknown = await pollResp.json();
    if (!isAgentJobStatus(statusData)) {
      throw new Error("Backend returned an invalid AgentJobStatus payload");
    }
    if (statusData.status === "completed" && statusData.result !== undefined) {
      return statusData.result;
    }
    if (statusData.status === "failed") {
      throw new Error(statusData.error ?? "Agent job failed");
    }
    if (statusData.status === "interrupted") {
      throw new Error(
        statusData.error ??
          "Agent job was interrupted by a backend restart; reconcile page state before retrying.",
      );
    }
    await sleepFn(pollIntervalMs, options.signal);
  }

  throw new Error(`Timed out waiting for agent job ${jobId}`);
}

export async function sendAgentStep(
  request: AgentRequest,
  baseUrl: string = DEFAULT_BACKEND_URL,
  fetchFn: typeof fetch = fetch,
): Promise<AgentStepResponse> {
  if (request.goal.trim().length === 0) {
    throw new Error("Goal must not be empty");
  }

  const response = await fetchFn(`${baseUrl}/agent/step`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    let detail = "";
    try {
      const errBody: unknown = await response.json();
      if (
        typeof errBody === "object" &&
        errBody !== null &&
        typeof (errBody as Record<string, unknown>)["detail"] === "string"
      ) {
        detail = `: ${(errBody as Record<string, unknown>)["detail"] as string}`;
      }
    } catch {
      // Ignore non-JSON error body.
    }
    throw new Error(`Agent step failed with status ${response.status}${detail}`);
  }

  const data: unknown = await response.json();
  if (!isAgentStepResponse(data)) {
    throw new Error("Backend returned an invalid AgentStepResponse payload");
  }

  return data;
}
