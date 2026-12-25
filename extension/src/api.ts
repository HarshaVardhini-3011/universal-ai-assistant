import {
  type EchoRequest,
  type EchoResponse,
  type HealthResponse,
  isEchoResponse,
  isHealthResponse,
} from "./types.js";

export const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000";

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
