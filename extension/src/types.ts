/**
 * TypeScript mirrors of the backend Pydantic JSON schemas (backend/app/schemas.py).
 */

export interface HealthResponse {
  status: "ok";
}

export interface EchoRequest {
  message: string;
}

export interface EchoResponse {
  reply: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isHealthResponse(value: unknown): value is HealthResponse {
  if (!isRecord(value)) {
    return false;
  }
  const keys = Object.keys(value);
  return keys.length === 1 && value["status"] === "ok";
}

export function isEchoResponse(value: unknown): value is EchoResponse {
  if (!isRecord(value)) {
    return false;
  }
  const keys = Object.keys(value);
  return keys.length === 1 && typeof value["reply"] === "string";
}
