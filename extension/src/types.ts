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

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Heading {
  level: 1 | 2 | 3;
  text: string;
}

export interface InteractiveElement {
  id: string;
  tag: string;
  role: string;
  name: string;
  input_type: string | null;
  sensitive: boolean;
  value?: string | null;
  bbox: BoundingBox;
}

export interface PageMap {
  url: string;
  title: string;
  captured_at: string;
  headings: Heading[];
  elements: InteractiveElement[];
  truncated: boolean;
}

export interface GetPageMapRequest {
  type: "GET_PAGE_MAP";
  refresh?: boolean;
}

export type PageMapMessageResponse =
  | { ok: true; page_map: PageMap }
  | { ok: false; error: string };

export const ELEMENT_ID_PATTERN = /^e[1-9]\d*$/;
export const MAX_HEADINGS = 100;
export const MAX_ELEMENTS = 300;
export const MAX_TITLE_LENGTH = 500;
export const MAX_URL_LENGTH = 2048;
export const MAX_HEADING_LENGTH = 300;
export const MAX_NAME_LENGTH = 200;
export const MAX_VALUE_LENGTH = 200;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasOnlyKeys(obj: Record<string, unknown>, allowed: ReadonlySet<string>): boolean {
  return Object.keys(obj).every((key) => allowed.has(key));
}

function isNonEmptyString(value: unknown, maxLen: number): value is string {
  return typeof value === "string" && value.length >= 1 && value.length <= maxLen;
}

function isBoundedString(value: unknown, maxLen: number): value is string {
  return typeof value === "string" && value.length <= maxLen;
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

const BBOX_KEYS = new Set(["x", "y", "width", "height"]);

export function isBoundingBox(value: unknown): value is BoundingBox {
  if (!isRecord(value) || !hasOnlyKeys(value, BBOX_KEYS)) {
    return false;
  }
  const { x, y, width, height } = value;
  return (
    typeof x === "number" &&
    Number.isFinite(x) &&
    typeof y === "number" &&
    Number.isFinite(y) &&
    typeof width === "number" &&
    Number.isFinite(width) &&
    width >= 0 &&
    typeof height === "number" &&
    Number.isFinite(height) &&
    height >= 0
  );
}

const HEADING_KEYS = new Set(["level", "text"]);

export function isHeading(value: unknown): value is Heading {
  if (!isRecord(value) || !hasOnlyKeys(value, HEADING_KEYS)) {
    return false;
  }
  const level = value["level"];
  const text = value["text"];
  return (level === 1 || level === 2 || level === 3) && isBoundedString(text, MAX_HEADING_LENGTH);
}

const ELEMENT_KEYS = new Set([
  "id",
  "tag",
  "role",
  "name",
  "input_type",
  "sensitive",
  "value",
  "bbox",
]);

export function isInteractiveElement(value: unknown): value is InteractiveElement {
  if (!isRecord(value) || !hasOnlyKeys(value, ELEMENT_KEYS)) {
    return false;
  }

  const id = value["id"];
  const tag = value["tag"];
  const role = value["role"];
  const name = value["name"];
  const inputType = value["input_type"];
  const sensitive = value["sensitive"];
  const bbox = value["bbox"];

  if (
    typeof id !== "string" ||
    !ELEMENT_ID_PATTERN.test(id) ||
    !isNonEmptyString(tag, 40) ||
    !isNonEmptyString(role, 40) ||
    !isBoundedString(name, MAX_NAME_LENGTH) ||
    !(inputType === null || isBoundedString(inputType, 40)) ||
    typeof sensitive !== "boolean" ||
    !isBoundingBox(bbox)
  ) {
    return false;
  }

  if (Object.prototype.hasOwnProperty.call(value, "value")) {
    if (sensitive) {
      return false;
    }
    const fieldValue = value["value"];
    if (!(fieldValue === null || isBoundedString(fieldValue, MAX_VALUE_LENGTH))) {
      return false;
    }
  }

  return true;
}

const PAGE_MAP_KEYS = new Set([
  "url",
  "title",
  "captured_at",
  "headings",
  "elements",
  "truncated",
]);

export function isPageMap(value: unknown): value is PageMap {
  if (!isRecord(value) || !hasOnlyKeys(value, PAGE_MAP_KEYS)) {
    return false;
  }

  const url = value["url"];
  const title = value["title"];
  const capturedAt = value["captured_at"];
  const headings = value["headings"];
  const elements = value["elements"];
  const truncated = value["truncated"];

  if (
    !isNonEmptyString(url, MAX_URL_LENGTH) ||
    !isBoundedString(title, MAX_TITLE_LENGTH) ||
    !isNonEmptyString(capturedAt, 64) ||
    typeof truncated !== "boolean" ||
    !Array.isArray(headings) ||
    headings.length > MAX_HEADINGS ||
    !headings.every(isHeading) ||
    !Array.isArray(elements) ||
    elements.length > MAX_ELEMENTS ||
    !elements.every(isInteractiveElement)
  ) {
    return false;
  }

  return true;
}

const RESPONSE_OK_KEYS = new Set(["ok", "page_map"]);
const RESPONSE_ERR_KEYS = new Set(["ok", "error"]);

export function isPageMapMessageResponse(value: unknown): value is PageMapMessageResponse {
  if (!isRecord(value)) {
    return false;
  }
  if (value["ok"] === true) {
    return hasOnlyKeys(value, RESPONSE_OK_KEYS) && isPageMap(value["page_map"]);
  }
  if (value["ok"] === false) {
    return hasOnlyKeys(value, RESPONSE_ERR_KEYS) && typeof value["error"] === "string";
  }
  return false;
}
