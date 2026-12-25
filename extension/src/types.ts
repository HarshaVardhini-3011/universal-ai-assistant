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

export type ActionType = "highlight" | "scroll" | "click" | "type" | "select" | "navigate";
export type ScrollDirection = "up" | "down" | "top" | "bottom";
export type NavigateTarget = "url" | "back" | "forward";

export interface HighlightAction {
  action: "highlight";
  target_id: string;
  duration_ms?: number;
}

export interface ScrollAction {
  action: "scroll";
  target_id?: string;
  direction?: ScrollDirection;
  amount?: number;
}

export interface ClickAction {
  action: "click";
  target_id: string;
}

export interface TypeAction {
  action: "type";
  target_id: string;
  text: string;
  clear?: boolean;
}

export interface SelectAction {
  action: "select";
  target_id: string;
  value: string;
}

export interface NavigateAction {
  action: "navigate";
  target: NavigateTarget;
  url?: string;
  allow_cross_origin?: boolean;
}

export type ActionRequest =
  | HighlightAction
  | ScrollAction
  | ClickAction
  | TypeAction
  | SelectAction
  | NavigateAction;

export interface ActionResult {
  ok: boolean;
  action: ActionType;
  target_id?: string;
  error?: string;
  page_map: PageMap;
}

export interface GetPageMapRequest {
  type: "GET_PAGE_MAP";
  refresh?: boolean;
}

export interface ExecuteActionMessage {
  type: "EXECUTE_ACTION";
  request: ActionRequest;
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
export const MAX_TYPE_TEXT_LENGTH = 10_000;
export const MAX_SELECT_VALUE_LENGTH = 500;
export const MAX_ERROR_LENGTH = 500;

const ACTION_TYPES: ReadonlySet<string> = new Set([
  "highlight",
  "scroll",
  "click",
  "type",
  "select",
  "navigate",
]);

const SCROLL_DIRECTIONS: ReadonlySet<string> = new Set(["up", "down", "top", "bottom"]);
const NAVIGATE_TARGETS: ReadonlySet<string> = new Set(["url", "back", "forward"]);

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

export function isElementId(value: unknown): value is string {
  return typeof value === "string" && ELEMENT_ID_PATTERN.test(value);
}

export function isAllowedNavigationUrl(rawUrl: string): boolean {
  const stripped = rawUrl.trim();
  if (stripped.length === 0 || stripped.length > MAX_URL_LENGTH) {
    return false;
  }
  for (let i = 0; i < stripped.length; i += 1) {
    const code = stripped.charCodeAt(i);
    if (code < 32 || code === 127) {
      return false;
    }
  }
  const schemeMatch = stripped.match(/^([a-zA-Z][a-zA-Z0-9+.-]*):/);
  if (schemeMatch !== null) {
    const scheme = schemeMatch[1]?.toLowerCase();
    return scheme === "http" || scheme === "https";
  }
  return true;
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
    !isElementId(id) ||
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

const HIGHLIGHT_KEYS = new Set(["action", "target_id", "duration_ms"]);
const SCROLL_KEYS = new Set(["action", "target_id", "direction", "amount"]);
const CLICK_KEYS = new Set(["action", "target_id"]);
const TYPE_KEYS = new Set(["action", "target_id", "text", "clear"]);
const SELECT_KEYS = new Set(["action", "target_id", "value"]);
const NAVIGATE_KEYS = new Set(["action", "target", "url", "allow_cross_origin"]);

export function isActionRequest(value: unknown): value is ActionRequest {
  if (!isRecord(value)) {
    return false;
  }
  const action = value["action"];
  if (typeof action !== "string") {
    return false;
  }

  switch (action) {
    case "highlight": {
      if (!hasOnlyKeys(value, HIGHLIGHT_KEYS) || !isElementId(value["target_id"])) {
        return false;
      }
      if (Object.prototype.hasOwnProperty.call(value, "duration_ms")) {
        const ms = value["duration_ms"];
        if (typeof ms !== "number" || !Number.isInteger(ms) || ms < 100 || ms > 10_000) {
          return false;
        }
      }
      return true;
    }

    case "scroll": {
      if (!hasOnlyKeys(value, SCROLL_KEYS)) {
        return false;
      }
      const hasTarget = Object.prototype.hasOwnProperty.call(value, "target_id");
      const hasDirection = Object.prototype.hasOwnProperty.call(value, "direction");
      if (!hasTarget && !hasDirection) {
        return false;
      }
      if (hasTarget && !isElementId(value["target_id"])) {
        return false;
      }
      if (
        hasDirection &&
        (typeof value["direction"] !== "string" || !SCROLL_DIRECTIONS.has(value["direction"]))
      ) {
        return false;
      }
      if (Object.prototype.hasOwnProperty.call(value, "amount")) {
        const amount = value["amount"];
        if (typeof amount !== "number" || !Number.isInteger(amount) || amount < 1 || amount > 5000) {
          return false;
        }
      }
      return true;
    }

    case "click": {
      return hasOnlyKeys(value, CLICK_KEYS) && isElementId(value["target_id"]);
    }

    case "type": {
      if (
        !hasOnlyKeys(value, TYPE_KEYS) ||
        !isElementId(value["target_id"]) ||
        !isBoundedString(value["text"], MAX_TYPE_TEXT_LENGTH)
      ) {
        return false;
      }
      if (
        Object.prototype.hasOwnProperty.call(value, "clear") &&
        typeof value["clear"] !== "boolean"
      ) {
        return false;
      }
      return true;
    }

    case "select": {
      return (
        hasOnlyKeys(value, SELECT_KEYS) &&
        isElementId(value["target_id"]) &&
        isBoundedString(value["value"], MAX_SELECT_VALUE_LENGTH)
      );
    }

    case "navigate": {
      if (!hasOnlyKeys(value, NAVIGATE_KEYS)) {
        return false;
      }
      const target = value["target"];
      if (typeof target !== "string" || !NAVIGATE_TARGETS.has(target)) {
        return false;
      }
      if (
        Object.prototype.hasOwnProperty.call(value, "allow_cross_origin") &&
        typeof value["allow_cross_origin"] !== "boolean"
      ) {
        return false;
      }
      const hasUrl = Object.prototype.hasOwnProperty.call(value, "url");
      if (target === "url") {
        return hasUrl && typeof value["url"] === "string" && isAllowedNavigationUrl(value["url"]);
      }
      return !hasUrl;
    }

    default:
      return false;
  }
}

const ACTION_RESULT_KEYS = new Set(["ok", "action", "target_id", "error", "page_map"]);

export function isActionResult(value: unknown): value is ActionResult {
  if (!isRecord(value) || !hasOnlyKeys(value, ACTION_RESULT_KEYS)) {
    return false;
  }
  const ok = value["ok"];
  const action = value["action"];
  const pageMap = value["page_map"];

  if (
    typeof ok !== "boolean" ||
    typeof action !== "string" ||
    !ACTION_TYPES.has(action) ||
    !isPageMap(pageMap)
  ) {
    return false;
  }

  if (
    Object.prototype.hasOwnProperty.call(value, "target_id") &&
    !isElementId(value["target_id"])
  ) {
    return false;
  }

  const hasError = Object.prototype.hasOwnProperty.call(value, "error");
  if (ok) {
    if (hasError) {
      return false;
    }
  } else {
    if (!hasError || !isNonEmptyString(value["error"], MAX_ERROR_LENGTH)) {
      return false;
    }
    if ((value["error"] as string).trim().length === 0) {
      return false;
    }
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
