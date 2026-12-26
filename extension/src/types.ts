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
  context?: string | null;
  price?: string | null;
  is_external?: boolean | null;
  bbox: BoundingBox;
}

export interface PageMap {
  url: string;
  title: string;
  captured_at: string;
  headings: Heading[];
  elements: InteractiveElement[];
  page_subject?: string | null;
  page_price?: string | null;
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

export type IntentType = "ask_site" | "guide" | "navigate_or_act" | "hybrid_task" | "clarify";
export type AgentMode = "auto" | "answer" | "guide" | "act";
export type AgentStepStatus = "act" | "guide" | "confirm" | "answer" | "clarify" | "stop";
export type JobState = "pending" | "running" | "completed" | "failed" | "interrupted";

export interface ActionHistoryItem {
  step: number;
  action: ActionRequest;
  ok: boolean;
  error?: string;
}

export interface GuideStep {
  step_number: number;
  target_id?: string;
  instruction: string;
}

export interface VisitedPageRef {
  url: string;
  title: string;
  origin: string;
}

export interface FocusedEntity {
  name: string;
  role: string;
  price?: string | null;
  url?: string | null;
  source_url: string;
}

export interface ConversationContext {
  session_origin?: string | null;
  active_task?: string | null;
  visited_pages?: VisitedPageRef[];
  completed_steps?: string[];
  last_entity?: FocusedEntity | null;
  pending_clarification?: string | null;
  last_answer_summary?: string | null;
  last_interrupted_step?: string | null;
}

export interface AgentRequest {
  goal: string;
  page_map: PageMap;
  mode?: AgentMode;
  step?: number;
  max_steps?: number;
  max_retries?: number;
  history?: ActionHistoryItem[];
  context?: ConversationContext;
  confirmed?: boolean;
  domain?: string;
  intent_override?: IntentType;
}

export interface PlannedAction {
  action: ActionRequest;
  reason: string;
  requires_confirmation: boolean;
  confirmation_prompt?: string;
}

export interface Citation {
  id: number;
  url: string;
  title: string;
}

export interface RetrievedChunk {
  chunk_id: string;
  url: string;
  title: string;
  chunk_index: number;
  text: string;
  dense_score: number;
  bm25_score: number;
  score: number;
}

export interface FinalAnswer {
  answer: string;
  abstained: boolean;
  confidence: number;
  citations: Citation[];
}

export interface AgentStepResponse {
  intent: IntentType;
  status: AgentStepStatus;
  step: number;
  max_steps: number;
  planned_action?: PlannedAction;
  guide_steps?: GuideStep[];
  final_answer?: FinalAnswer;
  clarification_question?: string;
  retrieved_chunks?: RetrievedChunk[];
  updated_context?: ConversationContext;
  error?: string;
}

export interface AgentJobCreated {
  job_id: string;
  status: JobState;
  reused?: boolean;
}

export interface AgentJobStatus {
  job_id: string;
  status: JobState;
  result?: AgentStepResponse;
  error?: string;
  needs_reconciliation?: boolean;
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
export const MAX_CONTEXT_LENGTH = 120;
export const MAX_PRICE_LENGTH = 32;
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
  "context",
  "price",
  "is_external",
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

  if (Object.prototype.hasOwnProperty.call(value, "context")) {
    const ctxVal = value["context"];
    if (!(ctxVal === null || isBoundedString(ctxVal, MAX_CONTEXT_LENGTH))) {
      return false;
    }
  }

  if (Object.prototype.hasOwnProperty.call(value, "price")) {
    const priceVal = value["price"];
    if (!(priceVal === null || isBoundedString(priceVal, MAX_PRICE_LENGTH))) {
      return false;
    }
  }

  if (Object.prototype.hasOwnProperty.call(value, "is_external")) {
    const extVal = value["is_external"];
    if (!(extVal === null || typeof extVal === "boolean")) {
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
  "page_subject",
  "page_price",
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

  if (Object.prototype.hasOwnProperty.call(value, "page_subject")) {
    const subjVal = value["page_subject"];
    if (!(subjVal === null || isBoundedString(subjVal, MAX_CONTEXT_LENGTH))) {
      return false;
    }
  }

  if (Object.prototype.hasOwnProperty.call(value, "page_price")) {
    const priceVal = value["page_price"];
    if (!(priceVal === null || isBoundedString(priceVal, MAX_PRICE_LENGTH))) {
      return false;
    }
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

const INTENT_TYPES: ReadonlySet<string> = new Set([
  "ask_site",
  "guide",
  "navigate_or_act",
  "hybrid_task",
  "clarify",
]);
const AGENT_STEP_STATUSES: ReadonlySet<string> = new Set([
  "act",
  "guide",
  "confirm",
  "answer",
  "clarify",
  "stop",
]);
const JOB_STATES: ReadonlySet<string> = new Set([
  "pending",
  "running",
  "completed",
  "failed",
  "interrupted",
]);
const GUIDE_STEP_KEYS = new Set(["step_number", "target_id", "instruction"]);
const JOB_CREATED_KEYS = new Set(["job_id", "status", "reused"]);
const JOB_STATUS_KEYS = new Set(["job_id", "status", "result", "error", "needs_reconciliation"]);
const CITATION_KEYS = new Set(["id", "url", "title"]);
const CHUNK_KEYS = new Set([
  "chunk_id",
  "url",
  "title",
  "chunk_index",
  "text",
  "dense_score",
  "bm25_score",
  "score",
]);
const PLANNED_ACTION_KEYS = new Set([
  "action",
  "reason",
  "requires_confirmation",
  "confirmation_prompt",
]);
const FINAL_ANSWER_KEYS = new Set(["answer", "abstained", "confidence", "citations"]);
const AGENT_STEP_RESPONSE_KEYS = new Set([
  "intent",
  "status",
  "step",
  "max_steps",
  "planned_action",
  "guide_steps",
  "final_answer",
  "clarification_question",
  "retrieved_chunks",
  "updated_context",
  "error",
]);
const VISITED_PAGE_KEYS = new Set(["url", "title", "origin"]);
const FOCUSED_ENTITY_KEYS = new Set(["name", "role", "price", "url", "source_url"]);
const CONVERSATION_CONTEXT_KEYS = new Set([
  "session_origin",
  "active_task",
  "visited_pages",
  "completed_steps",
  "last_entity",
  "pending_clarification",
  "last_answer_summary",
  "last_interrupted_step",
]);

export function isVisitedPageRef(value: unknown): value is VisitedPageRef {
  if (!isRecord(value) || !hasOnlyKeys(value, VISITED_PAGE_KEYS)) {
    return false;
  }
  return (
    isNonEmptyString(value["url"], MAX_URL_LENGTH) &&
    isBoundedString(value["title"], MAX_TITLE_LENGTH) &&
    isNonEmptyString(value["origin"], 255)
  );
}

export function isFocusedEntity(value: unknown): value is FocusedEntity {
  if (!isRecord(value) || !hasOnlyKeys(value, FOCUSED_ENTITY_KEYS)) {
    return false;
  }
  if (
    !isNonEmptyString(value["name"], MAX_NAME_LENGTH) ||
    !isBoundedString(value["role"], 40) ||
    !isNonEmptyString(value["source_url"], MAX_URL_LENGTH)
  ) {
    return false;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "price") &&
    value["price"] !== null &&
    !isBoundedString(value["price"], MAX_PRICE_LENGTH)
  ) {
    return false;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "url") &&
    value["url"] !== null &&
    !isBoundedString(value["url"], MAX_URL_LENGTH)
  ) {
    return false;
  }
  return true;
}

export function isConversationContext(value: unknown): value is ConversationContext {
  if (!isRecord(value) || !hasOnlyKeys(value, CONVERSATION_CONTEXT_KEYS)) {
    return false;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "session_origin") &&
    value["session_origin"] !== null &&
    !isBoundedString(value["session_origin"], 255)
  ) {
    return false;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "active_task") &&
    value["active_task"] !== null &&
    !isBoundedString(value["active_task"], 500)
  ) {
    return false;
  }
  if (Object.prototype.hasOwnProperty.call(value, "visited_pages")) {
    const pages = value["visited_pages"];
    if (!Array.isArray(pages) || pages.length > 10 || !pages.every(isVisitedPageRef)) {
      return false;
    }
  }
  if (Object.prototype.hasOwnProperty.call(value, "completed_steps")) {
    const steps = value["completed_steps"];
    if (
      !Array.isArray(steps) ||
      steps.length > 12 ||
      !steps.every((s) => isBoundedString(s, 200))
    ) {
      return false;
    }
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "last_entity") &&
    value["last_entity"] !== null &&
    !isFocusedEntity(value["last_entity"])
  ) {
    return false;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "pending_clarification") &&
    value["pending_clarification"] !== null &&
    !isBoundedString(value["pending_clarification"], 500)
  ) {
    return false;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "last_answer_summary") &&
    value["last_answer_summary"] !== null &&
    !isBoundedString(value["last_answer_summary"], 600)
  ) {
    return false;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "last_interrupted_step") &&
    value["last_interrupted_step"] !== null &&
    !isBoundedString(value["last_interrupted_step"], 300)
  ) {
    return false;
  }
  return true;
}

export function isGuideStep(value: unknown): value is GuideStep {
  if (!isRecord(value) || !hasOnlyKeys(value, GUIDE_STEP_KEYS)) {
    return false;
  }
  const num = value["step_number"];
  if (
    typeof num !== "number" ||
    !Number.isInteger(num) ||
    num < 1 ||
    num > 20 ||
    !isNonEmptyString(value["instruction"], 400)
  ) {
    return false;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "target_id") &&
    !isElementId(value["target_id"])
  ) {
    return false;
  }
  return true;
}

export function isAgentJobCreated(value: unknown): value is AgentJobCreated {
  if (!isRecord(value) || !hasOnlyKeys(value, JOB_CREATED_KEYS)) {
    return false;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "reused") &&
    typeof value["reused"] !== "boolean"
  ) {
    return false;
  }
  return (
    isNonEmptyString(value["job_id"], 64) &&
    typeof value["status"] === "string" &&
    JOB_STATES.has(value["status"])
  );
}

export function isAgentJobStatus(value: unknown): value is AgentJobStatus {
  if (!isRecord(value) || !hasOnlyKeys(value, JOB_STATUS_KEYS)) {
    return false;
  }
  if (
    !isNonEmptyString(value["job_id"], 64) ||
    typeof value["status"] !== "string" ||
    !JOB_STATES.has(value["status"])
  ) {
    return false;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "result") &&
    !isAgentStepResponse(value["result"])
  ) {
    return false;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "error") &&
    !isBoundedString(value["error"], MAX_ERROR_LENGTH)
  ) {
    return false;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "needs_reconciliation") &&
    typeof value["needs_reconciliation"] !== "boolean"
  ) {
    return false;
  }
  return true;
}

export function isCitation(value: unknown): value is Citation {
  if (!isRecord(value) || !hasOnlyKeys(value, CITATION_KEYS)) {
    return false;
  }
  const id = value["id"];
  return (
    typeof id === "number" &&
    Number.isInteger(id) &&
    id >= 1 &&
    isNonEmptyString(value["url"], MAX_URL_LENGTH) &&
    isBoundedString(value["title"], MAX_TITLE_LENGTH)
  );
}

export function isRetrievedChunk(value: unknown): value is RetrievedChunk {
  if (!isRecord(value) || !hasOnlyKeys(value, CHUNK_KEYS)) {
    return false;
  }
  const { chunk_index, dense_score, bm25_score, score } = value;
  return (
    isNonEmptyString(value["chunk_id"], 128) &&
    isNonEmptyString(value["url"], MAX_URL_LENGTH) &&
    isBoundedString(value["title"], MAX_TITLE_LENGTH) &&
    typeof chunk_index === "number" &&
    Number.isInteger(chunk_index) &&
    chunk_index >= 0 &&
    typeof value["text"] === "string" &&
    typeof dense_score === "number" &&
    dense_score >= 0 &&
    dense_score <= 1 &&
    typeof bm25_score === "number" &&
    bm25_score >= 0 &&
    typeof score === "number" &&
    score >= 0 &&
    score <= 1
  );
}

export function isPlannedAction(value: unknown): value is PlannedAction {
  if (!isRecord(value) || !hasOnlyKeys(value, PLANNED_ACTION_KEYS)) {
    return false;
  }
  if (
    !isActionRequest(value["action"]) ||
    !isNonEmptyString(value["reason"], 300) ||
    typeof value["requires_confirmation"] !== "boolean"
  ) {
    return false;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "confirmation_prompt") &&
    !isBoundedString(value["confirmation_prompt"], 300)
  ) {
    return false;
  }
  return true;
}

export function isFinalAnswer(value: unknown): value is FinalAnswer {
  if (!isRecord(value) || !hasOnlyKeys(value, FINAL_ANSWER_KEYS)) {
    return false;
  }
  const { confidence, citations } = value;
  return (
    isNonEmptyString(value["answer"], 4000) &&
    typeof value["abstained"] === "boolean" &&
    typeof confidence === "number" &&
    confidence >= 0 &&
    confidence <= 1 &&
    Array.isArray(citations) &&
    citations.every(isCitation)
  );
}

export function isAgentStepResponse(value: unknown): value is AgentStepResponse {
  if (!isRecord(value) || !hasOnlyKeys(value, AGENT_STEP_RESPONSE_KEYS)) {
    return false;
  }
  const intent = value["intent"];
  const status = value["status"];
  const step = value["step"];
  const maxSteps = value["max_steps"];

  if (
    typeof intent !== "string" ||
    !INTENT_TYPES.has(intent) ||
    typeof status !== "string" ||
    !AGENT_STEP_STATUSES.has(status) ||
    typeof step !== "number" ||
    !Number.isInteger(step) ||
    step < 1 ||
    step > 20 ||
    typeof maxSteps !== "number" ||
    !Number.isInteger(maxSteps) ||
    maxSteps < 1 ||
    maxSteps > 20
  ) {
    return false;
  }

  if (Object.prototype.hasOwnProperty.call(value, "retrieved_chunks")) {
    const chunks = value["retrieved_chunks"];
    if (!Array.isArray(chunks) || !chunks.every(isRetrievedChunk)) {
      return false;
    }
  }

  if (Object.prototype.hasOwnProperty.call(value, "updated_context")) {
    if (!isConversationContext(value["updated_context"])) {
      return false;
    }
  }

  if (Object.prototype.hasOwnProperty.call(value, "guide_steps")) {
    const steps = value["guide_steps"];
    if (!Array.isArray(steps) || !steps.every(isGuideStep)) {
      return false;
    }
  }

  const hasPlanned = Object.prototype.hasOwnProperty.call(value, "planned_action");
  const hasAnswer = Object.prototype.hasOwnProperty.call(value, "final_answer");
  const hasClarify = Object.prototype.hasOwnProperty.call(value, "clarification_question");
  const hasError = Object.prototype.hasOwnProperty.call(value, "error");
  const guideSteps = Array.isArray(value["guide_steps"]) ? value["guide_steps"] : [];

  switch (status) {
    case "act":
      return (
        hasPlanned &&
        isPlannedAction(value["planned_action"]) &&
        !hasAnswer &&
        !hasClarify &&
        !hasError &&
        guideSteps.length === 0
      );
    case "guide":
      return guideSteps.length >= 1 && !hasPlanned && !hasError;
    case "confirm":
      return (
        hasPlanned &&
        isPlannedAction(value["planned_action"]) &&
        value["planned_action"].requires_confirmation === true &&
        !hasAnswer &&
        !hasClarify &&
        !hasError &&
        guideSteps.length === 0
      );
    case "answer":
      return (
        hasAnswer &&
        isFinalAnswer(value["final_answer"]) &&
        !hasPlanned &&
        !hasClarify &&
        !hasError &&
        guideSteps.length === 0
      );
    case "clarify":
      return (
        hasClarify &&
        isNonEmptyString(value["clarification_question"], MAX_ERROR_LENGTH) &&
        !hasPlanned &&
        !hasAnswer &&
        !hasError &&
        guideSteps.length === 0
      );
    case "stop":
      if (hasPlanned) {
        return false;
      }
      if (hasError && !isNonEmptyString(value["error"], MAX_ERROR_LENGTH)) {
        return false;
      }
      if (hasAnswer && !isFinalAnswer(value["final_answer"])) {
        return false;
      }
      return hasError || hasAnswer;
    default:
      return false;
  }
}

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
