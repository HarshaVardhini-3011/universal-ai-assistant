import { executeAction } from "./executor.js";
import {
  type ElementLike,
  type PageMapSnapshot,
  type StyleLike,
  createDebouncedObserver,
  extractPageMapWithRefs,
} from "./extractor.js";
import {
  type ActionResult,
  type ActionType,
  type ExecuteActionMessage,
  type GetPageMapRequest,
  type PageMapMessageResponse,
  isActionRequest,
} from "./types.js";

const VALID_ACTION_TYPES: ReadonlySet<string> = new Set([
  "highlight",
  "scroll",
  "click",
  "type",
  "select",
  "navigate",
]);

function inferSafeActionType(rawRequest: unknown): ActionType {
  if (typeof rawRequest === "object" && rawRequest !== null) {
    const act = (rawRequest as Record<string, unknown>)["action"];
    if (typeof act === "string" && VALID_ACTION_TYPES.has(act)) {
      return act as ActionType;
    }
  }
  return "navigate";
}

function readComputedStyle(el: ElementLike): StyleLike {
  const style = window.getComputedStyle(el as unknown as Element);
  return {
    display: style.display,
    visibility: style.visibility,
    opacity: style.opacity,
  };
}

function captureSnapshot(): PageMapSnapshot {
  return extractPageMapWithRefs(document, { getComputedStyle: readComputedStyle });
}

// Keep active snapshot + refs aligned with the last map returned to the side panel
// so background DOM mutations cannot silently renumber IDs before an action runs.
let activeSnapshot: PageMapSnapshot = captureSnapshot();
let snapshotDirty = false;

const root = document.body ?? document.documentElement;
if (root !== null) {
  createDebouncedObserver(
    root,
    () => {
      snapshotDirty = true;
    },
    { delayMs: 250 },
  );
}

function isGetPageMapRequest(value: unknown): value is GetPageMapRequest {
  return (
    typeof value === "object" &&
    value !== null &&
    (value as Record<string, unknown>)["type"] === "GET_PAGE_MAP"
  );
}

function isExecuteActionMessage(value: unknown): value is ExecuteActionMessage {
  return (
    typeof value === "object" &&
    value !== null &&
    (value as Record<string, unknown>)["type"] === "EXECUTE_ACTION" &&
    isActionRequest((value as Record<string, unknown>)["request"])
  );
}

chrome.runtime.onMessage.addListener(
  (
    message: unknown,
    _sender: chrome.runtime.MessageSender,
    sendResponse: (response: PageMapMessageResponse | ActionResult) => void,
  ): boolean => {
    if (isGetPageMapRequest(message)) {
      try {
        if (message.refresh === true || snapshotDirty) {
          activeSnapshot = captureSnapshot();
          snapshotDirty = false;
        }
        sendResponse({ ok: true, page_map: activeSnapshot.pageMap });
      } catch (error: unknown) {
        const detail = error instanceof Error ? error.message : String(error);
        sendResponse({ ok: false, error: detail });
      }
      return false;
    }

    if (
      typeof message === "object" &&
      message !== null &&
      (message as Record<string, unknown>)["type"] === "EXECUTE_ACTION"
    ) {
      if (!isExecuteActionMessage(message)) {
        const rawReq = (message as Record<string, unknown>)["request"];
        activeSnapshot = captureSnapshot();
        snapshotDirty = false;
        sendResponse({
          ok: false,
          action: inferSafeActionType(rawReq),
          error: "Invalid or blocked action request (check target ID, URL scheme, or parameters)",
          page_map: activeSnapshot.pageMap,
        });
        return false;
      }

      const result = executeAction(message.request, activeSnapshot, document, {
        getComputedStyle: readComputedStyle,
        onSnapshot: (fresh) => {
          activeSnapshot = fresh;
          snapshotDirty = false;
        },
      });
      sendResponse(result);
      return false;
    }

    return false;
  },
);
