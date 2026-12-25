import {
  type ElementLike,
  type StyleLike,
  createDebouncedObserver,
  extractPageMap,
} from "./extractor.js";
import type { GetPageMapRequest, PageMap, PageMapMessageResponse } from "./types.js";

function readComputedStyle(el: ElementLike): StyleLike {
  const style = window.getComputedStyle(el as unknown as Element);
  return {
    display: style.display,
    visibility: style.visibility,
    opacity: style.opacity,
  };
}

function capture(): PageMap {
  return extractPageMap(document, { getComputedStyle: readComputedStyle });
}

let cachedPageMap: PageMap = capture();

const root = document.body ?? document.documentElement;
if (root !== null) {
  createDebouncedObserver(
    root,
    () => {
      cachedPageMap = capture();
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

chrome.runtime.onMessage.addListener(
  (
    message: unknown,
    _sender: chrome.runtime.MessageSender,
    sendResponse: (response: PageMapMessageResponse) => void,
  ): boolean => {
    if (!isGetPageMapRequest(message)) {
      return false;
    }

    try {
      if (message.refresh === true) {
        cachedPageMap = capture();
      }
      sendResponse({ ok: true, page_map: cachedPageMap });
    } catch (error: unknown) {
      const detail = error instanceof Error ? error.message : String(error);
      sendResponse({ ok: false, error: detail });
    }

    return false;
  },
);
