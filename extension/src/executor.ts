import {
  type DocumentLike,
  type ElementLike,
  type PageMapSnapshot,
  type StyleLike,
  extractPageMapWithRefs,
  getInputType,
  isElementVisible,
  isSensitiveField,
} from "./extractor.js";
import {
  type ActionRequest,
  type ActionResult,
  type ScrollDirection,
  isAllowedNavigationUrl,
} from "./types.js";

export interface ScrollTargetLike {
  innerHeight?: number;
  scrollBy?(options: { top: number; behavior?: ScrollBehavior }): void;
  scrollTo?(options: { top: number; behavior?: ScrollBehavior }): void;
}

export interface NavigationHandler {
  assign(url: string): void;
  back(): void;
  forward(): void;
}

export interface ActionExecutorOptions {
  getComputedStyle?: (el: ElementLike) => StyleLike;
  now?: () => string;
  windowLike?: ScrollTargetLike;
  navigation?: NavigationHandler;
  setTimeoutFn?: (fn: () => void, ms: number) => unknown;
  clearTimeoutFn?: (handle: unknown) => void;
  setNativeValue?: (el: ElementLike, value: string) => void;
  dispatchChangeEvents?: (el: ElementLike) => void;
  onSnapshot?: (snapshot: PageMapSnapshot) => void;
}

interface ActiveHighlight {
  el: ElementLike;
  outline: string;
  outlineOffset: string;
  timer: unknown;
}

const NON_TEXT_INPUT_TYPES: ReadonlySet<string> = new Set([
  "button",
  "submit",
  "reset",
  "checkbox",
  "radio",
  "file",
  "image",
  "range",
  "color",
  "hidden",
]);

let activeHighlight: ActiveHighlight | null = null;

function defaultSetNativeValue(el: ElementLike, value: string): void {
  const tag = el.tagName.toLowerCase();
  const proto =
    tag === "textarea" && typeof HTMLTextAreaElement !== "undefined"
      ? HTMLTextAreaElement.prototype
      : tag === "input" && typeof HTMLInputElement !== "undefined"
        ? HTMLInputElement.prototype
        : null;
  const descriptor = proto !== null ? Object.getOwnPropertyDescriptor(proto, "value") : undefined;
  if (descriptor?.set !== undefined) {
    descriptor.set.call(el, value);
  } else {
    el.value = value;
  }
}

function defaultDispatchChangeEvents(el: ElementLike): void {
  if (typeof el.dispatchEvent !== "function" || typeof Event === "undefined") {
    return;
  }
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

function isDisabled(el: ElementLike): boolean {
  if (el.disabled === true || el.hasAttribute("disabled")) {
    return true;
  }
  const ariaDisabled = el.getAttribute("aria-disabled");
  return ariaDisabled !== null && ariaDisabled.toLowerCase() === "true";
}

function clearHighlight(clearTimeoutFn: (handle: unknown) => void): void {
  if (activeHighlight === null) {
    return;
  }
  clearTimeoutFn(activeHighlight.timer);
  if (activeHighlight.el.style !== undefined) {
    activeHighlight.el.style.outline = activeHighlight.outline;
    activeHighlight.el.style.outlineOffset = activeHighlight.outlineOffset;
  }
  activeHighlight = null;
}

function defaultGetComputedStyle(_el: ElementLike): StyleLike {
  return { display: "block", visibility: "visible", opacity: "1" };
}

function resolveTarget(
  targetId: string,
  snapshot: PageMapSnapshot,
  getComputedStyleFn: (el: ElementLike) => StyleLike,
): { el: ElementLike; name: string } | { error: string } {
  const el = snapshot.refs.get(targetId);
  if (el === undefined) {
    return { error: `Unknown or stale element id: ${targetId}` };
  }
  if (el.isConnected === false) {
    return { error: `Element ${targetId} is stale (detached from DOM)` };
  }
  if (!isElementVisible(el, getComputedStyleFn)) {
    return { error: `Element ${targetId} is no longer visible` };
  }
  const entry = snapshot.pageMap.elements.find((item) => item.id === targetId);
  return { el, name: entry?.name ?? "" };
}

function performScrollViewport(
  direction: ScrollDirection,
  amount: number | undefined,
  win: ScrollTargetLike,
): string | null {
  const step = amount ?? Math.max(200, Math.round((win.innerHeight ?? 600) * 0.8));
  switch (direction) {
    case "down":
      if (typeof win.scrollBy !== "function") {
        return "Viewport scrolling is unavailable";
      }
      win.scrollBy({ top: step, behavior: "instant" });
      return null;
    case "up":
      if (typeof win.scrollBy !== "function") {
        return "Viewport scrolling is unavailable";
      }
      win.scrollBy({ top: -step, behavior: "instant" });
      return null;
    case "top":
      if (typeof win.scrollTo !== "function") {
        return "Viewport scrolling is unavailable";
      }
      win.scrollTo({ top: 0, behavior: "instant" });
      return null;
    case "bottom":
      if (typeof win.scrollTo !== "function") {
        return "Viewport scrolling is unavailable";
      }
      win.scrollTo({ top: Number.MAX_SAFE_INTEGER, behavior: "instant" });
      return null;
  }
}

export function validateNavigationUrl(
  rawUrl: string,
  currentUrl: string,
  allowCrossOrigin: boolean,
): { ok: true; href: string } | { ok: false; error: string } {
  if (!isAllowedNavigationUrl(rawUrl)) {
    return { ok: false, error: "Navigation URL must be relative or use http/https scheme" };
  }
  let parsed: URL;
  let current: URL;
  try {
    current = new URL(currentUrl);
    parsed = new URL(rawUrl, current);
  } catch {
    return { ok: false, error: "Invalid navigation URL" };
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return { ok: false, error: `Disallowed URL scheme: ${parsed.protocol}` };
  }
  if (parsed.origin !== current.origin && !allowCrossOrigin) {
    return {
      ok: false,
      error: "Cross-origin navigation blocked (set allow_cross_origin: true to permit)",
    };
  }
  return { ok: true, href: parsed.href };
}

function buildResult(
  ok: boolean,
  action: ActionRequest["action"],
  pageMap: PageMapSnapshot["pageMap"],
  targetId?: string,
  error?: string,
): ActionResult {
  const result: ActionResult = { ok, action, page_map: pageMap };
  if (targetId !== undefined) {
    result.target_id = targetId;
  }
  if (!ok) {
    result.error = (error ?? "Action failed").slice(0, 500);
  }
  return result;
}

export function executeAction(
  request: ActionRequest,
  snapshot: PageMapSnapshot,
  doc: DocumentLike,
  options: ActionExecutorOptions = {},
): ActionResult {
  const getComputedStyleFn = options.getComputedStyle ?? defaultGetComputedStyle;
  const setTimeoutFn = options.setTimeoutFn ?? ((fn, ms) => globalThis.setTimeout(fn, ms));
  const clearTimeoutFn =
    options.clearTimeoutFn ?? ((handle) => globalThis.clearTimeout(handle as number));
  const setNativeValue = options.setNativeValue ?? defaultSetNativeValue;
  const dispatchChangeEvents = options.dispatchChangeEvents ?? defaultDispatchChangeEvents;
  const win = options.windowLike ?? (typeof window !== "undefined" ? window : {});
  const nav =
    options.navigation ??
    (typeof window !== "undefined"
      ? {
          assign: (url: string) => window.location.assign(url),
          back: () => window.history.back(),
          forward: () => window.history.forward(),
        }
      : undefined);

  const targetId =
    "target_id" in request && typeof request.target_id === "string"
      ? request.target_id
      : undefined;

  let error: string | undefined;

  switch (request.action) {
    case "highlight": {
      const resolved = resolveTarget(request.target_id, snapshot, getComputedStyleFn);
      if ("error" in resolved) {
        error = resolved.error;
        break;
      }
      const { el } = resolved;
      if (el.style === undefined) {
        error = `Element ${request.target_id} does not support inline styling`;
        break;
      }
      clearHighlight(clearTimeoutFn);
      const prevOutline = el.style.outline;
      const prevOutlineOffset = el.style.outlineOffset;
      el.style.outline = "2px solid #f59e0b";
      el.style.outlineOffset = "2px";
      const durationMs = request.duration_ms ?? 1500;
      const timer = setTimeoutFn(() => {
        if (activeHighlight?.el === el) {
          el.style!.outline = prevOutline;
          el.style!.outlineOffset = prevOutlineOffset;
          activeHighlight = null;
        }
      }, durationMs);
      activeHighlight = {
        el,
        outline: prevOutline,
        outlineOffset: prevOutlineOffset,
        timer,
      };
      break;
    }

    case "scroll": {
      if (request.target_id !== undefined) {
        const resolved = resolveTarget(request.target_id, snapshot, getComputedStyleFn);
        if ("error" in resolved) {
          error = resolved.error;
          break;
        }
        if (typeof resolved.el.scrollIntoView !== "function") {
          error = `Element ${request.target_id} cannot be scrolled into view`;
          break;
        }
        resolved.el.scrollIntoView({ behavior: "instant", block: "center" });
      } else if (request.direction !== undefined) {
        const scrollError = performScrollViewport(request.direction, request.amount, win);
        if (scrollError !== null) {
          error = scrollError;
        }
      } else {
        error = "scroll requires either target_id or direction";
      }
      break;
    }

    case "click": {
      const resolved = resolveTarget(request.target_id, snapshot, getComputedStyleFn);
      if ("error" in resolved) {
        error = resolved.error;
        break;
      }
      if (isDisabled(resolved.el)) {
        error = `Element ${request.target_id} is disabled`;
        break;
      }
      if (typeof resolved.el.click !== "function") {
        error = `Element ${request.target_id} is not clickable`;
        break;
      }
      resolved.el.focus?.();
      resolved.el.click();
      break;
    }

    case "type": {
      const resolved = resolveTarget(request.target_id, snapshot, getComputedStyleFn);
      if ("error" in resolved) {
        error = resolved.error;
        break;
      }
      const { el, name } = resolved;
      const tag = el.tagName.toLowerCase();
      if (tag !== "input" && tag !== "textarea") {
        error = `Element ${request.target_id} is <${tag}>, not an input or textarea`;
        break;
      }
      const inputType = getInputType(el);
      if (inputType !== null && NON_TEXT_INPUT_TYPES.has(inputType)) {
        error = `Element ${request.target_id} has non-text input type "${inputType}"`;
        break;
      }
      if (isDisabled(el)) {
        error = `Element ${request.target_id} is disabled`;
        break;
      }
      if (el.readOnly === true || el.hasAttribute("readonly")) {
        error = `Element ${request.target_id} is read-only`;
        break;
      }
      if (isSensitiveField(el, inputType, name)) {
        // Never modify or echo attempted input for sensitive fields.
        error = `Refusing to type into sensitive field ${request.target_id}`;
        break;
      }
      const currentValue = typeof el.value === "string" ? el.value : "";
      const nextValue = request.clear === false ? `${currentValue}${request.text}` : request.text;
      el.focus?.();
      setNativeValue(el, nextValue);
      dispatchChangeEvents(el);
      break;
    }

    case "select": {
      const resolved = resolveTarget(request.target_id, snapshot, getComputedStyleFn);
      if ("error" in resolved) {
        error = resolved.error;
        break;
      }
      const { el, name } = resolved;
      if (el.tagName.toLowerCase() !== "select") {
        error = `Element ${request.target_id} is not a <select> element`;
        break;
      }
      if (isDisabled(el)) {
        error = `Element ${request.target_id} is disabled`;
        break;
      }
      if (isSensitiveField(el, "select", name)) {
        error = `Refusing to modify sensitive field ${request.target_id}`;
        break;
      }
      const optionsList = el.options;
      if (optionsList === undefined || optionsList.length === 0) {
        error = `Select ${request.target_id} has no options`;
        break;
      }
      const wanted = request.value.trim();
      const wantedLower = wanted.toLowerCase();
      let matched: (typeof optionsList)[number] | undefined;

      for (let i = 0; i < optionsList.length; i += 1) {
        const opt = optionsList[i];
        if (opt !== undefined && opt.value === request.value) {
          matched = opt;
          break;
        }
      }
      if (matched === undefined) {
        for (let i = 0; i < optionsList.length; i += 1) {
          const opt = optionsList[i];
          const text = (opt?.text ?? opt?.label ?? "").trim();
          if (opt !== undefined && text === wanted) {
            matched = opt;
            break;
          }
        }
      }
      if (matched === undefined) {
        for (let i = 0; i < optionsList.length; i += 1) {
          const opt = optionsList[i];
          const text = (opt?.text ?? opt?.label ?? "").trim().toLowerCase();
          if (opt !== undefined && text === wantedLower) {
            matched = opt;
            break;
          }
        }
      }

      if (matched === undefined) {
        error = `Option not found in select ${request.target_id}`;
        break;
      }
      if (matched.disabled === true) {
        error = `Requested option is disabled in select ${request.target_id}`;
        break;
      }
      el.value = matched.value ?? "";
      matched.selected = true;
      dispatchChangeEvents(el);
      break;
    }

    case "navigate": {
      if (nav === undefined) {
        error = "Navigation handler is unavailable";
        break;
      }
      if (request.target === "back") {
        nav.back();
        break;
      }
      if (request.target === "forward") {
        nav.forward();
        break;
      }
      if (request.url === undefined) {
        error = "navigate with target='url' requires url";
        break;
      }
      const validated = validateNavigationUrl(
        request.url,
        doc.location.href,
        request.allow_cross_origin === true,
      );
      if (!validated.ok) {
        error = validated.error;
        break;
      }
      nav.assign(validated.href);
      break;
    }
  }

  // Always capture a fresh PageMap after every action (never reuse a stale map).
  const extractOpts = {
    getComputedStyle: getComputedStyleFn,
    ...(options.now !== undefined ? { now: options.now } : {}),
  };
  const freshSnapshot = extractPageMapWithRefs(doc, extractOpts);
  options.onSnapshot?.(freshSnapshot);

  return buildResult(error === undefined, request.action, freshSnapshot.pageMap, targetId, error);
}
