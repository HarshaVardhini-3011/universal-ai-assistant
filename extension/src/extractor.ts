import {
  type BoundingBox,
  type Heading,
  type InteractiveElement,
  type PageMap,
  MAX_CONTEXT_LENGTH,
  MAX_ELEMENTS,
  MAX_HEADING_LENGTH,
  MAX_HEADINGS,
  MAX_NAME_LENGTH,
  MAX_PRICE_LENGTH,
  MAX_TITLE_LENGTH,
  MAX_URL_LENGTH,
  MAX_VALUE_LENGTH,
} from "./types.js";

/**
 * Minimal structural DOM interfaces so extraction logic runs identically in Chrome
 * and under node --test with lightweight mock nodes (no jsdom required).
 */
export interface RectLike {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface StyleLike {
  display: string;
  visibility: string;
  opacity: string;
}

export interface OptionLike {
  text?: string | null;
  value?: string;
  label?: string;
  disabled?: boolean;
  selected?: boolean;
}

export interface StyleMutableLike {
  outline: string;
  outlineOffset: string;
}

export interface ElementLike {
  tagName: string;
  textContent: string | null;
  parentElement: ElementLike | null;
  isConnected?: boolean;
  disabled?: boolean;
  readOnly?: boolean;
  style?: StyleMutableLike;
  getAttribute(name: string): string | null;
  hasAttribute(name: string): boolean;
  getBoundingClientRect(): RectLike;
  value?: string;
  checked?: boolean;
  selectedOptions?: ArrayLike<OptionLike>;
  options?: ArrayLike<OptionLike>;
  querySelector?(selector: string): ElementLike | null;
  querySelectorAll?(selector: string): ArrayLike<ElementLike>;
  click?(): void;
  focus?(): void;
  scrollIntoView?(arg?: ScrollIntoViewOptions): void;
  dispatchEvent?(event: Event): boolean;
}

export interface PageMapSnapshot {
  pageMap: PageMap;
  refs: Map<string, ElementLike>;
}

export interface DocumentLike {
  title: string;
  location: { href: string };
  querySelectorAll(selector: string): ArrayLike<ElementLike>;
  getElementById(id: string): ElementLike | null;
}

export interface ExtractOptions {
  maxHeadings?: number;
  maxElements?: number;
  now?: () => string;
  getComputedStyle?: (el: ElementLike) => StyleLike;
}

export const INTERACTIVE_ROLES: ReadonlySet<string> = new Set([
  "button",
  "link",
  "textbox",
  "searchbox",
  "combobox",
  "listbox",
  "option",
  "checkbox",
  "radio",
  "switch",
  "tab",
  "menuitem",
  "menuitemcheckbox",
  "menuitemradio",
  "slider",
  "spinbutton",
]);

export const HEADING_SELECTOR = "h1, h2, h3";

export const INTERACTIVE_SELECTOR = [
  "a[href]",
  "a[onclick]",
  'a[tabindex]:not([tabindex="-1"])',
  "button",
  'input:not([type="hidden"])',
  "select",
  "textarea",
  "summary",
  "[onclick]",
  '[contenteditable="true"]',
  '[contenteditable=""]',
  ...Array.from(INTERACTIVE_ROLES, (role) => `[role="${role}"]`),
].join(", ");

const SENSITIVE_AUTOCOMPLETE_TOKENS: ReadonlySet<string> = new Set([
  "current-password",
  "new-password",
  "one-time-code",
  "cc-name",
  "cc-given-name",
  "cc-additional-name",
  "cc-family-name",
  "cc-number",
  "cc-exp",
  "cc-exp-month",
  "cc-exp-year",
  "cc-csc",
  "cc-type",
  "transaction-amount",
]);

const SENSITIVE_KEYWORD_PATTERNS: readonly RegExp[] = [
  // Password
  /\b(?:password|passwd|passcode|pwd)\b/,
  // OTP / 2FA
  /\b(?:otp|one time|2fa|mfa|totp|verification code|security code|auth code)\b/,
  // Payment / card
  /\b(?:card number|credit card|debit card|cc num|cvv|cvc|csc|expiry|expiration|exp date|routing number|account number|iban|swift|bic|cardholder)\b/,
];

function normalizeText(raw: string | null | undefined, maxLen?: number): string {
  if (typeof raw !== "string") {
    return "";
  }
  const collapsed = raw.replace(/\s+/g, " ").trim();
  if (maxLen !== undefined && collapsed.length > maxLen) {
    return collapsed.slice(0, maxLen);
  }
  return collapsed;
}

function normalizeForKeywordMatch(raw: string): string {
  return raw
    .replace(/([a-z0-9])([A-Z][a-z])/g, "$1 $2")
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .toLowerCase()
    .trim();
}

function defaultGetComputedStyle(_el: ElementLike): StyleLike {
  return { display: "block", visibility: "visible", opacity: "1" };
}

function isHiddenByAncestor(
  el: ElementLike,
  getComputedStyleFn: (node: ElementLike) => StyleLike,
): boolean {
  let current: ElementLike | null = el;
  while (current !== null) {
    if (current.hasAttribute("hidden")) {
      return true;
    }
    const ariaHidden = current.getAttribute("aria-hidden");
    if (ariaHidden !== null && ariaHidden.toLowerCase() === "true") {
      return true;
    }
    const style = getComputedStyleFn(current);
    if (style.display === "none" || style.visibility === "hidden") {
      return true;
    }
    const opacity = Number.parseFloat(style.opacity);
    if (Number.isFinite(opacity) && opacity <= 0) {
      return true;
    }
    current = current.parentElement;
  }
  return false;
}

function toBoundingBox(rect: RectLike): BoundingBox | null {
  if (
    !Number.isFinite(rect.x) ||
    !Number.isFinite(rect.y) ||
    !Number.isFinite(rect.width) ||
    !Number.isFinite(rect.height) ||
    rect.width <= 0 ||
    rect.height <= 0
  ) {
    return null;
  }
  return {
    x: Math.round(rect.x),
    y: Math.round(rect.y),
    width: Math.round(rect.width),
    height: Math.round(rect.height),
  };
}

function buildLabelMap(doc: DocumentLike): Map<string, string> {
  const labelMap = new Map<string, string>();
  const labels = doc.querySelectorAll("label[for]");
  for (let i = 0; i < labels.length; i += 1) {
    const labelEl = labels[i];
    if (labelEl === undefined) {
      continue;
    }
    const targetId = labelEl.getAttribute("for");
    if (targetId === null || targetId.length === 0) {
      continue;
    }
    const text = normalizeText(labelEl.textContent, MAX_NAME_LENGTH);
    if (text.length > 0 && !labelMap.has(targetId)) {
      labelMap.set(targetId, text);
    }
  }
  return labelMap;
}

function findWrappingLabelText(el: ElementLike): string {
  let current: ElementLike | null = el.parentElement;
  while (current !== null) {
    if (current.tagName.toLowerCase() === "label") {
      return normalizeText(current.textContent, MAX_NAME_LENGTH);
    }
    current = current.parentElement;
  }
  return "";
}

function resolveAccessibleName(
  el: ElementLike,
  doc: DocumentLike,
  labelMap: Map<string, string>,
): string {
  const ariaLabel = normalizeText(el.getAttribute("aria-label"), MAX_NAME_LENGTH);
  if (ariaLabel.length > 0) {
    return ariaLabel;
  }

  const labelledBy = el.getAttribute("aria-labelledby");
  if (labelledBy !== null && labelledBy.trim().length > 0) {
    const parts: string[] = [];
    for (const refId of labelledBy.trim().split(/\s+/)) {
      const refEl = doc.getElementById(refId);
      if (refEl !== null) {
        const refText = normalizeText(refEl.textContent, MAX_NAME_LENGTH);
        if (refText.length > 0) {
          parts.push(refText);
        }
      }
    }
    const joined = normalizeText(parts.join(" "), MAX_NAME_LENGTH);
    if (joined.length > 0) {
      return joined;
    }
  }

  const id = el.getAttribute("id");
  if (id !== null && id.length > 0) {
    const associated = labelMap.get(id);
    if (associated !== undefined && associated.length > 0) {
      return associated;
    }
  }

  const wrapping = findWrappingLabelText(el);
  if (wrapping.length > 0) {
    return wrapping;
  }

  const tag = el.tagName.toLowerCase();
  if (tag === "input") {
    const inputType = getInputType(el);
    if (inputType === "submit" || inputType === "button" || inputType === "reset") {
      const btnValue = normalizeText(el.getAttribute("value") ?? el.value, MAX_NAME_LENGTH);
      if (btnValue.length > 0) {
        return btnValue;
      }
    }
  }
  if (tag === "input" || tag === "textarea") {
    const placeholder = normalizeText(el.getAttribute("placeholder"), MAX_NAME_LENGTH);
    if (placeholder.length > 0) {
      return placeholder;
    }
  }

  const title = normalizeText(el.getAttribute("title"), MAX_NAME_LENGTH);
  if (title.length > 0) {
    return title;
  }

  if (tag !== "input" && tag !== "select" && tag !== "textarea") {
    return normalizeText(el.textContent, MAX_NAME_LENGTH);
  }

  return "";
}

export function getInputType(el: ElementLike): string | null {
  const tag = el.tagName.toLowerCase();
  if (tag === "input") {
    const raw = el.getAttribute("type");
    return raw !== null && raw.trim().length > 0 ? raw.trim().toLowerCase().slice(0, 40) : "text";
  }
  if (tag === "textarea") {
    return "textarea";
  }
  if (tag === "select") {
    return "select";
  }
  const contentEditable = el.getAttribute("contenteditable");
  if (contentEditable === "" || contentEditable === "true") {
    return "contenteditable";
  }
  return null;
}

function inferRole(el: ElementLike, inputType: string | null): string {
  const explicitRole = el.getAttribute("role");
  if (explicitRole !== null && explicitRole.trim().length > 0) {
    return explicitRole.trim().toLowerCase().slice(0, 40);
  }

  const tag = el.tagName.toLowerCase();
  if (tag === "a") {
    return "link";
  }
  if (tag === "button" || tag === "summary") {
    return "button";
  }
  if (tag === "select") {
    return "combobox";
  }
  if (tag === "textarea") {
    return "textbox";
  }
  if (tag === "input") {
    switch (inputType) {
      case "button":
      case "submit":
      case "reset":
        return "button";
      case "checkbox":
        return "checkbox";
      case "radio":
        return "radio";
      case "search":
        return "searchbox";
      case "number":
        return "spinbutton";
      case "range":
        return "slider";
      default:
        return "textbox";
    }
  }
  if (inputType === "contenteditable") {
    return "textbox";
  }
  return tag.slice(0, 40);
}

/**
 * Determine whether a form control holds password, OTP/2FA, or payment/card data.
 * Uses only universal HTML attributes and word-boundary keyword matching.
 */
export function isSensitiveField(
  el: ElementLike,
  inputType: string | null,
  accessibleName: string,
): boolean {
  if (inputType === "password") {
    return true;
  }

  const autocomplete = el.getAttribute("autocomplete");
  if (autocomplete !== null && autocomplete.trim().length > 0) {
    for (const token of autocomplete.toLowerCase().split(/\s+/)) {
      if (SENSITIVE_AUTOCOMPLETE_TOKENS.has(token)) {
        return true;
      }
    }
  }

  const candidates = [
    el.getAttribute("name"),
    el.getAttribute("id"),
    el.getAttribute("aria-label"),
    el.getAttribute("placeholder"),
    el.getAttribute("title"),
    accessibleName,
  ];

  for (const candidate of candidates) {
    if (candidate === null || candidate.trim().length === 0) {
      continue;
    }
    const normalized = normalizeForKeywordMatch(candidate);
    if (SENSITIVE_KEYWORD_PATTERNS.some((pattern) => pattern.test(normalized))) {
      return true;
    }
  }

  return false;
}

function readSafeValue(el: ElementLike, inputType: string | null): string | undefined {
  const tag = el.tagName.toLowerCase();

  if (tag === "input") {
    if (inputType === "checkbox" || inputType === "radio") {
      if (typeof el.checked === "boolean") {
        return el.checked ? "checked" : "unchecked";
      }
      return el.hasAttribute("checked") ? "checked" : "unchecked";
    }
    if (inputType === "button" || inputType === "submit" || inputType === "reset") {
      return undefined;
    }
    const raw = typeof el.value === "string" ? el.value : el.getAttribute("value");
    const text = normalizeText(raw, MAX_VALUE_LENGTH);
    return text.length > 0 ? text : undefined;
  }

  if (tag === "textarea") {
    const raw = typeof el.value === "string" ? el.value : el.textContent;
    const text = normalizeText(raw, MAX_VALUE_LENGTH);
    return text.length > 0 ? text : undefined;
  }

  if (tag === "select") {
    if (el.selectedOptions !== undefined && el.selectedOptions.length > 0) {
      const option = el.selectedOptions[0];
      const text = normalizeText(option?.text ?? option?.value, MAX_VALUE_LENGTH);
      return text.length > 0 ? text : undefined;
    }
    return undefined;
  }

  return undefined;
}

function extractHeadingLevel(tagName: string): 1 | 2 | 3 | null {
  switch (tagName.toLowerCase()) {
    case "h1":
      return 1;
    case "h2":
      return 2;
    case "h3":
      return 3;
    default:
      return null;
  }
}

export function isElementVisible(
  el: ElementLike,
  getComputedStyleFn: (node: ElementLike) => StyleLike = defaultGetComputedStyle,
): boolean {
  if (el.isConnected === false) {
    return false;
  }
  if (isHiddenByAncestor(el, getComputedStyleFn)) {
    return false;
  }
  return toBoundingBox(el.getBoundingClientRect()) !== null;
}

const CARD_BOUNDARY_TAGS: ReadonlySet<string> = new Set([
  "article",
  "li",
  "tr",
  "fieldset",
  "figure",
  "section",
]);
const NAV_LANDMARK_TAGS: ReadonlySet<string> = new Set(["nav", "aside", "header", "footer"]);
const NAV_LANDMARK_ROLES: ReadonlySet<string> = new Set([
  "navigation",
  "menu",
  "menubar",
  "tablist",
]);
const LIST_CONTAINER_TAGS: ReadonlySet<string> = new Set(["ul", "ol"]);
const PAGE_ROOT_TAGS: ReadonlySet<string> = new Set(["body", "html", "main"]);
const PRICE_RE = /(?:[$£€¥₹]\s?\d{1,6}(?:[.,]\d{2})?|\d{1,6}(?:[.,]\d{2})\s?(?:USD|EUR|GBP|INR))/;
const PRICE_ALL_RE = /(?:[$£€¥₹]\s?\d{1,6}(?:[.,]\d{2})?|\d{1,6}(?:[.,]\d{2})\s?(?:USD|EUR|GBP|INR))/g;

function normalizePriceKey(raw: string): string {
  return raw.replace(/\s+/g, "").toUpperCase();
}

/**
 * Universally extract a single unambiguous price associated with a unique visible <h1>
 * on a detail page (no site-specific selectors). Returns {} when ambiguous or absent.
 */
function extractDetailPagePrice(
  doc: DocumentLike,
  getComputedStyleFn: (node: ElementLike) => StyleLike,
): { page_subject?: string; page_price?: string } {
  const h1Nodes = doc.querySelectorAll("h1");
  const visibleH1s: ElementLike[] = [];
  for (let i = 0; i < h1Nodes.length; i += 1) {
    const node = h1Nodes[i];
    if (!node) continue;
    if (isInsideNavigationLandmark(node)) continue;
    if (!isElementVisible(node, getComputedStyleFn)) continue;
    visibleH1s.push(node);
  }
  if (visibleH1s.length !== 1) {
    return {};
  }
  const h1 = visibleH1s[0];
  if (!h1) return {};
  const subject = normalizeText(h1.textContent, MAX_CONTEXT_LENGTH);
  if (subject.length < 2) {
    return {};
  }

  let current: ElementLike | null = h1.parentElement;
  let depth = 0;
  while (current !== null && depth < 3) {
    depth += 1;
    const tag = current.tagName.toLowerCase();
    if (PAGE_ROOT_TAGS.has(tag) || NAV_LANDMARK_TAGS.has(tag) || LIST_CONTAINER_TAGS.has(tag)) {
      break;
    }
    const text = normalizeText(current.textContent);
    if (text.length === 0 || text.length > 500) {
      current = current.parentElement;
      continue;
    }
    if (typeof current.querySelectorAll === "function") {
      const formControls = current.querySelectorAll("button, input:not([type=\"hidden\"]), select, textarea").length;
      if (formControls > 6) {
        break;
      }
    }
    const matches = text.match(PRICE_ALL_RE);
    if (matches !== null && matches.length > 0) {
      const distinct = new Set(matches.map(normalizePriceKey));
      if (distinct.size === 1) {
        return {
          page_subject: subject,
          page_price: normalizeText(matches[0], MAX_PRICE_LENGTH),
        };
      }
      // Conflicting prices (promo vs list, or multi-product region) -> do not guess.
      return {};
    }
    current = current.parentElement;
  }
  return {};
}

function isInsideNavigationLandmark(el: ElementLike): boolean {
  let node: ElementLike | null = el.parentElement;
  let depth = 0;
  while (node !== null && depth < 8) {
    depth += 1;
    const tag = node.tagName.toLowerCase();
    if (PAGE_ROOT_TAGS.has(tag)) {
      return false;
    }
    if (NAV_LANDMARK_TAGS.has(tag)) {
      return true;
    }
    const role = node.getAttribute("role");
    if (role !== null && NAV_LANDMARK_ROLES.has(role.trim().toLowerCase())) {
      return true;
    }
    node = node.parentElement;
  }
  return false;
}

function extractCardContextAndPrice(
  el: ElementLike,
  accessibleName: string,
): { context?: string; price?: string } {
  // Never inherit unrelated sibling labels inside navigation/sidebar/header/footer landmarks.
  if (isInsideNavigationLandmark(el)) {
    return {};
  }

  const ownLower = accessibleName.toLowerCase();
  let current: ElementLike | null = el.parentElement;
  let depth = 0;

  while (current !== null && depth < 5) {
    depth += 1;
    const tag = current.tagName.toLowerCase();
    if (
      PAGE_ROOT_TAGS.has(tag) ||
      NAV_LANDMARK_TAGS.has(tag) ||
      LIST_CONTAINER_TAGS.has(tag)
    ) {
      break;
    }
    const role = current.getAttribute("role");
    if (role !== null && NAV_LANDMARK_ROLES.has(role.trim().toLowerCase())) {
      break;
    }

    const containerText = normalizeText(current.textContent);
    if (containerText.length === 0 || containerText.length > 600) {
      current = current.parentElement;
      continue;
    }

    // Require querySelectorAll support (gracefully skipped on minimal node --test mocks).
    if (typeof current.querySelectorAll !== "function") {
      current = current.parentElement;
      continue;
    }

    const interactiveCount = current.querySelectorAll("button, input:not([type=\"hidden\"]), select, textarea").length;
    if (interactiveCount > 4) {
      // Too broad (likely a whole grid/section rather than one product card/row).
      break;
    }

    const isSemanticCard = CARD_BOUNDARY_TAGS.has(tag);
    let candidateTitle = "";

    // 1. Prefer heading/legend inside the card container.
    const headings = current.querySelectorAll("h1, h2, h3, h4, legend");
    for (let i = 0; i < headings.length; i += 1) {
      const node = headings[i];
      if (!node) continue;
      const text = normalizeText(node.textContent, MAX_CONTEXT_LENGTH);
      if (text.length >= 2 && text.toLowerCase() !== ownLower) {
        candidateTitle = text;
        break;
      }
    }

    // 2. Otherwise use the first descriptive link text inside the card that differs from this element.
    if (candidateTitle.length === 0) {
      const links = current.querySelectorAll("a");
      for (let i = 0; i < links.length; i += 1) {
        const node = links[i];
        if (!node || node === el) continue;
        const text = normalizeText(
          node.getAttribute("title") ?? node.getAttribute("aria-label") ?? node.textContent,
          MAX_CONTEXT_LENGTH,
        );
        if (text.length >= 2 && text.toLowerCase() !== ownLower && !PRICE_RE.test(text)) {
          candidateTitle = text;
          break;
        }
      }
    }

    const priceMatch = PRICE_RE.exec(containerText);
    const price = priceMatch ? normalizeText(priceMatch[0], MAX_PRICE_LENGTH) : undefined;

    if (candidateTitle.length > 0 || (isSemanticCard && price !== undefined)) {
      const out: { context?: string; price?: string } = {};
      if (candidateTitle.length > 0) {
        out.context = candidateTitle;
      }
      if (price !== undefined) {
        out.price = price;
      }
      return out;
    }

    current = current.parentElement;
  }

  return {};
}

export function extractPageMapWithRefs(
  doc: DocumentLike,
  options: ExtractOptions = {},
): PageMapSnapshot {
  const maxHeadings = options.maxHeadings ?? MAX_HEADINGS;
  const maxElements = options.maxElements ?? MAX_ELEMENTS;
  const now = options.now ?? (() => new Date().toISOString());
  const getComputedStyleFn = options.getComputedStyle ?? defaultGetComputedStyle;

  let truncated = false;

  const headings: Heading[] = [];
  const headingNodes = doc.querySelectorAll(HEADING_SELECTOR);
  for (let i = 0; i < headingNodes.length; i += 1) {
    const node = headingNodes[i];
    if (node === undefined) {
      continue;
    }
    const level = extractHeadingLevel(node.tagName);
    if (level === null || node.isConnected === false || isHiddenByAncestor(node, getComputedStyleFn)) {
      continue;
    }
    const text = normalizeText(node.textContent, MAX_HEADING_LENGTH);
    if (text.length === 0) {
      continue;
    }
    if (headings.length >= maxHeadings) {
      truncated = true;
      break;
    }
    headings.push({ level, text });
  }

  const labelMap = buildLabelMap(doc);
  const seen = new Set<ElementLike>();
  const elements: InteractiveElement[] = [];
  const refs = new Map<string, ElementLike>();
  const candidateNodes = doc.querySelectorAll(INTERACTIVE_SELECTOR);

  for (let i = 0; i < candidateNodes.length; i += 1) {
    const el = candidateNodes[i];
    if (el === undefined || seen.has(el)) {
      continue;
    }
    seen.add(el);

    if (el.isConnected === false || isHiddenByAncestor(el, getComputedStyleFn)) {
      continue;
    }

    const bbox = toBoundingBox(el.getBoundingClientRect());
    if (bbox === null) {
      continue;
    }

    if (elements.length >= maxElements) {
      truncated = true;
      break;
    }

    const id = `e${elements.length + 1}`;
    const tag = el.tagName.toLowerCase().slice(0, 40);
    const inputType = getInputType(el);
    const role = inferRole(el, inputType);
    const name = resolveAccessibleName(el, doc, labelMap);
    const sensitive = isSensitiveField(el, inputType, name);

    const item: InteractiveElement = {
      id,
      tag,
      role,
      name,
      input_type: inputType,
      sensitive,
      bbox,
    };

    // Never populate `value` (or contextual text) on password, OTP, or payment/card fields.
    if (!sensitive) {
      const safeValue = readSafeValue(el, inputType);
      if (safeValue !== undefined) {
        item.value = safeValue;
      }
      if (role === "button" || role === "link" || role === "checkbox" || role === "radio") {
        const { context, price } = extractCardContextAndPrice(el, name);
        if (context !== undefined) {
          item.context = context;
        }
        if (price !== undefined) {
          item.price = price;
        }
      }
      if (tag === "a") {
        const href = el.getAttribute("href");
        if (href !== null && href.trim().length > 0) {
          try {
            const baseUrl = normalizeText(doc.location.href, MAX_URL_LENGTH);
            const pageOrigin = new URL(baseUrl).origin;
            const targetUrl = new URL(href.trim(), baseUrl);
            if (
              (targetUrl.protocol === "http:" || targetUrl.protocol === "https:") &&
              (new URL(baseUrl).protocol === "http:" || new URL(baseUrl).protocol === "https:") &&
              targetUrl.origin !== pageOrigin
            ) {
              item.is_external = true;
            }
          } catch {
            // Ignore malformed or relative-without-base URLs.
          }
        }
      }
    }

    elements.push(item);
    refs.set(id, el);
  }

  const detailPrice = extractDetailPagePrice(doc, getComputedStyleFn);
  const pageMap: PageMap = {
    url: normalizeText(doc.location.href, MAX_URL_LENGTH) || "about:blank",
    title: normalizeText(doc.title, MAX_TITLE_LENGTH),
    captured_at: now(),
    headings,
    elements,
    truncated,
  };
  if (detailPrice.page_subject !== undefined && detailPrice.page_price !== undefined) {
    pageMap.page_subject = detailPrice.page_subject;
    pageMap.page_price = detailPrice.page_price;
  }

  return {
    pageMap,
    refs,
  };
}

export function extractPageMap(doc: DocumentLike, options: ExtractOptions = {}): PageMap {
  return extractPageMapWithRefs(doc, options).pageMap;
}

export interface ObserverLike {
  observe(target: unknown, options: MutationObserverInit): void;
  disconnect(): void;
}

export interface DebouncedObserverOptions {
  delayMs?: number;
  observerFactory?: (callback: () => void) => ObserverLike;
  setTimeoutFn?: (fn: () => void, ms: number) => unknown;
  clearTimeoutFn?: (handle: unknown) => void;
}

export interface DebouncedObserverHandle {
  observer: ObserverLike;
  disconnect(): void;
}

export const DEFAULT_OBSERVER_INIT: MutationObserverInit = {
  childList: true,
  subtree: true,
  attributes: true,
  attributeFilter: [
    "hidden",
    "style",
    "class",
    "aria-hidden",
    "aria-label",
    "role",
    "disabled",
    "type",
    "value",
  ],
};

export function createDebouncedObserver(
  target: unknown,
  onRefresh: () => void,
  options: DebouncedObserverOptions = {},
): DebouncedObserverHandle {
  const delayMs = options.delayMs ?? 250;
  const observerFactory =
    options.observerFactory ?? ((callback: () => void) => new MutationObserver(callback));
  const setTimeoutFn = options.setTimeoutFn ?? ((fn, ms) => globalThis.setTimeout(fn, ms));
  const clearTimeoutFn =
    options.clearTimeoutFn ?? ((handle) => globalThis.clearTimeout(handle as number));

  let timer: unknown = undefined;

  const observer = observerFactory(() => {
    if (timer !== undefined) {
      clearTimeoutFn(timer);
    }
    timer = setTimeoutFn(() => {
      timer = undefined;
      onRefresh();
    }, delayMs);
  });

  observer.observe(target, DEFAULT_OBSERVER_INIT);

  return {
    observer,
    disconnect(): void {
      if (timer !== undefined) {
        clearTimeoutFn(timer);
        timer = undefined;
      }
      observer.disconnect();
    },
  };
}
