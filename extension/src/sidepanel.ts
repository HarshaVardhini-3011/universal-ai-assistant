import { sendEcho } from "./api.js";
import { validateNavigationUrl } from "./executor.js";
import {
  type ActionRequest,
  type ActionResult,
  type ActionType,
  type ExecuteActionMessage,
  type GetPageMapRequest,
  type NavigateAction,
  type NavigateTarget,
  type PageMap,
  type ScrollDirection,
  isActionRequest,
  isActionResult,
  isPageMapMessageResponse,
} from "./types.js";

function requireElement<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (element === null) {
    throw new Error(`Missing required element #${id}`);
  }
  return element as T;
}

const form = requireElement<HTMLFormElement>("echo-form");
const input = requireElement<HTMLInputElement>("message-input");
const sendButton = requireElement<HTMLButtonElement>("send-button");
const messages = requireElement<HTMLElement>("messages");
const statusEl = requireElement<HTMLParagraphElement>("status");
const readPageButton = requireElement<HTMLButtonElement>("read-page-button");
const pageSummary = requireElement<HTMLElement>("page-summary");
const rawJsonDetails = requireElement<HTMLDetailsElement>("raw-json-details");
const rawJsonOutput = requireElement<HTMLPreElement>("raw-json-output");

const actionForm = requireElement<HTMLFormElement>("action-form");
const actionSelect = requireElement<HTMLSelectElement>("action-select");
const actionTargetIdInput = requireElement<HTMLInputElement>("action-target-id");
const actionScrollDirection = requireElement<HTMLSelectElement>("action-scroll-direction");
const actionTextInput = requireElement<HTMLInputElement>("action-text");
const actionClearInput = requireElement<HTMLInputElement>("action-clear");
const actionSelectValueInput = requireElement<HTMLInputElement>("action-select-value");
const actionNavTarget = requireElement<HTMLSelectElement>("action-nav-target");
const actionNavUrlInput = requireElement<HTMLInputElement>("action-nav-url");
const actionAllowCrossOrigin = requireElement<HTMLInputElement>("action-allow-cross-origin");
const runActionButton = requireElement<HTMLButtonElement>("run-action-button");
const actionStatus = requireElement<HTMLParagraphElement>("action-status");
const actionResultDetails = requireElement<HTMLDetailsElement>("action-result-details");
const actionResultOutput = requireElement<HTMLPreElement>("action-result-output");

const fieldTargetId = requireElement<HTMLElement>("field-target-id");
const fieldScrollDirection = requireElement<HTMLElement>("field-scroll-direction");
const fieldText = requireElement<HTMLElement>("field-text");
const fieldClear = requireElement<HTMLElement>("field-clear");
const fieldSelectValue = requireElement<HTMLElement>("field-select-value");
const fieldNavTarget = requireElement<HTMLElement>("field-nav-target");
const fieldNavUrl = requireElement<HTMLElement>("field-nav-url");
const fieldAllowCrossOrigin = requireElement<HTMLElement>("field-allow-cross-origin");

function setError(message: string | null): void {
  if (message === null) {
    statusEl.textContent = "";
    statusEl.hidden = true;
    return;
  }
  statusEl.textContent = message;
  statusEl.hidden = false;
}

function appendMessage(role: "user" | "reply", text: string): void {
  const item = document.createElement("div");
  item.className = `message message-${role}`;
  // Treat all content strictly as untrusted plain text; never use innerHTML.
  item.textContent = text;
  messages.appendChild(item);
  messages.scrollTop = messages.scrollHeight;
}

function appendSummaryLine(container: HTMLElement, label: string, value: string): void {
  const line = document.createElement("p");
  line.className = "summary-meta";
  const strong = document.createElement("strong");
  strong.textContent = `${label}: `;
  line.appendChild(strong);
  line.appendChild(document.createTextNode(value));
  container.appendChild(line);
}

function renderPageMap(pageMap: PageMap): void {
  pageSummary.replaceChildren();

  const sensitiveCount = pageMap.elements.filter((el) => el.sensitive).length;
  appendSummaryLine(pageSummary, "Title", pageMap.title || "(untitled)");
  appendSummaryLine(pageSummary, "URL", pageMap.url);
  appendSummaryLine(
    pageSummary,
    "Counts",
    `${pageMap.headings.length} headings, ${pageMap.elements.length} interactive elements, ${sensitiveCount} redacted${pageMap.truncated ? " (truncated)" : ""}`,
  );

  if (pageMap.headings.length > 0) {
    const title = document.createElement("p");
    title.className = "summary-heading";
    title.textContent = "Headings";
    pageSummary.appendChild(title);

    const list = document.createElement("ul");
    list.className = "summary-list";
    for (const heading of pageMap.headings) {
      const li = document.createElement("li");
      li.textContent = `h${heading.level}: ${heading.text}`;
      list.appendChild(li);
    }
    pageSummary.appendChild(list);
  }

  if (pageMap.elements.length > 0) {
    const title = document.createElement("p");
    title.className = "summary-heading";
    title.textContent = "Interactive elements";
    pageSummary.appendChild(title);

    const list = document.createElement("ul");
    list.className = "summary-list";
    for (const el of pageMap.elements) {
      const li = document.createElement("li");
      const typeLabel = el.input_type !== null ? ` [${el.input_type}]` : "";
      const redactedLabel = el.sensitive ? " [redacted]" : "";
      const nameLabel = el.name.length > 0 ? ` "${el.name}"` : "";
      const box = `(${el.bbox.x},${el.bbox.y} ${el.bbox.width}x${el.bbox.height})`;
      li.textContent = `${el.id} ${el.role} <${el.tag}>${typeLabel}${nameLabel}${redactedLabel} ${box}`;
      list.appendChild(li);
    }
    pageSummary.appendChild(list);
  }

  rawJsonOutput.textContent = JSON.stringify(pageMap, null, 2);
  pageSummary.hidden = false;
  rawJsonDetails.hidden = false;
}

function renderActionResult(result: ActionResult): void {
  const targetLabel = result.target_id !== undefined ? ` on ${result.target_id}` : "";
  actionStatus.className = `action-status ${result.ok ? "action-status-ok" : "action-status-err"}`;
  actionStatus.textContent = result.ok
    ? `OK: ${result.action}${targetLabel}`
    : `FAILED: ${result.action}${targetLabel} — ${result.error ?? "Unknown error"}`;
  actionStatus.hidden = false;

  actionResultOutput.textContent = JSON.stringify(result, null, 2);
  actionResultDetails.hidden = false;
  renderPageMap(result.page_map);
}

function updateActionFormVisibility(): void {
  const action = actionSelect.value as ActionType;
  const navTarget = actionNavTarget.value as NavigateTarget;

  fieldTargetId.hidden = action === "navigate";
  fieldScrollDirection.hidden = action !== "scroll";
  fieldText.hidden = action !== "type";
  fieldClear.hidden = action !== "type";
  fieldSelectValue.hidden = action !== "select";
  fieldNavTarget.hidden = action !== "navigate";
  fieldNavUrl.hidden = action !== "navigate" || navTarget !== "url";
  fieldAllowCrossOrigin.hidden = action !== "navigate" || navTarget !== "url";
}

function buildActionRequestFromForm(): ActionRequest | string {
  const action = actionSelect.value as ActionType;
  const targetId = actionTargetIdInput.value.trim();

  let request: unknown;
  switch (action) {
    case "highlight":
      request = { action: "highlight", target_id: targetId };
      break;
    case "scroll": {
      const direction = actionScrollDirection.value as ScrollDirection | "";
      const obj: Record<string, unknown> = { action: "scroll" };
      if (targetId.length > 0) {
        obj["target_id"] = targetId;
      }
      if (direction.length > 0) {
        obj["direction"] = direction;
      }
      request = obj;
      break;
    }
    case "click":
      request = { action: "click", target_id: targetId };
      break;
    case "type":
      request = {
        action: "type",
        target_id: targetId,
        text: actionTextInput.value,
        clear: actionClearInput.checked,
      };
      break;
    case "select":
      request = {
        action: "select",
        target_id: targetId,
        value: actionSelectValueInput.value,
      };
      break;
    case "navigate": {
      const target = actionNavTarget.value as NavigateTarget;
      const obj: Record<string, unknown> = {
        action: "navigate",
        target,
        allow_cross_origin: actionAllowCrossOrigin.checked,
      };
      if (target === "url") {
        obj["url"] = actionNavUrlInput.value.trim();
      }
      request = obj;
      break;
    }
  }

  if (!isActionRequest(request)) {
    return "Invalid action parameters. Check target ID (e.g. e1), URL scheme, or required fields.";
  }
  return request;
}

async function fetchPageMap(tabId: number): Promise<PageMap> {
  const request: GetPageMapRequest = { type: "GET_PAGE_MAP", refresh: true };
  const response: unknown = await chrome.tabs.sendMessage(tabId, request);
  if (!isPageMapMessageResponse(response)) {
    throw new Error("Received an invalid PageMap response from the page.");
  }
  if (!response.ok) {
    throw new Error(response.error);
  }
  return response.page_map;
}

function waitForTabComplete(tabId: number, timeoutMs: number = 10_000): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      chrome.tabs.onUpdated.removeListener(listener);
      reject(new Error("Timed out waiting for navigation to finish"));
    }, timeoutMs);

    const listener = (updatedTabId: number, changeInfo: { status?: string }): void => {
      if (updatedTabId === tabId && changeInfo.status === "complete") {
        window.clearTimeout(timer);
        chrome.tabs.onUpdated.removeListener(listener);
        resolve();
      }
    };

    chrome.tabs.onUpdated.addListener(listener);
  });
}

async function executeTabNavigation(tabId: number, request: NavigateAction): Promise<ActionResult> {
  const currentMap = await fetchPageMap(tabId);

  if (request.target === "url") {
    const validated = validateNavigationUrl(
      request.url ?? "",
      currentMap.url,
      request.allow_cross_origin === true,
    );
    if (!validated.ok) {
      return { ok: false, action: "navigate", error: validated.error, page_map: currentMap };
    }

    const currentParsed = new URL(currentMap.url);
    const nextParsed = new URL(validated.href);
    const isSameDocument =
      currentParsed.origin === nextParsed.origin &&
      currentParsed.pathname === nextParsed.pathname &&
      currentParsed.search === nextParsed.search;

    if (isSameDocument) {
      const msg: ExecuteActionMessage = { type: "EXECUTE_ACTION", request };
      const response: unknown = await chrome.tabs.sendMessage(tabId, msg);
      if (!isActionResult(response)) {
        throw new Error("Received an invalid ActionResult from the page.");
      }
      return response;
    }

    const loaded = waitForTabComplete(tabId);
    await chrome.tabs.update(tabId, { url: validated.href });
    await loaded;
    const freshMap = await fetchPageMap(tabId);
    return { ok: true, action: "navigate", page_map: freshMap };
  }

  const loaded = waitForTabComplete(tabId);
  if (request.target === "back") {
    await chrome.tabs.goBack(tabId);
  } else {
    await chrome.tabs.goForward(tabId);
  }
  await loaded;
  const freshMap = await fetchPageMap(tabId);
  return { ok: true, action: "navigate", page_map: freshMap };
}

actionSelect.addEventListener("change", updateActionFormVisibility);
actionNavTarget.addEventListener("change", updateActionFormVisibility);
updateActionFormVisibility();

readPageButton.addEventListener("click", async () => {
  setError(null);
  readPageButton.disabled = true;

  try {
    const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
    const activeTab = tabs[0];
    if (activeTab?.id === undefined) {
      setError("No active tab found.");
      return;
    }

    const pageMap = await fetchPageMap(activeTab.id);
    renderPageMap(pageMap);
  } catch (error: unknown) {
    const detail = error instanceof Error ? error.message : String(error);
    setError(
      `Could not read this page (reload the tab or try a normal http/https page): ${detail}`,
    );
  } finally {
    readPageButton.disabled = false;
  }
});

actionForm.addEventListener("submit", async (event: SubmitEvent) => {
  event.preventDefault();
  setError(null);

  const built = buildActionRequestFromForm();
  if (typeof built === "string") {
    setError(built);
    return;
  }

  runActionButton.disabled = true;
  try {
    const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
    const activeTab = tabs[0];
    if (activeTab?.id === undefined) {
      setError("No active tab found.");
      return;
    }

    let result: ActionResult;
    if (built.action === "navigate") {
      result = await executeTabNavigation(activeTab.id, built);
    } else {
      const msg: ExecuteActionMessage = { type: "EXECUTE_ACTION", request: built };
      const response: unknown = await chrome.tabs.sendMessage(activeTab.id, msg);
      if (!isActionResult(response)) {
        setError("Received an invalid ActionResult from the page.");
        return;
      }
      result = response;
    }

    renderActionResult(result);
  } catch (error: unknown) {
    const detail = error instanceof Error ? error.message : String(error);
    setError(`Action failed: ${detail}`);
  } finally {
    runActionButton.disabled = false;
  }
});

form.addEventListener("submit", async (event: SubmitEvent) => {
  event.preventDefault();

  const text = input.value.trim();
  if (text.length === 0) {
    return;
  }

  setError(null);
  input.value = "";
  input.disabled = true;
  sendButton.disabled = true;
  appendMessage("user", text);

  try {
    const result = await sendEcho(text);
    appendMessage("reply", result.reply);
  } catch (error: unknown) {
    const detail = error instanceof Error ? error.message : String(error);
    setError(`Could not reach backend: ${detail}`);
  } finally {
    input.disabled = false;
    sendButton.disabled = false;
    input.focus();
  }
});
