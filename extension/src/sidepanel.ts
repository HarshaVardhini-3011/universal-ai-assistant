import { sendEcho } from "./api.js";
import {
  type GetPageMapRequest,
  type PageMap,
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

    const request: GetPageMapRequest = { type: "GET_PAGE_MAP", refresh: true };
    const response: unknown = await chrome.tabs.sendMessage(activeTab.id, request);
    if (!isPageMapMessageResponse(response)) {
      setError("Received an invalid PageMap response from the page.");
      return;
    }
    if (!response.ok) {
      setError(`Could not read page: ${response.error}`);
      return;
    }

    renderPageMap(response.page_map);
  } catch (error: unknown) {
    const detail = error instanceof Error ? error.message : String(error);
    setError(
      `Could not read this page (reload the tab or try a normal http/https page): ${detail}`,
    );
  } finally {
    readPageButton.disabled = false;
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
