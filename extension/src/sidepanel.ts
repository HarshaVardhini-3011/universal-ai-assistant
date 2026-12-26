import { isSafeCitationUrl, runAgentStepAsync, sendEcho } from "./api.js";
import { validateNavigationUrl } from "./executor.js";
import {
  type ActionHistoryItem,
  type ActionRequest,
  type ActionResult,
  type ActionType,
  type AgentMode,
  type AgentRequest,
  type ConversationContext,
  type ExecuteActionMessage,
  type FinalAnswer,
  type GetPageMapRequest,
  type GuideStep,
  type IntentType,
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

const agentForm = requireElement<HTMLFormElement>("agent-form");
const agentModeSelect = requireElement<HTMLSelectElement>("agent-mode-select");
const agentGoalInput = requireElement<HTMLInputElement>("agent-goal-input");
const agentRunButton = requireElement<HTMLButtonElement>("agent-run-button");
const agentStopButton = requireElement<HTMLButtonElement>("agent-stop-button");
const agentGuideBox = requireElement<HTMLElement>("agent-guide-box");
const agentGuideList = requireElement<HTMLOListElement>("agent-guide-list");
const agentConfirmBox = requireElement<HTMLElement>("agent-confirm-box");
const agentConfirmText = requireElement<HTMLParagraphElement>("agent-confirm-text");
const agentConfirmYes = requireElement<HTMLButtonElement>("agent-confirm-yes");
const agentConfirmNo = requireElement<HTMLButtonElement>("agent-confirm-no");
const agentAnswerBox = requireElement<HTMLElement>("agent-answer-box");
const agentAnswerText = requireElement<HTMLParagraphElement>("agent-answer-text");
const agentCitationsList = requireElement<HTMLUListElement>("agent-citations-list");
const agentTrace = requireElement<HTMLUListElement>("agent-trace");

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

const DEFAULT_MAX_STEPS = 8;
const DEFAULT_MAX_RETRIES = 1;
const MAX_CONSECUTIVE_ACTION_FAILURES = 2;

interface PendingConfirmation {
  action: ActionRequest;
  reason: string;
  step: number;
  fingerprint: string;
}

interface AgentSession {
  tabId: number;
  goal: string;
  mode: AgentMode;
  step: number;
  maxSteps: number;
  maxRetries: number;
  consecutiveFailures: number;
  history: ActionHistoryItem[];
  executedFingerprints: Set<string>;
  pendingConfirmation?: PendingConfirmation;
  intentOverride?: IntentType;
}

let activeAgentSession: AgentSession | null = null;
let activeAbortController: AbortController | null = null;
let agentCancelled = false;
// Per-tab bounded conversation context (isolated across tabs and reset on origin change by backend).
const sessionContextByTab = new Map<number, ConversationContext>();

function actionFingerprint(step: number, action: ActionRequest): string {
  return `${step}:${JSON.stringify(action)}`;
}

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

function appendTraceLine(text: string): void {
  const li = document.createElement("li");
  li.textContent = text;
  agentTrace.appendChild(li);
  agentTrace.hidden = false;
  agentTrace.scrollTop = agentTrace.scrollHeight;
}

function renderGuideSteps(tabId: number, steps: GuideStep[]): void {
  agentGuideList.replaceChildren();
  for (const step of steps) {
    const li = document.createElement("li");
    li.textContent = step.instruction;
    if (step.target_id !== undefined) {
      const targetId = step.target_id;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-inline-highlight";
      btn.textContent = `Highlight ${targetId}`;
      btn.addEventListener("click", async () => {
        try {
          await runSingleAction(tabId, {
            action: "highlight",
            target_id: targetId,
            duration_ms: 4000,
          });
        } catch (err: unknown) {
          setError(`Could not highlight ${targetId}: ${err instanceof Error ? err.message : String(err)}`);
        }
      });
      li.appendChild(document.createTextNode(" "));
      li.appendChild(btn);
    }
    agentGuideList.appendChild(li);
  }
  agentGuideBox.hidden = false;
}

function renderFinalAnswer(finalAnswer: FinalAnswer): void {
  agentAnswerText.textContent = finalAnswer.answer;
  agentCitationsList.replaceChildren();
  for (const citation of finalAnswer.citations) {
    const li = document.createElement("li");
    if (isSafeCitationUrl(citation.url)) {
      const link = document.createElement("a");
      link.href = citation.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = `[${citation.id}] ${citation.title || citation.url}`;
      li.appendChild(link);
    } else {
      li.textContent = `[${citation.id}] ${citation.title || citation.url}`;
    }
    agentCitationsList.appendChild(li);
  }
  agentAnswerBox.hidden = false;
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

async function runSingleAction(tabId: number, request: ActionRequest): Promise<ActionResult> {
  if (request.action === "navigate") {
    return executeTabNavigation(tabId, request);
  }
  const msg: ExecuteActionMessage = { type: "EXECUTE_ACTION", request };
  const response: unknown = await chrome.tabs.sendMessage(tabId, msg);
  if (!isActionResult(response)) {
    throw new Error("Received an invalid ActionResult from the page.");
  }
  return response;
}

function setAgentBusy(busy: boolean): void {
  agentRunButton.disabled = busy;
  agentGoalInput.disabled = busy;
  agentModeSelect.disabled = busy;
  agentStopButton.hidden = !busy;
}

async function continueAgentLoop(
  session: AgentSession,
  executeConfirmedPending: boolean,
): Promise<void> {
  setAgentBusy(true);
  agentConfirmBox.hidden = true;
  activeAbortController = new AbortController();

  try {
    // Execute the exact pending action the user confirmed (never re-plan or double-execute!).
    if (executeConfirmedPending && session.pendingConfirmation !== undefined) {
      const pending = session.pendingConfirmation;
      delete session.pendingConfirmation;
      if (session.executedFingerprints.has(pending.fingerprint)) {
        appendTraceLine(`Skipped duplicate confirmed action at step ${pending.step}.`);
      } else {
        session.executedFingerprints.add(pending.fingerprint);
        appendTraceLine(
          `Step ${pending.step} [confirmed]: ${pending.action.action} — ${pending.reason}`,
        );
        const execResult = await runSingleAction(session.tabId, pending.action);
        renderActionResult(execResult);
        session.history.push({
          step: pending.step,
          action: pending.action,
          ok: execResult.ok,
          ...(execResult.error !== undefined ? { error: execResult.error } : {}),
        });
        session.consecutiveFailures = execResult.ok ? 0 : session.consecutiveFailures + 1;
        session.step = pending.step + 1;
        if (!execResult.ok) {
          appendTraceLine(`Confirmed action failed: ${execResult.error ?? "Unknown error"}`);
          if (session.consecutiveFailures >= MAX_CONSECUTIVE_ACTION_FAILURES) {
            appendTraceLine("Stopped: reached consecutive failure retry limit.");
            activeAgentSession = null;
            return;
          }
        }
      }
    }

    while (session.step <= session.maxSteps && !agentCancelled) {
      const pageMap = await fetchPageMap(session.tabId);
      renderPageMap(pageMap);

      const priorContext = sessionContextByTab.get(session.tabId);
      const req: AgentRequest = {
        goal: session.goal,
        page_map: pageMap,
        mode: session.mode,
        step: session.step,
        max_steps: session.maxSteps,
        max_retries: session.maxRetries,
        history: session.history,
        confirmed: false,
        ...(priorContext !== undefined ? { context: priorContext } : {}),
        ...(session.intentOverride !== undefined
          ? { intent_override: session.intentOverride }
          : {}),
      };

      const stepRes = await runAgentStepAsync(req, undefined, undefined, {
        signal: activeAbortController.signal,
      });
      if (stepRes.updated_context !== undefined) {
        sessionContextByTab.set(session.tabId, stepRes.updated_context);
      }
      session.intentOverride = stepRes.intent;

      if (agentCancelled) {
        appendTraceLine("Cancelled by user.");
        break;
      }

      if (stepRes.status === "guide" && stepRes.guide_steps !== undefined) {
        appendTraceLine(`Step ${stepRes.step} [guide]: showing ${stepRes.guide_steps.length} guided step(s) (no actions executed).`);
        renderGuideSteps(session.tabId, stepRes.guide_steps);
        // Optional non-mutating visual highlight for the first targeted step only.
        const firstTarget = stepRes.guide_steps.find((s) => s.target_id !== undefined)?.target_id;
        if (firstTarget !== undefined) {
          try {
            await runSingleAction(session.tabId, {
              action: "highlight",
              target_id: firstTarget,
              duration_ms: 4000,
            });
          } catch {
            // Non-fatal: guide text is already displayed safely.
          }
        }
        activeAgentSession = null;
        return;
      }

      if (stepRes.status === "clarify") {
        appendTraceLine(`Step ${stepRes.step} [${stepRes.intent}]: clarification needed.`);
        renderFinalAnswer({
          answer: stepRes.clarification_question ?? "Could you clarify your request?",
          abstained: false,
          confidence: 0,
          citations: [],
        });
        activeAgentSession = null;
        return;
      }

      if (stepRes.status === "answer" && stepRes.final_answer !== undefined) {
        appendTraceLine(
          `Step ${stepRes.step} [${stepRes.intent}]: answered${stepRes.final_answer.abstained ? " (abstained)" : ""}.`,
        );
        renderFinalAnswer(stepRes.final_answer);
        activeAgentSession = null;
        return;
      }

      if (stepRes.status === "confirm" && stepRes.planned_action !== undefined) {
        const planned = stepRes.planned_action;
        session.pendingConfirmation = {
          action: planned.action,
          reason: planned.reason,
          step: stepRes.step,
          fingerprint: actionFingerprint(stepRes.step, planned.action),
        };
        appendTraceLine(
          `Step ${stepRes.step} [${stepRes.intent}]: awaiting confirmation for ${planned.action.action}.`,
        );
        agentConfirmText.textContent =
          planned.confirmation_prompt ?? `Confirm action: ${planned.action.action}?`;
        agentConfirmYes.disabled = false;
        agentConfirmNo.disabled = false;
        agentConfirmBox.hidden = false;
        activeAgentSession = session;
        return;
      }

      if (stepRes.status === "stop") {
        appendTraceLine(`Stopped at step ${stepRes.step}: ${stepRes.error ?? "Finished."}`);
        if (stepRes.final_answer !== undefined) {
          renderFinalAnswer(stepRes.final_answer);
        } else if (stepRes.error !== undefined) {
          setError(stepRes.error);
        }
        activeAgentSession = null;
        return;
      }

      if (stepRes.status === "act" && stepRes.planned_action !== undefined) {
        const planned = stepRes.planned_action;
        const fp = actionFingerprint(stepRes.step, planned.action);
        if (session.executedFingerprints.has(fp)) {
          appendTraceLine(`Stopped: prevented duplicate action at step ${stepRes.step}.`);
          activeAgentSession = null;
          return;
        }
        session.executedFingerprints.add(fp);
        appendTraceLine(
          `Step ${stepRes.step} [${stepRes.intent}]: ${planned.action.action} — ${planned.reason}`,
        );
        const execResult = await runSingleAction(session.tabId, planned.action);
        renderActionResult(execResult);

        const historyItem: ActionHistoryItem = {
          step: session.step,
          action: planned.action,
          ok: execResult.ok,
          ...(execResult.error !== undefined ? { error: execResult.error } : {}),
        };
        session.history.push(historyItem);
        session.consecutiveFailures = execResult.ok ? 0 : session.consecutiveFailures + 1;
        session.step += 1;

        if (!execResult.ok) {
          appendTraceLine(`Action failed: ${execResult.error ?? "Unknown error"}`);
          if (session.consecutiveFailures >= MAX_CONSECUTIVE_ACTION_FAILURES) {
            appendTraceLine(
              `Stopped: reached consecutive action failure limit (${MAX_CONSECUTIVE_ACTION_FAILURES}).`,
            );
            activeAgentSession = null;
            return;
          }
        }
        continue;
      }

      setError("Agent returned an unexpected response shape.");
      break;
    }

    if (session.step > session.maxSteps && !agentCancelled) {
      appendTraceLine(`Stopped: reached max steps (${session.maxSteps}).`);
    }
    activeAgentSession = null;
  } catch (error: unknown) {
    if (error instanceof DOMException && error.name === "AbortError") {
      appendTraceLine("Cancelled by user.");
    } else {
      const detail = error instanceof Error ? error.message : String(error);
      setError(`Agent error: ${detail}`);
    }
    activeAgentSession = null;
  } finally {
    activeAbortController = null;
    setAgentBusy(false);
  }
}

agentForm.addEventListener("submit", async (event: SubmitEvent) => {
  event.preventDefault();
  setError(null);

  const goal = agentGoalInput.value.trim();
  if (goal.length === 0) {
    return;
  }

  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  const activeTab = tabs[0];
  if (activeTab?.id === undefined) {
    setError("No active tab found.");
    return;
  }

  agentCancelled = false;
  agentGuideBox.hidden = true;
  agentAnswerBox.hidden = true;
  agentConfirmBox.hidden = true;
  agentTrace.replaceChildren();
  agentTrace.hidden = true;

  activeAgentSession = {
    tabId: activeTab.id,
    goal,
    mode: agentModeSelect.value as AgentMode,
    step: 1,
    maxSteps: DEFAULT_MAX_STEPS,
    maxRetries: DEFAULT_MAX_RETRIES,
    consecutiveFailures: 0,
    history: [],
    executedFingerprints: new Set(),
  };

  await continueAgentLoop(activeAgentSession, false);
});

agentStopButton.addEventListener("click", () => {
  agentCancelled = true;
  activeAbortController?.abort();
  activeAgentSession = null;
  agentConfirmBox.hidden = true;
  setAgentBusy(false);
});

agentConfirmYes.addEventListener("click", async () => {
  if (activeAgentSession === null || activeAgentSession.pendingConfirmation === undefined) {
    return;
  }
  agentConfirmYes.disabled = true;
  agentConfirmNo.disabled = true;
  agentCancelled = false;
  await continueAgentLoop(activeAgentSession, true);
});

agentConfirmNo.addEventListener("click", () => {
  appendTraceLine("Action cancelled by user.");
  if (activeAgentSession !== null) {
    delete activeAgentSession.pendingConfirmation;
  }
  agentConfirmBox.hidden = true;
  activeAgentSession = null;
  setAgentBusy(false);
});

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

    const result = await runSingleAction(activeTab.id, built);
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
