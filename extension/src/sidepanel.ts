import { sendEcho } from "./api.js";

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
