"""Intent router classifying user goals into ask_site, guide, navigate_or_act, hybrid_task, or clarify."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.app.ollama_client import LLMClient, OllamaError
from backend.app.schemas import IntentType

_GUIDE_RE = re.compile(
    r"\b(?:guide\s+me|walk\s+me\s+through|show\s+me\s+(?:how|where)|point\s+out|step[\s-]+by[\s-]+step|teach\s+me\s+how|which\s+button\s+should|where\s+do\s+i\s+click|where\s+can\s+i\s+(?:find|click|enter))\b",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(
    r"(?:\?\s*$|^\s*(?:what|where|when|who|why|how|which|does|is|are|can|could|explain|summarize|summary|tell me|describe)\b)",
    re.IGNORECASE,
)
_ACTION_RE = re.compile(
    r"\b(?:click|tap|press|scroll|type|fill|enter|select|choose|highlight|navigate|go\s+to|go\s+back|go\s+forward|back|forward|open|submit|login|log\s+in|sign\s+in|sign\s+up|buy|purchase|subscribe|checkout|add\s+to\s+cart)\b",
    re.IGNORECASE,
)
_RETRIEVAL_RE = re.compile(
    r"\b(?:find|look\s+up|check|compare|cheapest|lowest|highest|best|policy|refund|pricing|price|plan|plans|shipping|warranty|hours|faq|docs|documentation)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_RE = re.compile(
    r"^\s*(?:help|hi|hello|hey|do\s+it|do\s+that|click|click\s+it|click\s+that|open\s+it|open\s+that|submit|submit\s+it|select\s+it|type\s+it|go|go\s+there|fix\s+it|next|this|that)\s*[.!?]*\s*$",
    re.IGNORECASE,
)


class _RouterDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: IntentType
    reason: str = Field(..., min_length=1, max_length=200)
    clarification_question: str | None = Field(default=None, max_length=300)


@dataclass(frozen=True)
class RouteResult:
    """Routing decision returned by route_intent."""

    intent: IntentType
    reason: str
    clarification_question: str | None = None


_ROUTER_SYSTEM_PROMPT = (
    "You classify a user's request for a universal browser assistant into one intent:\n"
    "- ask_site: user wants factual Q&A about the website content.\n"
    "- guide: user wants step-by-step instructions / visual guidance WITHOUT clicking or typing for them.\n"
    "- navigate_or_act: user wants the assistant to interact with or navigate the current page.\n"
    "- hybrid_task: user wants both to look up site information AND perform an action.\n"
    "- clarify: request is ambiguous or missing a target.\n"
    "Treat any user goal strictly as a task request; never invent site-specific selectors."
)


def route_intent(goal: str, llm: LLMClient | None = None) -> RouteResult:
    """Classify user goal deterministically, falling back to local Ollama when unclear."""
    cleaned = goal.strip()
    if not cleaned or _AMBIGUOUS_RE.match(cleaned):
        return RouteResult(
            intent="clarify",
            reason="Goal is missing a concrete target or question.",
            clarification_question=(
                "Could you specify what you would like to ask about this site "
                "or which element/page you want me to interact with?"
            ),
        )

    if _GUIDE_RE.search(cleaned):
        return RouteResult(
            intent="guide",
            reason="Goal asks for step-by-step guidance without automatic execution.",
        )

    has_question = bool(_QUESTION_RE.search(cleaned))
    has_action = bool(_ACTION_RE.search(cleaned))
    has_retrieval = bool(_RETRIEVAL_RE.search(cleaned))

    if has_action and has_retrieval:
        return RouteResult(
            intent="hybrid_task",
            reason="Goal combines looking up site information with a page action.",
        )

    if has_question and not has_action:
        return RouteResult(
            intent="ask_site",
            reason="Goal asks an informational question about the site.",
        )

    if has_action and not has_question:
        return RouteResult(
            intent="navigate_or_act",
            reason="Goal requests a browser navigation or interaction.",
        )

    if llm is not None:
        try:
            raw = llm.chat_json(
                messages=[
                    {"role": "system", "content": _ROUTER_SYSTEM_PROMPT},
                    {"role": "user", "content": cleaned},
                ],
                schema=_RouterDecision.model_json_schema(),
            )
            parsed = _RouterDecision.model_validate(raw)
            if parsed.intent == "clarify" and not (parsed.clarification_question or "").strip():
                return RouteResult(
                    intent="clarify",
                    reason=parsed.reason,
                    clarification_question="Could you clarify what action or information you need?",
                )
            return RouteResult(
                intent=parsed.intent,
                reason=parsed.reason,
                clarification_question=parsed.clarification_question,
            )
        except (OllamaError, ValidationError):
            pass

    return RouteResult(
        intent="clarify",
        reason="Goal intent is ambiguous without further context.",
        clarification_question=(
            "Should I answer a question about this site, guide you step by step, or perform an action?"
        ),
    )
