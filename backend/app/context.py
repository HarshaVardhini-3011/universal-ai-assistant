"""Bounded, origin-isolated multi-step task context and follow-up reference resolution.

Never stores raw DOM references, passwords, cookies, or form values.
Always revalidates any previously referenced entity against the LIVE PageMap before acting.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from backend.app.retriever import tokenize
from backend.app.schemas import (
    AgentStepResponse,
    ClickAction,
    ConversationContext,
    FocusedEntity,
    InteractiveElement,
    NavigateAction,
    PageMap,
    PlannedAction,
    VisitedPageRef,
)

MAX_VISITED_PAGES = 10
MAX_COMPLETED_STEPS = 12

_EXPLAIN_THIS_RE = re.compile(
    r"^\s*(?:please\s+)?(?:explain|summarize|describe|tell\s+me\s+about)\s+(?:this|this\s+page|the\s+current\s+page|what(?:'s|\s+is)\s+on\s+this\s+page)\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_PRICE_FOLLOWUP_RE = re.compile(
    r"^\s*(?:what\s+(?:is|'s)\s+(?:its|the|that)\s+price|how\s+much\s+(?:is|does)\s+(?:it|that)(?:\s+cost)?)\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_OPEN_REF_RE = re.compile(
    r"^\s*(?:please\s+)?(?:open|click|view|select)\s+(?:that|it|this|that\s+page|that\s+link|that\s+item|that\s+product|the\s+same\s+(?:page|item|product|link))\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_GO_BACK_PREV_RE = re.compile(
    r"^\s*(?:please\s+)?(?:go\s+back|return)\s+to\s+(?:the\s+)?previous\s+(?:result|page|site|screen)\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_CONTINUE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:continue|resume)(?:\s+from\s+where\s+(?:we|i)\s+(?:stopped|left\s+off))?\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_MORE_INFO_RE = re.compile(
    r"^\s*(?:please\s+)?(?:find|tell\s+me|give\s+me)\s+more\s+(?:info|information|details)\s+about\s+(?:it|that|this)\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_CHEAPEST_QUERY_RE = re.compile(
    r"\b(?:cheapest|lowest\s+price(?:d)?|least\s+expensive)\b",
    re.IGNORECASE,
)
_EXPENSIVE_QUERY_RE = re.compile(
    r"\b(?:most\s+expensive|highest\s+price(?:d)?|priciest)\b",
    re.IGNORECASE,
)
_NAMED_PRICE_QUERY_RE = re.compile(
    r"^\s*(?:what\s+(?:is|'s)\s+the\s+price\s+(?:of|for)|how\s+much\s+(?:is|does))\s+(?:the\s+)?(.+?)(?:\s+(?:cost|on\s+this\s+page))?\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_PRICE_AMOUNT_RE = re.compile(r"([$£€¥₹])\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)")


def _parse_price_amount(raw: str | None) -> tuple[str, float] | None:
    """Parse universal currency symbol and numeric amount from a displayed price string."""
    if not raw:
        return None
    m = _PRICE_AMOUNT_RE.search(raw)
    if not m:
        return None
    symbol = m.group(1)
    try:
        amount = float(m.group(2).replace(",", ""))
    except ValueError:
        return None
    return symbol, amount


def _collect_live_priced_items(page_map: PageMap) -> list[tuple[str, str, str, float, str]]:
    """Return deduplicated non-sensitive live priced items: (label, price_str, currency, amount, element_id)."""
    seen: dict[tuple[str, str], tuple[str, str, str, float, str]] = {}
    for el in page_map.elements:
        if el.sensitive or not el.price:
            continue
        parsed = _parse_price_amount(el.price)
        if parsed is None:
            continue
        label = (el.context or el.name or el.role).strip()
        if not label:
            continue
        key = (label.lower(), el.price.strip())
        if key not in seen:
            seen[key] = (label, el.price.strip(), parsed[0], parsed[1], el.id)
    return list(seen.values())


def origin_of(url: str) -> str:
    """Return normalized 'scheme://netloc' origin, or '' if invalid."""
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme.lower() in {"http", "https"} and parsed.netloc:
            return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
    except ValueError:
        pass
    return ""


def sanitize_context_for_page(
    raw_ctx: ConversationContext | None,
    page_map: PageMap,
) -> ConversationContext:
    """Isolate context strictly by origin and record the current visited page."""
    current_origin = origin_of(page_map.url)
    if raw_ctx is None:
        base = ConversationContext(session_origin=current_origin or None)
    elif (
        raw_ctx.session_origin
        and current_origin
        and raw_ctx.session_origin.lower() != current_origin.lower()
    ):
        # Cross-origin transition: isolate context completely so unrelated site state never bleeds over!
        base = ConversationContext(session_origin=current_origin)
    else:
        base = raw_ctx.model_copy(deep=True)
        if not base.session_origin and current_origin:
            base.session_origin = current_origin

    visited = list(base.visited_pages)
    if current_origin:
        if not visited or visited[-1].url != page_map.url:
            visited.append(
                VisitedPageRef(
                    url=page_map.url,
                    title=page_map.title[:500],
                    origin=current_origin,
                )
            )
        base.visited_pages = visited[-MAX_VISITED_PAGES:]
    return base


def _summarize_current_page(page_map: PageMap) -> str:
    """Produce a grounded summary strictly from live visible PageMap metadata."""
    parts: list[str] = []
    title = page_map.title.strip() or "(untitled)"
    parts.append(f"Current page: {title} ({page_map.url}).")

    if page_map.headings:
        h_texts = [h.text.strip() for h in page_map.headings[:6] if h.text.strip()]
        if h_texts:
            parts.append("Headings: " + "; ".join(h_texts) + ".")

    links = sum(1 for el in page_map.elements if el.role == "link")
    buttons = sum(1 for el in page_map.elements if el.role == "button")
    inputs = sum(1 for el in page_map.elements if el.role in {"textbox", "searchbox", "combobox"})
    sensitive = sum(1 for el in page_map.elements if el.sensitive)
    counts_msg = f"Interactive controls: {links} link(s), {buttons} button(s), {inputs} input/select field(s)"
    if sensitive:
        counts_msg += f" ({sensitive} sensitive field(s) protected)"
    parts.append(counts_msg + ".")

    priced = [
        f"{el.context or el.name} ({el.price})"
        for el in page_map.elements
        if el.price and (el.context or el.name)
    ]
    if priced:
        # Deduplicate preserving order.
        unique_priced = list(dict.fromkeys(priced))[:4]
        parts.append("Visible priced items: " + ", ".join(unique_priced) + ".")
    elif page_map.page_subject and page_map.page_price:
        parts.append(f"Primary item price: {page_map.page_subject} ({page_map.page_price}).")

    return " ".join(parts)[:2000]


def _find_live_matches_for_entity(
    entity: FocusedEntity,
    elements: list[InteractiveElement],
) -> list[InteractiveElement]:
    """Revalidate a previously referenced entity against the LIVE PageMap (never stale IDs)."""
    target_lower = entity.name.strip().lower()
    exact = [
        el
        for el in elements
        if not el.sensitive
        and (
            el.name.strip().lower() == target_lower
            or (el.context or "").strip().lower() == target_lower
        )
    ]
    if exact:
        return exact

    tokens = set(tokenize(entity.name))
    if not tokens:
        return []
    return [
        el
        for el in elements
        if not el.sensitive
        and tokens.issubset(set(tokenize(f"{el.name} {el.context or ''}")))
    ]


def resolve_followup_reference(
    goal: str,
    page_map: PageMap,
    ctx: ConversationContext,
    *,
    step: int,
    max_steps: int,
    intent: str,
) -> AgentStepResponse | None:
    """Resolve natural follow-up references safely using bounded origin-isolated context.

    Never executes on stale IDs or ambiguous matches; returns None when the request is not a follow-up.
    """
    cleaned = goal.strip()

    # 1. "Explain this" / "Summarize this page"
    if _EXPLAIN_THIS_RE.match(cleaned):
        from backend.app.schemas import FinalAnswer

        summary = _summarize_current_page(page_map)
        return AgentStepResponse(
            intent="ask_site",
            status="answer",
            step=step,
            max_steps=max_steps,
            final_answer=FinalAnswer(
                answer=summary,
                abstained=False,
                confidence=1.0,
                citations=[],
            ),
        )

    # 2. "What is its price?" / "How much is it?"
    if _PRICE_FOLLOWUP_RE.match(cleaned):
        from backend.app.schemas import FinalAnswer

        entity = ctx.last_entity
        if entity is None:
            return AgentStepResponse(
                intent="clarify",
                status="clarify",
                step=step,
                max_steps=max_steps,
                clarification_question="Which product or item would you like me to check the price for?",
            )

        live_matches = _find_live_matches_for_entity(entity, page_map.elements)
        live_price = next((el.price for el in live_matches if el.price), None)
        if not live_price and page_map.page_price and page_map.page_subject:
            subj_l = page_map.page_subject.lower()
            ent_l = entity.name.strip().lower()
            if subj_l in ent_l or ent_l in subj_l:
                live_price = page_map.page_price
        if live_price:
            return AgentStepResponse(
                intent="ask_site",
                status="answer",
                step=step,
                max_steps=max_steps,
                final_answer=FinalAnswer(
                    answer=f"The displayed price for '{entity.name}' on this page is {live_price}.",
                    abstained=False,
                    confidence=1.0,
                    citations=[],
                ),
            )
        if entity.price and origin_of(entity.source_url) == origin_of(page_map.url):
            return AgentStepResponse(
                intent="ask_site",
                status="answer",
                step=step,
                max_steps=max_steps,
                final_answer=FinalAnswer(
                    answer=f"The last observed price for '{entity.name}' (captured on {entity.source_url}) was {entity.price}.",
                    abstained=False,
                    confidence=0.9,
                    citations=[],
                ),
            )
        return AgentStepResponse(
            intent="clarify",
            status="clarify",
            step=step,
            max_steps=max_steps,
            clarification_question=f"I could not find a displayed price for '{entity.name}' on the current page. Which item should I inspect?",
        )

    # 3. "Open that page" / "Open it" / "Click it"
    if _OPEN_REF_RE.match(cleaned):
        entity = ctx.last_entity
        if entity is None:
            return AgentStepResponse(
                intent="clarify",
                status="clarify",
                step=step,
                max_steps=max_steps,
                clarification_question="Which link, item, or page would you like me to open?",
            )
        live_matches = _find_live_matches_for_entity(entity, page_map.elements)
        if len(live_matches) == 1:
            target = live_matches[0]
            return AgentStepResponse(
                intent="navigate_or_act",
                status="act",
                step=step,
                max_steps=max_steps,
                planned_action=PlannedAction(
                    action=ClickAction(action="click", target_id=target.id),
                    reason=f"Open previously referenced '{entity.name}' ({target.id})",
                    requires_confirmation=False,
                ),
            )
        if len(live_matches) > 1:
            labels = ", ".join(f"{el.id} ('{el.name or el.role}')" for el in live_matches[:3])
            return AgentStepResponse(
                intent="clarify",
                status="clarify",
                step=step,
                max_steps=max_steps,
                clarification_question=f"Multiple elements match '{entity.name}': {labels}. Which element ID should I open?",
            )
        return AgentStepResponse(
            intent="clarify",
            status="clarify",
            step=step,
            max_steps=max_steps,
            clarification_question=f"'{entity.name}' is no longer visible on the current page ({page_map.url}). Please specify another element or navigate back first.",
        )

    # 4. "Go back to the previous result" / "Go back to the previous page"
    if _GO_BACK_PREV_RE.match(cleaned):
        if len(ctx.visited_pages) >= 2:
            prev = ctx.visited_pages[-2]
            return AgentStepResponse(
                intent="navigate_or_act",
                status="act",
                step=step,
                max_steps=max_steps,
                planned_action=PlannedAction(
                    action=NavigateAction(action="navigate", target="back"),
                    reason=f"Return to previous page '{prev.title or prev.url}'",
                    requires_confirmation=False,
                ),
            )
        return AgentStepResponse(
            intent="clarify",
            status="clarify",
            step=step,
            max_steps=max_steps,
            clarification_question="I do not have a previous page recorded in this session on the current site. Please specify where you would like to go.",
        )

    # 5. "Continue from where we stopped" / "Resume"
    if _CONTINUE_RE.match(cleaned):
        if ctx.pending_clarification:
            return AgentStepResponse(
                intent="clarify",
                status="clarify",
                step=step,
                max_steps=max_steps,
                clarification_question=f"Before continuing, please clarify: {ctx.pending_clarification}",
            )
        if ctx.last_interrupted_step:
            return AgentStepResponse(
                intent="clarify",
                status="clarify",
                step=step,
                max_steps=max_steps,
                clarification_question=f"The previous task stopped safely at: {ctx.last_interrupted_step}. Please specify how you would like to proceed (paused steps are not auto-replayed).",
            )
        return AgentStepResponse(
            intent="clarify",
            status="clarify",
            step=step,
            max_steps=max_steps,
            clarification_question="There is no paused task to resume in this session. What would you like to do next?",
        )

    # 6. "Find more information about it" / "Tell me more about it"
    if _MORE_INFO_RE.match(cleaned):
        from backend.app.schemas import FinalAnswer

        entity = ctx.last_entity
        if entity is None:
            return AgentStepResponse(
                intent="clarify",
                status="clarify",
                step=step,
                max_steps=max_steps,
                clarification_question="What topic or item would you like more information about?",
            )
        live_matches = _find_live_matches_for_entity(entity, page_map.elements)
        if live_matches:
            # Check whether multiple genuinely distinct entities tie ambiguously.
            distinct_names = {
                (el.context or el.name).strip().lower()
                for el in live_matches
                if (el.context or el.name).strip()
            }
            if len(distinct_names) > 1 and entity.name.strip().lower() not in distinct_names:
                labels = ", ".join(f"{el.id} ('{el.context or el.name}')" for el in live_matches[:3])
                return AgentStepResponse(
                    intent="clarify",
                    status="clarify",
                    step=step,
                    max_steps=max_steps,
                    clarification_question=f"Multiple items match '{entity.name}': {labels}. Which one would you like more details about?",
                )

            # Prefer the live match that carries both matching role and displayed price.
            priced_matches = [el for el in live_matches if el.price]
            role_and_price = [el for el in priced_matches if el.role == entity.role]
            role_only = [el for el in live_matches if el.role == entity.role]
            chosen = (
                role_and_price[0]
                if role_and_price
                else (priced_matches[0] if priced_matches else (role_only[0] if role_only else live_matches[0]))
            )
            details = [f"'{chosen.context or chosen.name}' ({chosen.role}, id={chosen.id})"]
            live_price = chosen.price or next((el.price for el in live_matches if el.price), None)
            if live_price:
                details.append(f"displayed price: {live_price}")
            elif entity.price and origin_of(entity.source_url) == origin_of(page_map.url):
                details.append(f"last observed price on {entity.source_url}: {entity.price}")
            return AgentStepResponse(
                intent="ask_site",
                status="answer",
                step=step,
                max_steps=max_steps,
                final_answer=FinalAnswer(
                    answer=f"On the current page ({page_map.url}), I see " + ", ".join(details) + ".",
                    abstained=False,
                    confidence=1.0,
                    citations=[],
                ),
            )
        if entity.price and origin_of(entity.source_url) == origin_of(page_map.url):
            return AgentStepResponse(
                intent="ask_site",
                status="answer",
                step=step,
                max_steps=max_steps,
                final_answer=FinalAnswer(
                    answer=f"'{entity.name}' is not currently listed on {page_map.url}, but its last observed price on {entity.source_url} was {entity.price}.",
                    abstained=False,
                    confidence=0.9,
                    citations=[],
                ),
            )
        return AgentStepResponse(
            intent="clarify",
            status="clarify",
            step=step,
            max_steps=max_steps,
            clarification_question=f"'{entity.name}' is not present on the current page. Would you like me to navigate back or search the site?",
        )

    # 7. Live-PageMap extremum price queries ("cheapest", "lowest price", "most expensive", "highest price").
    want_min = bool(_CHEAPEST_QUERY_RE.search(cleaned))
    want_max = bool(_EXPENSIVE_QUERY_RE.search(cleaned))
    if want_min ^ want_max:
        from backend.app.schemas import FinalAnswer

        priced_items = _collect_live_priced_items(page_map)
        if priced_items:
            currencies = {item[2] for item in priced_items}
            if len(currencies) > 1:
                return AgentStepResponse(
                    intent="clarify",
                    status="clarify",
                    step=step,
                    max_steps=max_steps,
                    clarification_question=(
                        f"I see prices in multiple currencies ({', '.join(sorted(currencies))}) on this page, "
                        "so I cannot safely rank them without a conversion rate. Which item should I inspect?"
                    ),
                )
            extreme = min(item[3] for item in priced_items) if want_min else max(item[3] for item in priced_items)
            matches = [item for item in priced_items if abs(item[3] - extreme) < 1e-9]
            label_word = "cheapest" if want_min else "most expensive"
            if len(matches) == 1:
                m_label, m_price, _, _, m_id = matches[0]
                return AgentStepResponse(
                    intent="ask_site",
                    status="answer",
                    step=step,
                    max_steps=max_steps,
                    final_answer=FinalAnswer(
                        answer=f"The {label_word} item displayed on this page ({page_map.url}) is '{m_label}' at {m_price} (ref: {m_id}).",
                        abstained=False,
                        confidence=1.0,
                        citations=[],
                    ),
                )
            listed = ", ".join(f"'{m[0]}' ({m[1]}, {m[4]})" for m in matches[:4])
            return AgentStepResponse(
                intent="ask_site",
                status="answer",
                step=step,
                max_steps=max_steps,
                final_answer=FinalAnswer(
                    answer=f"Multiple items tie for {label_word} on this page ({page_map.url}): {listed}.",
                    abstained=False,
                    confidence=1.0,
                    citations=[],
                ),
            )

    # 8. Active-page specific product price query ("What is the price of <X>?").
    m_price = _NAMED_PRICE_QUERY_RE.match(cleaned)
    if m_price:
        from backend.app.schemas import FinalAnswer

        query_name = m_price.group(1).strip().strip("\"'")
        q_lower = query_name.lower()
        q_tokens = set(tokenize(query_name))
        if q_lower not in {"it", "this", "that", "the product", "the item"} and q_tokens:
            priced_items = _collect_live_priced_items(page_map)
            exact = [item for item in priced_items if q_lower in item[0].lower()]
            candidates = exact if exact else [
                item for item in priced_items if q_tokens.issubset(set(tokenize(item[0])))
            ]
            if len(candidates) == 1:
                c_label, c_price, _, _, c_id = candidates[0]
                return AgentStepResponse(
                    intent="ask_site",
                    status="answer",
                    step=step,
                    max_steps=max_steps,
                    final_answer=FinalAnswer(
                        answer=f"The displayed price for '{c_label}' on this page ({page_map.url}) is {c_price} (ref: {c_id}).",
                        abstained=False,
                        confidence=1.0,
                        citations=[],
                    ),
                )
            if len(candidates) > 1:
                listed = ", ".join(f"'{c[0]}' ({c[1]})" for c in candidates[:3])
                return AgentStepResponse(
                    intent="clarify",
                    status="clarify",
                    step=step,
                    max_steps=max_steps,
                    clarification_question=f"Multiple priced items match '{query_name}': {listed}. Which one did you mean?",
                )
            # Check detail-page primary subject + single unambiguous price around <h1>.
            if page_map.page_subject and page_map.page_price:
                subj_l = page_map.page_subject.strip().lower()
                subj_tokens = set(tokenize(page_map.page_subject))
                if q_lower in subj_l or subj_l in q_lower or (subj_tokens and q_tokens.issubset(subj_tokens)):
                    return AgentStepResponse(
                        intent="ask_site",
                        status="answer",
                        step=step,
                        max_steps=max_steps,
                        final_answer=FinalAnswer(
                            answer=f"The displayed price for '{page_map.page_subject}' on this page ({page_map.url}) is {page_map.page_price}.",
                            abstained=False,
                            confidence=1.0,
                            citations=[],
                        ),
                    )

    return None


def record_step_outcome(
    ctx: ConversationContext,
    goal: str,
    page_map: PageMap,
    response: AgentStepResponse,
) -> ConversationContext:
    """Update bounded, non-sensitive context from the planner response."""
    updated = ctx.model_copy(deep=True)
    updated.session_origin = origin_of(page_map.url) or updated.session_origin

    if response.status in {"act", "confirm"} and response.planned_action is not None:
        action = response.planned_action.action
        target_id = getattr(action, "target_id", None)
        target_el = (
            next((e for e in page_map.elements if e.id == target_id), None)
            if target_id is not None
            else None
        )
        # Never record sensitive element values or details in session context.
        if target_el is not None and not target_el.sensitive:
            updated.last_entity = FocusedEntity(
                name=(target_el.context or target_el.name or target_el.role)[:200],
                role=target_el.role,
                price=target_el.price,
                source_url=page_map.url,
            )
        if not updated.active_task:
            updated.active_task = goal.strip()[:500]
        step_note = f"{action.action}: {response.planned_action.reason}"[:200]
        updated.completed_steps = [*updated.completed_steps, step_note][-MAX_COMPLETED_STEPS:]
        updated.pending_clarification = None
        updated.last_interrupted_step = None
    elif response.status == "clarify" and response.clarification_question:
        updated.pending_clarification = response.clarification_question[:500]
    elif response.status == "stop" and response.error:
        updated.last_interrupted_step = response.error[:300]
    elif response.status == "answer" and response.final_answer and not response.final_answer.abstained:
        updated.last_answer_summary = response.final_answer.answer[:600]
        updated.pending_clarification = None

    return updated
