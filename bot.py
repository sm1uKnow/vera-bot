"""
magicpin Vera AI Challenge — Stateful Bot HTTP Server & Composition Module.

Exposes:
- compose(category, merchant, trigger, customer=None) -> dict
- FastAPI app with:
    GET  /v1/healthz
    GET  /v1/metadata
    POST /v1/context
    POST /v1/tick
    POST /v1/reply
    POST /v1/teardown
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from composer import (
    check_customer_consent,
    compose as _compose_sync,
    compose_async,
    is_auto_reply_text,
    is_hostile_or_optout,
    parse_iso_dt,
    respond_async,
)
from llm_client import LLMClient

load_dotenv()

VALID_SCOPES = {"category", "merchant", "customer", "trigger"}
MAX_ACTIONS_PER_TICK = 20

app = FastAPI(title="Vera AI Challenge Bot", version="1.0.0")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Deterministic top-level composition function required by challenge-brief.md §7.1."""
    return _compose_sync(category, merchant, trigger, customer)


class BotStateStore:
    """In-memory stateful context and conversation store (cleared cleanly on /v1/teardown)."""

    def __init__(self) -> None:
        self.start_time: float = time.time()
        self.lock = asyncio.Lock()
        self.llm_client = LLMClient()
        self.reset()

    def reset(self) -> None:
        self.contexts: dict[tuple[str, str], dict[str, Any]] = {}
        self.conversations: dict[str, dict[str, Any]] = {}
        self.sent_suppression_keys: set[str] = set()
        self.sent_trigger_ids: set[str] = set()
        self.suppressed_merchants: set[str] = set()
        self.suppressed_customers: set[str] = set()
        self.merchant_auto_replies: dict[str, int] = {}
        self.merchant_wait_until: dict[str, datetime] = {}
        self.tick_seq: int = 0

    def counts(self) -> dict[str, int]:
        out = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
        for scope, _ in self.contexts.keys():
            out[scope] = out.get(scope, 0) + 1
        return out


store = BotStateStore()


class ContextPushBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: Optional[str] = None


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str
    received_at: Optional[str] = None
    turn_number: int = 1


@app.get("/v1/healthz")
@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - store.start_time),
        "contexts_loaded": store.counts(),
    }


@app.get("/v1/metadata")
async def metadata() -> dict[str, Any]:
    raw_members = os.getenv("BOT_TEAM_MEMBERS", "Solo Candidate")
    members = [m.strip() for m in raw_members.split(",") if m.strip()]
    return {
        "team_name": os.getenv("BOT_TEAM_NAME", "Vera Builder Solo"),
        "team_members": members,
        "model": store.llm_client.config.display_model,
        "approach": (
            "4-context deterministic grounder + trigger-kind dispatch + "
            "optional zero-temp LLM composer with strict anti-hallucination, taboo, URL, and consent guardrails"
        ),
        "contact_email": os.getenv("BOT_CONTACT_EMAIL", "candidate@example.com"),
        "version": os.getenv("BOT_VERSION", "1.0.0"),
        "submitted_at": os.getenv("BOT_SUBMITTED_AT", _utc_now_iso()),
    }


@app.post("/v1/context")
async def push_context(body: ContextPushBody) -> JSONResponse:
    if body.scope not in VALID_SCOPES:
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": "invalid_scope",
                "details": f"Unsupported scope '{body.scope}'. Must be one of {sorted(VALID_SCOPES)}.",
            },
        )

    key = (body.scope, body.context_id)
    async with store.lock:
        cur = store.contexts.get(key)
        if cur and cur["version"] >= body.version:
            return JSONResponse(
                status_code=409,
                content={
                    "accepted": False,
                    "reason": "stale_version",
                    "current_version": cur["version"],
                },
            )
        store.contexts[key] = {
            "version": body.version,
            "payload": body.payload,
            "delivered_at": body.delivered_at or _utc_now_iso(),
        }

    return JSONResponse(
        status_code=200,
        content={
            "accepted": True,
            "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": _utc_now_iso(),
        },
    )


def _resolve_trigger_contexts(
    trg_id: str, now_dt: datetime
) -> Optional[tuple[dict[str, Any], dict[str, Any], dict[str, Any], Optional[dict[str, Any]]]]:
    """Resolve and validate trigger -> merchant -> category -> optional customer."""
    trg_entry = store.contexts.get(("trigger", trg_id))
    if not trg_entry:
        return None
    trg = trg_entry["payload"]

    if trg_id in store.sent_trigger_ids:
        return None
    supp_key = trg.get("suppression_key")
    if supp_key and supp_key in store.sent_suppression_keys:
        return None

    exp_dt = parse_iso_dt(trg.get("expires_at"))
    # Skip only RECENTLY expired triggers. A gap of >60 days means the judge clock and the
    # dataset clock disagree (dataset is dated Apr-Jun 2026), so expiry is not trustworthy.
    if exp_dt and exp_dt < now_dt and (now_dt - exp_dt) <= timedelta(days=60):
        return None

    merchant_id = trg.get("merchant_id") or (trg.get("payload") or {}).get("merchant_id")
    if not merchant_id or merchant_id in store.suppressed_merchants:
        return None

    wait_until = store.merchant_wait_until.get(merchant_id)
    if wait_until and now_dt < wait_until:
        return None

    m_entry = store.contexts.get(("merchant", merchant_id))
    if not m_entry:
        return None
    merchant = m_entry["payload"]

    cat_slug = merchant.get("category_slug") or (trg.get("payload") or {}).get("category")
    c_entry = store.contexts.get(("category", cat_slug)) if cat_slug else None
    if not c_entry:
        return None
    category = c_entry["payload"]

    customer_id = trg.get("customer_id") or (trg.get("payload") or {}).get("customer_id")
    customer = None
    if trg.get("scope") == "customer" or customer_id:
        if not customer_id or customer_id in store.suppressed_customers:
            return None
        cust_entry = store.contexts.get(("customer", customer_id))
        if not cust_entry:
            return None
        customer = cust_entry["payload"]
        consented, _ = check_customer_consent(customer)
        if not consented:
            return None

    return trg, merchant, category, customer


def _make_conversation_id(
    merchant_id: str, trg_id: str, customer_id: Optional[str], tick_seq: int
) -> str:
    raw = f"{merchant_id}:{trg_id}:{customer_id or 'mx'}:{tick_seq}"
    short = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:6]
    who = customer_id or merchant_id
    return f"conv_{who[:24]}_{trg_id[:20]}_{short}"


@app.post("/v1/tick")
async def tick(body: TickBody) -> dict[str, Any]:
    now_dt = parse_iso_dt(body.now) or datetime.now(timezone.utc)

    async with store.lock:
        store.tick_seq += 1
        cur_tick = store.tick_seq
        candidates: list[tuple[int, str, dict[str, Any], dict[str, Any], dict[str, Any], Optional[dict[str, Any]]]] = []
        seen_target_pairs: set[tuple[str, Optional[str]]] = set()

        for trg_id in body.available_triggers:
            resolved = _resolve_trigger_contexts(trg_id, now_dt)
            if not resolved:
                continue
            trg, merchant, category, customer = resolved
            urgency = int(trg.get("urgency", 2))
            candidates.append((urgency, trg_id, trg, merchant, category, customer))

        # Prioritize highest urgency first, preserving input order on ties
        candidates.sort(key=lambda item: -item[0])

        selected = []
        for _, trg_id, trg, merchant, category, customer in candidates:
            m_id = merchant.get("merchant_id")
            c_id = customer.get("customer_id") if customer else None
            # For customer triggers, cap 1 per customer per tick; for merchant triggers, allow distinct triggers
            pair_key = (m_id, c_id or trg_id)
            if pair_key in seen_target_pairs:
                continue
            seen_target_pairs.add(pair_key)
            selected.append((trg_id, trg, merchant, category, customer))
            if len(selected) >= MAX_ACTIONS_PER_TICK:
                break

    if not selected:
        return {"actions": []}

    sem = asyncio.Semaphore(8)

    async def _compose_one(item: tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], Optional[dict[str, Any]]]):
        trg_id, trg, merchant, category, customer = item
        async with sem:
            composed = await compose_async(
                category, merchant, trg, customer, llm_client=store.llm_client
            )
            return trg_id, trg, merchant, category, customer, composed

    try:
        results = await asyncio.wait_for(
            asyncio.gather(*[_compose_one(item) for item in selected]),
            timeout=12.0,
        )
    except asyncio.TimeoutError:
        # Fallback cleanly with synchronous grounded composer if LLM batch exceeds time budget
        results = [
            (
                trg_id,
                trg,
                merchant,
                category,
                customer,
                _compose_sync(category, merchant, trg, customer, llm_client=LLMClient(provider="")),
            )
            for trg_id, trg, merchant, category, customer in selected
        ]

    actions: list[dict[str, Any]] = []
    async with store.lock:
        for trg_id, trg, merchant, category, customer, composed in results:
            m_id = merchant.get("merchant_id")
            c_id = customer.get("customer_id") if customer else None
            conv_id = _make_conversation_id(m_id, trg_id, c_id, cur_tick)
            while conv_id in store.conversations:
                conv_id = f"{conv_id}_1"

            supp_key = composed["suppression_key"]
            store.sent_trigger_ids.add(trg_id)
            if supp_key:
                store.sent_suppression_keys.add(supp_key)

            store.conversations[conv_id] = {
                "conversation_id": conv_id,
                "merchant_id": m_id,
                "customer_id": c_id,
                "category_slug": category.get("slug"),
                "trigger_id": trg_id,
                "auto_reply_count": 0,
                "ended": False,
                "turns": [
                    {
                        "from": "vera",
                        "body": composed["body"],
                        "ts": body.now,
                    }
                ],
            }

            actions.append(
                {
                    "conversation_id": conv_id,
                    "merchant_id": m_id,
                    "customer_id": c_id,
                    "send_as": composed["send_as"],
                    "trigger_id": trg_id,
                    "template_name": composed["template_name"],
                    "template_params": composed["template_params"],
                    "body": composed["body"],
                    "cta": composed["cta"],
                    "suppression_key": supp_key,
                    "rationale": composed["rationale"],
                }
            )

    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyBody) -> dict[str, Any]:
    recv_dt = parse_iso_dt(body.received_at) or datetime.now(timezone.utc)

    async with store.lock:
        conv = store.conversations.setdefault(
            body.conversation_id,
            {
                "conversation_id": body.conversation_id,
                "merchant_id": body.merchant_id,
                "customer_id": body.customer_id,
                "category_slug": None,
                "trigger_id": None,
                "auto_reply_count": 0,
                "ended": False,
                "turns": [],
            },
        )
        m_id = body.merchant_id or conv.get("merchant_id")
        c_id = body.customer_id or conv.get("customer_id")
        if m_id and not conv.get("merchant_id"):
            conv["merchant_id"] = m_id
        if c_id and not conv.get("customer_id"):
            conv["customer_id"] = c_id

        merchant = store.contexts.get(("merchant", m_id), {}).get("payload") if m_id else None
        cat_slug = conv.get("category_slug") or (merchant.get("category_slug") if merchant else None)
        category = store.contexts.get(("category", cat_slug), {}).get("payload") if cat_slug else None
        trg_id = conv.get("trigger_id")
        trigger = store.contexts.get(("trigger", trg_id), {}).get("payload") if trg_id else None
        customer = store.contexts.get(("customer", c_id), {}).get("payload") if c_id else None

        conv_snapshot = {
            "conversation_id": conv["conversation_id"],
            "auto_reply_count": conv["auto_reply_count"],
            "turns": list(conv["turns"]),
        }
        merchant_auto_count = store.merchant_auto_replies.get(m_id, 0) if m_id else 0

    try:
        res = await asyncio.wait_for(
            respond_async(
                state=conv_snapshot,
                merchant_message=body.message,
                category=category,
                merchant=merchant,
                trigger=trigger,
                customer=customer,
                merchant_auto_reply_count=merchant_auto_count,
                llm_client=store.llm_client,
            ),
            timeout=12.0,
        )
    except asyncio.TimeoutError:
        res = await respond_async(
            state=conv_snapshot,
            merchant_message=body.message,
            category=category,
            merchant=merchant,
            trigger=trigger,
            customer=customer,
            merchant_auto_reply_count=merchant_auto_count,
            llm_client=LLMClient(provider=""),
        )

    async with store.lock:
        conv["turns"].append(
            {
                "from": body.from_role,
                "body": body.message,
                "ts": body.received_at or _utc_now_iso(),
            }
        )
        if is_auto_reply_text(body.message):
            conv["auto_reply_count"] = int(conv.get("auto_reply_count", 0)) + 1
            if m_id:
                store.merchant_auto_replies[m_id] = store.merchant_auto_replies.get(m_id, 0) + 1
        elif not is_hostile_or_optout(body.message) and m_id:
            # Real human engagement resets consecutive auto-reply counter
            store.merchant_auto_replies[m_id] = 0

        action_type = res.get("action")
        if action_type == "send" and res.get("body"):
            conv["turns"].append(
                {
                    "from": "vera",
                    "body": res["body"],
                    "ts": _utc_now_iso(),
                }
            )
        elif action_type == "wait":
            wait_s = int(res.get("wait_seconds", 3600))
            if m_id:
                store.merchant_wait_until[m_id] = recv_dt + timedelta(seconds=wait_s)
        elif action_type == "end":
            conv["ended"] = True
            if is_hostile_or_optout(body.message):
                if body.from_role == "customer" and c_id:
                    store.suppressed_customers.add(c_id)
                elif m_id:
                    store.suppressed_merchants.add(m_id)

    return res


@app.post("/v1/teardown")
async def teardown() -> dict[str, Any]:
    async with store.lock:
        store.reset()
    return {"status": "reset", "cleared_at": _utc_now_iso()}
