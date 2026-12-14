"""
Optional multi-turn conversation handler module (challenge-brief.md §7.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from composer import respond as _composer_respond


@dataclass
class ConversationState:
    conversation_id: str
    merchant: dict[str, Any] = field(default_factory=dict)
    category: dict[str, Any] = field(default_factory=dict)
    trigger: dict[str, Any] = field(default_factory=dict)
    customer: Optional[dict[str, Any]] = None
    turns: list[dict[str, Any]] = field(default_factory=list)
    auto_reply_count: int = 0
    ended: bool = False


def respond(state: ConversationState | dict[str, Any], merchant_message: str) -> dict[str, Any]:
    """Given the conversation state + merchant's latest message, produce the next reply."""
    if isinstance(state, ConversationState):
        state_dict = {
            "conversation_id": state.conversation_id,
            "turns": state.turns,
            "auto_reply_count": state.auto_reply_count,
            "ended": state.ended,
        }
        res = _composer_respond(
            state=state_dict,
            merchant_message=merchant_message,
            category=state.category,
            merchant=state.merchant,
            trigger=state.trigger,
            customer=state.customer,
        )
        state.turns.append({"from": "merchant", "body": merchant_message})
        if res.get("action") == "send" and res.get("body"):
            state.turns.append({"from": "vera", "body": res["body"]})
        elif res.get("action") == "end":
            state.ended = True
        return res

    return _composer_respond(
        state=state,
        merchant_message=merchant_message,
        category=state.get("category"),
        merchant=state.get("merchant"),
        trigger=state.get("trigger"),
        customer=state.get("customer"),
    )
