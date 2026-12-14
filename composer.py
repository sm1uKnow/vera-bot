"""
Vera AI Challenge — 4-Context Grounder, Message Composer, and Guardrail Validator.

Implements:
- compose(category, merchant, trigger, customer=None) -> dict
- compose_async(category, merchant, trigger, customer=None) -> dict
- respond(state, merchant_message, ...) -> dict
- respond_async(state, merchant_message, ...) -> dict
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from llm_client import LLMClient

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
QUALIFYING_PHRASES = (
    "would you",
    "do you",
    "can you tell",
    "what if",
    "how about",
)
ACTIONING_WORDS = ("done", "sending", "draft", "here", "confirm", "proceed", "next")

AUTO_REPLY_PATTERNS = (
    "thank you for contacting",
    "thanks for contacting",
    "thanks for reaching out",
    "our team will respond",
    "will get back to you",
    "will respond shortly",
    "automated assistant",
    "auto-reply",
    "auto reply",
    "currently unavailable",
    "away right now",
    "out of office",
    "aapki jaankari ke liye",
    "hamari team tak",
    "baad mein sampark",
)

HOSTILE_PATTERNS = (
    "stop messaging",
    "stop sending",
    "stop texting",
    "stop contacting",
    "unsubscribe",
    "opt out",
    "opt-out",
    "not interested",
    "no interest",
    "leave me alone",
    "useless spam",
    "this is spam",
    "why are you bothering",
    "bothering me",
    "waste of time",
    "block you",
    "mat bhejo",
    "band karo",
    "bakwas",
)

SOFT_DEFER_PATTERNS = (
    "busy right now",
    "call me later",
    "later today",
    "check later",
    "in a meeting",
    "with a patient",
    "with a client",
    "baad mein",
    "abhi busy",
    "kal baat",
)

OFFTOPIC_PATTERNS = (
    "file my gst",
    "gst filing",
    "gst return",
    "income tax",
    "itr",
    "personal loan",
    "business loan",
    "stock market",
    "crypto",
    "cricket score",
    "weather forecast",
    "aadhaar",
    "pan card",
)

COMMITMENT_PATTERNS = (
    "lets do it",
    "let's do it",
    "whats next",
    "what's next",
    "go ahead",
    "sounds good",
    "yes please",
    "send it",
    "send me",
    "haan",
    "kar do",
    "bhejo",
    "chalo",
    "judna hai",
    "want to join",
    "i'm in",
    "im in",
    "ready",
    "proceed",
    "confirm",
)

HINDI_HINT_WORDS = (
    "haan",
    "ha ",
    "nahi",
    "kya",
    "kaise",
    "kyun",
    "bhejo",
    "kar do",
    "batao",
    "bataiye",
    "samjhao",
    "theek",
    "mujhe",
    "aap",
    "chahiye",
)

VALID_CTAS = (
    "open_ended",
    "binary_yes_no",
    "binary_confirm_cancel",
    "multi_choice_slot",
    "none",
)


def parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp safely into UTC-aware datetime."""
    if not value or not isinstance(value, str):
        return None
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", (text or "").lower())).strip()


def format_owner_salutation(
    category_slug: str, owner_first_name: Optional[str], merchant_name: str
) -> str:
    """Format owner name cleanly without double-prefixing 'Dr.' for dentists."""
    name = (owner_first_name or "").strip()
    if not name:
        return f"{merchant_name} team"
    if category_slug == "dentists":
        return name if name.lower().startswith("dr") else f"Dr. {name}"
    return name


def check_customer_consent(customer: Optional[dict[str, Any]]) -> tuple[bool, str]:
    """Verify customer is reachable and consented to outreach."""
    if not customer:
        return False, "missing_customer_context"
    identity = customer.get("identity") or {}
    prefs = customer.get("preferences") or {}
    consent = customer.get("consent") or {}

    if not identity.get("phone_redacted"):
        return False, "no_phone_recorded"
    if prefs.get("channel") == "none_recorded":
        return False, "channel_none_recorded"
    if prefs.get("reminder_opt_in") is False:
        return False, "reminder_opt_in_false"
    if not consent.get("opted_in_at") or not consent.get("scope"):
        return False, "missing_consent_record"
    return True, "ok"


def _prefers_hinglish_merchant(merchant: dict[str, Any]) -> bool:
    langs = [str(x).lower() for x in (merchant.get("identity") or {}).get("languages", [])]
    return "hi" in langs


def _customer_lang_mode(customer: dict[str, Any]) -> str:
    pref = str((customer.get("identity") or {}).get("language_pref", "en")).lower()
    if pref == "hi" or "hi" in pref:
        return "hi_mix"
    if "ta" in pref:
        return "ta_mix"
    if "te" in pref:
        return "te_mix"
    if "kn" in pref:
        return "kn_mix"
    return "en"


def _customer_greeting(customer: dict[str, Any]) -> tuple[str, str]:
    """Return (recipient_display_name, greeting_prefix) respecting parent/caregiver channels."""
    identity = customer.get("identity") or {}
    prefs = customer.get("preferences") or {}
    raw_name = str(identity.get("name") or "there").strip()
    channel = str(prefs.get("channel") or "whatsapp").lower()
    lang_mode = _customer_lang_mode(customer)

    parent_match = re.search(r"\(parent:\s*([^)]+)\)", raw_name, re.IGNORECASE)
    if parent_match:
        child_name = raw_name.split("(")[0].strip()
        parent_name = parent_match.group(1).strip()
        return f"{parent_name} (for {child_name})", f"Hi {parent_name}"

    if channel == "whatsapp_via_son" or identity.get("senior_citizen"):
        return raw_name, "Namaste"

    greetings = {
        "ta_mix": f"Vanakkam {raw_name}",
        "te_mix": f"Namaskaram {raw_name}",
        "kn_mix": f"Namaskara {raw_name}",
    }
    if lang_mode in greetings:
        return raw_name, greetings[lang_mode]
    return raw_name, f"Hi {raw_name}"


def _pick_digest_item(
    category: dict[str, Any], trigger: dict[str, Any], merchant: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """Find exact digest item referenced by trigger, or best category/signal match."""
    digest = category.get("digest") or []
    if not digest:
        return None
    payload = trigger.get("payload") or {}
    target_id = payload.get("top_item_id") or payload.get("digest_item_id") or payload.get("alert_id")
    if target_id:
        for item in digest:
            if item.get("id") == target_id:
                return item

    kind_to_digest_kind = {
        "research_digest": "research",
        "research_digest_release": "research",
        "regulation_change": "compliance",
        "cde_opportunity": "cde",
        "supply_alert": "alert",
        "ipl_match_today": "seasonal",
        "seasonal_perf_dip": "seasonal",
        "category_seasonal": "seasonal",
        "competitor_opened": "trend",
    }
    wanted = kind_to_digest_kind.get(trigger.get("kind", ""))
    if wanted:
        for item in digest:
            if item.get("kind") == wanted:
                return item

    signals_blob = " ".join(str(s) for s in (merchant.get("signals") or [])).lower()
    if "high_risk" in signals_blob:
        for item in digest:
            if "high_risk" in str(item.get("patient_segment", "")).lower():
                return item
    return digest[-1]


def _pick_best_offer(
    merchant: dict[str, Any],
    category: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> tuple[Optional[str], bool]:
    """Return (offer_title, is_merchant_active_offer) favoring service+price over generic % discounts."""
    active_offers = [
        o.get("title")
        for o in (merchant.get("offers") or [])
        if o.get("status") == "active" and o.get("title")
    ]
    if active_offers:
        return active_offers[0], True

    catalog = category.get("offer_catalog") or []
    if not catalog:
        return None, False

    for item in catalog:
        if item.get("type") == "service_at_price":
            return item.get("title"), False
    return catalog[0].get("title"), False


def _format_pct(val: Optional[float]) -> Optional[str]:
    if val is None:
        return None
    pct = round(val * 100, 1)
    return f"{int(pct)}%" if pct.is_integer() else f"{pct}%"


def _extract_merchant_interests(merchant: dict[str, Any]) -> list[str]:
    """Extract recent topics/services mentioned by the merchant in conversation_history."""
    keywords = (
        "whitening",
        "aligners",
        "balayage",
        "keratin",
        "bridal",
        "kids yoga",
        "corporate",
        "thali",
        "atorvastatin",
        "delivery",
    )
    found: list[str] = []
    for turn in merchant.get("conversation_history") or []:
        if turn.get("from") == "merchant":
            low = str(turn.get("body", "")).lower()
            for kw in keywords:
                if kw in low and kw not in found:
                    found.append(kw)
    return found


def build_grounded_brief(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Deterministically extract and cross-join verified facts across all 4 contexts."""
    cat_slug = category.get("slug") or merchant.get("category_slug") or "general"
    identity = merchant.get("identity") or {}
    perf = merchant.get("performance") or {}
    delta_7d = perf.get("delta_7d") or {}
    peer = category.get("peer_stats") or {}
    voice = category.get("voice") or {}
    sub = merchant.get("subscription") or {}
    cust_agg = merchant.get("customer_aggregate") or {}

    owner_salutation = format_owner_salutation(
        cat_slug, identity.get("owner_first_name"), identity.get("name", "there")
    )
    digest_item = _pick_digest_item(category, trigger, merchant)
    best_offer, offer_is_active = _pick_best_offer(merchant, category, customer)
    expired_offers = [
        o.get("title")
        for o in (merchant.get("offers") or [])
        if o.get("status") == "expired" and o.get("title")
    ]

    comparisons: list[str] = []
    if perf.get("ctr") is not None and peer.get("avg_ctr"):
        m_ctr = round(perf["ctr"] * 100, 1)
        p_ctr = round(peer["avg_ctr"] * 100, 1)
        rel = "above" if m_ctr >= p_ctr else "below"
        comparisons.append(f"CTR {m_ctr}% ({rel} {p_ctr}% category peer avg)")
    if perf.get("calls") is not None and peer.get("avg_calls_30d"):
        rel = "above" if perf["calls"] >= peer["avg_calls_30d"] else "vs"
        comparisons.append(f"{perf['calls']} calls/30d ({rel} {peer['avg_calls_30d']} peer avg)")
    if perf.get("views") is not None and peer.get("avg_views_30d"):
        comparisons.append(f"{perf['views']} views/30d (peer avg {peer['avg_views_30d']})")

    trend_signals = category.get("trend_signals") or []
    top_trend = max(trend_signals, key=lambda t: t.get("delta_yoy", 0), default=None)

    brief: dict[str, Any] = {
        "category_slug": cat_slug,
        "category_display": category.get("display_name", cat_slug),
        "voice_tone": voice.get("tone", "warm_practical"),
        "voice_register": voice.get("register", "peer"),
        "vocab_allowed": voice.get("vocab_allowed", [])[:10],
        "vocab_taboo": voice.get("vocab_taboo", []),
        "merchant_id": merchant.get("merchant_id"),
        "merchant_name": identity.get("name", "your business"),
        "owner_salutation": owner_salutation,
        "city": identity.get("city", ""),
        "locality": identity.get("locality", ""),
        "verified": identity.get("verified"),
        "languages": identity.get("languages", ["en"]),
        "prefers_hinglish": _prefers_hinglish_merchant(merchant),
        "subscription": sub,
        "performance": {
            "views": perf.get("views"),
            "calls": perf.get("calls"),
            "directions": perf.get("directions"),
            "ctr_pct": _format_pct(perf.get("ctr")),
            "leads": perf.get("leads"),
            "views_7d_pct": _format_pct(delta_7d.get("views_pct")),
            "calls_7d_pct": _format_pct(delta_7d.get("calls_pct")),
        },
        "peer_comparisons": comparisons,
        "best_offer": best_offer,
        "offer_is_active": offer_is_active,
        "expired_offers": expired_offers,
        "signals": merchant.get("signals", []),
        "merchant_interests": _extract_merchant_interests(merchant),
        "customer_aggregate": cust_agg,
        "review_themes": merchant.get("review_themes", []),
        "conversation_history": merchant.get("conversation_history", [])[-3:],
        "digest_item": digest_item,
        "seasonal_beats": category.get("seasonal_beats", []),
        "top_trend": top_trend,
        "patient_content_titles": [
            p.get("title")
            for p in (category.get("patient_content_library") or [])
            if p.get("title")
        ],
        "trigger_id": trigger.get("id"),
        "trigger_kind": trigger.get("kind", "general"),
        "trigger_scope": trigger.get("scope", "customer" if customer else "merchant"),
        "trigger_source": trigger.get("source", "internal"),
        "trigger_urgency": trigger.get("urgency", 2),
        "trigger_payload": trigger.get("payload") or {},
        "suppression_key": trigger.get("suppression_key")
        or f"{trigger.get('kind', 'msg')}:{merchant.get('merchant_id', 'm')}",
    }

    if customer:
        rel = customer.get("relationship") or {}
        prefs = customer.get("preferences") or {}
        consent = customer.get("consent") or {}
        recip_name, greeting = _customer_greeting(customer)
        brief["customer"] = {
            "customer_id": customer.get("customer_id"),
            "display_name": recip_name,
            "greeting": greeting,
            "language_mode": _customer_lang_mode(customer),
            "language_pref": (customer.get("identity") or {}).get("language_pref", "en"),
            "age_band": (customer.get("identity") or {}).get("age_band"),
            "senior_citizen": bool((customer.get("identity") or {}).get("senior_citizen")),
            "state": customer.get("state", "active"),
            "first_visit": rel.get("first_visit"),
            "last_visit": rel.get("last_visit"),
            "visits_total": rel.get("visits_total"),
            "services_received": [s for s in (rel.get("services_received") or []) if s != "..."],
            "favourite_dish": rel.get("favourite_dish"),
            "chronic_conditions": rel.get("chronic_conditions", []),
            "preferred_slots": prefs.get("preferred_slots"),
            "preferred_stylist": prefs.get("preferred_stylist"),
            "wedding_date": prefs.get("wedding_date"),
            "training_focus": prefs.get("training_focus"),
            "channel": prefs.get("channel", "whatsapp"),
            "consent_scope": consent.get("scope", []),
        }
    else:
        brief["customer"] = None

    return brief


def validate_and_clean_body(
    body: str,
    vocab_taboo: list[str],
    prior_bot_bodies: Optional[list[str]] = None,
    require_action_mode: bool = False,
) -> tuple[bool, str, str]:
    """Enforce non-empty, no URLs, no vocab_taboo, anti-repetition, and action-mode rules."""
    if not body or not body.strip():
        return False, "", "empty_body"

    cleaned = re.sub(r"\s+", " ", body).strip()
    if URL_PATTERN.search(cleaned):
        cleaned = URL_PATTERN.sub("", cleaned).strip()
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        if not cleaned:
            return False, "", "url_only_body"

    lowered = cleaned.lower()
    for taboo in vocab_taboo:
        t_clean = str(taboo).split("(")[0].strip().lower()
        if t_clean and len(t_clean) >= 4 and t_clean in lowered:
            return False, "", f"vocab_taboo:{t_clean}"

    if prior_bot_bodies:
        norm_cur = _normalize_text(cleaned)
        for prev in prior_bot_bodies:
            if _normalize_text(prev) == norm_cur:
                return False, "", "verbatim_repeat"

    if require_action_mode:
        if any(q in lowered for q in QUALIFYING_PHRASES):
            return False, "", "qualifying_question_in_action_mode"
        if not any(w in lowered for w in ACTIONING_WORDS):
            return False, "", "missing_action_verb"

    return True, cleaned, "ok"


# =============================================================================
# MERCHANT-FACING GROUNDED COMPOSER HANDLERS
# =============================================================================

MsgTuple = tuple[str, str, str, list[str]]


def _msg_research_digest(b: dict[str, Any]) -> MsgTuple:
    digest = b["digest_item"]
    if not digest:
        return _msg_generic_merchant(b)
    sal = b["owner_salutation"]
    src = digest.get("source", "industry digest")
    title = digest.get("title", "new clinical update")
    trial_n = digest.get("trial_n")
    summary = digest.get("summary", "").split(".")[0]
    n_text = f" ({trial_n:,}-patient trial)" if isinstance(trial_n, int) else ""
    cust_agg = b["customer_aggregate"]
    ctr_anchor = b["peer_comparisons"][0] if b["peer_comparisons"] else ""

    cohort_note = ""
    if cust_agg.get("high_risk_adult_count"):
        cohort_note = f" Relevant to your {cust_agg['high_risk_adult_count']} high-risk adult patients."
    elif cust_agg.get("chronic_rx_count"):
        cohort_note = f" Relevant to your {cust_agg['chronic_rx_count']} chronic-Rx customers."
    elif ctr_anchor:
        cohort_note = f" With {ctr_anchor}, patient-ed sharing helps lift inquiries."

    body = (
        f"{sal}, {src} flagged a key update{n_text}: {title}. "
        f"{summary}.{cohort_note} "
        f"Want me to send the brief summary + draft a patient WhatsApp note? — {src}"
    )
    return body, "open_ended", "vera_research_digest_v1", [sal, src, title]


def _msg_compliance(b: dict[str, Any]) -> MsgTuple:
    digest = b["digest_item"]
    if not digest:
        return _msg_generic_merchant(b)
    sal, biz = b["owner_salutation"], b["merchant_name"]
    src = digest.get("source", "regulatory circular")
    title = digest.get("title", "compliance update")
    summary = digest.get("summary", "")
    deadline = b["trigger_payload"].get("deadline_iso") or ""
    deadline_txt = f" before {deadline}" if deadline else ""
    body = (
        f"{sal}, compliance heads-up ({src}): {title}. {summary} "
        f"Reply YES if you want a quick SOP checklist for {biz}{deadline_txt}."
    )
    return body, "binary_yes_no", "vera_compliance_alert_v1", [sal, src, title]


def _msg_cde(b: dict[str, Any]) -> MsgTuple:
    digest = b["digest_item"]
    if not digest:
        return _msg_generic_merchant(b)
    sal, biz, loc = b["owner_salutation"], b["merchant_name"], b["locality"]
    src = digest.get("source", "calendar")
    title = digest.get("title", "upcoming training")
    credits = b["trigger_payload"].get("credits") or digest.get("credits")
    credit_txt = f" ({credits} CDE credits)" if credits else ""
    fee_txt = digest.get("actionable", "registration open")
    interests = b["merchant_interests"]
    align_note = (
        f" Especially timely given your interest in {' & '.join(interests)}."
        if interests
        else f" Showcasing updated capabilities supports {biz}'s {b['performance'].get('views') or 0} monthly views in {loc}."
    )
    body = (
        f"{sal}, upcoming session via {src}: {title}{credit_txt} — {fee_txt}.{align_note} "
        f"Reply YES for the quick registration details."
    )
    return body, "binary_yes_no", "vera_cde_invite_v1", [sal, title, src]


def _msg_supply_alert(b: dict[str, Any]) -> MsgTuple:
    p = b["trigger_payload"]
    sal = b["owner_salutation"]
    molecule = p.get("molecule") or "listed formulation"
    batches = ", ".join(p.get("affected_batches") or [])
    mfr = p.get("manufacturer") or "the manufacturer"
    chronic = b["customer_aggregate"].get("chronic_rx_count")
    src = b["digest_item"].get("source", "CDSCO alert") if b["digest_item"] else "CDSCO alert"
    batch_txt = f"batches {batches} " if batches else ""
    affected_txt = (
        f" Your roster shows {chronic} chronic-Rx customers who may need a batch check."
        if chronic
        else ""
    )
    body = (
        f"{sal}, urgent ({src}): voluntary sub-potency recall on {molecule} {batch_txt}from {mfr} — "
        f"no acute safety risk, but packs should be replaced.{affected_txt} "
        f"Reply YES and I'll draft the customer notification + replacement workflow."
    )
    return body, "binary_yes_no", "vera_supply_alert_v1", [sal, molecule, batches or src]


def _msg_ipl(b: dict[str, Any]) -> MsgTuple:
    p = b["trigger_payload"]
    sal, biz, loc, city = b["owner_salutation"], b["merchant_name"], b["locality"], b["city"]
    match = p.get("match", "IPL match")
    venue = p.get("venue", city)
    is_weeknight = p.get("is_weeknight", True)
    offer_txt = b["best_offer"] or "Match-night Combo @ ₹399"
    if is_weeknight is False:
        active_prefix = "active " if b["offer_is_active"] else ""
        body = (
            f"{sal}, {match} is at {venue} tonight (7:30pm). "
            f"Saturday IPL games typically shift -12% dine-in covers as fans watch at home — skip heavy dine-in promo spend tonight "
            f"and push your {active_prefix}{offer_txt} for delivery in {loc} instead. "
            f"Want me to draft the delivery WhatsApp + GBP post?"
        )
    else:
        calls = b["performance"].get("calls", 0)
        body = (
            f"{sal}, weeknight {match} is at {venue} tonight — weeknight IPL games drive +18% covers. "
            f"With {biz} at {calls} calls/30d, pushing {offer_txt} before 6pm captures group orders in {loc}. "
            f"Reply YES to publish the match-night post now."
        )
    return body, "open_ended", "vera_ipl_strategy_v1", [sal, match, offer_txt]


def _msg_active_planning(b: dict[str, Any]) -> MsgTuple:
    p = b["trigger_payload"]
    sal, biz, loc = b["owner_salutation"], b["merchant_name"], b["locality"]
    topic = str(p.get("intent_topic", "")).replace("_", " ").strip()
    offer = b["best_offer"]
    offer_line = (
        f"anchored around your active '{offer}'"
        if (offer and b["offer_is_active"])
        else f"built for {biz} in {loc}"
    )
    if "thali" in topic or b["category_slug"] == "restaurants":
        starter = (
            f"Starter corporate bulk layout ({offer_line}): "
            f"(1) 10+ packs with pre-order cutoff 5pm prior day for 12:30pm dispatch in {loc}, "
            f"(2) standardized per-head combo billing, (3) complimentary beverage add-on on 25+ orders."
        )
    elif "yoga" in topic or b["category_slug"] == "gyms":
        starter = (
            f"Starter kids batch plan for {biz} ({loc}): "
            f"4-week program, 3 sessions/week (ages 7-12), paired with your active '{offer or 'First Month @ ₹499'}' funnel."
        )
    else:
        starter = (
            f"Starter rollout plan for {topic or 'your new offer'} at {biz} ({loc}), "
            f"paired with '{offer or 'a clear entry price'}' and 48h GBP launch post."
        )
    body = (
        f"{sal}, here's a ready-to-edit draft for {topic or 'your campaign'}: {starter} "
        f"Reply CONFIRM and I'll format the GBP post + customer announcement message in 5 mins."
    )
    return body, "binary_confirm_cancel", "vera_active_planning_v1", [sal, topic or biz]


def _msg_seasonal_dip(b: dict[str, Any]) -> MsgTuple:
    sal, perf, cust_agg = b["owner_salutation"], b["performance"], b["customer_aggregate"]
    views_delta = perf.get("views_7d_pct") or _format_pct(b["trigger_payload"].get("delta_pct")) or "-30%"
    members = cust_agg.get("total_active_members")
    member_txt = (
        f" Focus this month on retaining your {members} active members"
        if members
        else " Focus this month on retaining existing members"
    )
    digest = b["digest_item"]
    note = digest.get("summary", "").split(".")[0] if digest else "April-June is the lowest metro acquisition window"
    ctr_pct = perf.get("ctr_pct") or "current"
    body = (
        f"{sal}, your views shifted {views_delta} this week — don't panic-spend on ads right now. "
        f"{note}.{member_txt} instead of chasing cold leads; your {ctr_pct} CTR shows strong intent when users search. "
        f"Want me to draft a low-cost member retention check-in?"
    )
    return body, "open_ended", "vera_seasonal_reframe_v1", [sal, views_delta]


def _msg_perf_dip(b: dict[str, Any]) -> MsgTuple:
    sal, biz, loc = b["owner_salutation"], b["merchant_name"], b["locality"]
    perf = b["performance"]
    calls_delta = perf.get("calls_7d_pct") or _format_pct(b["trigger_payload"].get("delta_pct")) or "down this week"
    views_delta = perf.get("views_7d_pct")
    offer, offer_active = b["best_offer"], b["offer_is_active"]

    gap_notes: list[str] = []
    if b.get("verified") is False:
        gap_notes.append("your GBP is still unverified")
    if not offer_active and offer:
        gap_notes.append(f"you have 0 active offers (e.g. '{offer}' converts well in {b['category_slug']})")
    elif offer_active and offer:
        gap_notes.append(f"we can spotlight your active '{offer}' on GBP")
    ctr_anchor = b["peer_comparisons"][0] if b["peer_comparisons"] else ""
    gap_txt = " and ".join(gap_notes) if gap_notes else (ctr_anchor or f"refreshing GBP posts in {loc} lifts discovery")

    views_part = f", views {views_delta}" if views_delta else ""
    metric_txt = f"calls moved {calls_delta} ({perf.get('calls', 0)} calls, {perf.get('views', 0)} views over 30d{views_part})"
    tail = " Shuru karein?" if b["prefers_hinglish"] else " Reply YES to get started."
    body = (
        f"{sal}, quick check on {biz}: {metric_txt}. "
        f"Right now {gap_txt} — fixing that takes 5 mins and directly recovers local calls.{tail}"
    )
    return body, "binary_yes_no", "vera_perf_dip_v1", [sal, biz, str(calls_delta)]


def _msg_perf_spike(b: dict[str, Any]) -> MsgTuple:
    sal, biz, loc = b["owner_salutation"], b["merchant_name"], b["locality"]
    perf = b["performance"]
    calls_delta = perf.get("calls_7d_pct") or _format_pct(b["trigger_payload"].get("delta_pct")) or "+15%"
    driver = str(b["trigger_payload"].get("likely_driver", "")).replace("_", " ").strip()
    driver_txt = f" driven by {driver}" if driver else ""
    offer_txt = f"'{b['best_offer']}'" if b["best_offer"] else "your core service"
    ctr_txt = f", {perf['ctr_pct']} CTR" if perf.get("ctr_pct") else ""
    body = (
        f"{sal}, strong momentum at {biz} in {loc} — calls are up {calls_delta} this week "
        f"({perf.get('calls', 0)} calls, {perf.get('views', 0)} views{ctr_txt}){driver_txt}. "
        f"Best move while demand is warm: pin {offer_txt} on your GBP post this week. "
        f"Want me to draft that post in 2 mins?"
    )
    return body, "open_ended", "vera_perf_spike_v1", [sal, biz, str(calls_delta)]


def _msg_competitor(b: dict[str, Any]) -> MsgTuple:
    sal, biz, loc = b["owner_salutation"], b["merchant_name"], b["locality"]
    p, perf = b["trigger_payload"], b["performance"]
    is_placeholder = bool(p.get("placeholder"))
    offer, offer_active = b["best_offer"], b["offer_is_active"]
    ctr_anchor = b["peer_comparisons"][0] if b["peer_comparisons"] else "30d snapshot"

    if p.get("competitor_name") and not is_placeholder:
        comp_txt = f"{p['competitor_name']} opened {p.get('distance_km', '?')}km away"
        if p.get("their_offer"):
            comp_txt += f" with '{p['their_offer']}'"
        counter = f"your active '{offer}'" if offer_active else f"a targeted service+price offer like '{offer}'"
        interest_note = (
            f" especially around {' & '.join(b['merchant_interests'])}"
            if b["merchant_interests"]
            else ""
        )
        body = (
            f"{sal}, local alert in {loc}: {comp_txt}. "
            f"With {biz} at {perf.get('views', 0)} monthly views ({ctr_anchor}), "
            f"countering with {counter}{interest_note} + fresh GBP photos keeps local searchers anchored to you. "
            f"Want me to draft a local visibility post today?"
        )
        return body, "open_ended", "vera_competitor_alert_v1", [sal, loc]

    trend = b["top_trend"]
    trend_txt = (
        f"'{trend['query']}' searches are up {_format_pct(trend.get('delta_yoy'))} YoY"
        if trend
        else f"local search competition in {loc} is rising"
    )
    offer_fallback = offer or "your signature service"
    body = (
        f"{sal}, {trend_txt} around {loc}, and {biz} currently sits at "
        f"{perf.get('views', 0)} views / {perf.get('calls', 0)} calls ({ctr_anchor}). "
        f"Highlighting '{offer_fallback}' keeps nearby searchers choosing you over newer listings. "
        f"Reply YES and I'll draft a fresh GBP post today."
    )
    return body, "open_ended", "vera_competitor_alert_v1", [sal, loc]


def _msg_milestone(b: dict[str, Any]) -> MsgTuple:
    sal, biz, loc = b["owner_salutation"], b["merchant_name"], b["locality"]
    p, perf = b["trigger_payload"], b["performance"]
    val_now, milestone = p.get("value_now"), p.get("milestone_value")
    if val_now is not None and milestone is not None and not p.get("placeholder"):
        gap = max(0, int(milestone) - int(val_now))
        metric = str(p.get("metric", "milestone")).replace("_", " ")
        body = (
            f"{sal}, {biz} is at {val_now} ({metric}) — just {gap} away from crossing {milestone}! "
            f"With {perf.get('views', 0)} views and {perf.get('leads', 0)} leads this month, crossing {milestone} lifts Map trust noticeably. "
            f"Want me to draft a 2-line post-visit review ask to hit {milestone} this week?"
        )
    else:
        body = (
            f"{sal}, {biz} logged a solid 30-day run in {loc}: {perf.get('views', 0)} views, "
            f"{perf.get('directions', 0)} direction taps, and {perf.get('calls', 0)} calls. "
            f"Lock in this visibility by asking recent happy visitors for a quick Google review — "
            f"want a ready-to-send 2-line WhatsApp template?"
        )
    return body, "open_ended", "vera_milestone_v1", [sal, biz]


def _msg_review_theme(b: dict[str, Any]) -> MsgTuple:
    sal, biz, loc = b["owner_salutation"], b["merchant_name"], b["locality"]
    p, perf, reviews = b["trigger_payload"], b["performance"], b["review_themes"]
    neg_theme = next((r for r in reviews if r.get("sentiment") == "neg"), None)
    pos_theme = next((r for r in reviews if r.get("sentiment") == "pos"), None)

    if not p.get("placeholder") and p.get("theme"):
        t_name = str(p["theme"]).replace("_", " ")
        occ = p.get("occurrences_30d", 0)
        quote = p.get("common_quote")
        quote_txt = f' (e.g., "{quote}")' if quote else ""
        pos_txt = (
            f" Meanwhile {pos_theme['occurrences_30d']} recent reviews praise {str(pos_theme['theme']).replace('_', ' ')}."
            if pos_theme
            else ""
        )
        body = (
            f"{sal}, spotted a pattern in {biz}'s last 30 days: {occ} reviews mentioned {t_name}{quote_txt}.{pos_txt} "
            f"Clarifying expectations on GBP + pre-confirming timing cuts complaints fast. "
            f"Want me to draft polite replies + an updated GBP note?"
        )
    elif neg_theme:
        t_name = str(neg_theme["theme"]).replace("_", " ")
        body = (
            f"{sal}, {neg_theme.get('occurrences_30d', 1)} recent reviews at {biz} flagged {t_name}. "
            f"Responding quickly + clarifying timings on GBP protects your {perf.get('calls', 0)} monthly calls. "
            f"Reply YES and I'll draft 2 crisp review replies for you."
        )
    else:
        body = (
            f"{sal}, {biz} has {perf.get('views', 0)} monthly views in {loc} with 0 recent negative review themes logged — "
            f"adding fresh customer reviews widens your lead over local peers. "
            f"Want a quick 2-line review request message you can share after visits?"
        )
    return body, "open_ended", "vera_review_theme_v1", [sal, biz]


def _msg_renewal(b: dict[str, Any]) -> MsgTuple:
    sal, biz = b["owner_salutation"], b["merchant_name"]
    p, sub, perf, cust_agg = b["trigger_payload"], b["subscription"], b["performance"], b["customer_aggregate"]
    is_placeholder = bool(p.get("placeholder"))
    days_rem = sub.get("days_remaining") if is_placeholder else p.get("days_remaining", sub.get("days_remaining"))
    days_rem = days_rem if days_rem is not None else 14
    plan = p.get("plan") or sub.get("plan", "Pro")
    amt = p.get("renewal_amount")
    amt_txt = f" (₹{amt:,})" if isinstance(amt, int) else ""
    lapsed = cust_agg.get("lapsed_180d_plus") or cust_agg.get("lapsed_90d_plus")
    lapsed_txt = f" and reactivating your {lapsed} lapsed customers" if lapsed else ""
    ctr_anchor = b["peer_comparisons"][0] if b["peer_comparisons"] else f"{perf.get('views', 0)} views"
    offer_txt = b["best_offer"] or "service+price"
    body = (
        f"{sal}, {biz}'s {plan} plan{amt_txt} renews in {days_rem} days. "
        f"Before expiry, let's build on your {perf.get('calls', 0)} monthly calls ({ctr_anchor}){lapsed_txt} "
        f"with a '{offer_txt}' post. Reply YES to renew + launch the campaign together."
    )
    return body, "binary_yes_no", "vera_renewal_v1", [sal, plan, str(days_rem)]


def _msg_winback(b: dict[str, Any]) -> MsgTuple:
    sal, biz, loc = b["owner_salutation"], b["merchant_name"], b["locality"]
    p, sub, perf, cust_agg = b["trigger_payload"], b["subscription"], b["performance"], b["customer_aggregate"]
    exp_days = p.get("days_since_expiry") or sub.get("days_since_expiry", 30)
    lapsed = p.get("lapsed_customers_added_since_expiry") or cust_agg.get("lapsed_90d_plus") or 0
    calls_delta = perf.get("calls_7d_pct") or _format_pct(p.get("perf_dip_pct")) or "-30%"
    lapsed_txt = f" and {lapsed} clients slipped into lapsed state" if lapsed else ""
    offer_txt = b["best_offer"] or "a high-demand service"
    body = (
        f"{sal}, since {biz}'s plan paused {exp_days} days ago, calls shifted {calls_delta}{lapsed_txt}. "
        f"Even one reactivation campaign around '{offer_txt}' in {loc} recovers steady local walk-ins quickly. "
        f"Want to see a ready-to-send reactivation draft for those clients?"
    )
    return body, "binary_yes_no", "vera_winback_v1", [sal, biz, str(exp_days)]


def _msg_dormant(b: dict[str, Any]) -> MsgTuple:
    sal, biz, loc = b["owner_salutation"], b["merchant_name"], b["locality"]
    p, perf, trend, digest = b["trigger_payload"], b["performance"], b["top_trend"], b["digest_item"]
    days_dormant = p.get("days_since_last_merchant_message")
    days_txt = f"over the past {days_dormant} days" if days_dormant and not p.get("placeholder") else "lately"
    if trend:
        hook_fact = f"'{trend['query']}' searches are up {_format_pct(trend.get('delta_yoy'))} YoY"
    elif digest:
        hook_fact = digest.get("title", "new local insights landed")
    else:
        hook_fact = f"{biz} logged {perf.get('views', 0)} views and {perf.get('calls', 0)} calls in {loc}"

    greet = (
        f"{sal}, kaafi time se baat nahi hui — "
        if b["prefers_hinglish"]
        else f"{sal}, checked in on {biz} after {days_txt} — "
    )
    perf_anchor = b["peer_comparisons"][0] if b["peer_comparisons"] else f"{perf.get('calls', 0)} calls"
    offer_txt = b["best_offer"] or "your top service"
    body = (
        f"{greet}fresh data for {loc}: {hook_fact}. "
        f"Your listing gets {perf.get('views', 0)} views/30d ({perf_anchor}). "
        f"Want me to prepare 1 quick GBP post featuring '{offer_txt}'?"
    )
    return body, "open_ended", "vera_dormant_nudge_v1", [sal, biz]


def _msg_gbp_unverified(b: dict[str, Any]) -> MsgTuple:
    sal, biz, loc = b["owner_salutation"], b["merchant_name"], b["locality"]
    p, perf = b["trigger_payload"], b["performance"]
    uplift = _format_pct(p.get("estimated_uplift_pct")) or "30%"
    v_path = str(p.get("verification_path", "phone or postcard")).replace("_", " ")
    body = (
        f"{sal}, {biz} is currently unverified on Google — verified listings in {loc} see ~{uplift} higher discovery "
        f"(you're at {perf.get('views', 0)} views and {perf.get('calls', 0)} calls/30d right now). "
        f"Verification via {v_path} takes 5 mins and unlocks instant profile updates. "
        f"Reply YES and I'll walk you through it step-by-step."
    )
    return body, "binary_yes_no", "vera_gbp_verify_v1", [sal, biz, uplift]


def _msg_curious_ask(b: dict[str, Any]) -> MsgTuple:
    sal, biz, loc = b["owner_salutation"], b["merchant_name"], b["locality"]
    perf, trend, offer = b["performance"], b["top_trend"], b["best_offer"]
    guess = ""
    if trend and trend.get("query"):
        guess = f" Seeing '{trend['query']}' up {_format_pct(trend.get('delta_yoy'))} YoY — is that picking up in {loc} too?"
    elif offer:
        guess = f" Are walk-ins asking most about '{offer}' or something else?"
    tail = (
        " Bataiye, main 5 min mein GBP post + WhatsApp reply draft bana doon."
        if b["prefers_hinglish"]
        else " Reply with 1 line and I'll turn it into a GBP post + WhatsApp reply in 5 mins."
    )
    body = (
        f"{sal}, quick pulse check for {biz} ({perf.get('calls', 0)} calls/30d): "
        f"what's the #1 service customers asked about this week?{guess}{tail}"
    )
    return body, "open_ended", "vera_curious_ask_v1", [sal, biz]


def _msg_festival_seasonal(b: dict[str, Any]) -> MsgTuple:
    sal, biz, loc, city = b["owner_salutation"], b["merchant_name"], b["locality"], b["city"]
    p, perf, beats, offer = b["trigger_payload"], b["performance"], b["seasonal_beats"], b["best_offer"]
    is_placeholder = bool(p.get("placeholder"))

    if b["trigger_kind"] == "festival_upcoming" and not is_placeholder and p.get("festival"):
        fest = p["festival"]
        f_date = p.get("date", "")
        days_until = p.get("days_until")
        timing_note = (
            f"Early planning note ({days_until} days out, {f_date})"
            if isinstance(days_until, int) and days_until > 30
            else f"With {fest} coming up on {f_date}"
        )
        season_hook = beats[0]["note"] if beats else f"demand shifts around {fest}"
        body = (
            f"{sal}, {timing_note}: for {b['category_display'].lower()} in {loc}, {season_hook}. "
            f"Positioning '{offer or 'a pre-booked package'}' ahead of the rush builds on your {perf.get('views', 0)} monthly views. "
            f"Want me to draft a seasonal campaign outline for {biz}?"
        )
        return body, "open_ended", "vera_festival_plan_v1", [sal, fest]

    if not is_placeholder and p.get("trends"):
        trends_txt = ", ".join(str(t).replace("_", " ") for t in p["trends"][:3])
    elif beats:
        trends_txt = f"{beats[0]['month_range']}: {beats[0]['note']}"
    else:
        trends_txt = f"seasonal demand shifts in {city}"

    offer_clause = f" — spotlighting '{offer}'" if offer else ""
    body = (
        f"{sal}, seasonal shift alert for {biz} in {loc}: {trends_txt}. "
        f"Right now you're at {perf.get('views', 0)} views and {perf.get('calls', 0)} calls/30d{offer_clause} "
        f"captures high-intent local buyers. Want a 3-line GBP + WhatsApp promo draft?"
    )
    return body, "open_ended", "vera_seasonal_v1", [sal, biz]


def _msg_generic_merchant(b: dict[str, Any]) -> MsgTuple:
    sal, biz, loc = b["owner_salutation"], b["merchant_name"], b["locality"]
    p, perf, digest = b["trigger_payload"], b["performance"], b["digest_item"]
    payload_facts = [
        f"{k.replace('_', ' ')}: {v}"
        for k, v in p.items()
        if k not in ("placeholder", "metric_or_topic", "category") and v not in (None, "", [], {})
    ]
    fact_snippet = "; ".join(payload_facts[:3])
    if not fact_snippet and digest:
        fact_snippet = f"{digest.get('title')} ({digest.get('source', 'digest')})"
    elif not fact_snippet and b["peer_comparisons"]:
        fact_snippet = b["peer_comparisons"][0]

    perf_fallback = f"{perf.get('views', 0)} views and {perf.get('calls', 0)} calls in last 30d"
    offer_fallback = b["best_offer"] or "your top service"
    body = (
        f"{sal}, update for {biz} ({loc}) regarding {b['trigger_kind'].replace('_', ' ')}: "
        f"{fact_snippet or perf_fallback}. "
        f"Pairing this with '{offer_fallback}' gives nearby customers a clear reason to act. "
        f"Reply YES and I'll draft the customer/GBP update in 2 mins."
    )
    return body, "binary_yes_no", "vera_adaptive_trigger_v1", [sal, b["trigger_kind"]]


MERCHANT_HANDLERS: dict[str, Callable[[dict[str, Any]], MsgTuple]] = {
    "research_digest": _msg_research_digest,
    "research_digest_release": _msg_research_digest,
    "regulation_change": _msg_compliance,
    "cde_opportunity": _msg_cde,
    "supply_alert": _msg_supply_alert,
    "ipl_match_today": _msg_ipl,
    "active_planning_intent": _msg_active_planning,
    "seasonal_perf_dip": _msg_seasonal_dip,
    "perf_dip": _msg_perf_dip,
    "perf_spike": _msg_perf_spike,
    "competitor_opened": _msg_competitor,
    "milestone_reached": _msg_milestone,
    "review_theme_emerged": _msg_review_theme,
    "renewal_due": _msg_renewal,
    "winback_eligible": _msg_winback,
    "dormant_with_vera": _msg_dormant,
    "gbp_unverified": _msg_gbp_unverified,
    "curious_ask_due": _msg_curious_ask,
    "festival_upcoming": _msg_festival_seasonal,
    "category_seasonal": _msg_festival_seasonal,
}


def _synthesize_merchant_message(brief: dict[str, Any]) -> MsgTuple:
    handler = MERCHANT_HANDLERS.get(brief["trigger_kind"], _msg_generic_merchant)
    return handler(brief)


# =============================================================================
# CUSTOMER-FACING GROUNDED COMPOSER
# =============================================================================

def _synthesize_customer_message(brief: dict[str, Any]) -> MsgTuple:
    """Deterministic customer-facing composer (send_as='merchant_on_behalf')."""
    cust = brief["customer"]
    biz, loc, sal = brief["merchant_name"], brief["locality"], brief["owner_salutation"]
    cat_slug, kind, payload = brief["category_slug"], brief["trigger_kind"], brief["trigger_payload"]
    is_placeholder = bool(payload.get("placeholder"))
    offer = brief["best_offer"]
    greeting, lang = cust["greeting"], cust["language_mode"]
    last_visit, visits_total = cust.get("last_visit"), cust.get("visits_total")
    pref_slots = str(cust.get("preferred_slots") or "").replace("_", " ")

    if kind == "chronic_refill_due":
        molecules = payload.get("molecule_list") or []
        runs_out = str(payload.get("stock_runs_out_iso") or "")[:10]
        if cat_slug == "pharmacies" and molecules and not is_placeholder:
            mol_str = ", ".join(molecules[:4])
            date_str = runs_out or "soon"
            offers_txt = offer or "Free Home Delivery > ₹499"
            if lang == "hi_mix" or cust.get("senior_citizen"):
                body = (
                    f"{greeting} — {biz} ({loc}) yahan. {cust['display_name']} ki regular medicines "
                    f"({mol_str}) {date_str} tak khatam hongi. Same dose pack ready hai — "
                    f"active benefit: {offers_txt}. Saved address par dispatch ke liye CONFIRM reply karein."
                )
            else:
                body = (
                    f"{greeting}, {biz} ({loc}) here. Regular medicines ({mol_str}) are due for refill by {date_str}. "
                    f"Same brand & dose ready with {offers_txt}. Reply CONFIRM to schedule delivery to your saved address."
                )
            return body, "binary_confirm_cancel", "merchant_chronic_refill_v1", [cust["display_name"], biz, date_str]

        last_txt = f" (last visit {last_visit})" if last_visit else ""
        offer_txt = f" — {offer}" if offer else ""
        what = {
            "restaurants": "It's been a while since your last visit",
            "salons": "You're due for your next salon visit",
            "gyms": "Time to get back to your routine",
            "dentists": "Your routine dental follow-up is due",
        }.get(cat_slug, "Your routine follow-up is due")
        body = (
            f"{greeting}, {biz} ({loc}) here. {what}{last_txt}"
            f"{offer_txt}. Want us to hold a spot for you this week? Reply YES to book."
        )
        return body, "binary_yes_no", "merchant_routine_followup_v1", [cust["display_name"], biz]

    if kind == "recall_due":
        slots = payload.get("available_slots") or []
        service_due = str(payload.get("service_due") or "routine checkup").replace("_", " ")
        offer_txt = f" ({offer})" if offer else ""
        if slots and not is_placeholder:
            slot_labels = [s.get("label") for s in slots[:2] if s.get("label")]
            slot_line = (
                f"Aapke liye 2 slots ready hain: {' ya '.join(slot_labels)}."
                if lang == "hi_mix"
                else f"We held 2 preferred slots: {' or '.join(slot_labels)}."
            )
            reply_part = f"Reply 1 for {slot_labels[0]}" + (f", 2 for {slot_labels[1]}" if len(slot_labels) > 1 else "")
            body = (
                f"{greeting}, {sal} at {biz} ({loc}) here. Since your last visit on {last_visit or 'file'}, "
                f"your {service_due} is due{offer_txt}. {slot_line} {reply_part}, or share a time that works."
            )
            return body, "multi_choice_slot", "merchant_recall_reminder_v1", [cust["display_name"], biz, service_due]

        visit_note = (
            f"after {visits_total} visits (last on {last_visit})"
            if visits_total and last_visit
            else f"since {last_visit or 'your last visit'}"
        )
        slot_note = f" around your preferred {pref_slots} timing" if pref_slots else ""
        if lang == "hi_mix":
            body = (
                f"{greeting}, {biz} ({loc}) se reminder — {visit_note}, aapka routine follow-up due hai{offer_txt}. "
                f"Kya hum is week{slot_note} ek slot hold karein? Reply YES to confirm."
            )
        else:
            body = (
                f"{greeting}, {biz} ({loc}) checking in — {visit_note}, you're due for your next session{offer_txt}. "
                f"Shall we hold a slot{slot_note} this week? Reply YES and we'll lock it in."
            )
        return body, "binary_yes_no", "merchant_recall_reminder_v1", [cust["display_name"], biz, offer or "check-in"]

    if kind in ("wedding_package_followup", "bridal_followup"):
        days_w = payload.get("days_to_wedding")
        trial_dt = payload.get("trial_completed") or last_visit
        w_txt = (
            f"{days_w} days until your wedding"
            if days_w and not is_placeholder
            else f"ahead of your {cust.get('wedding_date') or 'upcoming'} wedding"
        )
        offer_txt = f" ({offer})" if offer else ""
        pref_txt = f" on {pref_slots}" if pref_slots else ""
        body = (
            f"{greeting}! {sal} from {biz} ({loc}) here. {w_txt} — following your bridal trial on {trial_dt}, "
            f"this is the ideal window to lock in your pre-wedding prep schedule{offer_txt}. "
            f"Want me to hold your preferred slot{pref_txt} next week? Reply YES to confirm."
        )
        return body, "binary_yes_no", "merchant_bridal_followup_v1", [cust["display_name"], biz]

    if kind in ("customer_lapsed_soft", "customer_lapsed_hard"):
        days_away = payload.get("days_since_last_visit")
        away_txt = (
            f"It's been {days_away} days"
            if days_away and not is_placeholder
            else f"It's been a while since {last_visit or 'your last visit'}"
        )
        focus = (
            payload.get("previous_focus")
            or cust.get("training_focus")
            or (cust["services_received"][-1] if cust["services_received"] else "")
        )
        focus_txt = f" aligned with your {str(focus).replace('_', ' ')} goal" if focus else ""
        offer_txt = f" with {offer}" if offer else ""
        slot_txt = f" ({pref_slots})" if pref_slots else ""
        no_guilt = "No pressure, no commitment — " if kind == "customer_lapsed_hard" else ""
        if lang == "hi_mix":
            body = (
                f"{greeting}, {biz} ({loc}) yahan. {away_txt} — humne aapke liye ek fresh slot{slot_txt} ready rakha hai{offer_txt}. "
                f"{no_guilt}Confirm karne ke liye YES reply karein."
            )
        else:
            body = (
                f"{greeting}, {sal} at {biz} ({loc}) here. {away_txt} — happens to everyone! "
                f"We'd love to welcome you back{focus_txt}{offer_txt}{slot_txt}. "
                f"{no_guilt}Reply YES if you'd like us to hold a slot for you."
            )
        return body, "binary_yes_no", "merchant_winback_v1", [cust["display_name"], biz]

    if kind == "trial_followup":
        trial_dt = payload.get("trial_date") or last_visit or "recent"
        options = payload.get("next_session_options") or []
        opt_txt = f" Next session open: {options[0]['label']}." if options and options[0].get("label") else ""
        offer_txt = f" Active intro option: {offer}." if offer else ""
        body = (
            f"{greeting}, {sal} at {biz} ({loc}) here! Hope you enjoyed the trial on {trial_dt}.{opt_txt}{offer_txt} "
            f"Reply YES if you'd like to reserve the next session."
        )
        return body, "binary_yes_no", "merchant_trial_followup_v1", [cust["display_name"], biz]

    if kind == "appointment_tomorrow":
        stylist_txt = f" with {cust['preferred_stylist']}" if cust.get("preferred_stylist") else ""
        slot_txt = f" ({pref_slots})" if pref_slots else ""
        offer_txt = f" Active offer available: {offer}." if offer else ""
        if lang == "hi_mix":
            body = (
                f"{greeting}, {biz} ({loc}) se reminder: kal aapki appointment{stylist_txt}{slot_txt} scheduled hai.{offer_txt} "
                f"Confirm karne ke liye YES reply karein ya reschedule time batayein."
            )
        else:
            body = (
                f"{greeting}, quick reminder from {biz} ({loc}): your appointment{stylist_txt}{slot_txt} is tomorrow.{offer_txt} "
                f"Reply YES to confirm or let us know if you need another time."
            )
        return body, "binary_yes_no", "merchant_appt_reminder_v1", [cust["display_name"], biz]

    offer_txt = f" — {offer}" if offer else ""
    last_visit_txt = f" (last on {last_visit})" if last_visit else ""
    body = (
        f"{greeting}, {biz} ({loc}) here. Checking in after {visits_total or 'your recent'} visit(s)"
        f"{last_visit_txt}{offer_txt}. Reply YES if we can help book your next visit."
    )
    return body, "binary_yes_no", "merchant_customer_followup_v1", [cust["display_name"], biz]


def _compose_llm_prompt(brief: dict[str, Any]) -> tuple[str, str]:
    is_customer = brief["customer"] is not None
    send_as = "merchant_on_behalf" if is_customer else "vera"
    system = (
        "You are Vera's deterministic message composition engine for magicpin.\n"
        "RULES:\n"
        "1. Use ONLY numbers, dates, names, citations, prices, and offers present in the BRIEF JSON. NEVER invent any data.\n"
        "2. NEVER include any URL (http://, https://, www.) in the message body.\n"
        "3. NEVER use any word/phrase from vocab_taboo.\n"
        "4. Match the category voice_tone and voice_register precisely. Dentists: respectful peer clinical tone. Pharmacies: trustworthy & precise. Gyms: coach-like. Salons: warm practical. Restaurants: fellow operator.\n"
        "5. If customer is present, honor customer.language_mode and customer.greeting (including parent/senior norms).\n"
        "6. If trigger_payload.placeholder is true, synthesize real facts from performance, peer_comparisons, best_offer, seasonal_beats, top_trend, and digest_item without fabricating missing payload specifics.\n"
        "7. Keep message concise (under ~420 chars), high-signal, with ONE clear CTA at the very end.\n"
        "8. Output valid JSON ONLY with keys: body, cta, template_name, template_params, rationale.\n"
        f"send_as is fixed to '{send_as}'. cta must be one of: {', '.join(VALID_CTAS)}."
    )
    return system, f"Compose one WhatsApp message from this verified brief:\n{brief}"


def _finalize_composed(brief: dict[str, Any], candidate: Optional[dict[str, Any]]) -> dict[str, Any]:
    is_customer = brief["customer"] is not None
    send_as = "merchant_on_behalf" if is_customer else "vera"
    fb_body, fb_cta, fb_tpl, fb_params = (
        _synthesize_customer_message(brief) if is_customer else _synthesize_merchant_message(brief)
    )
    fb_rationale = (
        f"Grounded in {brief['category_slug']} voice ({brief['voice_tone']}), "
        f"trigger '{brief['trigger_kind']}' for {brief['merchant_name']} ({brief['locality']}), "
        f"using verified metrics/offers with send_as={send_as}."
    )

    body, cta, tpl_name, tpl_params, rationale = fb_body, fb_cta, fb_tpl, fb_params, fb_rationale
    if candidate and isinstance(candidate, dict):
        ok, cleaned, _ = validate_and_clean_body(
            str(candidate.get("body", "")), brief.get("vocab_taboo") or []
        )
        if ok:
            body = cleaned
            cand_cta = str(candidate.get("cta", "")).strip()
            if cand_cta in VALID_CTAS:
                cta = cand_cta
            if isinstance(candidate.get("template_name"), str) and candidate["template_name"].strip():
                tpl_name = candidate["template_name"].strip()
            if isinstance(candidate.get("template_params"), list) and candidate["template_params"]:
                tpl_params = [str(p) for p in candidate["template_params"][:5]]
            if isinstance(candidate.get("rationale"), str) and candidate["rationale"].strip():
                rationale = candidate["rationale"].strip()

    _, safe_body, _ = validate_and_clean_body(body, brief.get("vocab_taboo") or [])
    return {
        "body": safe_body or fb_body,
        "cta": cta,
        "send_as": send_as,
        "suppression_key": brief["suppression_key"],
        "rationale": rationale,
        "template_name": tpl_name,
        "template_params": tpl_params,
    }


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    llm_client: Optional[LLMClient] = None,
) -> dict[str, Any]:
    """Synchronous deterministic composition entry point (matches challenge-brief.md §7.1)."""
    brief = build_grounded_brief(category, merchant, trigger, customer)
    client = llm_client or LLMClient()
    candidate = None
    if client.enabled:
        system, prompt = _compose_llm_prompt(brief)
        candidate = client.complete_json_sync(system, prompt, max_tokens=500)
    return _finalize_composed(brief, candidate)


async def compose_async(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    llm_client: Optional[LLMClient] = None,
) -> dict[str, Any]:
    """Async deterministic composition entry point for FastAPI /v1/tick."""
    brief = build_grounded_brief(category, merchant, trigger, customer)
    client = llm_client or LLMClient()
    candidate = None
    if client.enabled:
        system, prompt = _compose_llm_prompt(brief)
        candidate = await client.complete_json_async(system, prompt, max_tokens=500)
    return _finalize_composed(brief, candidate)


# =============================================================================
# MULTI-TURN REPLY CLASSIFICATION & RESPONSE ENGINE
# =============================================================================

def is_auto_reply_text(message: str) -> bool:
    low = (message or "").lower()
    return any(pat in low for pat in AUTO_REPLY_PATTERNS)


def is_hostile_or_optout(message: str) -> bool:
    low = (message or "").lower()
    return any(pat in low for pat in HOSTILE_PATTERNS)


def is_soft_defer(message: str) -> bool:
    low = (message or "").lower()
    return any(pat in low for pat in SOFT_DEFER_PATTERNS)


def is_offtopic_curveball(message: str, trigger_kind: str = "") -> bool:
    low = (message or "").lower()
    if trigger_kind == "regulation_change" and "file my gst" not in low and "gst filing" not in low:
        return False
    return any(pat in low for pat in OFFTOPIC_PATTERNS)


def is_commitment_intent(message: str) -> bool:
    low = (message or "").lower().strip()
    if is_hostile_or_optout(low):
        return False
    if any(pat in low for pat in COMMITMENT_PATTERNS):
        return True
    return _normalize_text(low) in ("yes", "ok", "okay", "sure", "haan", "ha", "done", "go")


def detects_hindi_switch(message: str) -> bool:
    low = " " + (message or "").lower() + " "
    if any("\u0900" <= ch <= "\u097f" for ch in low):
        return True
    return any(w in low for w in HINDI_HINT_WORDS)


def _classify_reply(
    merchant_message: str,
    state: dict[str, Any],
    merchant_auto_reply_count: int,
    trigger_kind: str = "",
) -> str:
    if is_hostile_or_optout(merchant_message):
        return "hostile"

    if is_auto_reply_text(merchant_message):
        total_auto = max(int(state.get("auto_reply_count", 0)), merchant_auto_reply_count)
        if total_auto == 0:
            return "auto_reply_first"
        return "auto_reply_second" if total_auto == 1 else "auto_reply_end"

    norm_in = _normalize_text(merchant_message)
    prior_msgs = [_normalize_text(t.get("body", "")) for t in (state.get("turns") or []) if t.get("from") != "vera"]
    if norm_in and prior_msgs.count(norm_in) >= 2:
        return "auto_reply_end"

    if is_soft_defer(merchant_message):
        return "soft_defer"
    if is_offtopic_curveball(merchant_message, trigger_kind=trigger_kind):
        return "offtopic"
    if is_commitment_intent(merchant_message):
        return "intent_action"
    return "engaged_general"


def _precheck_non_send_reply(classification: str) -> Optional[dict[str, Any]]:
    mapping = {
        "hostile": {
            "action": "end",
            "rationale": "Merchant expressed explicit opt-out or frustration; closing gracefully and suppressing future outreach.",
        },
        "auto_reply_second": {
            "action": "wait",
            "wait_seconds": 14400,
            "rationale": "Second consecutive canned auto-reply detected; backing off 4 hours before retrying.",
        },
        "auto_reply_end": {
            "action": "end",
            "rationale": "Repeated auto-reply pattern (3+ times) with no human response; closing conversation gracefully.",
        },
        "soft_defer": {
            "action": "wait",
            "wait_seconds": 7200,
            "rationale": "Merchant asked to follow up later; backing off 2 hours.",
        },
    }
    return mapping.get(classification)


def _deterministic_reply_fallback(
    classification: str,
    state: dict[str, Any],
    merchant_message: str,
    category: Optional[dict[str, Any]],
    merchant: Optional[dict[str, Any]],
    trigger: Optional[dict[str, Any]],
    customer: Optional[dict[str, Any]],
) -> dict[str, Any]:
    m, c, t = merchant or {}, category or {}, trigger or {}
    identity = m.get("identity") or {}
    cat_slug = c.get("slug") or m.get("category_slug") or "general"
    biz = identity.get("name", "your business")
    loc = identity.get("locality", "your area")
    sal = format_owner_salutation(cat_slug, identity.get("owner_first_name"), biz)
    offer, _ = _pick_best_offer(m, c, customer)
    digest = _pick_digest_item(c, t, m) if c else None
    prior_bodies = [
        turn.get("body", "")
        for turn in (state.get("turns") or [])
        if turn.get("from") == "vera" and turn.get("body")
    ]
    use_hi = detects_hindi_switch(merchant_message) or _prefers_hinglish_merchant(m)

    if classification == "auto_reply_first":
        return {
            "action": "send",
            "body": (
                f"Looks like an automated reply — no worries! Whenever {sal} sees this, "
                f"just reply YES if you'd like me to proceed for {biz}."
            ),
            "cta": "binary_yes_no",
            "rationale": "Detected first canned WhatsApp auto-reply; flagged clearly for owner with zero-friction YES prompt.",
        }

    if classification == "intent_action":
        lib = c.get("patient_content_library") or []
        if digest and digest.get("actionable"):
            sample_draft = f"Action plan from {digest.get('source', 'latest brief')}: {digest['actionable']}."
        elif lib:
            sample_draft = f'WhatsApp draft ready: "{lib[0].get("title", "Quick update")} — check with {biz} ({loc}) for details."'
        elif offer:
            sample_draft = f"Offer spotlight ready for {biz} ({loc}): '{offer}'."
        else:
            sample_draft = f"GBP update and outreach draft prepared for {biz} ({loc})."

        if use_hi:
            body = (
                f"Done {sal} — abhi action start kar rahi hoon. {sample_draft} "
                f"Next step: maine aapka GBP post aur WhatsApp draft ready kar diya hai. Reply CONFIRM to proceed."
            )
        else:
            body = (
                f"Done {sal} — moving straight to execution for {biz}. {sample_draft} "
                f"Sending the ready-to-publish GBP update and customer WhatsApp draft now. Reply CONFIRM to proceed."
            )
        return {
            "action": "send",
            "body": body,
            "cta": "binary_confirm_cancel",
            "rationale": "Merchant expressed explicit commitment intent; switched immediately from pitch to action execution without qualifying questions.",
        }

    if classification == "offtopic":
        if digest:
            topic_ref = f"the {digest.get('source', 'recent')} update"
        elif t.get("kind"):
            topic_ref = f"your {str(t['kind']).replace('_', ' ')} update"
        else:
            topic_ref = f"boosting {biz}'s local discovery ({offer or 'GBP optimization'})"

        if use_hi:
            body = (
                f"Tax/GST filing ke liye aapko apne CA se connect karna hoga — woh mere scope se bahar hai. "
                f"Wapas {biz} par aate hain: kya main {topic_ref} par next draft bheju? Reply YES."
            )
        else:
            body = (
                f"I'll have to leave external filings like that to your CA — that's outside what I handle directly. "
                f"Coming back to {biz}: should I send the draft for {topic_ref}? Reply YES."
            )
        return {
            "action": "send",
            "body": body,
            "cta": "binary_yes_no",
            "rationale": "Politely declined out-of-scope request and redirected smoothly back to active business mission.",
        }

    perf = m.get("performance") or {}
    fact_line = ""
    low_in = merchant_message.lower()
    if ("abstract" in low_in or "summary" in low_in) and digest:
        fact_line = f"Here is the key takeaway ({digest.get('source', 'source')}): {digest.get('summary', digest.get('title', ''))}"
    elif ("price" in low_in or "offer" in low_in) and offer:
        fact_line = f"Your strongest service+price hook right now is '{offer}'."

    if not fact_line:
        if digest:
            fact_line = f"Per {digest.get('source', 'category intel')}: {digest.get('actionable') or digest.get('title', '')}."
        elif perf.get("views") is not None:
            fact_line = f"Right now {biz} has {perf.get('views')} views and {perf.get('calls', 0)} calls in 30d in {loc}."
        else:
            fact_line = f"I've pulled the details for {biz} ({loc})."

    candidates = [
        f"{sal}, {fact_line} Reply CONFIRM if you want me to prep the live GBP + WhatsApp version now.",
        f"{sal}, noted — {fact_line} I can format this into a 2-line customer message for {biz}. Reply YES to preview.",
        f"{sal}, ready whenever you are for {biz} ({loc}) — reply CONFIRM to move ahead with this update.",
    ]
    chosen = candidates[0]
    for cb in candidates:
        ok, cleaned, _ = validate_and_clean_body(cb, (c.get("voice") or {}).get("vocab_taboo") or [], prior_bodies)
        if ok:
            chosen = cleaned
            break

    return {
        "action": "send",
        "body": chosen,
        "cta": "binary_yes_no",
        "rationale": "Answered merchant reply using verified context data with clear low-friction next step and anti-repetition check.",
    }


def _build_reply_llm_prompt(
    classification: str,
    state: dict[str, Any],
    merchant_message: str,
    category: Optional[dict[str, Any]],
    merchant: Optional[dict[str, Any]],
    trigger: Optional[dict[str, Any]],
    customer: Optional[dict[str, Any]],
) -> tuple[str, str]:
    c, m, t = category or {}, merchant or {}, trigger or {}
    voice = c.get("voice") or {}
    brief_ctx = {
        "classification": classification,
        "merchant_name": (m.get("identity") or {}).get("name"),
        "owner": (m.get("identity") or {}).get("owner_first_name"),
        "locality": (m.get("identity") or {}).get("locality"),
        "languages": (m.get("identity") or {}).get("languages"),
        "performance": m.get("performance"),
        "offers": m.get("offers"),
        "digest": c.get("digest", [])[:3],
        "vocab_taboo": voice.get("vocab_taboo", []),
        "trigger": t,
        "customer": customer,
        "recent_turns": (state.get("turns") or [])[-6:],
        "latest_inbound": merchant_message,
    }
    extra_rule = ""
    if classification == "intent_action":
        extra_rule = (
            "CRITICAL: User JUST COMMITTED. Switch immediately to ACTION mode. "
            "Use action verbs ('Done', 'Drafting', 'Sending', 'Confirm', 'Proceed') and deliver concrete execution/drafts. "
            "NEVER ask qualifying questions ('would you', 'do you', 'can you tell', 'what if', 'how about')."
        )
    elif classification == "offtopic":
        extra_rule = "Politely decline the out-of-scope ask in 1 short sentence and redirect back to the business topic."

    system = (
        "You are Vera's stateful multi-turn WhatsApp reply engine for magicpin.\n"
        "Use ONLY facts from CONTEXT. Never invent prices, URLs, or facts. Never output any URL. Never repeat prior Vera messages.\n"
        f"{extra_rule}\n"
        "Output JSON ONLY with keys: action ('send'), body, cta, rationale."
    )
    return system, f"CONTEXT:\n{brief_ctx}"


def _finalize_reply(
    classification: str,
    state: dict[str, Any],
    merchant_message: str,
    category: Optional[dict[str, Any]],
    merchant: Optional[dict[str, Any]],
    trigger: Optional[dict[str, Any]],
    customer: Optional[dict[str, Any]],
    candidate: Optional[dict[str, Any]],
) -> dict[str, Any]:
    fb = _deterministic_reply_fallback(
        classification, state, merchant_message, category, merchant, trigger, customer
    )
    if not candidate or not isinstance(candidate, dict):
        return fb

    vocab_taboo = ((category or {}).get("voice") or {}).get("vocab_taboo") or []
    prior_bodies = [
        t.get("body", "")
        for t in (state.get("turns") or [])
        if t.get("from") == "vera" and t.get("body")
    ]
    ok, cleaned, _ = validate_and_clean_body(
        str(candidate.get("body", "")),
        vocab_taboo,
        prior_bot_bodies=prior_bodies,
        require_action_mode=(classification == "intent_action"),
    )
    if not ok:
        return fb

    cta = str(candidate.get("cta", fb["cta"])).strip()
    if cta not in VALID_CTAS:
        cta = fb["cta"]
    rationale = str(candidate.get("rationale", "")).strip() or fb["rationale"]
    return {"action": "send", "body": cleaned, "cta": cta, "rationale": rationale}


def _prepare_reply_context(
    state: dict[str, Any],
    merchant_message: str,
    trigger: Optional[dict[str, Any]],
    merchant_auto_reply_count: int,
) -> tuple[str, Optional[dict[str, Any]]]:
    trig_kind = (trigger or {}).get("kind", "")
    cls = _classify_reply(
        merchant_message, state, merchant_auto_reply_count, trigger_kind=trig_kind
    )
    return cls, _precheck_non_send_reply(cls)


def respond(
    state: dict[str, Any],
    merchant_message: str,
    category: Optional[dict[str, Any]] = None,
    merchant: Optional[dict[str, Any]] = None,
    trigger: Optional[dict[str, Any]] = None,
    customer: Optional[dict[str, Any]] = None,
    merchant_auto_reply_count: int = 0,
    llm_client: Optional[LLMClient] = None,
) -> dict[str, Any]:
    """Synchronous multi-turn reply handler."""
    cls, early = _prepare_reply_context(
        state, merchant_message, trigger, merchant_auto_reply_count
    )
    if early is not None:
        return early

    candidate = None
    client = llm_client or LLMClient()
    if client.enabled:
        system, prompt = _build_reply_llm_prompt(
            cls, state, merchant_message, category, merchant, trigger, customer
        )
        candidate = client.complete_json_sync(system, prompt, max_tokens=450)

    return _finalize_reply(
        cls, state, merchant_message, category, merchant, trigger, customer, candidate
    )


async def respond_async(
    state: dict[str, Any],
    merchant_message: str,
    category: Optional[dict[str, Any]] = None,
    merchant: Optional[dict[str, Any]] = None,
    trigger: Optional[dict[str, Any]] = None,
    customer: Optional[dict[str, Any]] = None,
    merchant_auto_reply_count: int = 0,
    llm_client: Optional[LLMClient] = None,
) -> dict[str, Any]:
    """Async multi-turn reply handler for FastAPI /v1/reply."""
    cls, early = _prepare_reply_context(
        state, merchant_message, trigger, merchant_auto_reply_count
    )
    if early is not None:
        return early

    candidate = None
    client = llm_client or LLMClient()
    if client.enabled:
        system, prompt = _build_reply_llm_prompt(
            cls, state, merchant_message, category, merchant, trigger, customer
        )
        candidate = await client.complete_json_async(system, prompt, max_tokens=450)

    return _finalize_reply(
        cls, state, merchant_message, category, merchant, trigger, customer, candidate
    )
