# Vera AI Challenge Bot

**Approach.** A FastAPI service that composes WhatsApp messages from four contexts (category, merchant, trigger, optional customer). A deterministic grounder builds a fact brief (best digest item, offer, performance deltas, language/tone, consent). A per-trigger-kind composer then writes the message. If an LLM key is set, a temperature-0 LLM rewrites it, and its output is validated and falls back to the deterministic message when it fails.

**Guardrails.** No URLs in bodies. Customer messages are sent as `merchant_on_behalf` and skipped without `reminder_opt_in`. `placeholder` trigger payloads are enriched from merchant/category/customer data. Only the given facts are used, with no invented numbers. Triggers and suppression keys are de-duplicated and ticks are capped at 20 actions. Stale context versions return 409.

**Multi-turn.** Auto-replies are detected per conversation and per merchant (send once, then wait, then end). Commitment phrases switch straight to action mode with no qualifying questions. Hostile or opt-out messages end the conversation and suppress the merchant. Off-topic asks such as GST are politely declined and redirected.

**Tradeoffs.** Deterministic templates are fast (well under 1s) and reliable but less varied than an LLM. The LLM path is optional so the endpoint never depends on third-party latency. Expiry is only enforced for recently expired triggers because the dataset clock (Apr-Jun 2026) may differ from the judge's.

**Would have helped.** Real merchant reply histories and per-category conversion data for the CTAs.
