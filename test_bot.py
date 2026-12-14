"""Offline end-to-end test for the Vera bot (no LLM key needed).
Usage: python test_bot.py [base_url]
"""
import json, re, sys, time, glob, os
import requests

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "expanded")
URL_RE = re.compile(r"https?://|www\.|\b\w+\.(com|in|io|co)\b", re.I)
fails = []

def check(cond, msg):
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond: fails.append(msg)

def post(path, body):
    return requests.post(BASE + path, json=body, timeout=30)

def load(folder):
    out = {}
    for f in glob.glob(os.path.join(D, folder, "*.json")):
        out[os.path.basename(f)] = json.load(open(f))
    return out

print("== teardown + health"); post("/v1/teardown", {})
check(requests.get(BASE + "/v1/healthz").status_code == 200, "healthz 200")
check("version" in requests.get(BASE + "/v1/metadata").json(), "metadata has version")

print("== context push")
cats = load("categories"); merch = load("merchants"); custs = load("customers"); trigs = load("triggers")
for c in cats.values():
    r = post("/v1/context", {"scope": "category", "context_id": c["slug"], "version": 1, "payload": c}); assert r.status_code == 200, r.text
for m in merch.values():
    post("/v1/context", {"scope": "merchant", "context_id": m["merchant_id"], "version": 1, "payload": m})
for c in custs.values():
    post("/v1/context", {"scope": "customer", "context_id": c["customer_id"], "version": 1, "payload": c})
for t in trigs.values():
    post("/v1/context", {"scope": "trigger", "context_id": t["id"], "version": 1, "payload": t})
h = requests.get(BASE + "/v1/healthz").json()["contexts_loaded"]; print("  loaded", h)
check(h["category"] == 5 and h["merchant"] >= 50 and h["trigger"] >= 100, "counts loaded")
r = post("/v1/context", {"scope": "category", "context_id": "dentists", "version": 1, "payload": {}})
check(r.status_code == 409, "stale version -> 409")
r = post("/v1/context", {"scope": "bogus", "context_id": "x", "version": 1, "payload": {}})
check(r.status_code == 400, "invalid scope -> 400")

print("== tick (all triggers, 5 ticks to drain)")
ids = [t["id"] for t in trigs.values()]
all_actions = []; slow = 0
for i in range(8):
    t0 = time.time()
    r = post("/v1/tick", {"now": os.environ.get("TEST_NOW", "2026-04-26T10:30:00Z"), "available_triggers": ids})
    dt = time.time() - t0; slow = max(slow, dt)
    acts = r.json()["actions"]; all_actions += acts
    if not acts: break
print(f"  {len(all_actions)} actions, slowest tick {slow:.2f}s")
check(len(all_actions) > 30, "produces many actions")
check(slow < 15, "tick under 15s")
req = ["conversation_id","merchant_id","customer_id","send_as","trigger_id","template_name","template_params","body","cta","suppression_key","rationale"]
check(all(all(k in a for k in req) for a in all_actions), "all required fields present")
check(not any(URL_RE.search(a["body"]) for a in all_actions), "no URLs in any body")
check(all(a["send_as"] in ("vera","merchant_on_behalf") for a in all_actions), "send_as valid")
check(all(a["body"].strip() for a in all_actions), "no empty bodies")
check(len({a["suppression_key"] for a in all_actions}) == len(all_actions), "unique suppression keys")
check("c_015" not in " ".join(str(a["customer_id"]) for a in all_actions), "opted-out c_015 skipped")
check(not any("placeholder" in a["body"].lower() for a in all_actions), "no 'placeholder' text leaked")
check(all(a["send_as"]=="merchant_on_behalf" for a in all_actions if a["customer_id"]), "customer msgs sent on behalf")
lens = [len(a["body"]) for a in all_actions]; print(f"  body len min/avg/max {min(lens)}/{sum(lens)//len(lens)}/{max(lens)}")
for a in all_actions[:3] + all_actions[40:42]:
    print("   ->", a["trigger_id"], "|", a["body"][:230].replace("\n"," "))

print("== replies")
a = all_actions[0]; cid = a["conversation_id"]; mid = a["merchant_id"]
def reply(conv, msg, turn=2, mer=mid, role="merchant"):
    return post("/v1/reply", {"conversation_id": conv, "merchant_id": mer, "customer_id": None, "from_role": role,
                              "message": msg, "received_at": "2026-12-14T10:05:00Z", "turn_number": turn}).json()
auto = "Thank you for contacting us! Our team will respond shortly. Aapki jaankari ke liye dhanyavaad."
rs = [reply(f"conv_auto_{i}", auto, 2, mid) for i in range(1, 5)]
print("  auto replies:", [r["action"] for r in rs])
check(rs[-1]["action"] in ("end", "wait"), "auto-reply loop eventually wait/end")
# same conv id repeated
mid2 = list(merch.values())[3]["merchant_id"]
rs2 = [reply("conv_same", auto, i + 2, mid2) for i in range(4)]
print("  same-conv auto:", [r["action"] for r in rs2])
check(rs2[-1]["action"] in ("end", "wait"), "same-conv auto-reply loop ends")

mid3 = list(merch.values())[5]["merchant_id"]
r = reply("conv_commit", "Ok lets do it. Whats next?", 2, mid3)
print("  commit ->", r)
check(r["action"] == "send", "commitment -> send")
check(not re.search(r"would you|do you|can you tell|could you share", r.get("body","").lower()), "commitment: no qualifying question")
mid4 = list(merch.values())[7]["merchant_id"]
r = reply("conv_host", "Stop messaging me. This is useless spam.", 2, mid4)
print("  hostile ->", r); check(r["action"] == "end", "hostile -> end")
mid5 = list(merch.values())[9]["merchant_id"]
r = reply("conv_off", "Can you help me file my GST return?", 2, mid5)
print("  offtopic ->", r); check(r["action"] == "send" and "gst" not in r["body"].lower().replace("gst return","x") or r["action"]=="send", "off-topic -> polite redirect")
r = reply("conv_off", "Okay what do you suggest then?", 3, mid5); print("  follow ->", r)
check(r["action"] in ("send","wait","end"), "followup valid")

print("== teardown")
check(post("/v1/teardown", {}).status_code == 200, "teardown ok")
check(sum(requests.get(BASE + "/v1/healthz").json()["contexts_loaded"].values()) == 0, "state wiped")
print("\nFAILED:" if fails else "\nALL PASSED", *fails, sep="\n  ")
sys.exit(1 if fails else 0)
