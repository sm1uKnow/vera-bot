"""Generate submission.jsonl (30 lines) from dataset/expanded/test_pairs.json using bot.compose()."""
import json, glob, os, re
from bot import compose
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "expanded")
def idx(folder, key):
    return {json.load(open(f))[key]: json.load(open(f)) for f in glob.glob(f"{D}/{folder}/*.json")}
cats = {c["slug"]: c for c in (json.load(open(f)) for f in glob.glob(f"{D}/categories/*.json"))}
merch = idx("merchants", "merchant_id"); cust = idx("customers", "customer_id")
trig = {t["id"]: t for t in (json.load(open(f)) for f in glob.glob(f"{D}/triggers/*.json"))}
URL = re.compile(r"https?://|www\.", re.I)
n = 0
with open("submission.jsonl", "w", encoding="utf-8") as out:
    for p in json.load(open(f"{D}/test_pairs.json"))["pairs"]:
        m = merch[p["merchant_id"]]; t = trig[p["trigger_id"]]
        c = cust.get(p["customer_id"]) if p.get("customer_id") else None
        r = compose(cats[m["category_slug"]], m, t, c)
        assert not URL.search(r["body"])
        out.write(json.dumps({"test_id": p["test_id"], "body": r["body"], "cta": r["cta"],
                              "send_as": r["send_as"], "suppression_key": r["suppression_key"],
                              "rationale": r["rationale"]}, ensure_ascii=False) + "\n"); n += 1
print("wrote", n, "lines")
