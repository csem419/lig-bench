"""Build site/site-data.json: everything the benchmark website shows, without the repeated table contexts."""
import csv, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
items = [json.loads(l) for l in open(R("data", "ligbench.jsonl"))]
an = json.load(open(R("results", "analysis.json")))
rows = list(csv.DictReader(open(R("results", "item_scores.csv"))))
MODELS = [m["model"] for m in an["models"]]
slim = []
for it in items:
    s = {k: v for k, v in it.items() if k not in ("context", "train_rows")}
    if it.get("context"):
        s["context_kind"] = ("table1_minus_target" if it["answer_type"] == "numeric_factor" else
                             "tables_1_2" if "Table 1" in it["context"] and "Table 2" in it["context"] else
                             "table1" if "Table 1" in it["context"] else "table2")
    if it["answer_type"] == "numeric_factor":
        s["train_rows"] = it["train_rows"]
    s["answers"] = {}
    for r in rows:
        if r["id"] == it["id"] and r["model"] in MODELS:
            s["answers"][r["model"]] = {"parsed": r["parsed"], "correct": r["correct"] == "True",
                                         "cut_off": r["cut_off"] == "True"}
    slim.append(s)
ctx = open(R("data", "context_tables.md")).read()
os.makedirs(R("site"), exist_ok=True)
json.dump({"items": slim, "analysis": an, "context_tables": ctx}, open(R("site", "site-data.json"), "w"),
          ensure_ascii=False, separators=(",", ":"))
print(os.path.getsize(R("site", "site-data.json")) // 1024, "KB")
