"""Collect everything the report and the website need into results/analysis.json."""
import csv, json, math, os, statistics as st
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
ITEMS = {json.loads(l)["id"]: json.loads(l) for l in open(R("data", "ligbench.jsonl"))}
rows = list(csv.DictReader(open(R("results", "item_scores.csv"))))
summ = list(csv.DictReader(open(R("results", "summary.csv"))))
MODELS = ["deepseek-v4.1-flash", "qwen3.8-flash-next", "gemma-4-31b", "qwen3-vl-30b", "glm-5.3"]
LABEL = {"deepseek-v4.1-flash": "DeepSeek-V4.1-Flash", "qwen3.8-flash-next": "Qwen3.8-Flash-Next",
         "gemma-4-31b": "Gemma-4-31B", "qwen3-vl-30b": "Qwen3-VL-30B", "glm-5.3": "GLM-5.3"}
BASE = ["baseline:global-median", "baseline:energy-density-regression", "baseline:same-speed-median", "baseline:nearest-neighbour"]

def final_records(m):
    last = {}
    for l in open(R("results", "raw", f"{m}.jsonl")):
        r = json.loads(l)
        if "error" not in r:
            last[r["id"]] = r
    return last

out = {"models": [], "baselines": [], "prediction": [], "items": [], "tokens": []}
for s in summ:
    m = s["model"]
    rec = {k: (None if v == "" else v) for k, v in s.items()}
    for k, v in list(rec.items()):
        try:
            rec[k] = float(v) if k not in ("model", "D_abstained_when_unanswerable", "D_abstained_when_answerable") else v
        except (TypeError, ValueError):
            pass
    rec["label"] = LABEL.get(m, m.replace("baseline:", "").replace("-", " ").capitalize())
    (out["baselines"] if m.startswith("baseline:") else out["models"]).append(rec)
out["models"].sort(key=lambda r: -r["overall_%"])

for iid, it in ITEMS.items():
    if it["answer_type"] != "numeric_factor":
        continue
    t = it["target"]
    p = {"id": iid, "batch": t["batch"], "sample": t["sample"], "power_pct": t["power_pct"], "speed": t["speed"],
         "measured": it["answer"], "preds": {}}
    for m in MODELS + BASE:
        r = next(x for x in rows if x["model"] == m and x["id"] == iid)
        p["preds"][m] = {"value": float(r["pred"]) if r["pred"] not in ("", None) else None,
                         "cut_off": r["cut_off"] == "True", "within_2x": r["correct"] == "True",
                         "parsed": r["parsed"]}
    out["prediction"].append(p)

for iid, it in ITEMS.items():
    rs = [x for x in rows if x["id"] == iid and x["model"] in MODELS]
    out["items"].append({"id": iid, "track": it["track"], "section": rs[0]["section"], "subtype": it.get("subtype"),
                         "n_correct": sum(x["correct"] == "True" for x in rs),
                         "correct_by_model": {x["model"]: x["correct"] == "True" for x in rs}})

for m in MODELS:
    fin = final_records(m)
    allrec = [json.loads(l) for l in open(R("results", "raw", f"{m}.jsonl"))]
    def toks(ids):
        v = [(fin[i].get("usage") or {}).get("completion_tokens") for i in ids if i in fin]
        return [x for x in v if x is not None]
    pred_ids = [i for i, it in ITEMS.items() if it["answer_type"] == "numeric_factor"]
    other_ids = [i for i in ITEMS if i not in pred_ids]
    tp, to = toks(pred_ids), toks(other_ids)
    out["tokens"].append({"model": m, "label": LABEL[m],
                          "median_completion_tokens_other": st.median(to), "median_completion_tokens_prediction": st.median(tp),
                          "max_completion_tokens": max(tp + to),
                          "final_cut_offs": sum(1 for i in fin if fin[i].get("finish_reason") == "length"),
                          "api_calls": len(allrec), "api_errors_retried": sum("error" in r for r in allrec),
                          "total_completion_tokens": sum(toks(list(ITEMS))),
                          "median_latency_s": st.median([fin[i]["latency_s"] for i in fin])})

json.dump(out, open(R("results", "analysis.json"), "w"), indent=1)
print(json.dumps(out["tokens"], indent=1))
print("hard items:", [(i["id"], i["n_correct"]) for i in out["items"] if i["n_correct"] < 5])
