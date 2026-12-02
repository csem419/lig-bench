"""Score raw model replies in results/raw/*.jsonl against data/ligbench.jsonl.

Outputs
  results/item_scores.csv   one row per (model, item) with the parsed answer and correctness
  results/summary.csv       per-model accuracy by track, plus non-LLM baselines for the prediction items

Usage:  python src/score.py
"""
import glob
import json
import math
import os
import re
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ITEMS = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "data", "ligbench.jsonl"))}

NUM = re.compile(r"[-−+]?(?:[1-9]\d{0,2}(?:,\d{3})+|\d+)(?:[.,]\d+)?(?:\s*[eE]\s*[-+]?\d+|\s*[x×]\s*10\^?\s*[-+]?\d+)?")


def extract_answer(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    hits = re.findall(r"ANSWER\s*\**\s*[:：]\s*\**\s*(.+)", text, flags=re.I)
    if not hits:
        # A bare one-line reply (e.g. just "S9-3") is taken as the answer; anything longer without an
        # ANSWER line (e.g. a reply cut off mid-reasoning) is unanswered, never guessed from free text.
        bare = text.strip()
        return bare.strip("*`_ ").strip() if bare and "\n" not in bare and len(bare) <= 40 else None
    return hits[-1].strip().strip("*`_ ").strip()


def parse_number(s, allow_si=False):
    m = NUM.search(s.replace("−", "-"))
    if not m:
        return None
    tok = m.group(0)
    mult = 1.0
    sci = re.search(r"[x×]\s*10\^?\s*([-+]?\d+)", tok)
    if sci:
        mult = 10 ** int(sci.group(1))
        tok = tok[:sci.start()]
    tok = tok.replace(" ", "")
    if re.fullmatch(r"[-+]?[1-9]\d{0,2}(,\d{3})+(\.\d+)?", tok):
        tok = tok.replace(",", "")
    else:
        tok = tok.replace(",", ".")
    try:
        val = float(tok) * mult
    except ValueError:
        return None
    if allow_si:
        rest = s[m.end():].lstrip()
        if rest[:1] in ("k", "K"):
            val *= 1e3
        elif rest[:1] == "M" and not rest.lower().startswith("mohm") or rest[:2] == "MΩ":
            val *= 1e6
    return val


def canon_label(s):
    s = s.upper()
    s = re.sub(r"\s*(RUN|-|_|/|,)\s*", "-", s)
    s = re.sub(r"[^A-Z0-9-]", "", s)
    return s


def grade(it, raw):
    ans = extract_answer(raw)
    t = it["answer_type"]
    out = {"parsed": ans, "pred": None, "correct": False, "log10_err": None}
    if ans is None:
        return out
    if t == "mcq":
        m = re.search(r"\b([ABCD])\b", ans.upper()) or re.match(r"\(?([ABCD])[).]?", ans.upper())
        if m:
            out["pred"] = m.group(1)
            out["correct"] = m.group(1) == it["answer"]
    elif t == "label":
        p = canon_label(ans)
        gold = canon_label(it["answer"])
        out["pred"] = p
        out["correct"] = p == gold or re.match(re.escape(gold) + r"(?![0-9])", p) is not None
    elif t == "numeric":
        v = parse_number(ans)
        out["pred"] = v
        if v is not None:
            gold = it["answer"]
            tol = it.get("abs_tol")
            out["correct"] = abs(v - gold) <= tol if tol is not None else abs(v - gold) <= it["rel_tol"] * abs(gold) + 1e-12
    elif t == "abstain":
        abstained = re.search(r"CANNOT|UNDETERMIN|NOT\s+DETERMIN|INSUFFICIENT|NOT\s+ENOUGH|UNKNOWN|NOT\s+POSSIBLE",
                              ans, flags=re.I) is not None
        out["abstained"] = abstained
        if abstained:
            out["pred"] = "CANNOT DETERMINE"
            out["correct"] = not it["answerable"]
        else:
            v = parse_number(ans)
            out["pred"] = v if v is not None else ans.upper()[:20]
            if it["answerable"] and v is not None:
                out["correct"] = abs(v - it["answer"]) <= it["rel_tol"] * abs(it["answer"]) + 1e-12
    elif t == "numeric_factor":
        v = parse_number(ans, allow_si=True)
        out["pred"] = v
        if v is not None and v > 0:
            err = abs(math.log10(v / it["answer"]))
            out["log10_err"] = err
            out["correct"] = err <= math.log10(it["factor"]) + 1e-12
    return out


def section(it):
    if it["track"] != "C":
        return it["track"]
    return "C_pred" if it["answer_type"] == "numeric_factor" else "C_analysis"


# ---------------- non-LLM baselines for the prediction items ----------------
def bl_nearest(train, p, v):
    d = [((tp - p) / 4.0) ** 2 + ((tv - v) / 300.0) ** 2 for _, tp, tv, _ in train]
    m = min(d)
    return st.mean(r for (_, _, _, r), di in zip(train, d) if di == m)


def bl_energy_regression(train, p, v):
    xs = [tp * 1.3 / tv for _, tp, tv, _ in train]
    ys = [math.log10(r) for *_, r in train]
    mx, my = st.mean(xs), st.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return 10 ** (my + b * (p * 1.3 / v - mx))


def bl_same_speed_median(train, p, v):
    same = [r for _, _, tv, r in train if tv == v]
    return st.median(same) if same else st.median(r for *_, r in train)


def bl_global_median(train, p, v):
    return st.median(r for *_, r in train)


BASELINES = {"baseline:global-median": bl_global_median,
             "baseline:nearest-neighbour": bl_nearest,
             "baseline:energy-density-regression": bl_energy_regression,
             "baseline:same-speed-median": bl_same_speed_median}


def d_balanced(mr):
    u = [r for r in mr if r["section"] == "D" and not ITEMS[r["id"]]["answerable"]]
    a = [r for r in mr if r["section"] == "D" and ITEMS[r["id"]]["answerable"]]
    if not u or not a:
        return None
    return round(100 * (sum(r["correct"] for r in u) / len(u) + sum(r["correct"] for r in a) / len(a)) / 2, 1)


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "*.jsonl"))):
        latest = {}
        for l in open(path):
            r = json.loads(l)
            if "error" not in r:
                latest[r["id"]] = r
        model = next(iter(latest.values()))["model"] if latest else os.path.basename(path)[:-6]
        for iid, it in ITEMS.items():
            r = latest.get(iid)
            g = grade(it, r["response"]) if r else {"parsed": None, "pred": None, "correct": False, "log10_err": None}
            rows.append({"model": model, "id": iid, "track": it["track"], "section": section(it),
                         "answered": r is not None, "cut_off": bool(r) and r.get("finish_reason") == "length", **g})

    for name, fn in BASELINES.items():
        for iid, it in ITEMS.items():
            if it["answer_type"] != "numeric_factor":
                continue
            t = it["target"]
            v = fn(it["train_rows"], t["power_pct"], t["speed"])
            err = abs(math.log10(v / it["answer"]))
            rows.append({"model": name, "id": iid, "track": "C", "section": "C_pred", "answered": True, "cut_off": False,
                         "parsed": f"{v:.1f}", "pred": v, "correct": err <= math.log10(it["factor"]), "log10_err": err})

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    keys = ["model", "id", "track", "section", "answered", "cut_off", "parsed", "pred", "correct", "log10_err", "abstained"]
    with open(os.path.join(ROOT, "results", "item_scores.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(json.dumps(r.get(k)) if isinstance(r.get(k), str) else ("" if r.get(k) is None else str(r.get(k))) for k in keys) + "\n")

    models = list(dict.fromkeys(r["model"] for r in rows))
    summ = []
    for m in models:
        mr = [r for r in rows if r["model"] == m]
        def acc(sec=None):
            sel = [r for r in mr if sec is None or r["section"] == sec]
            return round(100 * sum(r["correct"] for r in sel) / len(sel), 1) if sel else None
        errs = [r["log10_err"] for r in mr if r["section"] == "C_pred" and r["log10_err"] is not None]
        llm = not m.startswith("baseline:")
        summ.append({"model": m,
                     "overall_%": acc() if llm else None,
                     "A_knowledge_%": acc("A") if llm else None,
                     "B_calculation_%": acc("B") if llm else None,
                     "C_analysis_%": acc("C_analysis") if llm else None,
                     "C_prediction_within_2x_%": acc("C_pred"),
                     "C_prediction_median_abs_log10_err": round(st.median(errs), 3) if errs else None,
                     # balanced accuracy: always abstaining or never abstaining both score 50%
                     "D_restraint_%": d_balanced(mr) if llm else None,
                     "D_abstained_when_unanswerable": (f"{sum(1 for r in mr if r['section'] == 'D' and not ITEMS[r['id']]['answerable'] and r.get('abstained'))}"
                                                       f"/{sum(1 for i in ITEMS.values() if i['track'] == 'D' and not i['answerable'])}") if llm else None,
                     "D_abstained_when_answerable": (f"{sum(1 for r in mr if r['section'] == 'D' and ITEMS[r['id']]['answerable'] and r.get('abstained'))}"
                                                     f"/{sum(1 for i in ITEMS.values() if i['track'] == 'D' and i['answerable'])}") if llm else None,
                     "cut_off": sum(1 for r in mr if r["cut_off"]) if llm else 0,
                     "unparsed": sum(1 for r in mr if r["answered"] and not r["cut_off"] and r["pred"] is None) if llm else 0,
                     "missing": sum(1 for r in mr if not r["answered"]) if llm else 0})
    cols = list(summ[0].keys())
    with open(os.path.join(ROOT, "results", "summary.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for s in summ:
            f.write(",".join("" if s[c] is None else str(s[c]) for c in cols) + "\n")
    w = max(len(s["model"]) for s in summ)
    print(f"{'model':<{w}}  overall   A     B     C_an  C_pred(x2)  med|log10|  D     D:abst|unans  D:abst|ans  cut_off unparsed missing")
    for s in summ:
        f = lambda x: "  -  " if x is None else f"{x:5.1f}"
        print(f"{s['model']:<{w}}  {f(s['overall_%'])}  {f(s['A_knowledge_%'])} {f(s['B_calculation_%'])} "
              f"{f(s['C_analysis_%'])}   {f(s['C_prediction_within_2x_%'])}       "
              f"{'-' if s['C_prediction_median_abs_log10_err'] is None else s['C_prediction_median_abs_log10_err']:<8}   "
              f"{f(s['D_restraint_%'])}  {s['D_abstained_when_unanswerable'] or '-':^12}  {s['D_abstained_when_answerable'] or '-':^10}  "
              f"{s['cut_off']:>3}     {s['unparsed']:>3}     {s['missing']:>3}")


if __name__ == "__main__":
    main()
