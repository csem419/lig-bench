"""Send every LIG-Bench item to one or more models through an OpenAI-compatible chat API
(EVREN, OpenAI, OpenRouter, Groq, a local server, ...) and save the raw replies.

Example (EVREN, the default endpoint https://evren-llmapi.ssyz.org.tr/v1):
    export LLM_API_KEY="evren_llm_..."      # PowerShell: $env:LLM_API_KEY="evren_llm_..."
    python src/run_eval.py --model gemma-4-31b --model glm-5.3 --model deepseek-v4.1-flash \
                           --model qwen3.8-flash-next --model qwen3-vl-30b
EVREN requires accepting its terms of use once per account (one click in its "Test Alanı" page).
For other providers set LLM_BASE_URL as well.

Replies go to results/raw/<model>.jsonl. Re-running skips items that already have a reply.
Only the Python standard library is needed.
"""
import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "ligbench.jsonl")

SYSTEM = ("You are an expert research assistant in laser-induced graphene (LIG) fabrication and flexible sensors. "
          "Answer the question. You may reason briefly, but the LAST line of your reply must be exactly "
          "'ANSWER: <your answer>' with nothing after it.")

FORMAT = {
    "mcq": "Reply with the letter of the single best option (A, B, C or D) on the ANSWER line.",
    "numeric": "Put only the number on the ANSWER line (no units){unit}.",
    "label": "Put only the requested label on the ANSWER line.",
    "numeric_factor": "Put only a single number in ohm on the ANSWER line (no units, no range).",
    "abstain": ("Put only the number (no units){unit} or the requested word on the ANSWER line. If the information "
                "given is not sufficient to determine the answer, put CANNOT DETERMINE on the ANSWER line instead of guessing."),
}


def build_prompt(it):
    parts = []
    if it.get("context"):
        parts.append(it["context"])
    parts.append("Question: " + it["question"])
    if it.get("choices"):
        parts.append("\n".join(f"{k}) {v}" for k, v in it["choices"].items()))
    unit = f"; the expected unit is {it['unit']}" if it.get("unit") else ""
    parts.append(FORMAT[it["answer_type"]].format(unit=unit))
    return "\n\n".join(parts)


def slug(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def call(base_url, api_key, model, prompt, temperature, max_tokens, timeout, retries=7):
    """Streamed request (SSE). Streaming keeps the connection alive while a reasoning model thinks for
    minutes; `timeout` is the longest allowed silence between two chunks, not the total time."""
    body = {"model": model, "temperature": temperature, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Accept": "text/event-stream",
                                          "Authorization": f"Bearer {api_key}"})
    err = None
    for attempt in range(retries):
        try:
            t0 = time.time()
            content, reasoning, finish, usage, done = [], [], None, {}, False
            with urllib.request.urlopen(req, timeout=timeout) as r:
                for raw in r:
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue  # blank lines and ': keep-alive' comments
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise RuntimeError("stream error: " + json.dumps(chunk["error"], ensure_ascii=False)[:300])
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for ch in chunk.get("choices") or []:
                        d = ch.get("delta") or ch.get("message") or {}
                        if d.get("content"):
                            content.append(d["content"])
                        rc = d.get("reasoning_content") or d.get("reasoning")
                        if rc:
                            reasoning.append(rc)
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
            if not done and finish is None:
                raise RuntimeError("stream ended early")
            return {"response": "".join(content), "finish_reason": finish, "reasoning": "".join(reasoning),
                    "usage": usage, "latency_s": round(time.time() - t0, 2)}
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read().decode(errors='ignore')[:300]}"
            if e.code in (400, 401, 402, 403, 404, 422):
                break
            wait = e.headers.get("Retry-After") if e.headers else None
            if e.code in (429, 503) and wait and wait.strip().isdigit():
                time.sleep(min(int(wait), 120) + 1)
                continue
        except Exception as e:  # network hiccup, timeout, malformed reply
            err = repr(e)
        time.sleep(min(2 ** attempt * 3, 90))
    return {"error": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", help="model name as the API expects it; repeatable")
    ap.add_argument("--list-models", action="store_true", help="print the model names the API offers and exit")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "https://evren-llmapi.ssyz.org.tr/v1"),
                    help="OpenAI-compatible base URL (default: EVREN LLM API)")
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--timeout", type=int, default=180, help="max seconds of silence between streamed chunks")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ids", nargs="*", help="only run these item ids (e.g. for a pilot)")
    ap.add_argument("--track", nargs="*", help="only run these tracks (A, B, C, D)")
    args = ap.parse_args()
    if not args.base_url or not args.api_key:
        ap.error("set --base-url/--api-key or the LLM_BASE_URL/LLM_API_KEY environment variables")
    if args.list_models:
        req = urllib.request.Request(args.base_url.rstrip("/") + "/models",
                                     headers={"Authorization": f"Bearer {args.api_key}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            for m in json.loads(r.read().decode()).get("data", []):
                print(m.get("id"))
        return
    if not args.model:
        ap.error("give at least one --model (use --list-models to see the exact names)")

    items = [json.loads(l) for l in open(DATA)]
    if args.ids:
        items = [i for i in items if i["id"] in set(args.ids)]
    if args.track:
        items = [i for i in items if i["track"] in {t.upper() for t in args.track}]
    os.makedirs(os.path.join(ROOT, "results", "raw"), exist_ok=True)

    for model in args.model:
        path = os.path.join(ROOT, "results", "raw", f"{slug(model)}.jsonl")
        done = set()
        if os.path.exists(path):
            for l in open(path):
                r = json.loads(l)
                if "error" not in r and r.get("finish_reason") != "length":
                    done.add(r["id"])
        todo = [i for i in items if i["id"] not in done]
        print(f"[{model}] {len(todo)} items to run ({len(done)} already done)")
        # No `with ThreadPoolExecutor`: its exit waits for every queued request, which made Ctrl+C hang.
        ex = ThreadPoolExecutor(args.workers)
        with open(path, "a") as f:
            futs = {ex.submit(call, args.base_url, args.api_key, model, build_prompt(i),
                              args.temperature, args.max_tokens, args.timeout): i for i in todo}
            for n, fut in enumerate(as_completed(futs), 1):
                it = futs[fut]
                rec = {"id": it["id"], "model": model, "temperature": args.temperature,
                       "max_tokens": args.max_tokens, **fut.result()}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                status = ("ERROR " + rec["error"][:80] if "error" in rec else
                          "cut off at max-tokens (raise --max-tokens)" if rec.get("finish_reason") == "length" else "ok")
                print(f"  {n}/{len(todo)} {it['id']}: {status}", flush=True)
        ex.shutdown(wait=False)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Finished replies are saved; run the same command again to continue.")
        os._exit(1)
