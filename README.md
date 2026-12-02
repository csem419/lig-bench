# LIG-Bench

**Can an LLM act as a lab assistant for laser-induced graphene (LIG) fabrication?**

LIG-Bench is a 76-item benchmark that tests large language models on the work a researcher actually does when making LIG sensors with a CO2 laser:
- knowing the process,
- doing the process calculations,
- reasoning over real, noisy measurements from the lab bench,
- recognising when those measurements cannot answer a question.

Course project for CMPE/EEEN 566 (Artificial Intelligence), Istanbul Bilgi University · Cem Saçu · December 2026.

- **Website** (leaderboard, charts, every item with its source and the models' answers, in-browser scorer): https://csem419.github.io/lig-bench/
- **Report:** [`LIG-Bench_Report.pdf`](LIG-Bench_Report.pdf)

## Results (1–2 December 2026, models served by EVREN)

| Model | Overall (76) | A Knowledge (18) | B Calculation (19) | C Analysis (16) | C Prediction within 2× (10) | Typical prediction error | D Restraint, balanced (13) | No answer within budget |
|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | **94.7** | **100.0** | 100.0 | 100.0 | 60.0 | ×1.58 | **100.0** | 0 |
| Qwen3.8-Flash-Next | 93.4 | 94.4 | 100.0 | 100.0 | 60.0 | **×1.34** | **100.0** | 1 |
| Gemma-4-31B | 92.1 | 94.4 | 100.0 | 100.0 | 60.0 | ×1.53 | 93.8 | 0 |
| Qwen3-VL-30B | 90.8 | 94.4 | 100.0 | 93.8 | 60.0 | ×1.44 | 93.8 | 2 |
| GLM-5.3 | 85.5 | 88.9 | 100.0 | 100.0 | 20.0 | ×2.99 | 93.8 | 4 |
| *Baseline: median of other samples* | | | | | 60.0 | ×1.85 | | |
| *Baseline: energy-density fit* | | | | | 50.0 | ×2.25 | | |
| *Baseline: same-speed median* | | | | | 40.0 | ×2.31 | | |
| *Baseline: nearest neighbour* | | | | | 30.0 | ×2.26 | | |

**What the results show:**
- **Calculations and table reading are solved.** Every model got all 19 calculations right, and four of five got all 16 analysis items.
- **Prediction did not beat the simplest baseline.** No model placed more held-out samples within 2× than "the median of the other samples".
- **Long reasoning did not help on prediction.** On those items the models wrote 7–87× more tokens than elsewhere. GLM-5.3 gave no answer on 4 of 10, even with 32,768 tokens.

## Why this benchmark

Existing science benchmarks for LLMs (MaScQA, MatSciBench, MSQA) test textbook-style materials knowledge. Little is known about whether a model can help with a specific, hands-on fabrication process, where the real answers live in a lab notebook. Tracks C and D use previously unpublished measurements from our own LIG samples, so no model can have seen the answers during training.

## Design

| Track | What it tests | Items | Ground truth | Scoring |
|---|---|---|---|---|
| **A: Domain knowledge** | LIG mechanisms, Raman interpretation, effect of laser parameters, lasers and precursors | 18 MCQ | A verbatim quote from one of five peer-reviewed papers, stored with each item | exact letter |
| **B: Process calculations** | Energy density, fluence, spot/line overlap, sheet resistance (2-probe, TLM, 4-point), gauge factor, cantilever strain | 19 numeric | Computed in `src/build_dataset.py` | within ±2 % |
| **C: Real lab data, analysis** | Aggregation, selection under constraints, Spearman correlation, reproducibility, data-quality checks, literature-vs-data conflicts | 16 (numeric / label / MCQ) | Computed from our measurement tables | exact or within tolerance |
| **C: Real lab data, prediction** | Predict the resistance of a held-out sample from the remaining data | 10 numeric | Measured value | within a factor of 2 |
| **D: Knowing what the data cannot tell** | 8 questions the data cannot answer (missing geometry, optics, untested range…), 5 look-alikes that it can | 13 | `CANNOT DETERMINE` or the computed value | balanced accuracy (always or never abstaining = 50 %) |

### The lab data (Tracks C and D)
LIG strips were written on polyimide tape on paper with a 130 W glass-tube CO2 laser cutter (SEC ATİK 1410).
- **Batch 1:** 16 samples on a power × speed grid (8–12 % power, 100–400 mm/s).
- **Batch 3:** 10 samples in a fine power sweep (9.0–10.0 % in 0.1 % steps) at 200 mm/s.
- **Measurements:** two-wire resistance readings with a Keysight 34450A. Cantilever bending tests (5 × 1 mm steps, 3 runs per sample) give sensitivity (%/mm) and linearity (R²).

The raw table is `data/lig_measurements.csv`. The two tables exactly as the models see them are in `data/context_tables.md`.

The data are deliberately left noisy. Repeat readings of one sample agree within ~2 %, but the same nominal setting made in different batches can differ by about 2× (Batch 1 S7 vs Batch 3 S5).

### Baselines
Track A has a 25 % chance baseline. For the prediction items, four non-LLM baselines run on exactly the same context rows:
- global median
- nearest neighbour in (power, speed)
- log-linear regression on line energy density P/v
- same-speed median

## Running it

Any OpenAI-compatible chat endpoint works (EVREN, OpenAI, OpenRouter, Groq, a local vLLM/Ollama server). Only the Python standard library is needed to run and score models; `pandas` and `numpy` are needed only to rebuild the dataset.

The models in this study were served by **EVREN**, Türkiye's national AI platform. EVREN offers open-weight models through an OpenAI-compatible gateway at `https://evren-llmapi.ssyz.org.tr/v1`, and that address is the script's default. EVREN asks each account to accept its terms of use once before the first call.

```bash
export LLM_API_KEY="evren_llm_..."          # PowerShell: $env:LLM_API_KEY="evren_llm_..."
# other providers: also export LLM_BASE_URL="https://<api-address>/v1"

python src/run_eval.py --list-models        # exact model names the key can use

# pilot: 4 items on one model
python src/run_eval.py --model gemma-4-31b --ids A01 B01 C01 C17

# full run (add --track D to run one track only; --workers 1 when the API is busy)
python src/run_eval.py --model gemma-4-31b --model glm-5.3 --model deepseek-v4.1-flash \
                       --model qwen3.8-flash-next --model qwen3-vl-30b

# replies cut off at 16,384 tokens: one more try with a bigger budget
python src/run_eval.py --model <...> --max-tokens 32768

python src/score.py          # -> results/summary.csv, results/item_scores.csv
python src/analyze.py        # -> results/analysis.json (token use, per-item difficulty)
```

| Model (EVREN name) | Family | Parameters | Notes |
|---|---|---|---|
| `gemma-4-31b` | Google Gemma | 31.3B dense | text + image |
| `glm-5.3` | Z.ai GLM | 753B MoE (~40B active), FP8 | EVREN's flagship |
| `deepseek-v4.1-flash` | DeepSeek | ~763B MoE (~16B active) | reasoning model |
| `qwen3.8-flash-next` | Qwen | 180B MoE (~6B active) | reasoning model |
| `qwen3-vl-30b` | Qwen | 31.1B MoE (~3B active) | vision-language model, used here on text only |

**Settings:**
- temperature 0
- every model gets the same system prompt
- `max_tokens` 16,384, covering both thinking and the final answer. Replies cut off at this limit were asked once more at 32,768; if cut off again they count as wrong
- requests are streamed, so long reasoning does not time out

**Scoring:**
- The scorer reads the last `ANSWER:` line. A bare one-line reply is also accepted, and a reply with no readable answer is wrong.
- The parser handles markdown, `<think>` blocks, thousands separators, decimal commas, ×10^n and kΩ/MΩ suffixes.
- `site/scorer.js` is a line-for-line JavaScript port used by the website. It gives identical results on all 380 model answers.

## Files

```
data/ligbench.jsonl          the benchmark (one item per line)
data/lig_measurements.csv    raw lab measurements
data/context_tables.md       the tables shown to the models in Tracks C and D
src/build_dataset.py         builds every item and computes every ground truth
src/verify_quotes.py         checks each Track A quote against the source papers' text
src/run_eval.py              queries models (OpenAI-compatible API, streaming, resumable)
src/score.py                 parses, scores, and computes baselines
src/analyze.py               token use and per-item difficulty for the report and site
src/site_data.py, build_site.py   build the website from the results
site/                        the website source (template, scorer.js, site-data.json)
docs/                        the built website served by GitHub Pages
results/raw/*.jsonl          every raw model reply, including reasoning text and token usage
results/summary.csv          leaderboard
results/item_scores.csv      one row per model and item
```

## Item format

```json
{"id": "B03", "track": "B", "subtype": "overlap", "answer_type": "numeric",
 "question": "...", "answer": 80.0, "unit": "%", "rel_tol": 0.02, "source": "computed"}
```

- **Track A** items also carry `choices`, `source` and `evidence`, where `evidence` is the supporting quote.
- **Tracks C and D** carry `context`.
- **Prediction items** also carry `target` and `train_rows`.
- **Track D** items carry `answerable`, plus a `rationale` for why an item can or cannot be answered.

## Limitations

- **One machine, one tape type.** Track C measures in-context reasoning on this dataset, not general LIG truths.
- **Optics not recorded.** Spot size, line spacing and focus were not recorded, so line energy density P/v is only a proxy.
- **Two-wire readings.** Every resistance includes contact resistance.
- **Five papers for Track A.** Answers follow the cited paper, even where it is debatable. A15 tests exactly this: a paper labels a 450 nm laser "UV", and the item's documented answer is "visible (blue)".
- **Ceiling effects.** Tracks B, C-analysis and D are near 100 % for every model, so the spread between models comes from 13 items.
- **One run per model.** Each model was run once at temperature 0, so there are no confidence intervals.

## Sources (Track A)

- Ikram et al., *Microchimica Acta* 192:554 (2025)
- Wanjari et al., *Environ. Sci. Pollut. Res.* 30:42643–42657 (2023)
- Tao et al., *Nature Communications* 8:14579 (2017)
- Settu et al., *Polymers* 13:2795 (2021)
- Wang et al., *IEEE Sensors Journal* 26(22):33903 (2026)
