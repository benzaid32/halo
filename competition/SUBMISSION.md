# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category: `tokenization`
- Reference row: `qwen3-4b-tokenization-cpu16`
- Best-use tracks: `modal`
- Team lead: @benzaid32
- Branch of the public fork that holds the final code: `work`

## What changed and why

Halo's raw-text preparation called the tokenizer once per document and then made a second dataset pass to drop rows the tokenizer rejected. I changed `halo/data/pipeline/text_rows.py` and `halo/data/preprocessed/tokenization.py` so the raw-text map tokenizes documents in batches and drops rejected documents in that same map. This removes one full Arrow pass and most per-document Python calls. The output is unchanged: every `input_ids` row, `attention_mask` and row order is identical. Chat and VLM paths still use the per-row map and filter.

## Result

Whole pinned FineWeb-Edu sample, Qwen3-4B tokenizer, 16 pinned CPUs, 3 interleaved repeats after one discarded warm-up per side:

- Baseline: **3,211,585.3 text-tokens/s**
- With this change: **4,983,390.1 text-tokens/s**
- Speedup: **1.552× (+55.2%)**
- Checks: `inputs ok`, `batch_digests ok` on every repeat

Measured point: `whole sample` — 3,211,585.3 → 4,983,390.1 text-tokens/s.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

The row is CPU-only: 16 pinned CPUs, 1 declared GPU (idle), recorded hardware H100. A cold run of the command took 2.5 minutes in the official image.

## What it builds on

Nothing beyond the Halo base commit and the libraries and data named in the writeup: Hugging Face `datasets`, `tokenizers` and `transformers`, the Qwen3-4B-Instruct-2507 tokenizer, and FineWeb-Edu `sample-10BT`.

## Limits

Only raw-text tokenization. Chat and VLM paths keep the per-row map and filter. The gain comes from fewer Python calls and one less full Arrow pass, so it shrinks on small corpora or when tokenization is already I/O-bound. `attention_mask` is still written; output schema and row order are unchanged. No GPU work is measured.

## Acknowledgment

- Rules read and accepted by: @benzaid32, 2026-12-01
