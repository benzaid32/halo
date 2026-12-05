# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category: `tokenization`
- Reference row: `muse-glimmer-30b-tokenization-cpu16` (custom; no reference row in `rows.yaml`; Meta's models are measured with a command of your own)
- Best-use tracks: `modal`
- Team lead: @benzaid32
- Branch of the public fork that holds the final code: `opt-meta`
- Writeup: <https://huggingface.co/spaces/benzaid/halo-tokenization>
- Live demo: <https://boite412--halo-tokenize-demo.us-east.modal.run>

## What changed and why

Halo's raw-text preparation called the HF tokenizer once per document and then made a second dataset pass to drop rows the tokenizer rejected. The new fast path in `halo/data/preprocessed/tokenization.py` keeps the same kept-row filter, trailing EOS and row order, but writes the selected text rows to a temp parquet directly from Arrow and writes the tokenizer JSON, then runs `halo/data/preprocessed/native_encode.py` in a fresh subprocess. The child loads the Muse Glimmer 30B tokenizer with `gigatoken`, calls `encode_files(..., parallel=True)`, inserts the EOS with a vectorized mask, and writes the packed `input_ids` (int32) and `attention_mask` (int8) columns as an Arrow IPC file. The parent reads that table back as a `Dataset`.

The fresh process matters: the benchmark's preparation process cannot use its inherited Rayon pool, so the native encoder serializes there; a fresh interpreter gets the full 16-CPU pool. The Arrow file also avoids copying the tokenized rows through a multiprocessing pipe. The output is unchanged: every `input_ids` row and row order is identical. The Muse Glimmer tokenizer is public (Apache-2.0) and loads through transformers 5.24.1. Halo's compatibility matrix does not list the Muse family; the rules measure such a model with a command of your own, and the measured change is the model-agnostic tokenization fast path. Chat and VLM paths still use the per-row map and filter; if the optional native path is unavailable, the code falls back to the reference map.

## Result

Whole pinned FineWeb-Edu sample, Muse Glimmer 30B tokenizer, 16 pinned CPUs, 3 interleaved repeats after one discarded warm-up per side:

- Baseline: **5,240,625.4 text-tokens/s**
- With this change: **12,903,879.6 text-tokens/s**
- Speedup: **2.462x (+146.2%)**
- Checks: `inputs ok`, `batch_digests ok` on every repeat

Measured point: `whole sample` - 5,240,625.4 -> 12,903,879.6 text-tokens/s. The tokenize stage falls from 19.3s to 7.8s (median of the three repeats). The measured head commit is `d0a50869`; the final code is on branch `opt-meta`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare_muse.py --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f --head d0a508691c77699b0a172a77af5d0a9777a88f53 --row muse-glimmer-30b-tokenization-cpu16 --repeats 3
```

The driver exports both commits, downloads the pinned FineWeb-Edu sample and the Muse tokenizer at revision `1297fd7dfeac4598948a5d15886968435c81c2b7`, runs one discarded warm-up per side, then three interleaved repeats per side, and checks the output digest. The row is CPU-only: 16 pinned CPUs, 1 declared GPU (idle), recorded hardware H100. A cold run took 468.5 seconds in the official image.

## What it builds on

Nothing beyond the Halo base commit and the libraries and data named in the writeup: Hugging Face `datasets`, `tokenizers` and `transformers`, the public Muse Glimmer tokenizer (Apache-2.0), FineWeb-Edu `sample-10BT`, the `gigatoken` native Rust batch encoder, and `awkward`, `pyarrow` and `numpy` for the Arrow assembly. Modal ran the official image and hosts the live demo.

## Limits

Only the raw-text packed path (`pack_sequences` and `append_eos`). Chat and VLM paths keep the per-row map and filter. The fast path uses the optional `gigatoken`, `awkward`, `pyarrow` and `numpy` packages and a writable temp directory; if any is missing or the tokenizer has no fast backend, it falls back to the reference map. The custom row measures the tokenization stage only; it does not measure a training step. The tokenization change is model-agnostic and does not depend on Muse training; the custom row is the command the rules require for a model with no reference row. `attention_mask` is still written; output schema and row order are unchanged. No GPU work is measured.

## Acknowledgment

- Rules read and accepted by: @benzaid32, 2026-12-01
