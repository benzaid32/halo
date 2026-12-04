# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category: `tokenization`
- Reference row: `gpt-oss-20b-tokenization-cpu16`
- Best-use tracks: `modal`
- Team lead: @benzaid32
- Branch of the public fork that holds the final code: `opt-gpt-oss`
- Writeup: <https://huggingface.co/spaces/benzaid/halo-tokenization>
- Live demo: <https://boite412--halo-tokenize-demo.us-east.modal.run>

## What changed and why

Halo's raw-text preparation called the HF tokenizer once per document and then made a second dataset pass to drop rows the tokenizer rejected. The new fast path in `halo/data/preprocessed/tokenization.py` keeps the same kept-row filter, trailing EOS and row order, but writes the selected text rows to a temp parquet directly from Arrow and writes the tokenizer JSON, then runs `halo/data/preprocessed/native_encode.py` in a fresh subprocess. The child loads the GPT-OSS-20B tokenizer with `gigatoken`, calls `encode_files(..., parallel=True)`, inserts the EOS with a vectorized mask, and writes the packed `input_ids` (int32) and `attention_mask` (int8) columns as an Arrow IPC file. The parent reads that table back as a `Dataset`.

The fresh process matters: the benchmark's preparation process cannot use its inherited Rayon pool, so the native encoder serializes there; a fresh interpreter gets the full 16-CPU pool. The Arrow file also avoids copying the tokenized rows through a multiprocessing pipe. The output is unchanged: every `input_ids` row, `attention_mask` and row order is identical. Chat and VLM paths still use the per-row map and filter; if the optional native path is unavailable, the code falls back to the reference map.

## Result

Whole pinned FineWeb-Edu sample, GPT-OSS-20B tokenizer, 16 pinned CPUs, 3 interleaved repeats after one discarded warm-up per side:

- Baseline: **3,732,270.6 text-tokens/s**
- With this change: **11,366,887.2 text-tokens/s**
- Speedup: **3.046x (+204.6%)**
- Checks: `inputs ok`, `batch_digests ok` on every repeat

Measured point: `whole sample` - 3,732,270.6 -> 11,366,887.2 text-tokens/s. The tokenize stage falls from 27.0s to 8.9s (median of the three repeats). The measured head commit is `d0a50869`; the final code is on branch `opt-gpt-oss`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16
```

The full base-vs-head comparison:

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-tokenization-cpu16 \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f --repeats 3
python scripts/benchmarks/reference/compare.py report <root>/results/gpt-oss-20b-tokenization-cpu16
```

The row is CPU-only: 16 pinned CPUs, 1 declared GPU (idle), recorded hardware H100. A cold run of the command took 2.5 minutes in the official image.

## What it builds on

Nothing beyond the Halo base commit and the libraries and data named in the writeup: Hugging Face `datasets`, `tokenizers` and `transformers`, the GPT-OSS-20B tokenizer, FineWeb-Edu `sample-10BT`, the `gigatoken` native Rust batch encoder, and `awkward`, `pyarrow` and `numpy` for the Arrow assembly. Modal ran the official image and hosts the live demo.

## Limits

Only the raw-text packed path (`pack_sequences` and `append_eos`). Chat and VLM paths keep the per-row map and filter. The fast path uses the optional `gigatoken`, `awkward`, `pyarrow` and `numpy` packages and a writable temp directory; if any is missing or the tokenizer has no fast backend, it falls back to the reference map. The gain comes from the native Rust batch encoder and fewer Python calls, so it shrinks on small corpora or when tokenization is already I/O-bound. `attention_mask` is still written; output schema and row order are unchanged. No GPU work is measured.

## Acknowledgment

- Rules read and accepted by: @benzaid32, 2026-12-01
