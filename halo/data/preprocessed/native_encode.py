"""Encode a parquet text column in a fresh process and write the packed token columns as Arrow.

Run by ``tokenization._tokenize_text_fast``: a fresh interpreter has its own gigatoken Rayon pool, which
the benchmark's forked preparation process cannot use, and the Arrow file keeps the 100M-token result off
the multiprocessing pickle pipe.
"""

from __future__ import annotations

import sys

import awkward as ak
import gigatoken
import numpy as np
import pyarrow as pa


def main() -> None:
    tokenizer_path, texts_path, out_path, eos_id = sys.argv[1:5]
    eos = int(eos_id)
    native = gigatoken.Tokenizer.from_json(tokenizer_path)
    encoded = native.encode_files(texts_path, parallel=True)
    lengths = ak.to_numpy(ak.num(encoded, axis=1)).astype(np.int64)
    flat = ak.to_numpy(ak.flatten(encoded)).astype(np.uint32)
    # Every kept document gets its trailing EOS, so no row can come out empty: reserve one slot per row.
    new_lengths = lengths + 1
    offsets = np.zeros(len(new_lengths) + 1, dtype=np.int64)
    np.cumsum(new_lengths, out=offsets[1:])
    total = int(offsets[-1])
    if total >= 2**31:
        raise SystemExit(f"packed token stream too large for int32 offsets: {total}")
    is_eos = np.zeros(total, dtype=bool)
    is_eos[offsets[1:] - 1] = True
    expanded = np.empty(total, dtype=np.uint32)
    expanded[is_eos] = eos
    expanded[~is_eos] = flat
    list_offsets = pa.array(offsets.astype(np.int32), type=pa.int32())
    input_ids = pa.ListArray.from_arrays(list_offsets, pa.array(expanded.astype(np.int32), type=pa.int32()))
    attention_mask = pa.ListArray.from_arrays(list_offsets, pa.array(np.ones(total, dtype=np.int8), type=pa.int8()))
    table = pa.table({"input_ids": input_ids, "attention_mask": attention_mask})
    with pa.OSFile(out_path, "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)


if __name__ == "__main__":
    main()
