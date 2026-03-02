import os
import argparse
from datasets import load_dataset
import pyarrow as pa
import pyarrow.parquet as pq

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_id", default="openslr/librispeech_lm")
    parser.add_argument("--split", default="train")
    parser.add_argument("--out_dir", default="data/raw/librispeech_lm_parquet")
    parser.add_argument("--max_rows", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=50000)
    args = parser.parse_args()

    ensure_dir(args.out_dir)

    print(f"Loading dataset: {args.dataset_id} split={args.split}")
    ds = load_dataset(args.dataset_id, split=args.split)

    print("Columns:", ds.column_names)

    total = len(ds) if args.max_rows == 0 else min(len(ds), args.max_rows)
    print(f"Total rows to export: {total}")

    start = 0
    part = 0
    while start < total:
        end = min(start + args.batch_size, total)
        chunk = ds.select(range(start, end))

        table = pa.Table.from_pydict({"text": chunk["text"]})

        out_file = os.path.join(args.out_dir, f"part-{part:05d}.parquet")
        pq.write_table(table, out_file, compression="snappy")

        print(f"Wrote {out_file} rows={end-start}")
        start = end
        part += 1

    print("Done. Parquet data saved at:", args.out_dir)

if __name__ == "__main__":
    main()