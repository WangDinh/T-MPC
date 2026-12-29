"""Download AcmeTrace per-GPU power (HuggingFace Qinghao/AcmeTrace, ~6.7 GB of CSV) into the AcmeTrace project folder
(ACME_DIR/data/utilization/, same layout as the HuggingFace repo) and sum it per node into node_gpu_W.parquet /
node_gpu_n.parquet, which tmpc/data/acme.py reads. Also downloads the 5-min IPMI server power used for the non-GPU fit.
Usage: python scripts/prepare_acme.py [--clusters seren kalos] [--keep-csv]
"""
import argparse
import urllib.request

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc

from tmpc.data.acme import UTIL_DIR

HF = "https://huggingface.co/datasets/Qinghao/AcmeTrace/resolve/main/data/utilization/"
IPMI_FILES = ("GPU_AB_Power.csv", "GPU_C_Power.csv", "CPU_D_Power.csv")


def download(rel):
    path = UTIL_DIR / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", rel)
        urllib.request.urlretrieve(HF + rel, path)
    return path


def aggregate(csv_path, out_dir):
    """Per-GPU columns '<ip>-<gpu>' -> per-node sum (W) and count of reporting GPUs, timestamps in Shanghai time."""
    gcols = open(csv_path).readline().strip().split(",")[1:]
    node_of = [c.rsplit("-", 1)[0] for c in gcols]
    nodes = sorted(set(node_of))
    col_node = np.array([nodes.index(n) for n in node_of])
    conv = pc.ConvertOptions(column_types={c: pa.float32() for c in gcols} | {"Time": pa.string()})
    reader = pc.open_csv(csv_path, read_options=pc.ReadOptions(block_size=1 << 26), convert_options=conv)
    times, sums, counts = [], [], []
    for batch in reader:
        a = np.column_stack([batch.column(c).to_numpy(zero_copy_only=False) for c in gcols])
        ok = ~np.isnan(a)
        sums.append(np.column_stack([np.nansum(a[:, col_node == j], 1) for j in range(len(nodes))]))
        counts.append(np.column_stack([ok[:, col_node == j].sum(1) for j in range(len(nodes))]).astype(np.int16))
        times += batch.column("Time").to_pylist()
    t = pd.to_datetime(pd.Series(times), utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).to_numpy()
    w = pd.DataFrame(np.vstack(sums), columns=nodes, index=t)
    n = pd.DataFrame(np.vstack(counts), columns=nodes, index=t)
    keep = ~w.index.duplicated()
    w[keep].sort_index().to_parquet(out_dir / "node_gpu_W.parquet")
    n[keep].sort_index().to_parquet(out_dir / "node_gpu_n.parquet")
    print(out_dir.name, "nodes", len(nodes), "rows", keep.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clusters", nargs="+", default=["seren", "kalos"])
    parser.add_argument("--keep-csv", action="store_true", help="keep the per-GPU CSVs after aggregating")
    args = parser.parse_args()
    for f in IPMI_FILES:
        download(f"ipmi/{f}")
    for cluster in args.clusters:
        csv = download(f"{cluster}/POWER_USAGE.csv")
        aggregate(csv, csv.parent)
        if not args.keep_csv:
            csv.unlink()
