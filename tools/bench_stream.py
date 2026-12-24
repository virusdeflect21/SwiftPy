"""Linux: measure the dataset pipeline, without model memory or upstream network I/O."""
import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swiftpy.data import StreamConfig, stream_batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, required=True)
    args = parser.parse_args()
    if args.rows <= 0:
        parser.error("rows must be positive")
    # Construct a new string per row; do not cache or prebuild the source.
    rows = ({"text": f"{i:016x}" + "a" * 239} for i in range(args.rows))
    config = StreamConfig(seq_len=128, batch_size=8, shuffle_buffer=32)
    t = perf_counter()
    n = sum(b.mask.count(1) for b in stream_batches(rows, config))
    assert n == args.rows * 256
    print(json.dumps({"rows":args.rows, "scored_bytes":n,
                      "max_rss_KiB_linux":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      "elapsed_seconds":perf_counter() - t}))


if __name__ == "__main__":
    main()
