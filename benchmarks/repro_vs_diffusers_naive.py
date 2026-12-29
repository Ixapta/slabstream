"""Run a synthetic staging comparison and emit the archived L4 reference."""

import argparse
from dataclasses import asdict

from slabstream.oss_release_gate import (
    BenchmarkMode, MetricEvidence, _live_comparison, _offline_comparison, canonical_json,
    l4_reference_metrics,
)


def run_repro_benchmark(
    mode: BenchmarkMode = BenchmarkMode.OFFLINE_DETERMINISTIC, *, seed: int = 2026,
) -> dict[str, object]:
    mode = BenchmarkMode(mode)
    if mode is BenchmarkMode.OFFLINE_DETERMINISTIC:
        executed = {"evidence": MetricEvidence.EXECUTED_OFFLINE_CPU, "steps": 3,
                    **_offline_comparison(seed)}
    else:
        executed = _live_comparison(mode, seed)
    return {"mode": mode, "seed": seed, "executed": executed,
            "l4_reference": asdict(l4_reference_metrics())}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=BenchmarkMode, choices=list(BenchmarkMode),
                        default=BenchmarkMode.OFFLINE_DETERMINISTIC)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    print(canonical_json(run_repro_benchmark(args.mode, seed=args.seed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
