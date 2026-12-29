"""Run the package release gate and emit its canonical JSON verdict."""

import argparse
from pathlib import Path

from slabstream import BenchmarkMode, RegressionVerdict, verify_package_regression


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=BenchmarkMode, choices=list(BenchmarkMode),
                        default=BenchmarkMode.OFFLINE_DETERMINISTIC)
    parser.add_argument("--work-dir", type=Path, default=Path("slabstream_work"))
    args = parser.parse_args(argv)
    report = verify_package_regression(args.work_dir, mode=args.mode)
    print(report.canonical_json())
    return 0 if report.verdict is RegressionVerdict.PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
