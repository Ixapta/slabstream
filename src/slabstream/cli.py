"""Command line entry points; every subcommand writes canonical JSON to stdout."""

import argparse
from collections.abc import Sequence
from dataclasses import asdict

from .dit_catalog import (
    build_assumed_parameters, build_gpu_catalog, build_model_catalog, summarize_footprint,
)
from .oss_release_gate import canonical_json

Result = tuple[object, int]


def _inspect_catalog(options: argparse.Namespace) -> Result:
    return {
        "assumed_parameters": asdict(build_assumed_parameters()),
        "gpus": [asdict(gpu) for gpu in build_gpu_catalog()],
        "models": [
            {**asdict(model), "footprint": asdict(summarize_footprint(model))}
            for model in build_model_catalog()
        ],
    }, 0


HANDLERS = {
    "inspect-catalog": _inspect_catalog,
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="slabstream")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect-catalog")
    return parser


def main(argv: Sequence[str]) -> int:
    """Run one subcommand and return its exit status."""
    options = _parser().parse_args(argv)
    result, status = HANDLERS[options.command](options)
    print(canonical_json(result))
    return status
