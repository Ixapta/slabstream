"""Bundle native/ and comfyui_nodes/ into wheels. The project table is in pyproject.toml.

Importing this file needs only the standard library.
"""

import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
PACKAGE = "slabstream"
NATIVE_SUFFIXES = {".h", ".hpp", ".cu", ".cpp"}


def _collect(root: Path, suffixes: set[str]) -> tuple[Path, ...]:
    found = [path for path in root.rglob("*") if path.suffix in suffixes and path.is_file()]
    return tuple(sorted(found, key=lambda path: path.relative_to(root).as_posix()))


def collect_native_files(repo_root: Path = REPO_ROOT) -> tuple[Path, ...]:
    """Return the native sources and headers, sorted by relative path."""
    return _collect(Path(repo_root) / "native", NATIVE_SUFFIXES)


def collect_comfyui_files(repo_root: Path = REPO_ROOT) -> tuple[Path, ...]:
    """Return the ComfyUI node modules, sorted by relative path."""
    return _collect(Path(repo_root) / "comfyui_nodes", {".py"})


def _bundle_plan(repo_root: Path, build_lib: Path) -> list[tuple[Path, Path]]:
    """Return the source and destination of every bundled file."""
    repo_root, package = Path(repo_root), Path(build_lib) / PACKAGE
    return [
        (source, package / bundled / source.relative_to(repo_root / folder))
        for folder, bundled, sources in (
            ("native", "_native", collect_native_files(repo_root)),
            ("comfyui_nodes", "_comfyui_nodes", collect_comfyui_files(repo_root)),
        ) for source in sources
    ]


def copy_bundled_assets(repo_root: Path, build_lib: Path) -> list[str]:
    """Copy the bundled files below build_lib and return their sorted destinations."""
    plan = _bundle_plan(repo_root, build_lib)
    for source, target in plan:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return sorted(str(target) for _, target in plan)


def make_build_py_class(base_cmd: type) -> type:
    """Extend a build_py command so that it also builds the bundled files."""

    class BuildPyWithAssets(base_cmd):
        def run(self):
            # First, as the run() of distutils can byte-compile all that get_outputs() lists.
            copy_bundled_assets(REPO_ROOT, Path(self.build_lib))
            super().run()

        def get_outputs(self, include_bytecode: int = 1) -> list[str]:
            plan = _bundle_plan(REPO_ROOT, Path(self.build_lib))
            return [*super().get_outputs(include_bytecode),
                    *sorted(str(target) for _, target in plan)]

        def get_source_files(self) -> list[str]:
            """Put the native sources in the sdist, so a wheel built from it has them."""
            return [*super().get_source_files(),
                    *(str(path.relative_to(REPO_ROOT)) for path in collect_native_files())]

    return BuildPyWithAssets


def build_setup_kwargs(*, base_build_py: type | None = None) -> dict[str, object]:
    """Return the setup() arguments. Without a base command, use the one of setuptools."""
    if base_build_py is None:
        from setuptools.command.build_py import build_py as base_build_py
    return {
        "packages": [PACKAGE, "comfyui_nodes"],
        "package_dir": {PACKAGE: f"src/{PACKAGE}", "comfyui_nodes": "comfyui_nodes"},
        "cmdclass": {"build_py": make_build_py_class(base_build_py)},
    }


def build_distribution_kwargs(*, base_build_py: type | None = None) -> dict[str, object]:
    """Return the setup() arguments of a distribution, whose nodes are below the package.

    A top-level comfyui_nodes would collide with that of any other distribution.
    """
    nodes = f"{PACKAGE}.comfyui_nodes"
    return build_setup_kwargs(base_build_py=base_build_py) | {
        "packages": [PACKAGE, nodes],
        "package_dir": {PACKAGE: f"src/{PACKAGE}", nodes: "comfyui_nodes"},
    }


if __name__ == "__main__":
    from setuptools import setup

    setup(**build_distribution_kwargs())
