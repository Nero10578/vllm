#!/usr/bin/env python3
"""Keep the setuptools editable finder in sync with this repo's `radiance_*.py`.

`setup.py` exposes every `radiance_*.py` in the repo root as a top-level
py_module via `py_modules=[p.stem for p in ROOT_DIR.glob("radiance_*.py")]`.
The generated finder file only gains those names when the editable install is
regenerated, and `pip install -e .` currently fails on this host in the
cmake/hiprtc step (missing `_rocm_sdk_core` version file), so a newly added
module silently fails to import inside the engine core -- visible only as
`[radiance] <name> install failed: ModuleNotFoundError`.

This rewrites the finder's `MAPPING` in place: one entry per `radiance_*.py` at
the repo root. Idempotent, safe to re-run after adding a module.

  .venv/bin/python radiance/refresh_editable_finder.py           # fix in place
  .venv/bin/python radiance/refresh_editable_finder.py --check   # exit 1 if stale
"""
from __future__ import annotations

import argparse
import ast
import glob
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_finder_file() -> Path | None:
    venv = ROOT / ".venv"
    candidates = sorted(
        glob.glob(str(venv / "lib" / "python*" / "site-packages"
                      / "__editable___vllm_*_finder.py"))
    )
    return Path(candidates[0]) if candidates else None


def parse_mapping(path: Path) -> tuple[dict[str, str], str]:
    src = path.read_text()
    marker = "MAPPING: dict[str, str] = "
    start = src.index(marker) + len(marker)
    end = src.index("\n", start)
    mapping = ast.literal_eval(src[start:end])
    assert isinstance(mapping, dict)
    return mapping, src[:start] + "%MAPPING%" + src[end:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="report missing modules instead of writing")
    args = ap.parse_args()

    finder = find_finder_file()
    if finder is None:
        print("no editable finder found under .venv; nothing to do")
        return 0

    mapping, template = parse_mapping(finder)
    wanted = {p.stem: str(p.with_suffix(""))
              for p in sorted(ROOT.glob("radiance_*.py"))}
    missing = {k: v for k, v in wanted.items() if mapping.get(k) != v}

    if not missing:
        print(f"finder up to date ({len(wanted)} radiance_* modules)")
        return 0
    if args.check:
        print(f"stale: {', '.join(sorted(missing))}")
        return 1

    mapping.update(missing)
    body = "{" + ", ".join(f"{k!r}: {v!r}" for k, v in sorted(mapping.items())) + "}"
    finder.write_text(template.replace("%MAPPING%", body))
    print(f"{finder.name}: added {', '.join(sorted(missing))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
