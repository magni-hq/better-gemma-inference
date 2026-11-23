"""Run torch-dependent unit tests inside the pinned vLLM image (the CPU selftest image has no torch, so they skip there).

    g4bench modal script --path kernels/engine_tests.py --execute -- tests/test_patch_draft_kv_fp8.py [...]
Installs pytest into the container if missing, runs pytest -rs on the given test files (repo-relative) and exits with
pytest's return code; -rs lists any test that still skipped.
"""

import os
import subprocess
import sys


def main() -> int:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        import pytest  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest==8.4.2"], check=True)
    files = [os.path.join(repo, f) for f in (sys.argv[1:] or ["tests/test_patch_draft_kv_fp8.py"])]
    env = dict(os.environ, PYTHONPATH=os.path.join(repo, "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", *files],
                          cwd=repo, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
