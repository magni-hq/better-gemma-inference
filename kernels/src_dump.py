"""Print excerpts of installed vLLM source: args are `relpath:start-end` (relative to the vllm package) or `grep:REGEX:relpath`."""
import pathlib
import re
import sys

import vllm

root = pathlib.Path(vllm.__file__).parent


def resolve(rel: str) -> pathlib.Path:
    """rel relative to the vllm package, else the first file of that basename anywhere in it."""
    p = root / rel
    if p.exists():
        return p
    hits = sorted(root.rglob(pathlib.Path(rel).name))
    print(f"# {rel} -> {[h.relative_to(root).as_posix() for h in hits]}")
    return hits[0]


for a in sys.argv[1:]:
    if a.startswith("grep:"):
        _, rx, rel = a.split(":", 2)
        for i, line in enumerate(resolve(rel).read_text().splitlines(), 1):
            if re.search(rx, line):
                print(f"{rel}:{i}: {line}")
    else:
        rel, rng = a.rsplit(":", 1)
        s, e = (int(x) for x in rng.split("-"))
        lines = resolve(rel).read_text().splitlines()
        print(f"==== {rel}:{s}-{e}")
        for i in range(s, min(e, len(lines)) + 1):
            print(f"{i}: {lines[i - 1]}")
