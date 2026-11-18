"""Print excerpts of installed vLLM source: args are `relpath:start-end` (relative to the vllm package) or `grep:REGEX:relpath`."""
import pathlib
import re
import sys

import vllm

root = pathlib.Path(vllm.__file__).parent
for a in sys.argv[1:]:
    if a.startswith("grep:"):
        _, rx, rel = a.split(":", 2)
        for i, line in enumerate((root / rel).read_text().splitlines(), 1):
            if re.search(rx, line):
                print(f"{rel}:{i}: {line}")
    else:
        rel, rng = a.rsplit(":", 1)
        s, e = (int(x) for x in rng.split("-"))
        lines = (root / rel).read_text().splitlines()
        print(f"==== {rel}:{s}-{e}")
        for i in range(s, min(e, len(lines)) + 1):
            print(f"{i}: {lines[i - 1]}")
