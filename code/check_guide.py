#!/usr/bin/env python3
"""Run every Python block in the guide and compare it with the output printed below it.

    uv run --no-project --with numpy --with scipy --with sympy python code/check_guide.py

Blocks in one numbered section share variables, exactly as a reader would type them.
--fill replaces a text block that contains only @@ with the real output (used while writing).
"""
import contextlib
import io
import os
import re
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUIDE = ROOT / "pro-enough-3d-math-guide.md"
sys.path.insert(0, str(ROOT / "code"))
os.chdir(ROOT / "code")
PRELUDE = "import numpy as np\nimport pe3d as m\nimport gofer\nrad = np.radians\nnp.set_printoptions(precision=4, suppress=True)\n"


def main():
    fill = "--fill" in sys.argv
    src = GUIDE.read_text()
    parts = re.split(r"(?m)^(?=### )", src)
    ran = checked = bad = 0
    for i, part in enumerate(parts):
        env = {"__name__": "guide"}
        exec(PRELUDE, env)
        title = part.split("\n", 1)[0]
        pos, out = 0, []
        for k in re.finditer(r"(?ms)^(> )?```python\n(.*?)^(?:> )?```\n(?:\n?(?:> )?```text\n(.*?)^(?:> )?```\n)?", part):
            code, want = k.group(2), k.group(3)
            if k.group(1):
                code = re.sub(r"(?m)^> ?", "", code)
            buf = io.StringIO()
            ran += 1
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(code, title, "exec"), env)
            except Exception:
                bad += 1
                print(f"ERROR in {title}\n{code}\n{traceback.format_exc(limit=2)}")
                continue
            got = "\n".join(x.rstrip() for x in buf.getvalue().rstrip().split("\n"))
            if want is None:
                if got:
                    print(f"note: output not shown in {title}:\n{got}")
            elif want.strip() == "@@" and fill:
                out.append(part[pos:k.start(3)] + got + "\n")
                pos = k.end(3)
                print(f"--- filled {title}\n{got}")
            else:
                checked += 1
                if want.rstrip() != got:
                    bad += 1
                    print(f"MISMATCH in {title}\n--- guide\n{want}--- real\n{got}")
        parts[i] = "".join(out) + part[pos:]
    if fill:
        GUIDE.write_text("".join(parts))
    print(f"{ran} blocks run, {checked} outputs compared, {bad} problems")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
