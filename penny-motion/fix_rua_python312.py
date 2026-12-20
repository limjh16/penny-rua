import ast
from importlib.metadata import distribution
import os
from pathlib import Path


def main():
    root = distribution("hebbian-rua")
    path = Path(root.locate_file("hebbian_rua/client/rua_client.py"))
    text = path.read_text()
    if "from __future__ import annotations" in text:
        print("RUA annotation compatibility already applied")
        return
    tree = ast.parse(text)
    first = tree.body[0]
    line = first.end_lineno if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str) else 0
    lines = text.splitlines(keepends=True)
    lines.insert(line, "\nfrom __future__ import annotations\n")
    tmp = path.with_suffix(".python312.tmp")
    tmp.write_text("".join(lines))
    tmp.chmod(path.stat().st_mode)
    os.replace(tmp, path)
    print("Applied Python 3.12 annotation compatibility:", path)


if __name__ == "__main__":
    main()
