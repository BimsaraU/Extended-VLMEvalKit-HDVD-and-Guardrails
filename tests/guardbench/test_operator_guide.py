"""The operator guide must match the code: every flag it uses exists, every GUARD_* variable the code reads is documented."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDE = (ROOT / "docs" / "guardbench" / "OPERATOR_GUIDE.md").read_text()
SUBCOMMANDS = {"fetch": {"plan", "get"}, "audit": {"sample", "apply"}, "convert": {"convert", "extract", "build-tsv"}}


def commands():
    text = "\n".join(re.findall(r"```bash\n(.*?)```", GUIDE, re.S)).replace("\\\n", " ")
    for line in text.splitlines():
        m = re.search(r"python scripts/guardbench/(\w+)\.py(.*)", line)
        if m:
            yield m.group(1), m.group(2)


CMDS = sorted({(s, tuple(sorted(set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", rest)))),
                next((t for t in rest.split() if t in SUBCOMMANDS.get(s, ())), None)) for s, rest in commands()})


def test_the_guide_has_commands():
    assert {c[0] for c in CMDS} >= {"doctor", "meva_candidates", "fetch", "convert", "audit", "run_bench", "pope_from_hf", "anchor",
                                    "t7_contact_sheet"}


@pytest.mark.parametrize("script, flags, sub", CMDS)
def test_every_flag_in_the_guide_exists(script, flags, sub):
    help_text = subprocess.run([sys.executable, str(ROOT / "scripts" / "guardbench" / f"{script}.py"), *([sub] if sub else []), "--help"],
                               capture_output=True, text=True, cwd=ROOT, timeout=300).stdout
    missing = [f for f in flags if f not in help_text and f != "--help"]
    assert not missing, f"{script} {sub or ''}: the guide uses {missing}, which --help does not list"


def test_every_guard_variable_the_code_reads_is_documented():
    code = ""
    for d in ("vlmeval/guardbench", "scripts/guardbench", "dashboard"):
        for p in (ROOT / d).rglob("*"):
            if p.suffix in (".py", ".sh") and p.is_file():
                code += p.read_text()
    code += (ROOT / "vlmeval/vlm/guarded_vlm.py").read_text()
    read = set(re.findall(r"""(?:environ(?:\.get)?\(?\[?|getenv\()\s*["'](GUARD_[A-Z_]+)["']""", code)) | set(re.findall(r"\$\{?(GUARD_[A-Z_]+)", code))
    assert read, "no variables found: the pattern is wrong"
    missing = sorted(v for v in read if v not in GUIDE)
    assert not missing, f"read by the code but not in the operator guide: {missing}"
