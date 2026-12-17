#!/usr/bin/env python3
"""Install, verify, or compare the BADGERS coding-agent-resources files.

coding-agent-resources/ is the committed source of truth. Each coding agent reads its files
from a dot-directory or repo location that git ignores, so this script copies them
into place.

    python coding-agent-resources/install.py                  # install every agent
    python coding-agent-resources/install.py kiro codex       # install selected agents
    python coding-agent-resources/install.py --check          # installed copies match source? (exit 1 if not)
    python coding-agent-resources/install.py --parity         # skills identical across agents? (exit 1 if not)
    python coding-agent-resources/install.py --dry-run
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# agent -> list of (source under coding-agent-resources/, destination under repo root)
MAPPINGS: dict[str, list[tuple[str, str]]] = {
    "claude-code": [
        ("claude-code/CLAUDE.md", "CLAUDE.md"),
        ("claude-code/skills", ".claude/skills"),
        ("claude-code/rules", ".claude/rules"),
    ],
    "codex": [
        ("codex/skills", ".agents/skills"),
        ("codex/agents-md", "."),  # nested AGENTS.md files mirror their repo paths
    ],
    "kiro": [
        ("kiro/skills", ".kiro/skills"),
        ("kiro/steering", ".kiro/steering"),
    ],
}


def files(src: Path) -> list[Path]:
    return [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file())


def pairs(agent: str):
    for source, dest in MAPPINGS[agent]:
        src, dst = HERE / source, ROOT / dest
        for f in files(src):
            rel = Path() if src.is_file() else f.relative_to(src)
            yield f, (dst if src.is_file() else dst / rel)


def install(agents: list[str], dry_run: bool) -> int:
    for agent in agents:
        count = 0
        for src, dst in pairs(agent):
            if dst.exists() and filecmp.cmp(src, dst, shallow=False):
                continue
            if dst.exists() and dst.name == "AGENTS.md" and dst.parent == ROOT:
                continue  # never overwrite the committed root AGENTS.md
            count += 1
            print(f"  {'would copy' if dry_run else 'copy'} {dst.relative_to(ROOT)}")
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        print(f"{agent}: {count} file(s) {'to update' if dry_run else 'updated'}")
    return 0


def check(agents: list[str]) -> int:
    bad = 0
    for agent in agents:
        for src, dst in pairs(agent):
            if not dst.exists():
                print(f"MISSING {dst.relative_to(ROOT)}")
                bad += 1
            elif not filecmp.cmp(src, dst, shallow=False):
                print(f"STALE   {dst.relative_to(ROOT)}")
                bad += 1
    print("installed copies match source" if not bad else f"{bad} file(s) need install")
    return 1 if bad else 0


def parity() -> int:
    """Skills are intentionally duplicated; they must stay byte-identical."""
    base = {p.relative_to(HERE / "claude-code" / "skills"): p for p in files(HERE / "claude-code" / "skills")}
    bad = 0
    for agent in ("codex", "kiro"):
        root = HERE / agent / "skills"
        other = {p.relative_to(root): p for p in files(root)}
        for rel in sorted(base.keys() | other.keys()):
            if rel not in other or rel not in base:
                print(f"{agent}: {rel} exists in only one copy")
                bad += 1
            elif not filecmp.cmp(base[rel], other[rel], shallow=False):
                print(f"{agent}: {rel} differs from claude-code")
                bad += 1
    print("skills identical across agents" if not bad else f"{bad} skill difference(s)")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("agents", nargs="*", metavar="agent", help="claude-code, codex, kiro (default: all)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    agents = a.agents or list(MAPPINGS)
    unknown = [x for x in agents if x not in MAPPINGS]
    if unknown:
        ap.error(f"unknown agent(s): {unknown}; choose from {list(MAPPINGS)}")
    if a.parity:
        return parity()
    if a.check:
        return check(agents)
    return install(agents, a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
