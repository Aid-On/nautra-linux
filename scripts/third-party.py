#!/usr/bin/env python3
"""Writes the licences of every crate that is linked into the program.

    python3 scripts/third-party.py aarch64-apple-darwin > THIRD-PARTY.txt
"""
import json
import pathlib
import subprocess
import sys

metadata = json.loads(subprocess.run(
    ["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", sys.argv[1]],
    check=True, capture_output=True, text=True).stdout)
packages = {p["id"]: p for p in metadata["packages"]}
nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}

linked, waiting = set(), [metadata["resolve"]["root"]]
while waiting:
    at = waiting.pop()
    if at in linked:
        continue
    linked.add(at)
    waiting += [d["pkg"] for d in nodes[at]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]

print("The program holds these crates, each under the licence it names.")
for package in sorted((packages[i] for i in linked if packages[i]["source"]), key=lambda p: (p["name"], p["version"])):
    home = pathlib.Path(package["manifest_path"]).parent
    print(f"\n{'=' * 72}\n{package['name']} {package['version']}: {package['license'] or 'see below'}\n{package['repository'] or ''}")
    for text in sorted(p for p in home.iterdir() if p.is_file() and p.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "COPYRIGHT", "NOTICE"))):
        print(f"\n--- {text.name}\n\n{text.read_text(errors='replace').strip()}")
