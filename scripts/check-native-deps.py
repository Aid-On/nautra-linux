#!/usr/bin/env python3
"""almide.toml and Cargo.toml say the same version and dependencies, and the
command line says that version."""

import pathlib
import tomllib

root = pathlib.Path(__file__).parent.parent
almide, cargo = (tomllib.loads((root / name).read_text()) for name in ("almide.toml", "Cargo.toml"))
assert almide["native-deps"] == cargo["dependencies"], "the native dependencies differ"
version = almide["package"]["version"]
assert version == cargo["package"]["version"], "the versions differ"
assert f'version = "{version}"' in (root / "native/host/command.rs").read_text(), "command.rs has another version"
