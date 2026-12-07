"""Install or verify the exact-pinned EHRAgent prompts and toolkit without global installs."""

import argparse
import hashlib
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="memcure setup", description=__doc__)
    parser.add_argument("--install", action="store_true", help="Install missing environments; otherwise verify only")
    parser.add_argument("--agent", choices=("ehragent",), default="ehragent")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="MemCure workspace; defaults to the current directory")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    lock = json.loads((root / "external/pins/runtime-lock.json").read_text(encoding="utf-8"))
    base = root / ".cache/runtimes"
    from urllib.request import urlopen
    from memcure.agents.ehragent import assets
    spec = lock["ehragent"]
    checkout = base / "ehragent"
    if args.install:
        for relative, expected in spec["files_sha256"].items():
            target = checkout / relative
            if target.is_file():
                require(hashlib.sha256(target.read_bytes()).hexdigest() == expected,
                        "EHRAgent assets changed; refusing to overwrite")
                continue
            url = f"https://raw.githubusercontent.com/wshi83/EhrAgent/{spec['commit']}/{relative}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
            require(hashlib.sha256(data).hexdigest() == expected, "EHRAgent asset checksum differs")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".part")
            temporary.write_bytes(data)
            temporary.replace(target)
    assets(checkout, root / "external/pins/runtime-lock.json")
    print("Pinned EHRAgent prompts/toolkit verified. Dependencies: uv sync --locked --extra ehragent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
