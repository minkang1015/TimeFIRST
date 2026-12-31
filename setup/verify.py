"""Check effective package versions without importing GPU frameworks."""

from importlib import metadata
import json
from pathlib import Path
import sys


def check(path):
    for line in path.read_text().splitlines():
        if line.startswith("-r "):
            check(path.parent / line[3:])
        elif " @ git+" in line:
            name = line.split()[0]
            direct = metadata.distribution(name).read_text("direct_url.json")
            if not direct or json.loads(direct)["vcs_info"]["commit_id"] != line.rsplit("@", 1)[1]:
                raise RuntimeError(f"Unexpected VCS revision for {name}")
        else:
            name, expected = line.split("==")
            found = metadata.version(name)
            if expected != found:
                raise RuntimeError(f"{name}: expected {expected}, found {found}")


if __name__ == "__main__":
    if sys.version_info[:2] != (3, 12):
        sys.exit("Expected Python 3.12")
    check(Path(sys.argv[1]))
