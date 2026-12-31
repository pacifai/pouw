"""Checks the transcripts of a run without a GPU, each in several processes, since one uses only a core or two.

python check.py <run's folder> <processes for each transcript> <the model's folder>
"""

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

run, processes = Path(sys.argv[1]), int(sys.argv[2])
weights = sorted(Path(sys.argv[3]).glob("*.safetensors"))
OPENED = re.compile(rb'"method": "open".{0,40}?"commitment": "([0-9a-f]{8})')

for transcript in sorted(run.glob("**/transcript.jsonl")):
    server = transcript.parent
    if (server / "check-until").exists():
        continue
    (server / "check-since").write_text(f"{time.time()}\n")
    # Every process gets all commitments, and the openings of some of them.
    with tempfile.TemporaryDirectory(dir=server) as folder:
        parts = [Path(folder) / str(number) for number in range(processes)]
        files = [part.open("wb") for part in parts]
        with transcript.open("rb") as lines:
            for line in lines:
                opening = OPENED.search(line[:300])
                for file in [files[int(opening[1], 16) // 10 % processes]] if opening else files:
                    file.write(line)
        for file in files:
            file.close()
        key = re.search("^public key: (.*)", (server / "beacon.log").read_text())[1]
        command = [sys.executable, "-m", "pouw", "check-transcripts", "--settings", server / "settings.toml"]
        command += ["--beacon-key", key, "--weights", *weights, "--log"]
        checks = [subprocess.Popen([*command, f"{part}.log", "--", part], stdout=subprocess.DEVNULL) for part in parts]
        codes, seen = [check.wait() for check in checks], set()
        with (server / "verdicts.jsonl").open("w") as verdicts:
            for part in parts:
                for line in Path(f"{part}.log").open():
                    one = json.loads(line)
                    if "tile" not in one:
                        if one["commitment"] in seen:
                            continue
                        seen.add(one["commitment"])
                    verdicts.write(line)
    if any(codes):
        sys.exit(f"{server}: a check stopped, with exit codes {codes}")
    (server / "check-until").write_text(f"{time.time()}\n")
    print(server, "checked", flush=True)
