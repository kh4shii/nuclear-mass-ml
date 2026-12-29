"""Download the AME2016 and AME2020 mass tables.

The official source is the Atomic Mass Data Center (www-nds.iaea.org/amdc).
Here I take the unchanged copies kept in the OpenMC repository, because
their versions are fixed. The checksum makes sure the file is the same one
I used.
"""
import hashlib
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/openmc-dev/openmc"
FILES = {
    "ame2016.txt": (f"{BASE}/v0.12.0/openmc/data/mass16.txt",
                    "238ea38206ed07dccf937eeb85479368"),
    "ame2020.txt": (f"{BASE}/v0.15.0/openmc/data/mass_1.mas20.txt",
                    "6d28b75833cf53c7cc230223f63da6f6"),
}

folder = Path("data")
folder.mkdir(exist_ok=True)
for name, (url, md5) in FILES.items():
    raw = urllib.request.urlopen(url).read()
    if hashlib.md5(raw).hexdigest() != md5:
        raise SystemExit(f"{name}: checksum is different, file may have changed")
    (folder / name).write_bytes(raw)
    print("saved", folder / name)
