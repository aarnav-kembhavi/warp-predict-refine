"""Print the tail of a fetched Kaggle kernel log (JSON lines of stdout chunks). Usage: kaggle_log.py <log> [n]"""
import json
import sys

t = open(sys.argv[1], encoding="utf-8").read()
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
try:
    lines = "".join(e.get("data", "") for e in json.loads(t)).splitlines()
except Exception:
    lines = t.splitlines()
print("\n".join(l[:220] for l in lines if l.startswith(("[", "$", "exit", "check", "pack", "it ", "TAESD", "train", "saved")) or "Error" in l)[-6000:] if n == 0 else "\n".join(l[:220] for l in lines[-n:]))
