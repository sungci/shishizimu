"""Read local decision counters. Never read meeting exports or contact the app."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys


def _stats(values):
    if not values:
        return {"n": 0}
    values.sort()

    def percentile(f):
        pos = (len(values) - 1) * f
        i = int(pos)
        return round(values[i] + (values[min(i + 1, len(values)-1)] - values[i]) * (pos - i), 1)

    return {"n": len(values), "p50": percentile(.50), "p95": percentile(.95)}


def read_summary(folder, *, session=None, row=None, track=None, revision=None, lookup=None):
    counts = Counter(final=0, preview=0, display=0, incomplete=0, dropped=0)
    times = {"first_mt_ms": [], "after_seal_ms": []}
    events = Counter()
    terms = defaultdict(Counter)
    for name in ("terms.previous.jsonl", "terms.jsonl"):
        path = folder / name
        if not path.is_file():
            continue
        with path.open("rb") as data:
            for line in data:
                try:
                    item = json.loads(line)
                except (ValueError, UnicodeError):
                    counts["incomplete"] += 1
                    continue
                if not isinstance(item, dict) or item.get("phase") not in ("final", "preview", "display"):
                    counts["incomplete"] += 1
                    continue
                if any(v is not None and item.get(k) != v
                       for k, v in (("session", session), ("row", row), ("track", track), ("revision", revision))):
                    continue
                phase = item["phase"]
                counts[phase] += 1
                counts["dropped"] += item.get("dropped", 0)
                counts["interrupted"] += int(bool(item.get("interrupted")))
                counts["truncated"] += int(bool(item.get("truncated")))
                if phase == "display":
                    for k in times:
                        if type(item.get(k)) is int:
                            times[k].append(item[k])
                    continue
                counts[phase+"_requests"] += item.get("requests", 0)
                if phase == "preview":
                    continue
                counts["final_with_history"] += int(bool(item.get("context")))
                for stage, reason, code in item.get("events", ()):
                    event = stage + "." + reason
                    if not re.fullmatch(r"[a-z_]{1,20}\.[a-z_]{1,24}", event):
                        continue
                    events[event] += 1
                    if lookup is not None and code in lookup:
                        terms[lookup[code]][event] += 1
    return {**counts, "events": dict(events), "terms": dict(terms), **{k: _stats(v) for k,v in times.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True, type=Path, help="Portable root, or an isolated replay directory")
    parser.add_argument("--session", type=int)
    parser.add_argument("--row", type=int)
    parser.add_argument("--revision", type=int)
    parser.add_argument("--track", choices=["mic", "system"])
    parser.add_argument("--dictionary", type=Path, help="Optional trusted local TSV. Resolve known headwords only.")
    args = parser.parse_args()
    folder = args.home / "logs"
    if not any((folder / name).is_file() for name in ("terms.jsonl", "terms.previous.jsonl")):
        parser.error("No term diagnostics found in logs/")
    lookup = None
    if args.dictionary:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from core.term_diagnostics import identifier
        lookup = {}
        for line in args.dictionary.read_text("utf-8-sig").splitlines():
            if line.strip() and "\t" in line and not line.lstrip().startswith("#"):
                name = line.split("\t", 1)[0].strip()
                lookup[identifier(name)] = name
    stats = read_summary(folder, session=args.session, row=args.row, track=args.track,
                         revision=args.revision, lookup=lookup)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
