"""Observer and runtime checks matching the dual-track 3.2.0 benchmark.

Only the frame reconstruction and local runtime fingerprint are needed.
Never load a model, configure a device, or contact any running service.
"""
import json
import unicodedata

LANES=("system","mic")
MODEL_SHA = "857a2c94c3026d19f4e207863182ccddc8cc5a8adabaee8ecca351b1a8947597"
ARGS = "-c 1024 -np 2 -ctk q8_0 -ctv q8_0 --jinja --cache-ram 256 --temp 0 --seed 42 --no-webui".split()
EXPECTED_META = {"channel_mode": "dual", "streamrevise": True, "dual_enabled": True,
                 "fast_live": True, "asr_model": "x-asr-480", "target": "双语互译",
                 "denoise": True, "mt_acceleration": "Vulkan"}


def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())

def seconds(clock):
    h, m, s = clock.split(":")
    return int(h)*3600 + int(m)*60 + float(s)

def stats(vals):
    v = sorted(x for x in vals if x is not None)
    if not v:
        return dict(n=0, p50=None, p95=None, max=None)
    def percentile(q):
        at = (len(v)-1)*q
        lo = int(at)
        return round(v[lo]+(v[min(lo+1, len(v)-1)]-v[lo])*(at-lo), 3)
    return dict(n=len(v), p50=percentile(.50), p95=percentile(.95), max=round(v[-1], 3))

def compact(r):
    return r.get("track"), r.get("text","").strip(), r.get("confirmed"), r.get("translation","").strip() if r.get("translation") else "", bool(r.get("same_lang"))

def observe(directory, frame_hook=None):
    # /watch uses full frames, tail replacements and sparse edits, all with
    # absolute indices. Record the START of the LAST uninterrupted final state.
    state, events, epoch = [], {}, None
    count = edits = 0
    previous = -1.
    with (directory/"frames.jsonl").open("rb") as f:
        for line in f:
            t, frame = json.loads(line)
            require(t >= previous, "observer time decreased")
            previous = t
            if "lines" not in frame:
                continue
            if "session_epoch" in frame:
                epoch = epoch if epoch is not None else frame["session_epoch"]
                require(epoch==frame["session_epoch"], "mixed sessions")
            count += 1
            offset = frame.get("lines_from",0)
            require(0 <= offset <= len(state), "missing /watch tail")
            changed = set()
            for i, row in frame.get("line_edits",[]):
                require(0 <= i < len(state), "patch out of bounds")
                state[i] = row
                changed.add(i)
                edits += 1
            newlen = offset+len(frame["lines"])
            require(newlen >= len(state), "dual-track stream unexpectedly removed lines")
            state[offset:] = frame["lines"]
            changed.update(range(offset,len(state)))
            if frame_hook:
                frame_hook(state, changed, frame)
            for i in sorted(changed):
                row = state[i]
                if row.get("speaker")==-2:
                    continue
                track, src, confirmed, dst, same = compact(row)
                require(track in LANES and (track=="mic")== (row.get("speaker")==8), f"bad speaker/track at {i}")
                if not norm(src):
                    continue
                e = events.setdefault(i, dict(i=i, track=track, first=t, audio_end=seconds(row["end"]),
                                              first_mt=None, preview=None, seal=None, final=None,
                                              dst_key=None, seal_key=None))
                require(e["track"]==track, "row changed lanes")
                draft = (row.get("preview") or {}).get("translation") if confirmed is False else None
                if draft and norm(draft) and e["preview"] is None:
                    e["preview"] = t
                if ((draft and norm(draft)) or (confirmed is True and norm(dst))) and e["first_mt"] is None:
                    e["first_mt"] = t
                key = src if confirmed is True else None
                if key != e["seal_key"]:
                    e["seal_key"],e["seal"] = key, t if key else None
                key = (src,dst) if confirmed is True and not same and norm(dst) else None
                if key != e["dst_key"]:
                    e["dst_key"],e["final"] = key, t if key else None
    require(count and events, "no valid frames yet")
    meta = dict(watch_frames=count, sparse_edits=edits, last_frame_s=previous, watch_rows=len(state))
    finals=read(directory/"final.json")
    require(state==finals, "observer differs from final.json")
    require(all(r.get("confirmed") is True and not r.get("preview")
                for r in finals if r.get("speaker")!=-2), "open draft at end of replay")
    for i, e in events.items():
        r = finals[i]
        track,src,confirmed,dst,same=compact(r)
        e["src"] = src if confirmed is True else ""
        e["dst"] = dst if confirmed is True and not same and e["dst_key"]==(src,dst) else ""
        e["speaker"] = r["speaker"]
        e["end"] = seconds(r["end"])
    return list(events.values()),meta

def ms(t,basis):
    return round((t-basis)*1000,3) if t is not None and basis is not None else None

def latest(seq):
    return max(seq) if seq and None not in seq else None

def earliest(seq):
    return min((n for n in seq if n is not None), default=None)
