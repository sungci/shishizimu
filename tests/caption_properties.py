"""Run from the subtitle repository root with python -B -X utf8 <this file>.
No model, microphone, production journal, application instance or external APIs.
Every check records its input count and at most two reproducible counterexamples.
"""

import asyncio
import itertools as it
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

import audio_agent as audio
from core import glossary, journal, web_setup
from core.asr_runtime import select_runtime
from core.journal import LiveSessionJournal
from core.translation_check import conflicting_day, fact_warning
from core.wlk_compat import common_prefix_size
from tests.test_server_app import _load_server_module

properties = {}


def check(name, cond, example):
    stats = properties.setdefault(name, dict(tested=0, failures=0, examples=[]))
    stats["tested"] += 1
    if not cond:
        stats["failures"] += 1
        if len(stats["examples"]) < 2:
            stats["examples"].append(example)


def row(i):
    return dict(speaker=1, start=str(3 * i), end=str(3 * i + 2), text=f"现场报告第{i}项已经确认。")


def update(srv, state, raw, screen, query):
    payload = srv._prepare_frame(state, {"lines": raw})
    boundary = len(state.fixed_lines)
    edits = []
    cut = srv._update_frame(state, payload, edits=edits)
    if cut is not None:
        msg = srv._wire_frame(
            NS(query_params=query), state.latest_payload, cut, edits=edits, tail_from=boundary
        )
        for i, item in msg.get("line_edits", []):
            screen[i] = item
        screen[msg.get("lines_from", 0) :] = msg["lines"]
    return state.latest_payload["lines"]


def finite_model():
    # Exhaust every binary list pair and every valid prefix bound through length 6.
    seqs = [list(seq) for n in range(7) for seq in it.product((0, 1), repeat=n)]
    for a, b in it.product(seqs, repeat=2):
        for limit in range(min(len(a), len(b)) + 1):
            k = common_prefix_size(a, b, limit)
            expected = next((i for i in range(limit) if a[i] != b[i]), limit)
            check("W01_common_prefix", k == expected, [a, b, limit, k, expected])
    for policy in ("auto", "localagreement", "simulstreaming"):
        for hf, pt, ct, torch in it.product((False, True), repeat=4):
            r = select_runtime(policy, hf=hf, pt=pt, ct2_cuda=ct, torch_cuda=torch)
            allowed = ct if r.policy == "localagreement" else torch
            ok = r.device != "cuda" or allowed
            if policy != "auto":
                ok &= r.policy == policy
            if r.backend == "faster-whisper" and r.policy == "simulstreaming":
                ok &= hf and ct and torch
            if policy == "auto" and (hf or pt):
                ok &= hf if r.policy == "localagreement" else pt
            check("H01_runtime", ok, [policy, hf, pt, ct, torch])
    for ram, gpu in it.product((4, 7.6, 8, 12, 15.6, 16, 32), ("", "Intel Iris Xe", "AMD Radeon")):
        from core.hardware import Hardware
        from core.portable import resolve_quality_preset

        hw = Hardware(ram, gpu, 8, 4, "win32")
        explicit = resolve_quality_preset("fast", hw, explicit_asr="medium", explicit_tier="7b")
        check("H02_explicit_model", not hw.has_nvidia and explicit == ("medium", "7b"), [ram, gpu])


def warmup(srv):
    for fast, device, backend, custom in it.product(
        (True, False), ("cpu", "cuda"), ("faster-whisper", "whisper"), ("", "custom.wav")
    ):
        calls = []

        def decode(audio, **options):
            def lazy():
                calls.append((len(audio), bool(audio.any()), options["beam_size"]))
                yield "ignored"

            return lazy(), None

        eng = NS(asr=NS(model=NS(transcribe=decode)))
        with (
            patch.object(srv, "FAST_LIVE", fast),
            patch.object(srv, "_runtime", NS(device=device)),
            patch.object(srv, "_asr_backend", backend),
            patch.dict(os.environ, {"WLK_WARMUP_FILE": custom}),
        ):
            before = srv._recent_context_tail
            srv._warm_live_model(eng)
            expected = fast and device == "cuda" and backend == "faster-whisper" and not custom
            check(
                "H03_local_warmup",
                calls == ([(16000, False, srv.ASR_BEAM_SIZE)] if expected else [])
                and srv._recent_context_tail == before,
                [fast, device, backend, custom],
            )


def inputs():
    # Permute same-name mics, loopbacks and unrelated devices.
    speaker = NS(id="sink", name="Headset")
    candidates = [
        NS(id=i, name=n, isloopback=b)
        for i, n, b in (
            ("sink", "Headset", False),
            ("other", "Headset", True),
            ("sink", "Headset", True),
            ("unused", "other", False),
        )
    ]
    for order in it.permutations(candidates):
        sc = NS(all_microphones=lambda **kw: order)
        with patch.object(audio, "sc", sc):
            x = audio.resolve_loopback(speaker)
            check("A01_loopback_identity", x is candidates[2], [c.id for c in order])
    with patch.object(audio, "np", np):
        for n, m, channels in it.product((1, 19, 64, 1024), (1, 48, 128, 1024), (1, 2)):

            def make(length, amplitude):
                return NS(record=lambda numframes: np.full((length, channels), amplitude, dtype=np.float32))

            for x, y in ((0.5, -0.5), (0.75, 0.75), (-1.0, -0.5), (0.5, 0)):
                raw = audio.capture_chunk([("system", make(n, x), 1), ("mic", make(m, y), 1)], 1024)
                pcm = np.frombuffer(raw, dtype="<i2")
                expected = int(max(-1, min(1, x + y)) * 32767)
                check(
                    "A02_pcm_alignment",
                    len(pcm) == min(n, m) and np.all(pcm == expected),
                    [n, m, channels, x, y],
                )
        for v in (np.nan, np.inf, -np.inf):
            for n in (1, 16, 127):
                track = audio._Input(None, NS(rate=16000, frames=n))
                track.recorder = NS(record=lambda numframes: np.full(numframes, v))
                good = NS(record=lambda numframes: np.full(numframes, 0.25))
                pcm = audio.capture_chunk([("system", track, 1), ("mic", good, 1)], n)
                check(
                    "A03_single_bad_input",
                    track.failed and pcm == np.int16(8191).tobytes() * n,
                    [str(v), n],
                )


def forms_and_terms(tmp):
    install = tmp / "离线应用"
    form = web_setup.defaults(None, install)
    for key, (_, _, values) in web_setup._OPTIONS.items():
        for choice, portable in it.product(values, (True, False)):
            data = dict(form, **{key: choice}, portable_mode=portable, data_dir=str(tmp / "DATA"))
            orig = data.copy()
            normalized = web_setup.validate(data)
            ok = (
                normalized == web_setup.validate(normalized)
                and data == orig
                and (not portable or normalized["data_dir"] == normalized["install_dir"])
            )
            check("S01_setup_round_trip", ok and not install.exists(), [key, choice, portable])
    for suffix, bom, newline in it.product((".csv", ".tsv"), ("", "\ufeff"), ("", "\n", "\r\n")):
        sep = "," if suffix == ".csv" else "\t"
        p = tmp / ("terms" + suffix)
        p.write_text(bom + "原词" + sep + "Original" + newline, encoding="utf8", newline="")
        old = glossary.load_glossary_file(p)["entries"]
        key, val = "交通,工程", 'Transit, "A"'
        glossary.append_glossary_entry(p, key, val)
        rows = glossary.load_glossary_file(p)["entries"]
        removed = glossary.remove_glossary_entry(p, key)
        after = glossary.load_glossary_file(p)["entries"]
        check(
            "G01_glossary_round_trip",
            len(rows) == len(old) + 1
            and rows[-1]["src"] == key
            and rows[-1]["dst"] == val
            and removed == 1
            and after == old,
            [suffix, bool(bom), repr(newline)],
        )


def semantics(srv):
    days = list(
        zip(
            ("前天", "昨天", "今天", "明天", "后天"),
            ("the day before yesterday", "yesterday", "today", "tomorrow", "the day after tomorrow"),
        )
    )
    for (i, (zh, _)), (j, (_, en)) in it.product(enumerate(days), repeat=2):
        for a, b, target in [(zh, en, "英语"), (en, zh, "简体中文")]:
            check("T01_relative_day", bool(conflicting_day(a, b, target)) == (i != j), [a, b])
    for n, extra, (zh, en) in it.product(
        (0, 1, 12, 321, 1250, 9999),
        (0, 1),
        (("公里", "km"), ("米", "meters"), ("公斤", "kg"), ("吨", "tons")),
    ):
        a, b = f"{n}{zh}", f"{n + extra:,} {en}"
        for x, y, t in [(a, b, "英语"), (b, a, "简体中文")]:
            check("T02_number_change", fact_warning(x, y, t) == ("数字" if extra else ""), [x, y])
    for z, e in (("完成", "complete"), ("批准", "approve"), ("交付", "deliver"), ("支付", "pay")):
        for neg_a, neg_b in it.product((False, True), repeat=2):
            zh = ("未" if neg_a else "") + z
            en = ("did not " if neg_b else "") + e
            check("T03_negation", bool(fact_warning(zh, en, "英语")) == (neg_a != neg_b), [zh, en])
    for n, suffix in it.product(
        ("5", "10", "125", "五"), ("0", "万元", "点三", "％", ".25", "．25", "，000", "千克")
    ):
        if n == "五" and suffix[0] in "0.．，":
            continue
        src = "预算金额" + n
        check("T04_revised_amount", not srv._safe_extension(src, src + suffix), [src, suffix])
    for n in range(12, 44):
        prefix = "今天我们介绍施工现场各个单位围绕工程实际情况制定的进度安排和下一阶段的工作计划"[:n]
        for literal in (
            "2026年12月12日",
            "3,400.50美元",
            "十五点三十分",
            "3.14公里",
            "10.5平方米",
            "12.45万平方米",
            "12米/秒",
            "15°C",
            "１２．５平方米",
            "５，０００万立方米",
        ):
            text = prefix + literal + "的相关内容由技术部门检查后请大家讨论具体情况"
            parts = srv._live_zh_pieces(text)
            check("Z01_lossless", "".join(parts) == text and all(parts), [n, literal])
            check("Z02_atomic_units", any(literal in s for s in parts), [n, literal, parts])
    for prefix in (
        "我们先讨论今天的工作进度",
        "本周统计建设项目人员和工程设备",
        "已经检查原始费用明细整数部分共计",
    ):
        for mid in ("，然后", "请大家", "。", "接下来", "我们会", "验收小组"):
            text = prefix + mid + "确定各小组后续提交给技术团队核对的记录是否存在任何需要调整的情况"
            previous = []
            for k in range(1, len(text) + 1):
                current = srv._live_zh_pieces(text[:k])
                check(
                    "Z03_append_only_cuts",
                    previous == current[: len(previous)],
                    [text, k, previous, current],
                )
                previous = current[:-1]
    for value in (
        "NaN",
        "inf",
        "-inf",
        "1e309",
        "00:inf",
        "1:00:nan",
        "1e308",
        "0:00:00",
        "12.3",
        "incorrect",
    ):
        try:
            num = srv._parse_ts_seconds(value)
            srv.split_long_lines(
                [
                    dict(
                        row(0),
                        start="-1e308",
                        end=value,
                        text="我们先准备一份完整的材料，然后再讨论明天的工作计划。",
                    )
                ]
            )
            check("Z04_finite_time", num is None or math.isfinite(num), [value])
        except (ValueError, OverflowError) as err:
            check("Z04_finite_time", False, [value, type(err).__name__])


def long_records(tmp):
    # The default compaction threshold must not act as a retention policy.
    # Passing an explicit cap remains a supported rolling-log mode.
    with patch.object(journal, "DEFAULT_JOURNAL_MAX_BYTES", 4096):
        for n in (64, 120, 300):
            j = LiveSessionJournal(tmp / f"long-{n}.jsonl")
            epoch = j.next_session_epoch()
            rows = [row(i) for i in range(n)]
            j.upsert_payload_lines(epoch, rows)
            for i in (0, n - 1, n // 2):
                rows[i]["translation"] = f"OK {i}"
                j.upsert_payload_lines(epoch, [rows[i]], speech_offset=i)
            expected = [(line["text"], line.get("translation", "")) for line in rows]
            saved = LiveSessionJournal(j.path)
            actual = [(rec["src"], rec["dst"]) for rec in saved.all_records()]
            check("J08_long_compaction", actual == expected, [n, len(actual)])
            token = saved.split()["id"]
            archived = [(rec["src"], rec["dst"]) for rec in saved.part_records(token)]
            check("J09_complete_archive", archived == expected, [n, len(archived)])


def records(srv, tmp):
    j = LiveSessionJournal(tmp / "isolated.jsonl", max_bytes=4096)
    archived = []
    for n in (1, 3, 7, 11):
        epoch = j.start_recording()
        # Updates at an offset are patches, not authoritative replacement frames.
        rows = [dict(row(i), translation="") for i in range(n)]
        j.upsert_payload_lines(epoch, rows)
        for step in range(100):
            i = step % n
            rows[i]["translation"] = f"translated {step}"
            j.upsert_payload_lines(epoch, [rows[i]], speech_offset=i)
            expected = [(line["text"], line["translation"]) for line in rows]
            check(
                "J01_patch_preserves_neighbors",
                [(r["src"], r["dst"]) for r in j.all_records()] == expected,
                [n, step],
            )
        blocked = False
        try:
            j.split()
        except ValueError:
            blocked = True
        check("J02_split_requires_stop", blocked and len(j.all_records()) == n, n)
        j.end_recording()
        check("J03_restart_after_flush", LiveSessionJournal(j.path).all_records() == j.all_records(), n)
        data = j.all_records()
        token = j.split()["id"]
        archived.append((token, data))
        j = LiveSessionJournal(j.path)
        for part, expected in archived:
            check(
                "J04_independent_parts",
                j.part_records(part) == expected and not j.all_records(),
                [n, len(expected)],
            )
    for n in range(2, 8):
        for retained in range(n):
            srv.journal = LiveSessionJournal(tmp / f"shrink-{n}-{retained}.jsonl")
            ep = srv.journal.next_session_epoch()
            srv.journal.upsert_payload_lines(ep, [{"text": "上一次收音"}])
            state = srv.SessionState(epoch=srv.journal.next_session_epoch())
            rows = [row(i) for i in range(n)]
            screen = []
            update(srv, state, rows, screen, {"delta": "1"})
            update(srv, state, rows[:retained], screen, {"delta": "1"})
            saved = LiveSessionJournal(srv.journal.path).all_records()
            expected = ["上一次收音"] + [r["text"] for r in screen]
            check(
                "J05_retracted_rows", expected == [r["src"] for r in saved], [n, retained, len(saved) - 1]
            )
    for n in (1, 2, 5, 12):
        for position in range(n + 1):
            for query in ({}, {"delta": "1"}, {"delta": "1", "patches": "1"}):
                state = srv.SessionState(epoch=srv.journal.next_session_epoch())
                rows = [row(i) for i in range(n)]
                screen = []
                update(srv, state, rows, screen, query)
                plus = rows[:position] + [{"speaker": -2}] + rows[position:]
                sent = update(srv, state, plus, screen, query)
                check("W02_silence_structure", sent == screen, [n, position, query, len(screen), len(sent)])


def backlog(srv, tmp):
    for size in (2, 5, 25, 300, 1199):
        srv.journal = LiveSessionJournal(tmp / f"pending-{size}.jsonl")
        state = srv.SessionState(epoch=srv.journal.next_session_epoch())
        rows = [row(i) for i in range(size + 1)]
        screen = []
        query = {"delta": "1", "patches": "1"}
        update(srv, state, rows, screen, query)
        for i in (0, size // 2, size - 1):
            rows[-1] = dict(rows[-1], text=f"讲话中第{i}项")
            frame = srv._prepare_frame(state, {"lines": rows})
            check("W08_only_mutable_tail", len(frame["lines"]) == 1, [size, i, len(frame["lines"])])
            previous = state.latest_payload["lines"]
            src = rows[i]["text"]
            state.remember(srv._text_cache_key(src), "OK " + src)
            update(srv, state, rows, screen, query)
            check(
                "T12_late_translation",
                screen[i].get("translation") == "OK " + src
                and i not in state.pending_lines
                and screen[-1]["text"] == rows[-1]["text"]
                and screen == state.latest_payload["lines"],
                [size, i],
            )
            check(
                "T13_late_isolated",
                all(old == new for j, (old, new) in enumerate(zip(previous, screen[:-1])) if i != j),
                [size, i],
            )
        # An edit to an already translated row must invalidate its old result.
        rows[0] = dict(rows[0], text="更新后没有通过审核。")
        update(srv, state, rows, screen, query)
        check(
            "T14_rewind_after_completion",
            not screen[0].get("translation")
            and 0 in state.pending_lines
            and screen == state.latest_payload["lines"],
            size,
        )


def alias_safety(srv, tmp):
    for n in (2, 8, 32):
        srv.journal = LiveSessionJournal(tmp / f"alias-{n}.jsonl")
        state = srv.SessionState(epoch=srv.journal.next_session_epoch())
        raw = [row(i) for i in range(n)]
        screen = []
        for i in range(n):
            update(srv, state, raw, screen, {"delta": "1"})
            raw[i]["text"] = f"已就地修订第{i}项。"
            update(srv, state, raw, screen, {"delta": "1"})
            check(
                "W11_independent_source_snapshot",
                screen[i]["text"] == raw[i]["text"],
                [n, i, screen[i]["text"]],
            )


def unpunctuated(srv, tmp):
    # Every gap is initially too wide for a merge. Changing only a later
    # timestamp may make the preceding group mergeable again.
    for size in (5, 25, 300):
        srv.journal = LiveSessionJournal(tmp / f"merge-{size}.jsonl")
        state = srv.SessionState(epoch=srv.journal.next_session_epoch())
        screen = []
        raw = [
            dict(row(i), text=f"第{i}项未结束", start=str(5 * i), end=str(5 * i + 1)) for i in range(size)
        ]
        for idx in (size - 1, size - 2, size // 2, 1):
            query = {"delta": "1", "patches": "1"}
            update(srv, state, raw.copy(), screen, query)
            next_frame = srv._prepare_frame(state, {"lines": raw.copy()})
            check(
                "W09_unpunctuated_work",
                len(next_frame["lines"]) <= 2,
                [size, idx, len(next_frame["lines"])],
            )
            for stamp in (raw[idx - 1]["end"], str(idx * 5)):
                raw[idx] = dict(raw[idx], start=stamp, text=f"对照第{idx}项{stamp}")
                update(srv, state, raw.copy(), screen, query)
                full = {"lines": [x.copy() for x in raw]}
                srv.postprocess_payload(full)
                text = [x["text"] for x in full["lines"]]
                check(
                    "W10_reopen_merge",
                    text == [x["text"] for x in screen] == [r["src"] for r in srv.journal.all_records()],
                    [size, idx, stamp],
                )


def revisions(srv, tmp):
    for style in ("full", "delta", "patch"):
        query = {"full": {}, "delta": {"delta": "1"}, "patch": {"delta": "1", "patches": "1"}}[style]
        for seed in range(6):
            rng = random.Random(seed)
            srv.journal = LiveSessionJournal(tmp / f"edits-{style}-{seed}.jsonl")
            state = srv.SessionState(epoch=srv.journal.next_session_epoch())
            screen = []
            raw = [row(i) for i in range(8)]
            for step in range(48):
                op = rng.choice(("append", "edit", "retract", "translate", "translate", "repeat"))
                if not raw or op == "append":
                    raw.append(row(len(raw)))
                elif op == "edit":
                    i = rng.randrange(len(raw))
                    raw[i] = dict(raw[i], text=f"检查第{i}项的第{step}个版本。")
                elif op == "retract":
                    raw.pop()
                elif op == "translate":
                    src = rng.choice(raw)["text"]
                    state.remember(srv._text_cache_key(src), "OK " + src)
                old = state.latest_payload.get("lines", [])
                before = [x.copy() for x in old]
                latest = update(srv, state, raw.copy(), screen, query)
                sample = [style, seed, step, op]
                check("W03_immutable_snapshot", before == old, sample)
                check("W04_delta_replay", screen == latest, sample)
                full = {"lines": [x.copy() for x in raw]}
                srv.postprocess_payload(full)
                check(
                    "W05_equal_sources",
                    [x["text"] for x in latest] == [x["text"] for x in full["lines"]],
                    sample,
                )
                check(
                    "T05_exact_pairs",
                    all(not x.get("translation") or x["translation"] == "OK " + x["text"] for x in latest),
                    sample,
                )


async def congestion(srv, tmp):
    srv.journal = LiveSessionJournal(tmp / "queue.jsonl")
    with patch.object(srv, "ASR_REFINE", False):
        for depth, limit, live in it.product((5, 25, 300), (1, 2, 4), (False, True)):
            rows = [row(i) for i in range(depth)]
            if live:
                rows[-1]["text"] = "这句正在识别"
            state = srv.SessionState(epoch=srv.journal.next_session_epoch())
            update(srv, state, rows, [], {})
            called = []

            async def translate(src, *args, **kwargs):
                called.append(src)
                await asyncio.sleep(0)
                return "checking"

            with (
                patch.object(srv, "translate_one", translate),
                patch.object(srv, "MT_MAX_CONCURRENCY", limit),
            ):
                srv.schedule_translations(state.active_frame(), state, speech_offset=state.fixed_speech)
                srv.flush_pending_debounce(state)
                await asyncio.gather(*state.inflight)
                srv._cancel_debounce(state)
                check(
                    "T15_live_and_oldest_share_batch",
                    rows[-1]["text"] in called
                    and rows[0]["text"] in called
                    and len(called) <= max(2, limit),
                    [depth, limit, live, len(called), called[:2]],
                )

    for failure in ("", "   ", "\n", RuntimeError("offline")):
        for threshold in (1, 3, 5):
            with (
                patch.object(srv, "mt_state", srv.MTState()),
                patch.object(srv, "CIRCUIT_THRESHOLD", threshold),
                patch.object(srv, "MT_RETRIES", 0),
                patch.object(srv, "_mt_client", AsyncMock()) as client,
                patch.object(srv, "log"),
            ):
                response = Mock()
                response.json.return_value = {"choices": [{"message": {"content": failure}}]}
                if isinstance(failure, Exception):
                    client.post.side_effect = failure
                else:
                    client.post.return_value = response
                for _ in range(threshold + 2):
                    await srv.translate_one("进度确认。", "英语")
                check(
                    "T16_failed_results_pause_retries",
                    srv.mt_state.degraded
                    and srv.mt_state.failed == threshold
                    and client.post.await_count == threshold
                    and srv.mt_state.ok == 0,
                    [repr(failure), threshold, client.post.await_count],
                )
                srv.mt_state.degraded_until = 0
                client.post.side_effect = None
                response.json.return_value = {"choices": [{"message": {"content": "Confirmed."}}]}
                client.post.return_value = response
                result = await srv.translate_one("进度确认。", "英语")
                check(
                    "T17_recovery",
                    result == "Confirmed."
                    and not srv.mt_state.degraded
                    and srv.mt_state.consecutive_failures == 0,
                    [repr(failure), threshold],
                )


async def async_results(srv, tmp):
    async def identity(s, *args, **kw):
        await asyncio.sleep(0)
        return "translated " + s

    srv.journal = LiveSessionJournal(tmp / "end.jsonl")
    with patch.object(srv, "translate_one", identity), patch.object(srv, "ASR_REFINE", False):
        for n in (1, 2, 3, 4, 5, 9, 17, 25):
            state = srv.SessionState(epoch=srv.journal.next_session_epoch())
            update(srv, state, [row(i) for i in range(n)], [], {})
            await srv._finish_translations(state)
            speech = state.latest_payload["lines"]
            check(
                "T06_stop_drains_batches",
                len(speech) == n and all(x.get("translation") == "translated " + x["text"] for x in speech),
                n,
            )
        for changed in ("不", "还没", "取消", "改为", "5"):
            state = srv.SessionState(epoch=srv.journal.next_session_epoch())
            raw = dict(row(0), text="项目支出5")
            current = dict(raw, text=raw["text"] + changed + "元")
            update(srv, state, [raw], [], {})
            ctx = srv._build_task_context(
                raw, 0, raw["text"], srv._get_glossary_snapshot(), srv.TARGET_LANG_FULL, is_committed=False
            )
            work = asyncio.create_task(srv._translate_task(raw["text"], state, ctx=ctx, allow_refine=False))
            await asyncio.sleep(0)
            update(srv, state, [current], [], {})
            await work
            srv._update_frame(state, srv._refresh_frame(state))
            saved = srv.journal.all_records()[-1]
            check(
                "T07_stale_draft_not_persisted",
                not saved["dst"] and saved["src"] == current["text"],
                changed,
            )
        for n in (3, 8, 19):
            state = srv.SessionState(epoch=srv.journal.next_session_epoch())
            with patch.object(srv, "CACHE_MAX", n):
                for i in range(3 * n):
                    src = f"Different phrase {i}"
                    ctx = srv._build_task_context(
                        row(i), i, src, srv._get_glossary_snapshot(), "英语", is_committed=True
                    )
                    await srv._translate_task(src, state, ctx=ctx, allow_refine=False)
                check(
                    "T08_same_language_cache_bounded",
                    len(state.text_translations) == n
                    and state.text_translations.get(ctx.text_key) == ("", ""),
                    [n, len(state.text_translations)],
                )


def evaluate():
    properties.clear()
    with tempfile.TemporaryDirectory(prefix="caption-property-") as path:
        tmp = Path(path)
        with patch.dict(
            os.environ, {"LIVE_JOURNAL_FILE": str(tmp / "initial.jsonl"), "HF_HUB_OFFLINE": "1"}
        ):
            srv = _load_server_module()
            srv.FAST_LIVE = True
            srv.TARGET_LANG_FULL = "英语"
            srv.SKIP_SAME_LANG = True
            srv.ASR_LANG = "auto"
            finite_model()
            warmup(srv)
            inputs()
            forms_and_terms(tmp)
            semantics(srv)
            records(srv, tmp)
            long_records(tmp)
            revisions(srv, tmp)
            backlog(srv, tmp)
            unpunctuated(srv, tmp)
            alias_safety(srv, tmp)
            asyncio.run(async_results(srv, tmp))
            asyncio.run(congestion(srv, tmp))
    return dict(properties)


def main():
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
    return int(any(s["failures"] for s in properties.values()))


if __name__ == "__main__":
    raise SystemExit(main())
