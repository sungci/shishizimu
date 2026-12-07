"""
Hy MT3 subtitle - acceptance test suite (AI quality + latency).

Runs against the local llama-server OpenAI-compatible endpoint.
No ASR required: tests the MT link directly, then reports pass/fail per contract.

Usage:
    python 07_acceptance.py
    python 07_acceptance.py --url http://127.0.0.1:8080/v1/chat/completions --json report.json
"""
import argparse
import json
import re
import sys
import time
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8080/v1/chat/completions"
TARGET = "英语"
TERMS = ["法力涌动 翻译成 Mana Surge", "冷却缩减 翻译成 Cooldown Reduction"]

# (id, source, expected_keywords, min_length_ratio, category)
# Each expected_keyword item can be a str or tuple[str, ...] of acceptable variants.
SAMPLES = [
    ("TC-01", "今天天气真好。", [("weather",), ("nice", "good", "fine")], 0.3, "daily"),
    ("TC-02", "明天下午三点开会，请准时参加。", [("3", "three"), ("meeting",)], 0.3, "daily"),
    ("TC-03", "法力涌动和冷却缩减都需要调整。", [("Mana Surge",), ("Cooldown Reduction",)], 0.3, "glossary"),
    ("TC-04", "这个方案的营收增长了百分之二十。", [("20", "twenty"), ("revenue",)], 0.3, "number"),
    ("TC-05", "我们需要在下季度之前完成产品发布。", [("quarter",), ("product",), ("launch", "release")], 0.3, "long"),
    ("TC-06", "请把这份报告发给张伟。", [("Zhang Wei",), ("report",)], 0.3, "name"),
    ("TC-07", "服务器响应时间超过预期，需要排查。", [("server",), ("response",)], 0.3, "daily"),
    ("TC-08", " Thanks for joining today's call.", [("thanks", "thank you"), ("joining",)], 0.3, "en_source"),
    ("TC-09", "我觉得这个想法很有意思。", [("idea",), ("interesting",)], 0.3, "daily"),
    ("TC-10", "数据已经同步完成，可以开始了。", [("data",), ("sync", "synchroniz"), ("start", "begin")], 0.3, "daily"),
    ("TC-11", "如果明天下雨，会议就改到线上。", [("rain", "rains"), ("online",), ("meeting",)], 0.3, "conditional"),
    ("TC-12", "", [], 0.0, "empty_boundary"),
]

BAD_PREFIX = re.compile(r"^(翻译如下|译文|注[:：]|说明[:：]|Translation\s*:|Note\s*:)", re.I)


def call_mt(url: str, source: str, timeout: float) -> tuple[str, float]:
    if not source or not source.strip():
        return "", 0.0
    prompt = ("参考下面的翻译：\n" + "\n".join(TERMS) + "\n" +
              f"将以下文本翻译为{TARGET}，注意只需要输出翻译后的结果，不要额外解释：\n" + source)
    body = json.dumps({
        "model": "hy-mt3",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7, "top_p": 0.6, "max_tokens": 128, "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    with opener.open(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    latency = (time.perf_counter() - t0) * 1000
    return data["choices"][0]["message"]["content"].strip(), latency


def _keyword_matched(item, lowered_translation: str) -> bool:
    if isinstance(item, (tuple, list)):
        return any(opt.lower() in lowered_translation for opt in item)
    return str(item).lower() in lowered_translation


def evaluate(case, translation, latency, latency_threshold, model_desc):
    cid, source, keywords, ratio, category = case
    checks = {}
    if category == "empty_boundary":
        checks["no_crash"] = True
        checks["empty_output"] = (translation == "")
        passed = all(checks.values())
        return {"id": cid, "category": category, "source": source, "translation": translation,
                "latency_ms": round(latency, 1), "checks": checks, "pass": passed}

    lowered = translation.lower()
    checks["non_empty"] = bool(translation)
    checks["no_explanation"] = not bool(BAD_PREFIX.match(translation))
    checks["length_floor"] = len(translation) >= len(source) * ratio
    checks["keywords_present"] = all(_keyword_matched(k, lowered) for k in keywords)
    checks["latency_ok"] = latency <= latency_threshold
    passed = all(checks.values())
    return {"id": cid, "category": category, "source": source, "translation": translation,
            "latency_ms": round(latency, 1), "checks": checks, "pass": passed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--latency-threshold", type=float, default=1500.0,
                    help="MT single-sentence P95 threshold in ms (contract: 1500)")
    ap.add_argument("--json", default="", help="write full report to this file")
    args = ap.parse_args()

    print("Hy MT3 acceptance suite")
    print(f"  endpoint : {args.url}")
    print(f"  target   : {TARGET}   latency threshold: {args.latency_threshold:.0f} ms")
    print("-" * 72)

    results = []
    for case in SAMPLES:
        try:
            translation, latency = call_mt(args.url, case[1], args.timeout)
            result = evaluate(case, translation, latency, args.latency_threshold, "hy-mt3-1.8b-q4km")
        except Exception as exc:
            result = {"id": case[0], "category": case[4], "source": case[1],
                      "translation": "", "latency_ms": 0,
                      "error": str(exc), "pass": False}
        results.append(result)
        flag = "PASS" if result["pass"] else "FAIL"
        print(f"[{flag}] {result['id']:6} {result.get('latency_ms', 0):7.1f}ms  "
              f"{case[1][:26]:<28} -> {result.get('translation', '')[:40]}")
        if not result["pass"] and "checks" in result:
            failed = [k for k, v in result["checks"].items() if not v]
            print(f"         failed checks: {', '.join(failed)}")
        if "error" in result:
            print(f"         error: {result['error'][:80]}")

    passed = sum(1 for r in results if r["pass"])
    total = len(results)
    latencies = sorted(r["latency_ms"] for r in results if r["latency_ms"] > 0)
    p50 = latencies[len(latencies) // 2] if latencies else 0
    p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0

    print("-" * 72)
    print(f"Result: {passed}/{total} passed ({passed / total * 100:.1f}%)")
    print(f"MT latency  P50={p50:.1f}ms  P95={p95:.1f}ms")
    print("Contract: term consistency 100%, no-explanation 100%, P95 <= 1500ms")

    if args.json:
        report = {"summary": {"passed": passed, "total": total,
                              "p50_ms": round(p50, 1), "p95_ms": round(p95, 1)},
                  "results": results}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"Report written: {args.json}")

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
