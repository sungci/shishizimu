"""国内外并发测速竞速与下载通道自动择优单元测试。"""
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests._bootstrap import ROOT, complete_hf_snapshot

sys.path.insert(0, str(ROOT))

import core.net_speed as net_speed  # noqa: E402
import core.portable as portable  # noqa: E402
import download_model  # noqa: E402


class TestNetSpeedRacing(unittest.TestCase):
    def test_mirror_ignoring_range_falls_back_to_full_download(self):
        payload = b"AAAABBBBCCCC"

        class Response(io.BytesIO):
            status = 200
            headers = {"Content-Length": str(len(payload)), "Accept-Ranges": "bytes"}

            def geturl(self):
                return "https://example.invalid/model.gguf"

        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(download_model, "_CHUNK_SIZE", 4), \
             mock.patch.object(download_model, "_MULTIPART_MIN_BYTES", 4), \
             mock.patch("urllib.request.urlopen", side_effect=lambda *a, **kw: Response(payload)):
            result = download_model.download_from_url(
                "test", "https://example.invalid/model.gguf", Path(tmp), "fixture.gguf", workers=2,
            )
            self.assertIsNotNone(result)
            self.assertEqual(result.read_bytes(), payload)
            self.assertFalse(result.with_suffix(".gguf.part.json").exists())

    def test_normalize_download_source(self):
        self.assertEqual(net_speed.normalize_download_source(None), "auto")
        self.assertEqual(net_speed.normalize_download_source("auto"), "auto")
        self.assertEqual(net_speed.normalize_download_source("mirror"), "mirror")
        self.assertEqual(net_speed.normalize_download_source("official"), "official")
        self.assertEqual(net_speed.normalize_download_source(True), "mirror")
        self.assertEqual(net_speed.normalize_download_source(False), "official")

    def test_race_endpoints_adapts_to_china_vs_overseas_throughput(self):
        candidates = [
            ("HuggingFace 官方", "https://huggingface.co/repo/resolve/main/model.gguf"),
            ("HF-Mirror 国内镜像", "https://hf-mirror.com/repo/resolve/main/model.gguf"),
            ("魔搭 ModelScope", "https://modelscope.cn/models/repo/resolve/master/model.gguf"),
        ]

        # 场景 A：国内无代理网络（魔搭最快 8 MB/s，HF-Mirror 次之，官方超时失败）
        def china_probe(name, url, **_kw):
            if "modelscope" in url:
                return net_speed.ProbeResult(name, url, True, 45.0, 8 * 1024 * 1024)
            if "hf-mirror" in url:
                return net_speed.ProbeResult(name, url, True, 90.0, 3 * 1024 * 1024)
            return net_speed.ProbeResult(name, url, False, 3500.0, 0.0, "timeout")

        with mock.patch.object(net_speed, "probe_url", side_effect=china_probe):
            res_cn = net_speed.race_endpoints(candidates, mode="auto", probe_throughput=True)
        self.assertEqual([r.name for r in res_cn], ["魔搭 ModelScope", "HF-Mirror 国内镜像", "HuggingFace 官方"])

        # 场景 B：海外/高带宽国际网络（HuggingFace 官方 40 MB/s，国内镜像极慢）
        def overseas_probe(name, url, **_kw):
            if "huggingface.co" in url:
                return net_speed.ProbeResult(name, url, True, 18.0, 40 * 1024 * 1024)
            if "hf-mirror" in url:
                return net_speed.ProbeResult(name, url, True, 320.0, 0.2 * 1024 * 1024)
            return net_speed.ProbeResult(name, url, False, 3500.0, 0.0, "timeout")

        with mock.patch.object(net_speed, "probe_url", side_effect=overseas_probe):
            res_us = net_speed.race_endpoints(candidates, mode="auto", probe_throughput=True)
        self.assertEqual(res_us[0].name, "HuggingFace 官方")

    def test_select_fastest_urls_latency_and_forced_modes(self):
        cands = [
            ("清华 PyPI 镜像", "https://pypi.tuna.tsinghua.edu.cn/simple"),
            ("PyPI 官方", "https://pypi.org/simple"),
            ("阿里云 PyPI 镜像", "https://mirrors.aliyun.com/pypi/simple"),
        ]

        def overseas_latency(name, url, **_kw):
            lat = 12.0 if "pypi.org" in url else 260.0
            return net_speed.ProbeResult(name, url, True, lat)

        with mock.patch.object(net_speed, "probe_url", side_effect=overseas_latency):
            auto_urls = net_speed.select_fastest_urls(cands, mode="auto", probe_throughput=False)
        self.assertEqual(auto_urls[0], "https://pypi.org/simple")

        mirror_urls = net_speed.select_fastest_urls(cands, mode="mirror")
        self.assertIn("tuna.tsinghua", mirror_urls[0])
        official_urls = net_speed.select_fastest_urls(cands, mode="official")
        self.assertEqual(official_urls[0], "https://pypi.org/simple")

    def test_download_model_select_routes_overseas_winner(self):
        def fake_race(cands, **_kw):
            return [
                net_speed.ProbeResult(n, u, True, 20.0 if "huggingface.co" in u else 300.0, 30_000_000 if "huggingface.co" in u else 500_000)
                for n, u in reversed(cands)
            ]

        with mock.patch.object(download_model, "race_endpoints", side_effect=fake_race):
            routes = download_model._select_download_routes(
                "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
                "qwen2.5-1.5b-instruct-q4_k_m.gguf",
                "auto",
                refine_tier="1.5b",
            )
        self.assertEqual(len(routes), 3)
        self.assertEqual(routes[0][0], "魔搭 ModelScope")

    def test_download_model_includes_modelscope_for_mt_tiers(self):
        for tier, repo, fname in [
            ("1.8b", "tencent/Hy-MT3-1.8B-GGUF", "Hy-MT3-1.8B-Q4_K_M.gguf"),
            ("7b", "tencent/Hy-MT3-7B-GGUF", "Hy-MT3-7B-Q4_K_M.gguf"),
        ]:
            routes = download_model._select_download_routes(repo, fname, "mirror", tier=tier)
            self.assertEqual(len(routes), 3)
            self.assertEqual(routes[0][0], "魔搭 ModelScope")
            self.assertIn(f"Tencent-Hunyuan/Hy-MT3-{tier.upper()}-GGUF", routes[0][1])

    def test_download_from_url_multirange_and_resume(self):
        payload = bytes((i % 251) for i in range(4096))

        class _RangeResp:
            def __init__(self, status: int, data: bytes, headers: dict[str, str], url: str):
                self.status = status
                self._data = data
                self._pos = 0
                self.headers = headers
                self._url = url

            def geturl(self):
                return self._url

            def read(self, n=-1):
                if self._pos >= len(self._data):
                    return b""
                if n is None or n < 0:
                    chunk = self._data[self._pos:]
                    self._pos = len(self._data)
                    return chunk
                chunk = self._data[self._pos:self._pos + n]
                self._pos += len(chunk)
                return chunk

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        def fake_urlopen(req, timeout=30):
            rng = req.headers.get("Range")
            cdn = "https://cdn.example.invalid/file.gguf"
            if not rng:
                return _RangeResp(
                    200,
                    payload,
                    {"Content-Length": str(len(payload)), "Accept-Ranges": "bytes"},
                    cdn,
                )
            spec = rng.split("=", 1)[1]
            s_str, e_str = spec.split("-", 1)
            s = int(s_str)
            e = int(e_str) if e_str else len(payload) - 1
            return _RangeResp(
                206,
                payload[s:e + 1],
                {
                    "Content-Length": str(e - s + 1),
                    "Content-Range": f"bytes {s}-{e}/{len(payload)}",
                    "Accept-Ranges": "bytes",
                },
                cdn,
            )

        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(download_model, "_MULTIPART_MIN_BYTES", 2048), \
             mock.patch.object(download_model, "_CHUNK_SIZE", 1024), \
             mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = Path(tmp)
            got = download_model.download_from_url(
                "魔搭 ModelScope",
                "https://www.modelscope.cn/models/Tencent-Hunyuan/Hy-MT3-1.8B-GGUF/resolve/master/Hy-MT3-1.8B-Q4_K_M.gguf",
                out,
                "Hy-MT3-1.8B-Q4_K_M.gguf",
                interval_sec=10.0,
                workers=4,
            )
            self.assertEqual(got, out / "Hy-MT3-1.8B-Q4_K_M.gguf")
            self.assertEqual(got.read_bytes(), payload)
            self.assertFalse((out / "Hy-MT3-1.8B-Q4_K_M.gguf.part").exists())
            self.assertFalse((out / "Hy-MT3-1.8B-Q4_K_M.gguf.part.json").exists())

            # 模拟中断后断点续传（仅第 0、2 块完成）
            part = out / "resume.gguf.part"
            part.write_bytes(b"\x00" * len(payload))
            with open(part, "r+b") as fh:
                fh.seek(0)
                fh.write(payload[:1024])
                fh.seek(2048)
                fh.write(payload[2048:3072])
            download_model._save_part_state(out / "resume.gguf.part.json", len(payload), 1024, {0, 2})

            seen_ranges: list[str] = []

            def tracking_urlopen(req, timeout=30):
                seen_ranges.append(req.headers.get("Range", ""))
                return fake_urlopen(req, timeout=timeout)

            with mock.patch("urllib.request.urlopen", side_effect=tracking_urlopen):
                got2 = download_model.download_from_url(
                    "魔搭 ModelScope",
                    "https://www.modelscope.cn/models/file.gguf",
                    out,
                    "resume.gguf",
                    interval_sec=10.0,
                    workers=3,
                )
            self.assertEqual(got2, out / "resume.gguf")
            self.assertEqual(got2.read_bytes(), payload)
            self.assertIn("bytes=1024-2047", seen_ranges)
            self.assertIn("bytes=3072-4095", seen_ranges)
            self.assertNotIn("bytes=2048-3071", seen_ranges)

    def test_ensure_asr_model_cached_uses_raced_overseas_endpoint(self):
        from core.paths import hf_repo_dir_name

        with tempfile.TemporaryDirectory() as tmp:
            inst = Path(tmp) / "app"
            inst.mkdir()
            captured_envs: list[dict] = []

            def fake_stream(cmd, log, env=None, cwd=None):
                captured_envs.append(dict(env or {}))
                snap = inst / "models" / ".cache" / "huggingface" / "hub" / hf_repo_dir_name("small") / "snapshots" / "r1"
                snap.mkdir(parents=True, exist_ok=True)
                complete_hf_snapshot(snap)
                (snap / "model.bin").write_bytes(b"ok")
                return 0

            with mock.patch.object(portable, "hf_hub_cache_dir", return_value=inst / "host_empty"), \
                 mock.patch.object(portable, "race_endpoints", return_value=[
                     net_speed.ProbeResult("HuggingFace 官方", "https://huggingface.co/Systran/faster-whisper-small/resolve/main/model.bin", True, 15.0, 20_000_000),
                     net_speed.ProbeResult("HF-Mirror 国内镜像", "https://hf-mirror.com/Systran/faster-whisper-small/resolve/main/model.bin", True, 200.0, 500_000),
                 ]), \
                 mock.patch.object(portable, "_stream_cmd", side_effect=fake_stream):
                ok = portable.ensure_asr_model_cached("python.exe", inst, inst, "small", mirror_mode="auto")

            self.assertTrue(ok)
            self.assertEqual(captured_envs[0]["HF_ENDPOINT"], portable.HF_OFFICIAL)


if __name__ == "__main__":
    unittest.main()
