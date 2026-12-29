"""03_server.py FastAPI 端点、WebSocket 契约、异步回填与熔断集成测试。

用 TestClient + mock 的 TranscriptionEngine/AudioProcessor/httpx，
不加载真实 X-ASR 或 HY-MT 即可验证服务端行为。
"""
import asyncio
import json
import importlib.util
import sys
import tempfile
import unittest
from core import APP_DISPLAY_NAME
from pathlib import Path
from unittest import mock

from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))


def _deps_available() -> bool:
    return all(
        importlib.util.find_spec(name) is not None
        for name in ("fastapi", "httpx", "numpy", "starlette")
    )


def _load_server_module():
    spec = importlib.util.spec_from_file_location("server03", str(ROOT / "03_server.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _FakeResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def to_dict(self) -> dict:
        return dict(self._payload)


class _FakeAudioProcessor:
    scripted_frames: list[dict] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.received_chunks: list[bytes] = []
        self.cleaned = False

    async def create_tasks(self):
        async def _gen():
            for frame in self.scripted_frames:
                yield _FakeResponse(frame)
        return _gen()

    async def process_audio(self, data: bytes):
        self.received_chunks.append(data)

    async def cleanup(self):
        self.cleaned = True


@unittest.skipUnless(_deps_available(), "fastapi/httpx/numpy not installed")
class TestServerApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = _load_server_module()
        from fastapi.testclient import TestClient
        cls.TestClient = TestClient

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.terms_path = Path(self._tmp.name) / "terms.txt"
        self.terms_path.write_text("法力涌动\tMana Surge\t技能\n", encoding="utf-8")

        self.srv.TERMS_FILE = str(self.terms_path)
        self.srv.GLOSSARIES_DIR = str(ROOT / "glossaries")
        self.srv.ACTIVE_GLOSSARY = self.srv.DEFAULT_GLOSSARY_ID
        self.srv._glossary_override = False
        self.srv._terms_source_key = None
        self.srv._terms_mtime = 0.0
        self.srv._terms_prompt = ""
        self.srv.ACCESS_TOKEN = ""
        self.srv.TARGET_LANG_FULL = "英语"
        self.srv.ASR_LANG = "auto"
        self.srv.ASR_MODEL = "x-asr-160"
        # Replay archived WLK frames in their original conservative decoding mode.
        self.srv.FAST_LIVE = False
        self.srv.MT_STREAM = False
        self.srv.AUDIO_DENOISE = True
        self.srv.AUDIO_AGC = True
        self.srv.SIMPLIFY_ZH = True
        self.srv.SKIP_SAME_LANG = True
        self.srv.MAX_SESSIONS = 2
        self.srv.sessions = 0
        self.srv._latest_broadcast = {}
        self.srv._latest_desktop = {}
        self.srv._watchers.clear()
        self.srv.MT_DEBOUNCE = 0.0
        self.srv.CIRCUIT_THRESHOLD = 3
        self.srv.CIRCUIT_COOLDOWN = 60.0
        self.srv.MT_RETRIES = 0
        self.srv.mt_state = self.srv.MTState()
        self.tmp_dir = Path(self._tmp.name)
        self.srv.journal = self.srv.LiveSessionJournal(self.tmp_dir / ".live_session.jsonl")
        _FakeAudioProcessor.scripted_frames = []

    def _make_client(self, mt_handler=None):
        srv = self.srv
        mock_client = mock.AsyncMock()
        if mt_handler is not None:
            mock_client.post.side_effect = mt_handler
        else:
            resp = mock.MagicMock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {
                "choices": [{"message": {"content": "The weather is nice."}}]
            }
            mock_client.post.return_value = resp

        p_engine = mock.patch.object(srv, "TranscriptionEngine", return_value=object())
        p_proc = mock.patch.object(srv, "AudioProcessor", _FakeAudioProcessor)
        p_httpx = mock.patch.object(srv.httpx, "AsyncClient", return_value=mock_client)
        p_engine.start()
        p_proc.start()
        p_httpx.start()
        self.addCleanup(p_engine.stop)
        self.addCleanup(p_proc.stop)
        self.addCleanup(p_httpx.stop)
        return self.TestClient(srv.app, base_url="http://localhost:8000"), mock_client

    def test_health_metrics_and_subtitle(self):
        client, _ = self._make_client()
        with client:
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            body = h.json()
            self.assertTrue(body["engine"])
            self.assertEqual(body["status"], "ok")
            self.assertEqual(body, json.loads(asyncio.run(self.srv.health()).body))

            m = client.get("/metrics")
            self.assertEqual(m.status_code, 200)
            self.assertIn("mt_latency_p95_ms", m.json())

            sub = client.get("/subtitle")
            self.assertEqual(sub.status_code, 200)
            self.assertIn(APP_DISPLAY_NAME, sub.text)
            self.assertIn("mt_degraded", sub.text)

    def test_local_subtitle_page_establishes_write_session(self):
        client, _ = self._make_client()
        with client:
            self.assertEqual(client.post("/config", json={}).status_code, 401)
            page = client.get("/subtitle")
            cookie = page.headers.get("set-cookie", "").lower()
            self.assertIn("httponly", cookie)
            self.assertIn("samesite=strict", cookie)
            self.assertEqual(client.post("/config", headers={"Origin": "https://example.org"},
                                         json={"denoise": False}).status_code, 401)
            self.assertEqual(client.post("/config", headers={"Sec-Fetch-Site": "cross-site"},
                                         json={"denoise": False}).status_code, 401)
            response = client.post(
                "/config",
                headers={"Origin": "http://localhost:8000", "Sec-Fetch-Site": "same-origin"},
                json={"denoise": False},
            )
            self.assertEqual(response.status_code, 200)

    def test_local_web_session_only_authenticates_managed_loopback_websockets(self):
        from starlette.websockets import WebSocketDisconnect

        srv = self.srv
        srv.ACCESS_TOKEN = "test-api"
        origin = "http://127.0.0.1:17861"
        backend = "http://127.0.0.1:8000"
        web_session = {"SHISHIZIMU_WEB_ORIGIN": origin, "SHISHIZIMU_WEB_SESSION": "test-web"}
        headers = {"Origin": origin, "Cookie": "ssz_web_17861=test-web"}
        client, _ = self._make_client()
        with mock.patch.dict("os.environ", web_session), client, \
                self.TestClient(srv.app, base_url=backend, client=("127.0.0.1", 53900)) as local:
            with local.websocket_connect("/watch", headers=headers):
                pass
            with local.websocket_connect("/asr", headers=headers) as ws:
                self.assertEqual(ws.receive_json()["type"], "config")
                ws.send_bytes(b"")
                while ws.receive_json().get("type") != "ready_to_stop":
                    pass
            self.assertEqual(local.post("/config", headers={**headers, "Origin": backend}, json={}).status_code, 401)
            for peer, sent, env in (
                (client, headers, {}),
                (local, {"Origin": origin}, {}),
                (local, {"Cookie": headers["Cookie"]}, {}),
                (local, {**headers, "Origin": origin + "0"}, {}),
                (local, {**headers, "Cookie": "ssz_web_17861=wrong"}, {}),
                (local, {**headers, "Cookie": "ssz_web_8000=test-web"}, {}),
                (local, {**headers, "Cookie": "ssz_web=test-web"}, {}),
                (local, headers, {"SHISHIZIMU_WEB_ORIGIN": ""}),
                (local, headers, {"SHISHIZIMU_WEB_SESSION": ""}),
            ):
                with mock.patch.dict("os.environ", env), self.assertRaises(WebSocketDisconnect) as error:
                    with peer.websocket_connect("/watch", headers=sent):
                        pass
                self.assertEqual(error.exception.code, 4401)
            with local.websocket_connect("/watch", headers={"Authorization": "Bearer test-api"}):
                pass

    def test_clear_during_capture_only_journals_subsequent_lines(self):
        import asyncio

        old = {"speaker": 1, "start": "0:00:01", "end": "0:00:02", "text": "First item."}
        new = {"speaker": 1, "start": "0:00:03", "end": "0:00:04", "text": "Second item."}

        class Capture(_FakeAudioProcessor):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.frames = asyncio.Queue()
                self.lines = []

            async def process_audio(self, data):
                if data:
                    self.lines.append((old, new)[len(self.lines)])
                    await self.frames.put(_FakeResponse({"lines": [dict(line) for line in self.lines]}))
                else:
                    await self.frames.put(None)

            async def create_tasks(self):
                async def frames():
                    while (frame := await self.frames.get()) is not None:
                        yield frame
                return frames()

        client, _ = self._make_client()
        with mock.patch.object(self.srv, "AudioProcessor", Capture), client:
            client.get("/subtitle")
            with client.websocket_connect("/asr") as ws:
                self.assertEqual(ws.receive_json()["type"], "config")
                ws.send_bytes(b"\x00\x00")
                self.assertEqual(ws.receive_json()["lines"][0]["text"], old["text"])
                self.assertEqual(client.post("/journal/clear").status_code, 200)
                ws.send_bytes(b"\x00\x00")
                ws.send_bytes(b"")
                while (frame := ws.receive_json()).get("type") != "ready_to_stop":
                    if any(line.get("text") == new["text"] for line in frame.get("lines", [])):
                        self.assertEqual([line["text"] for line in frame["lines"]], [new["text"]])
            self.assertEqual([row["src"] for row in self.srv.journal.all_records()], [new["text"]])

    def test_export_does_not_append_subtitle_display_groups(self):
        journal = self.srv.journal
        journal.upsert_payload_lines(journal.next_session_epoch(), [
            {"speaker": 1, "start": 1, "end": 2, "text": "First item."},
            {"speaker": 1, "start": 3, "end": 4, "text": "Second item."},
        ])
        rows = journal.resolve_export_records([{"src": "First item. Second item.", "time": ""}])
        self.assertEqual([row["src"] for row in rows], ["First item.", "Second item."])

    def test_terms_get_post_delete_and_auth(self):
        self.srv.ACCESS_TOKEN = "secret123"
        client, _ = self._make_client()
        with client:
            r_get = client.get("/terms")
            self.assertEqual(r_get.status_code, 200)
            self.assertEqual(len(r_get.json()["entries"]), 1)

            # Missing token rejected
            self.assertEqual(
                client.post("/terms", json={"src": "大招", "dst": "Ultimate"}).status_code,
                401,
            )
            # Tab/newline injection rejected
            self.assertEqual(
                client.post("/terms?token=secret123",
                            json={"src": "坏\t词", "dst": "bad"}).status_code,
                400,
            )
            # Valid POST + reload
            r_post = client.post("/terms?token=secret123",
                                 json={"src": "大招", "dst": "Ultimate"})
            self.assertEqual(r_post.status_code, 200)
            self.assertEqual(r_post.json()["count"], 2)
            self.assertIn("Ultimate", client.get("/terms").json()["prompt_prefix"])

            # DELETE via Bearer header
            r_del = client.request(
                "DELETE", "/terms",
                headers={"Authorization": "Bearer secret123"},
                json={"src": "大招"},
            )
            self.assertEqual(r_del.status_code, 200)
            self.assertEqual(r_del.json()["removed"], 1)
            self.assertEqual(len(client.get("/terms").json()["entries"]), 1)

    def test_scene_is_full_and_old_priority_payload_cannot_change_order(self):
        srv = self.srv
        gdir = Path(self._tmp.name) / "scenes"
        gdir.mkdir()
        text = "# @categories: enabled\n道岔\tTurnout\t轨道\n桥墩\tPier\t桥涵\n隧道\tTunnel\t隧道\n"
        (gdir / "铁道工程.txt").write_text(text, "utf-8")
        (gdir / "AI.txt").write_text("# @categories: enabled\n神经网络\tneural network\t算法\n", "utf-8")
        srv.GLOSSARIES_DIR = str(gdir)
        srv.TERMS_FILE = srv._DEFAULT_TERMS_FILE
        client, _ = self._make_client()
        with client:
            client.get("/subtitle")
            catalog = client.get("/glossaries").json()
            self.assertEqual([r["id"] for r in catalog["glossaries"]], ["铁道工程", "AI", "none"])
            self.assertNotIn("specialties", catalog)
            self.assertNotIn("categories", catalog["glossaries"][0])
            before = srv._get_glossary_snapshot()
            # A previously opened 3.2 page may still send its old setting.
            body = {"glossary": "铁道工程", "specialties": ["轨道", "桥涵"]}
            response = client.post("/config", json=body).json()
            self.assertEqual(response["glossary_count"], 3)
            self.assertNotIn("specialties", response)
            self.assertIs(before.entries.lookup, srv._get_glossary_snapshot().entries.lookup)
            self.assertEqual(srv._text_cache_key("隧道")[1], before.cache_version)
            self.assertIn("Tunnel", srv.get_terms_prompt("隧道"))
            srv._reload_glossary_if_needed(force=True)
            for url in ("/health", "/config", "/terms", "/glossaries"):
                self.assertNotIn("specialties", client.get(url).json())
            self.assertEqual(client.post("/config", json={"glossary": "AI"}).json()["glossary_count"], 1)
            self.assertEqual(client.post("/config", json={"glossary": "铁道工程"}).json()["glossary_count"], 3)
            self.assertEqual((gdir / "铁道工程.txt").read_text("utf-8"),text)

    def test_legacy_traffic_scene_opens_full_table(self):
        srv = self.srv
        gdir = Path(self._tmp.name) / "scoped"
        gdir.mkdir()
        table = gdir / "交通工程.txt"
        table.write_text("# @categories: enabled\n道岔\tTurnout\t轨道\n桥墩\tPier\t桥涵\n", "utf-8")
        srv.GLOSSARIES_DIR = str(gdir)
        srv.TERMS_FILE = srv._DEFAULT_TERMS_FILE
        srv.ACTIVE_GLOSSARY = "交通工程"
        srv._glossary_override = False
        srv._terms_source_key = None
        srv.ACCESS_TOKEN = ""
        client, _ = self._make_client()
        with client:
            self.assertEqual(client.get("/subtitle").status_code, 200)
            system = client.get("/glossaries").json()
            self.assertEqual([x["count"] for x in system["glossaries"]], [2, 0])
            key_all = srv._text_cache_key("桥墩")
            response = client.post("/config", json={"glossary": "交通工程::轨道"}).json()
            self.assertEqual(response["glossary"], "交通工程")
            self.assertEqual(srv._text_cache_key("桥墩"), key_all)
            self.assertIn("Pier", srv.build_prompt("桥墩", "英语"))
            self.assertIn("Turnout", srv.build_prompt("道岔", "英语"))
            self.assertEqual(client.post("/terms", json={"src": "轨枕", "dst": "Sleeper"}).json()["count"], 3)
            self.assertEqual(client.get("/health").json()["glossary_count"], 3)
            self.assertIn("桥墩", table.read_text("utf-8"))

    def test_glossaries_listing_switching_and_cache_isolation(self):
        gdir = Path(self._tmp.name) / "glossaries"
        gdir.mkdir()
        (gdir / "交通工程.txt").write_text("# @name: 交通工程\n隧道\tTunnel\n路基\tSubgrade\n", encoding="utf-8")
        (gdir / "custom.csv").write_text("# @name: 自定义电力\n中文,英文\n牵引变电所,Traction substation\n", encoding="utf-8")
        self.srv.GLOSSARIES_DIR = str(gdir)
        self.srv.TERMS_FILE = self.srv._DEFAULT_TERMS_FILE
        self.srv.ACTIVE_GLOSSARY = "交通工程"
        self.srv._glossary_override = False
        self.srv._terms_source_key = None
        self.srv._terms_mtime = 0.0
        self.srv.ACCESS_TOKEN = ""

        client, _ = self._make_client()
        with client:
            # GET /subtitle establishes local write session cookie for POST /config
            self.assertEqual(client.get("/subtitle").status_code, 200)
            res = client.get("/glossaries")
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertEqual(data["active"], "交通工程")
            ids = [item["id"] for item in data["glossaries"]]
            self.assertEqual(ids[0], "交通工程")
            self.assertIn("custom", ids)
            self.assertEqual(ids[-1], "none")

            h = client.get("/health").json()
            self.assertEqual(h["glossary"], "交通工程")
            self.assertEqual(h["glossary_count"], 2)

            key_traffic = self.srv._text_cache_key("隧道贯通")
            self.assertIn("Tunnel", self.srv.build_prompt("隧道贯通", "英语"))

            sw = client.post("/config", json={"glossary": "none"})
            self.assertEqual(sw.status_code, 200)
            self.assertEqual(sw.json()["glossary"], "none")
            key_none = self.srv._text_cache_key("隧道贯通")
            self.assertNotEqual(key_traffic, key_none)
            self.assertNotIn("Tunnel", self.srv.build_prompt("隧道贯通", "英语"))

            sw2 = client.post("/config", json={"glossary": "custom"})
            self.assertEqual(sw2.status_code, 200)
            self.assertEqual(sw2.json()["glossary"], "custom")
            self.assertEqual(sw2.json()["glossary_name"], "自定义电力")
            self.assertIn("Traction substation", self.srv.build_prompt("牵引变电所投运", "英语"))

            # Unified CSV CRUD via /terms (append + parse + remove preserving comments/header)
            r_add_csv = client.post(
                "/terms",
                json={"src": "连续梁, 钢箱", "dst": 'Continuous, "box" girder', "note": "结构"},
            )
            self.assertEqual(r_add_csv.status_code, 200)
            self.assertEqual(r_add_csv.json()["count"], 2)
            r_get_csv = client.get("/terms").json()
            self.assertTrue(any(e["src"] == "连续梁, 钢箱" and e["dst"] == 'Continuous, "box" girder' for e in r_get_csv["entries"]))
            r_del_csv = client.request("DELETE", "/terms", json={"src": "牵引变电所"})
            self.assertEqual(r_del_csv.status_code, 200)
            self.assertEqual(r_del_csv.json()["removed"], 1)
            csv_raw = (gdir / "custom.csv").read_text(encoding="utf-8")
            self.assertIn("# @name: 自定义电力", csv_raw)
            self.assertIn("中文,英文", csv_raw)

    def test_hot_path_zero_file_io_over_320_lines_and_background_reload(self):
        import asyncio

        gdir = Path(self._tmp.name) / "glossaries_bg"
        gdir.mkdir()
        gfile = gdir / "交通工程.txt"
        gfile.write_text("# @name: 交通工程\n隧道\tTunnel\n", encoding="utf-8")
        self.srv.GLOSSARIES_DIR = str(gdir)
        self.srv.TERMS_FILE = self.srv._DEFAULT_TERMS_FILE
        self.srv.ACTIVE_GLOSSARY = "交通工程"
        self.srv._glossary_override = False
        self.srv._terms_source_key = None
        self.srv._terms_mtime = 0.0
        old_interval = self.srv.GLOSSARY_WATCH_INTERVAL
        self.srv.GLOSSARY_WATCH_INTERVAL = 0.05
        self.addCleanup(setattr, self.srv, "GLOSSARY_WATCH_INTERVAL", old_interval)

        client, _ = self._make_client()
        with client:
            state = self.srv.SessionState()
            lines = [{"speaker": 1, "start": f"0:00:{i:02d}", "text": f"第{i}句 隧道贯通"} for i in range(320)]
            payload = {"lines": lines}

            with mock.patch.object(self.srv.os.path, "getmtime", side_effect=AssertionError("unexpected stat on hot path")), \
                 mock.patch.object(self.srv, "load_glossary_file", side_effect=AssertionError("unexpected file read on hot path")):
                self.srv.fill_translations(payload, state)
                snap = self.srv._get_glossary_snapshot()
                self.assertEqual(snap.glossary_id, "交通工程")
                async def _check_sched():
                    # Verify schedule_translations runs cleanly with 0 stat/open calls
                    def _discard_task(coro):
                        coro.close()
                        return mock.MagicMock()

                    with mock.patch.object(self.srv.asyncio, "create_task", side_effect=_discard_task) as m_task:
                        self.srv.schedule_translations(payload, state)
                        self.assertGreater(m_task.call_count, 0)
                asyncio.run(_check_sched())

            # External edit should be picked up in background worker thread
            old_m = self.srv.os.path.getmtime(gfile)
            gfile.write_text("# @name: 交通工程\n隧道\tTunnel\n仰拱\tTunnel invert\n", encoding="utf-8")
            self.srv.os.utime(gfile, (old_m + 5, old_m + 5))
            deadline = __import__("time").monotonic() + 1.5
            while __import__("time").monotonic() < deadline:
                if len(self.srv._get_glossary_snapshot().entries) == 2:
                    break
                __import__("time").sleep(0.05)
            self.assertEqual(len(self.srv._get_glossary_snapshot().entries), 2)

    def test_stop_flush_uses_active_glossary_after_switch(self):
        import asyncio

        async def scenario():
            srv = self.srv
            srv._reload_glossary_if_needed(force=True)
            state = srv.SessionState()
            src = "还在讲话"
            line = {"speaker": 1, "start": "0:00:00", "text": src}
            old_key = srv._text_cache_key(src)

            with mock.patch.object(srv, "MT_DEBOUNCE", 1.0), \
                 mock.patch.object(srv, "ASR_REFINE", False), \
                 mock.patch.object(srv, "translate_one", return_value="Still speaking") as translate:
                srv.schedule_translations({"lines": [line]}, state)
                self.assertIsNotNone(state.pending_tail)

                switched, snapshot = srv._apply_glossary_switch_sync("none")
                self.assertTrue(switched)
                state.input_ended = True
                srv.flush_pending_debounce(state)
                await asyncio.gather(*state.inflight)

                translate.assert_awaited_once_with(src, srv.TARGET_LANG_FULL, snapshot=snapshot)
                self.assertEqual(state.text_translations[srv._text_cache_key(src)], ("Still speaking", ""))
                self.assertNotIn(old_key, state.text_translations)

        asyncio.run(scenario())

    def test_preserves_finalized_translations_past_cache_max_and_freezes_task_context(self):
        import asyncio

        gdir = Path(self._tmp.name) / "glossaries_fin"
        gdir.mkdir()
        (gdir / "交通工程.txt").write_text("# @name: 交通工程\n隧道\tTunnel\n", encoding="utf-8")
        (gdir / "b.txt").write_text("# @name: 乙词表\n隧道\tUnderpass\n", encoding="utf-8")
        self.srv.GLOSSARIES_DIR = str(gdir)
        self.srv.TERMS_FILE = self.srv._DEFAULT_TERMS_FILE
        self.srv.ACTIVE_GLOSSARY = "交通工程"
        self.srv._glossary_override = False
        self.srv._terms_source_key = None
        self.srv._terms_mtime = 0.0
        old_cache_max = self.srv.CACHE_MAX
        self.srv.CACHE_MAX = 3
        self.addCleanup(setattr, self.srv, "CACHE_MAX", old_cache_max)

        async def _scenario():
            prompts_sent = []
            gate = asyncio.Event()
            block_refine = False

            async def fake_post(url, json=None, timeout=None):
                prompts_sent.append((url, json["messages"][0]["content"]))
                if "后处理助手" in json["messages"][0]["content"]:
                    if block_refine:
                        await gate.wait()
                    content = json["messages"][0]["content"].splitlines()[-1]
                else:
                    content = "TX:" + json["messages"][0]["content"].splitlines()[-1]
                r = mock.MagicMock()
                r.raise_for_status.return_value = None
                r.json.return_value = {"choices": [{"message": {"content": content}}]}
                return r

            old_client = self.srv._mt_client
            old_refine = self.srv.ASR_REFINE
            old_ref_url = self.srv.REFINE_URL
            self.srv._mt_client = mock.AsyncMock()
            self.srv._mt_client.post.side_effect = fake_post
            self.srv.ASR_REFINE = True
            self.srv.REFINE_URL = "http://127.0.0.1:8081/v1/chat/completions"
            self.addCleanup(setattr, self.srv, "_mt_client", old_client)
            self.addCleanup(setattr, self.srv, "ASR_REFINE", old_refine)
            self.addCleanup(setattr, self.srv, "REFINE_URL", old_ref_url)

            self.srv._reload_glossary_if_needed(force=True)
            state = self.srv.SessionState()
            journal = self.srv.LiveSessionJournal(self.tmp_dir / "fin.jsonl")
            epoch = journal.next_session_epoch()

            # 1) Translate 6 committed lines (> CACHE_MAX=3) under glossary A, keeping a 7th as tail
            snap_a = self.srv._get_glossary_snapshot()
            hist_lines = [{"speaker": 1, "start": f"0:0{i}:00", "text": f"第{i}句 隧道施工"} for i in range(6)]
            for i, ln in enumerate(hist_lines):
                ctx = self.srv._build_task_context(ln, i, ln["text"], snap_a, self.srv.TARGET_LANG_FULL, is_committed=True)
                await self.srv._translate_task(ln["text"], state, ctx=ctx, allow_refine=False)
            self.assertLessEqual(len(state.text_translations), 3)  # oldest evicted from bounded cache

            tail_pending = {"speaker": 1, "start": "0:06:00", "text": "正在讲的隧道问题"}
            payload_before = {"lines": [*hist_lines, tail_pending]}
            self.srv.fill_translations(payload_before, state)
            journal.upsert_payload_lines(epoch, payload_before["lines"])

            # 2) Start an async task on uncommitted tail under A and suspend during refine
            block_refine = True
            inflight_ctx = self.srv._build_task_context(
                tail_pending, 6, tail_pending["text"], snap_a, self.srv.TARGET_LANG_FULL, is_committed=False
            )
            inflight_task = asyncio.create_task(
                self.srv._translate_task(tail_pending["text"], state, ctx=inflight_ctx, allow_refine=True)
            )
            await asyncio.sleep(0.02)

            # 3) Switch active glossary to B mid-flight, plus add new line & revise line 0
            self.srv._apply_glossary_switch_sync("b")
            prompts_sent.clear()
            gate.set()
            await inflight_task

            # In-flight task must still have prompted MT using snapshot A ("Tunnel"), not B ("Underpass")
            mt_calls = [p for u, p in prompts_sent if u == self.srv.MT_URL]
            self.assertEqual(len(mt_calls), 1)
            self.assertIn("隧道 翻译成 Tunnel", mt_calls[0])
            self.assertNotIn("Underpass", mt_calls[0])

            # Current display under B must NOT show A's stale tail result in B's view,
            # while finalized history [0..5] IS preserved without new MT requests!
            new_tail = {"speaker": 1, "start": "0:07:00", "text": "新隧道断面"}
            payload_after = {"lines": [*hist_lines, tail_pending, new_tail]}
            self.srv.fill_translations(payload_after, state)
            for i in range(6):
                self.assertTrue(payload_after["lines"][i]["translation"].startswith("TX:"))
            # Export must retain all 6 finalized old translations immediately
            exported = journal.resolve_export_records([])
            self.assertEqual(sum(1 for r in exported[:6] if r["dst"].startswith("TX:")), 6)

            # Scheduling under B must issue 0 new requests for finalized [0..5], and schedule pending+new under B
            block_refine = False
            prompts_sent.clear()
            launched_tasks = []
            real_create_task = asyncio.create_task
            def _capture_task(coro):
                t = real_create_task(coro)
                launched_tasks.append(t)
                return t
            with mock.patch.object(self.srv.asyncio, "create_task", side_effect=_capture_task):
                self.srv.schedule_translations(payload_after, state)
            if launched_tasks:
                await asyncio.gather(*launched_tasks)
            mt_after_switch = [p for u, p in prompts_sent if u == self.srv.MT_URL]
            # Only tail_pending (was uncommitted) + new_tail (ends without period? wait DEBOUNCE=0 in setUp -> launched!)
            self.assertLessEqual(len(mt_after_switch), 2)
            for p in mt_after_switch:
                self.assertIn("Underpass", p)
                self.assertNotIn("第0句", p)

            # Revising a committed line's text must invalidate finalized match and re-translate
            revised_line0 = {"speaker": 1, "start": "0:00:00", "text": "第0句 已修订隧道方案"}
            payload_rev = {"lines": [revised_line0, *hist_lines[1:], tail_pending]}
            self.srv.fill_translations(payload_rev, state)
            self.assertEqual(payload_rev["lines"][0].get("translation", ""), "")

        asyncio.run(_scenario())

    def test_ws_rejects_non_full_mode_bad_origin_bad_token_and_session_limit(self):
        from starlette.websockets import WebSocketDisconnect

        self.srv.ACCESS_TOKEN = "tok"
        client, _ = self._make_client()
        with client:
            with client.websocket_connect("/asr?mode=diff&token=tok") as ws:
                msg = ws.receive_json()
                self.assertEqual(msg["type"], "error")
                with self.assertRaises(WebSocketDisconnect) as exc:
                    ws.receive_json()
                self.assertEqual(exc.exception.code, 4400)

            with self.assertRaises(WebSocketDisconnect) as exc:
                with client.websocket_connect("/asr?mode=full&token=wrong"):
                    pass
            self.assertEqual(exc.exception.code, 4401)

            with self.assertRaises(WebSocketDisconnect) as exc:
                with client.websocket_connect(
                    "/asr?mode=full&token=tok",
                    headers={"origin": "https://evil.example.com"},
                ):
                    pass
            self.assertEqual(exc.exception.code, 4403)

            self.srv.sessions = self.srv.MAX_SESSIONS
            with self.assertRaises(WebSocketDisconnect) as exc:
                with client.websocket_connect("/asr?mode=full&token=tok"):
                    pass
            self.assertEqual(exc.exception.code, 1013)

    def test_ws_async_backfill_and_final_ready_to_stop(self):
        _FakeAudioProcessor.scripted_frames = [
            {
                "lines": [{"speaker": 1, "start": "0:00:01", "end": "0:00:03", "text": "今天天气真好。"}],
                "buffer_transcription": "",
                "buffer_translation": "",
            }
        ]
        client, mock_client = self._make_client()
        with client:
            with client.websocket_connect("/asr?mode=full") as ws:
                cfg = ws.receive_json()
                self.assertEqual(cfg["type"], "config")
                self.assertFalse(cfg["context"]["supported"])

                ws.send_bytes(b"\x00\x01" * 16)
                ws.send_bytes(b"")

                frames = []
                while True:
                    msg = ws.receive_json()
                    frames.append(msg)
                    if msg.get("type") == "ready_to_stop":
                        break

                snapshots = [f for f in frames if "lines" in f]
                self.assertTrue(snapshots)
                final = snapshots[-1]
                self.assertEqual(final["lines"][0]["translation"], "The weather is nice.")
                self.assertNotIn("buffer_translation", final)
                self.assertEqual(mock_client.post.call_count, 1)
        self.assertEqual(self.srv.sessions, 0)

    def test_empty_text_skips_mt_request(self):
        import asyncio
        client, mock_client = self._make_client()
        with client:
            res = asyncio.run(self.srv.translate_one("   "))
            self.assertEqual(res, "")
            self.assertEqual(mock_client.post.call_count, 0)

    def test_slow_viewer_does_not_hold_the_recognition_stream(self):
        srv = self.srv
        fast, stalled = mock.AsyncMock(), mock.AsyncMock()
        for ws in (fast, stalled):
            ws.query_params = {}
        async def never_send(*args):
            await asyncio.Event().wait()
        stalled.send_json.side_effect = never_send

        async def check():
            payload = {"lines": [], "journal_revision": srv._journal_revision}
            with mock.patch.object(srv, "_watchers", {fast, stalled}), \
                 mock.patch.object(srv, "WATCH_SEND_TIMEOUT", .02, create=True):
                await asyncio.wait_for(srv._broadcast_watchers(payload), 1)
                self.assertEqual(srv._watchers, {fast})
                fast.send_json.assert_awaited_once()
                stalled.close.assert_awaited_once()
        asyncio.run(check())

    def test_decoder_failure_cannot_generate_false_drain_confirmation(self):
        from core.audio_diag import AudioDiagnostics
        srv = self.srv
        ws = mock.AsyncMock()
        ws.query_params = {"desktop_source":"mix"}
        ws.receive_bytes.return_value = b""
        async def broken():
            yield _FakeResponse({"lines":[]})
            raise RuntimeError("sensitive meeting material")
        proc = _FakeAudioProcessor()
        proc.create_tasks = mock.AsyncMock(return_value=broken())
        diag = AudioDiagnostics("engine", self.tmp_dir)
        with mock.patch.object(srv, "AudioProcessor", return_value=proc), \
             mock.patch.object(srv, "origin_ok", return_value=True), \
             mock.patch.object(srv, "_diag", diag, create=True):
            asyncio.run(srv.websocket_endpoint(ws))
        self.assertNotIn("ready_to_stop", str(ws.send_json.await_args_list))
        self.assertEqual(srv.sessions, 0)
        self.assertTrue(proc.cleaned)
        ws.close.assert_awaited_once()
        logs = diag.path.read_text("utf8")
        self.assertIn("result_error", logs)
        self.assertNotIn("sensitive", logs)

    def test_stalled_desktop_releases_session_even_with_open_socket_or_full_queue(self):
        srv = self.srv

        async def attempt(block_in_queue):
            ws = mock.AsyncMock()
            ws.query_params = {"desktop_source":"mix"}
            proc = _FakeAudioProcessor()
            async def block(*args):
                await asyncio.Event().wait()
            if block_in_queue:
                ws.receive_bytes.return_value = bytes(1024)
                proc.process_audio = block
            else:
                ws.receive_bytes.side_effect = block
            with mock.patch.object(srv, "AudioProcessor", return_value=proc), \
                 mock.patch.object(srv, "origin_ok", return_value=True), \
                 mock.patch.object(srv, "DESKTOP_TIMEOUT", .04, create=True):
                try:
                    await asyncio.wait_for(srv.websocket_endpoint(ws), 1)
                except asyncio.TimeoutError:
                    self.fail("stalled capture held the recording slot")
            self.assertTrue(proc.cleaned)
            self.assertEqual(srv.sessions, 0)
            self.assertIsNone(srv._desktop_audio())
            ws.close.assert_awaited_once()
            self.assertNotIn("ready_to_stop", str(ws.send_json.await_args_list))

        for blocked in (True, False):
            with self.subTest(queue=blocked):
                asyncio.run(attempt(blocked))

    def test_desktop_audio_reports_live_stalled_then_disconnected(self):
        srv = self.srv
        state = srv.SessionState(desktop_source="system")
        with mock.patch.object(srv, "_active_sessions", {123: state}):
            self.assertFalse(srv._desktop_audio()["receiving"])
            state.last_audio = srv.time.monotonic()
            self.assertEqual(srv._desktop_audio(), {"source": "system", "receiving": True, "signal": False})
            state.last_signal = state.last_audio
            self.assertTrue(srv._desktop_audio()["signal"])
            state.last_audio -= 10
            self.assertFalse(srv._desktop_audio()["receiving"])
        self.assertIsNone(srv._desktop_audio())

    def test_day_and_time_hint_preserves_paired_phrase_and_custom_glossary(self):
        srv = self.srv
        src = "明天下午三点开会。请大家准时参加。"
        with mock.patch.object(srv, "get_terms_prompt", return_value="参考下面的翻译：\n隧道 翻译成 tunnel\n"):
            prompt = srv.build_prompt(src, "英语")
            self.assertIn("明天下午 翻译成 tomorrow afternoon", prompt)
            self.assertIn("隧道 翻译成 tunnel", prompt)
            self.assertTrue(prompt.endswith(src))
        with mock.patch.object(srv, "get_terms_prompt", return_value=""):
            self.assertIn("this morning", srv.build_prompt("今天上午开会。", "英语"))
            self.assertIn("yesterday evening", srv.build_prompt("昨天晚上讨论。", "英语"))
            self.assertNotIn("tomorrow afternoon", srv.build_prompt("今天和明天下午", "英语"))
            self.assertNotIn("tomorrow afternoon", srv.build_prompt(src, "简体中文"))
        with mock.patch.object(srv, "get_terms_prompt", return_value="明天下午 翻译成 tomorrow PM\n"):
            self.assertNotIn("tomorrow afternoon", srv.build_prompt(src, "英语"))

    def test_day_contradiction_retries_once_with_original_glossary_and_flags_persistent_errors(self):
        srv = self.srv
        bad = mock.Mock()
        bad.json.return_value = {"choices": [{"message": {"content": "This afternoon."}}]}
        good = mock.Mock()
        good.json.return_value = {"choices": [{"message": {"content": "Tomorrow afternoon."}}]}
        client = mock.AsyncMock()
        client.post.side_effect = [bad, good]
        src = "明天下午开会。"
        with mock.patch.object(srv, "_mt_client", client), mock.patch.object(srv, "MT_RETRIES", 1):
            self.assertEqual(asyncio.run(srv.translate_one(src)), "Tomorrow afternoon.")
        first, second = [call.kwargs["json"]["messages"][0]["content"] for call in client.post.await_args_list]
        self.assertTrue(second.endswith(first))
        self.assertIn("tomorrow", second)
        self.assertEqual(srv.mt_state.retries, 1)
        state = srv.SessionState()
        row = {"text": src, "speaker": 1}
        state.remember(srv._text_cache_key(src), "This afternoon.")
        srv.fill_translations({"lines": [row]}, state)
        self.assertTrue(row.get("date_warning"))
        self.assertIsNone(srv.conflicting_day("今天和明天", "Today", "英语"))
        self.assertIsNone(srv.conflicting_day("今天下午", "This afternoon", "英语"))
        self.assertIsNone(srv.conflicting_day("明天", "Next Friday", "英语"))
        self.assertEqual(srv.conflicting_day("Tomorrow afternoon", "今天下午", "简体中文"), ("Tomorrow", "明天"))

    def test_conflict_hints_follow_corrections_without_changing_saved_text(self):
        srv = self.srv
        state = srv.SessionState()
        src = "距离为 15 公里。"
        row = {"text": src, "speaker": 1}
        for translated, warning in (("15 meters.", "单位"), ("16 kilometres.", "数字"), ("15 km.", None)):
            state.remember(srv._text_cache_key(src), translated)
            srv.fill_translations({"lines": [row]}, state)
            self.assertEqual(row.get("fact_warning"), warning)
            srv.journal.upsert_payload_lines(1, [row])
            record = srv.journal.all_records()[0]
            self.assertEqual((record["src"], record["dst"]), (src, translated))
            self.assertNotIn("fact_warning", record)

    def test_growing_source_never_carries_a_prefix_translation(self):
        srv = self.srv
        state = srv.SessionState()
        line = {"start": "00:01", "text": "合同已批准", "speaker": 1}
        state.remember(srv._text_cache_key(line["text"]), "Approved.")
        srv.fill_translations({"lines": [line]}, state)
        self.assertEqual(line["translation"], "Approved.")
        line["text"] += "的说法并不准确。"
        srv.fill_translations({"lines": [line]}, state)
        self.assertFalse(line.get("translation"))
        self.assertNotIn("preview", line)

    def test_continuous_growth_bounds_wait_coalesces_work_and_only_exports_exact_pairs(self):
        srv = self.srv
        srv.MT_DEBOUNCE = 0.18
        src = "我们今天讨论交通工程项目下一阶段的采购计划和具体安排"
        state = srv.SessionState(epoch=1)
        clock = mock.Mock()
        calls = []

        async def scenario():
            gate = asyncio.Event()

            async def translate(text, *args, **kwargs):
                calls.append(text)
                await gate.wait()
                return "TX " + text

            def update(i):
                # Faster than the quiet interval, with jitter in the first timestamp.
                clock.monotonic.return_value = 100 + i * 0.105
                row = {"speaker": 1, "start": str(1 + (i % 2) * 0.01), "text": src[:6 + i]}
                srv._update_frame(state, srv._prepare_frame(state, {"lines": [row]}))
                srv.schedule_translations(state.active_frame(), state)

            with mock.patch.object(srv, "time", clock), \
                    mock.patch.object(srv, "translate_one", side_effect=translate), \
                    mock.patch.object(srv, "refine_asr_text",
                                      side_effect=lambda text, **kw: text.replace("交通工程", "市政工程")) as refine:
                for i in range(7):
                    update(i)
                await asyncio.sleep(0)
                prefix = src[:12]
                refined = prefix.replace("交通工程", "市政工程")
                self.assertEqual(calls, [refined])
                for i in range(7, 21):
                    update(i)
                self.assertEqual(len(state.inflight), 1)
                gate.set()
                await asyncio.gather(*state.inflight)
                # A preview alone must change the outgoing frame signature.
                self.assertEqual(srv._update_frame(state, srv._refresh_frame(state)), 0)
                line = state.latest_payload["lines"][0]
                self.assertEqual(line["text"], src)
                self.assertEqual(line["preview"], {
                    "text": prefix, "refined_text": refined, "translation": "TX " + refined,
                })
                self.assertNotIn("translation", line)
                self.assertNotIn("refined_text", line)
                self.assertFalse(state.finalized_results)
                self.assertEqual(srv.journal.all_records()[0]["dst"], "")
                self.assertTrue(srv._has_unscheduled_work(state.active_frame(), state, include_tail=True))
                srv.schedule_translations(state.active_frame(), state)
                await asyncio.gather(*state.inflight)
                srv._update_frame(state, srv._refresh_frame(state))
                final = src.replace("交通工程", "市政工程")
                self.assertEqual(calls, [refined, final])
                self.assertEqual(refine.await_count, 2)
                self.assertNotIn("preview", state.latest_payload["lines"][0])
                self.assertEqual(state.latest_payload["lines"][0]["translation"], "TX " + final)
                self.assertEqual(srv.journal.resolve_export_records([])[0]["dst"], "TX " + final)
        asyncio.run(scenario())

    def test_quiet_tail_uses_configured_delay_and_punctuation_flushes_latest_source_once(self):
        srv = self.srv
        state = srv.SessionState()
        srv.MT_DEBOUNCE = 0.02
        row = {"speaker": 1, "start": "1", "text": "今天的会议安排"}
        payload = {"lines": [row]}

        async def scenario():
            with mock.patch.object(srv, "translate_one", return_value="Done.") as mt:
                srv.schedule_translations(payload, state)
                self.assertFalse(state.inflight)
                await asyncio.wait_for(state.dirty.wait(), timeout=0.5)
                await asyncio.sleep(0)
                self.assertEqual(mt.await_count, 1)
                row["text"] += "如下"
                srv.schedule_translations(payload, state)
                row["text"] += "。"
                srv.schedule_translations(payload, state)
                self.assertEqual(len(state.inflight), 1)
                row["start"] = "1.1"
                srv.schedule_translations(payload, state)
                await asyncio.gather(*state.inflight)
                await asyncio.sleep(0.04)
                self.assertEqual([call.args[0] for call in mt.await_args_list], ["今天的会议安排", row["text"]])
        asyncio.run(scenario())

    def test_incremental_phrases_reuse_pause_boundaries_then_settle_with_one_full_review(self):
        srv = self.srv
        srv.MT_DEBOUNCE = 0.18
        state = srv.SessionState(epoch=1)
        first = "我们今天讨论交通工程项目下一阶段的采购计划和具体安排，"
        second = "然后需要大家确认新一轮材料的交付日期，"
        last = "并且联系施工单位及时沟通未来一段时间的进场计划"
        whole = first + second + last
        clock = mock.Mock()
        clock.monotonic.return_value = 100.0
        calls = []
        snapshot = srv._get_glossary_snapshot()

        async def translate(text, target, **kwargs):
            self.assertIs(kwargs["snapshot"], snapshot)
            self.assertEqual(target, "英语")
            calls.append(text)
            return "Reviewed" if text == whole else "Draft"

        async def scenario():
            def send(text):
                row = {"speaker": 1, "start": "1", "text": text}
                srv._update_frame(state, srv._prepare_frame(state, {"lines": [row]}))
                srv.schedule_translations(state.active_frame(), state)

            async def step():
                srv.flush_pending_debounce(state)
                await asyncio.gather(*state.inflight)
                srv._update_frame(state, srv._refresh_frame(state))
                return state.latest_payload["lines"][0]

            with mock.patch.object(srv, "time", clock), mock.patch.object(srv, "translate_one", side_effect=translate), \
                    mock.patch.object(srv, "refine_asr_text", side_effect=lambda text, **kw: text) as refine:
                send(first + second[:9])
                self.assertEqual((await step())["preview"]["text"], first)
                clock.monotonic.return_value += 0.5
                send(whole)
                self.assertEqual((await step())["preview"]["text"], first + second)
                line = await step()
                self.assertEqual(line["preview"], {"text": whole, "translation": "Draft Draft Draft"})
                self.assertNotIn("translation", line)
                self.assertFalse(state.text_translations or state.finalized_results)
                self.assertEqual(srv.journal.all_records()[0]["dst"], "")
                await step()  # A duplicate ASR frame must not resubmit the provisional last piece.
                self.assertEqual(calls, [first, second, last])
                clock.monotonic.return_value += 1.81
                send(whole)
                line = await step()
                self.assertEqual(calls, [first, second, last, whole])
                self.assertEqual([call.args[0] for call in refine.await_args_list], calls)
                self.assertNotIn("preview", line)
                self.assertEqual(line["translation"], "Reviewed")
                self.assertEqual(srv.journal.resolve_export_records([])[0]["dst"], "Reviewed")
                self.assertEqual(len(srv.journal.all_records()), 1)
        asyncio.run(scenario())

    def test_preview_spacing_includes_the_inference_time(self):
        srv = self.srv
        srv.MT_DEBOUNCE = 0.18
        clock = mock.Mock()

        async def scenario():
            for duration, expected in ((0.12, 0.18), (0.4, 0.0)):
                clock.monotonic.return_value = 100.0
                state = srv.SessionState()
                row = {"speaker": 1, "start": "1", "text":
                       "我们先核对一下这周所有项目的施工进度和采购计划，然后把报告交给负责沟通的同事"}

                async def translate(*args, **kwargs):
                    clock.monotonic.return_value += duration
                    return "Draft"

                loop = asyncio.get_running_loop()
                with mock.patch.object(srv, "time", clock), mock.patch.object(loop, "call_later") as schedule, \
                        mock.patch.object(srv, "translate_one", side_effect=translate), \
                        mock.patch.object(srv, "refine_asr_text", side_effect=lambda text, **kw: text):
                    srv.schedule_translations({"lines": [row]}, state)
                    self.assertAlmostEqual(schedule.call_args.args[0], 0.06)
                    clock.monotonic.return_value += 0.06
                    srv.flush_pending_debounce(state)
                    await asyncio.gather(*state.inflight)
                    self.assertTrue(state.preview)
                    self.assertAlmostEqual(schedule.call_args.args[0], expected)
                    self.assertIs(schedule.call_args.args[1], srv.flush_pending_debounce)
                    srv._cancel_debounce(state)

        asyncio.run(scenario())

    def test_growing_english_tail_sends_only_short_pieces_until_stop_and_keeps_original_row(self):
        srv = self.srv
        srv.MT_DEBOUNCE = 0.18
        srv.TARGET_LANG_FULL = "简体中文"
        src = ("Our team started reviewing the technical design and the construction schedule this morning "
               "and the next step will be a review of the site conditions before we submit our plan for the "
               "final review with the local engineering office and obtain the necessary approvals from the "
               "regional authority as soon as practical for every group")
        self.assertEqual(len(src), 329)
        state = srv.SessionState(epoch=1)
        calls = []

        async def translate(text, *args, **kwargs):
            calls.append(text)
            return "整句" if text == src else "分句"

        async def scenario():
            with mock.patch.object(srv, "translate_one", side_effect=translate):
                visible = ""
                for length in (152, 220, 290, 329):
                    row = {"speaker": 1, "start": "0", "text": src[:length]}
                    srv._update_frame(state, srv._prepare_frame(state, {"lines": [row]}))
                    srv.schedule_translations(state.active_frame(), state)
                    srv.flush_pending_debounce(state)
                    await asyncio.gather(*state.inflight)
                    srv._update_frame(state, srv._refresh_frame(state))
                    line = state.latest_payload["lines"][0]
                    self.assertNotIn("translation", line)
                    self.assertTrue(line["preview"]["text"].startswith(visible))
                    visible = line["preview"]["text"]
                    self.assertTrue(src.startswith(visible))
                self.assertGreater(len(visible), 200)
                self.assertTrue(all(4 <= len(piece.split()) <= 16 for piece in calls))
                self.assertEqual(" ".join(calls), visible)
                self.assertFalse(state.text_translations)
                await srv._finish_translations(state)
                self.assertEqual(calls[-1], src)
                self.assertEqual(calls.count(src), 1)
                final = state.latest_payload["lines"]
                self.assertEqual(len(final), 1)
                self.assertEqual(final[0]["translation"], "整句")
                self.assertNotIn("preview", final[0])
                self.assertEqual(srv.journal.all_records()[0]["src"], src)
        asyncio.run(scenario())

    def test_revised_tail_cancels_stale_phrase_and_late_reply_cannot_replace_new_preview(self):
        srv = self.srv
        state = srv.SessionState()
        before = "我们今天讨论第一阶段的采购计划和具体安排，"
        after = "我们今天讨论下个阶段的施工进度和人员调配情况，"
        tail = "然后需要大家确认新一轮材料的交付日期和相关负责人"

        async def scenario():
            cancelled = asyncio.Event()
            release = asyncio.Event()

            async def mt(text, *args, **kwargs):
                if text == before:
                    try:
                        await release.wait()
                    except asyncio.CancelledError:
                        cancelled.set()
                        await release.wait()  # Simulate a response already buffered by the provider.
                    return "Old"
                return "Current" if text == after else "Final"

            def send(text):
                srv.schedule_translations({"lines": [{"text": text, "speaker": 1}]}, state)

            with mock.patch.object(srv, "translate_one", side_effect=mt):
                send(before + tail)
                old = state.tail_work.task
                await asyncio.sleep(0)
                send(after + tail)
                await asyncio.wait_for(cancelled.wait(), 0.5)
                await state.tail_work.task
                visible = state.preview.text
                self.assertTrue(visible.startswith(after))
                release.set()
                await old
                self.assertTrue(state.preview.text.startswith(visible))
                self.assertTrue(state.preview.translation.startswith("Current"))
                self.assertNotIn("Old", state.preview.translation)
                self.assertFalse(state.text_translations)
                final = after + tail + "。"
                send(final)
                await asyncio.gather(*state.inflight)
                self.assertEqual(state.text_translations, {srv._text_cache_key(final): ("Final", "")})
        asyncio.run(scenario())

    def test_incremental_preview_rejects_changed_numbers_dates_and_polarity(self):
        srv = self.srv
        for source, wrong in (
            ("我们已经确认本次项目材料的采购费用为25万元，", "The cost is 52."),
            ("我们已经确认本次项目将在明天下午召开协调会议，", "We will meet this afternoon."),
            ("我们今天刚刚确认该项目的最新申请尚未批准，", "The application is approved."),
        ):
            async def scenario():
                state = srv.SessionState()
                row = {"text": source + "接下来需要大家逐项核对现有信息", "speaker": 1}
                with mock.patch.object(srv, "translate_one", return_value=wrong) as mt:
                    srv.schedule_translations({"lines": [row]}, state)
                    await asyncio.gather(*state.inflight)
                    self.assertEqual(mt.await_args.args[0], source)
                    srv.fill_translations({"lines": [row]}, state)
                    self.assertNotIn("preview", row)
                    self.assertNotIn("translation", row)
                    self.assertFalse(state.preview_base or state.text_translations)
                    srv._cancel_debounce(state)
            with self.subTest(source=source):
                asyncio.run(scenario())

    def test_preview_rejects_amount_date_continuations_and_corrections(self):
        safe = self.srv._safe_extension
        for prefix, suffix in (
            ("工程费用为五百", "万元"), ("单价五百", "元"), ("数量二十", "五"),
            ("合同日期是2026", "年12月"), ("合同日期是2026年", "12月"),
            ("会议安排在明", "天上午"), ("Total: 25", " million"),
            ("Total: 25,", "000"), ("Delivery 2026-", "12-20"),
            ("预计周四", "，应为周五"), ("我们批准了", "，而是推迟了"),
            ("The deadline is Monday", ", actually Friday"),
        ):
            with self.subTest(prefix=prefix, suffix=suffix):
                self.assertFalse(safe(prefix, prefix + suffix))
        self.assertTrue(safe("请大家考虑", "请大家考虑未来一段时间的安排"))

    def test_phrase_boundary_avoids_splitting_a_matched_glossary_term(self):
        from dataclasses import replace
        srv = self.srv
        lead = "teams review project records verify contract costs coordinate delivery schedules confirm regional "
        term = "traction substation"
        src = lead + term + " needs before submitting the detailed procurement plan"
        snapshot = replace(srv._get_glossary_snapshot(), entries=({"src": "牵引变电所", "dst": term},))
        ctx = srv._build_task_context({"text": src}, 0, src, snapshot, "简体中文", is_committed=False)
        end = srv._phrase_end(src, ctx, "简体中文")
        self.assertGreaterEqual(len(src[:end].split()), 8)
        self.assertLessEqual(len(src[:end].split()), 16)
        self.assertFalse(len(lead) < end < len(lead) + len(term))

    def test_reopened_long_tail_retires_slow_whole_sentence_pass(self):
        srv = self.srv
        state = srv.SessionState()
        src = "我们今天讨论下个阶段的施工进度和人员调配情况，然后需要大家确认新一轮材料的交付日期"

        async def scenario():
            cancelled = asyncio.Event()
            gate = asyncio.Event()

            async def mt(text, *args, **kwargs):
                if text == src:
                    try:
                        await gate.wait()
                    except asyncio.CancelledError:
                        cancelled.set()
                        return "Obsolete"
                return "Draft"

            with mock.patch.object(srv, "translate_one", side_effect=mt):
                with mock.patch.object(srv, "_TAIL_SETTLE", 0):
                    srv.schedule_translations({"lines": [{"text": src}]}, state)
                    await asyncio.sleep(0)
                old = state.tail_work.task
                srv.schedule_translations({"lines": [{"text": src + "和相关负责人"}]}, state)
                await asyncio.wait_for(cancelled.wait(), 0.5)
                await old
                self.assertFalse(state.text_translations)
                self.assertNotIn(srv._text_cache_key(src), state.scheduled)
                self.assertTrue(state.preview.translation.startswith("Draft"))
                self.assertNotIn("Obsolete", state.preview.translation)
                srv._cancel_debounce(state)
        asyncio.run(scenario())

    def test_preview_hides_on_correction_negation_commit_or_stop(self):
        srv = self.srv
        state = srv.SessionState()
        src = "合同已经批准"
        row = {"text": src, "start": "1", "speaker": 1}
        ctx = srv._build_task_context(row, 0, src, srv._get_glossary_snapshot(),
                                      srv.TARGET_LANG_FULL, is_committed=False)
        with mock.patch.object(srv, "translate_one", return_value="Approved."):
            asyncio.run(srv._translate_task(src, state, ctx=ctx, allow_refine=False))
        row["text"] = src + "并开始执行"
        srv.fill_translations({"lines": [row]}, state)
        self.assertEqual(row["preview"], {"text": src, "translation": "Approved."})
        shifted = {**row, "start": "0:00:02"}
        srv.fill_translations({"lines": [shifted]}, state)
        self.assertEqual(shifted["preview"], row["preview"])
        for change in ({"text": "合同仍在审核中"}, {"text": src + "的说法并不准确"},
                       {"text": src + "并开始执行。"}, {"speaker": 2}, {"start": "6"}):
            edited = {**row, **change}
            srv.fill_translations({"lines": [edited]}, state)
            self.assertNotIn("preview", edited)
            self.assertNotIn("translation", edited)
        committed = row.copy()
        srv.fill_translations({"lines": [committed, {"text": "下一句"}]}, state)
        self.assertNotIn("preview", committed)
        with mock.patch.object(srv, "TARGET_LANG_FULL", "日语"):
            edited = row.copy()
            srv.fill_translations({"lines": [edited]}, state)
            self.assertNotIn("preview", edited)
        state.input_ended = True
        srv.fill_translations({"lines": [row]}, state)
        self.assertNotIn("preview", row)

    def test_preview_never_completes_partial_words_or_amounts_and_retains_date_warning(self):
        srv = self.srv
        srv.TARGET_LANG_FULL = "双语互译"

        def preview(prefix, suffix, text):
            state = srv.SessionState()
            row = {"speaker": 1, "text": prefix}
            ctx = srv._build_task_context(row, 0, prefix, srv._get_glossary_snapshot(),
                                          srv.TARGET_LANG_FULL, is_committed=False)
            with mock.patch.object(srv, "translate_one", return_value=text):
                asyncio.run(srv._translate_task(prefix, state, ctx=ctx, allow_refine=False))
            row["text"] += suffix
            srv.fill_translations({"lines": [row]}, state)
            self.assertNotIn("translation", row)
            return row.get("preview")

        self.assertIsNone(preview("we can", "’t agree", "我们可以"))
        self.assertIsNone(preview("we agree", "d yesterday", "我们同意"))
        self.assertIsNone(preview("we can", " not agree", "我们可以"))
        self.assertIsNone(preview("费用为2", ".50元", "The fee is 2"))
        self.assertTrue(preview("明天下午", "开会讨论", "This afternoon")["date_warning"])

    def test_congested_timer_defers_latest_tail_and_rechecks_target_on_recovery(self):
        srv = self.srv
        state = srv.SessionState()
        srv.MT_DEBOUNCE = 0.45
        row = {"speaker": 1, "start": "1", "text": "这是一段"}
        frame = {"lines": [row]}

        async def scenario():
            with mock.patch.object(srv, "translate_one", return_value="OK") as mt:
                srv.schedule_translations(frame, state)
                srv.mt_state.latencies.extend([4, 5])
                state.inflight.add(object())  # GPU became busy during the quiet interval.
                row["text"] += "连续发言"
                srv.schedule_translations(frame, state)
                srv.flush_pending_debounce(state)
                self.assertEqual(len(state.inflight), 1)
                self.assertTrue(srv._has_unscheduled_work(frame, state, include_tail=True))
                state.inflight.clear()
                with mock.patch.object(srv, "TARGET_LANG_FULL", "日语"):
                    srv.flush_pending_debounce(state)
                    self.assertFalse(state.inflight)
                    state.input_ended = True
                    srv.schedule_translations(frame, state)
                    await asyncio.gather(*state.inflight)
                    mt.assert_awaited_once_with(row["text"], "日语", snapshot=srv._get_glossary_snapshot())
                    srv.fill_translations(frame, state)
                    self.assertEqual(row["translation"], "OK")
        asyncio.run(scenario())

    def test_clear_discards_results_already_in_flight(self):
        srv = self.srv
        state = srv.SessionState(epoch=1)
        frame = {"lines": [{"text": "从前的内容", "speaker": 1}]}

        async def scenario():
            gate = asyncio.Event()

            async def translate(*args, **kwargs):
                await gate.wait()
                return "Old text"

            with mock.patch.object(srv, "_active_sessions", {state.epoch: state}), \
                    mock.patch.object(srv, "translate_one", side_effect=translate), \
                    mock.patch.object(srv, "write_request_ok", return_value=True):
                srv.schedule_translations(frame, state)
                await asyncio.sleep(0)
                self.assertTrue(state.inflight)
                await srv.clear_live_journal(mock.Mock())
                gate.set()
                await asyncio.gather(*state.inflight)
                self.assertFalse(state.scheduled)
                self.assertFalse(state.finalized_results)
                self.assertFalse(state.text_translations)
                self.assertFalse(state.preview)
                self.assertFalse(srv.journal.all_records())
        asyncio.run(scenario())

    def test_finish_drains_more_than_one_batch_and_keeps_refine(self):
        srv = self.srv
        async def scenario():
            raws = [dict(speaker=1 + i % 2, start=str(4*i), end=str(4*i + 2),
                         text=f"会议讨论第{i}个问题。") for i in range(15)]
            state = srv.SessionState(epoch=1)
            srv._update_frame(state, srv._prepare_frame(state, {"lines": raws}))
            async def translate(text, *args, **kwargs):
                await asyncio.sleep(0)
                return "ok " + text
            with mock.patch.object(srv, "translate_one", side_effect=translate), \
                    mock.patch.object(srv, "refine_asr_text", side_effect=lambda text, **kw: text) as refine:
                await srv._finish_translations(state)
            self.assertEqual(len(srv.journal.all_records()), len(raws))
            self.assertTrue(all(item["dst"] for item in srv.journal.all_records()))
            self.assertEqual(refine.await_count, len(raws))
        asyncio.run(scenario())

    def test_runtime_policy_and_device_in_health(self):
        client, _ = self._make_client()
        with client:
            data = client.get("/health").json()
        self.assertIn(data["asr_device"], ("cuda", "cpu"))
        self.assertEqual(data["policy"], "streaming")
        self.assertEqual(data["backend"], "x-asr")

    def test_postprocess_simplifies_zh_and_drops_hallucinations(self):
        _FakeAudioProcessor.scripted_frames = [
            {
                "lines": [
                    {"speaker": 1, "start": "0:00:01", "end": "0:00:02", "text": "字幕by索蘭婭"},
                    {"speaker": 1, "start": "0:00:03", "end": "0:00:05", "text": "我們今天討論這個問題。"},
                ],
                "buffer_transcription": "謝謝大家收看拜拜",
                "buffer_translation": "",
            }
        ]
        client, _ = self._make_client()
        with client:
            with client.websocket_connect("/asr?mode=full") as ws:
                ws.receive_json()
                ws.send_bytes(b"")
                snapshots = []
                while True:
                    msg = ws.receive_json()
                    if "lines" in msg:
                        snapshots.append(msg)
                    if msg.get("type") == "ready_to_stop":
                        break
            final = snapshots[-1]
            self.assertEqual(len(final["lines"]), 1)
            self.assertEqual(final["lines"][0]["text"], "我们今天讨论这个问题。")
            self.assertEqual(final["buffer_transcription"], "")

    def test_config_endpoint_and_bilingual_auto_target(self):
        self.srv.ACCESS_TOKEN = "cfg-tok"
        client, _ = self._make_client()
        with client:
            self.assertEqual(client.post("/config", json={"asr_lang": "auto"}).status_code, 401)
            r = client.post(
                "/config?token=cfg-tok",
                json={"asr_lang": "auto", "target_lang": "双语互译", "denoise": False},
            )
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["asr_lang"], "auto")
            self.assertEqual(r.json()["target_lang"], "双语互译")
            self.assertFalse(r.json()["denoise"])
            self.assertEqual(self.srv.resolve_target_lang("今天天气真好"), "英语")
            self.assertEqual(self.srv.resolve_target_lang("Hello everyone"), "简体中文")

    def test_desktop_viewer_does_not_replay_browser_capture(self):
        srv = self.srv
        viewer = mock.Mock()
        viewer.query_params = {"desktop": "1"}
        viewer.send_json = mock.AsyncMock()
        state = srv.SessionState(desktop_source="mix", input_ended=True)
        frame = {"session_epoch": 1, "journal_revision": srv._journal_revision, "lines": []}
        with mock.patch.object(srv, "_active_sessions", {1: state}), mock.patch.object(srv, "_watchers", {viewer}):
            asyncio.run(srv._broadcast_watchers(frame))
            asyncio.run(srv._broadcast_watchers(dict(frame, session_epoch=2)))
            viewer.send_json.assert_awaited_once_with(frame)
            self.assertEqual(srv._latest_desktop, frame)
            self.assertIsNone(srv._desktop_audio())
            asyncio.run(srv._broadcast_watchers({"journal_revision": srv._journal_revision, "lines": []}))
            self.assertEqual(viewer.send_json.await_count, 2)

    def test_watch_endpoint_receives_asr_broadcast(self):
        _FakeAudioProcessor.scripted_frames = [
            {
                "lines": [{"speaker": 1, "start": "0:00:01", "end": "0:00:02", "text": "今天天氣真好。"}],
                "buffer_transcription": "",
                "buffer_translation": "",
            }
        ]
        client, _ = self._make_client()
        with client:
            with client.websocket_connect("/watch") as watcher:
                with client.websocket_connect("/asr?mode=full") as ws:
                    ws.receive_json()
                    ws.send_bytes(b"")
                    while True:
                        msg = ws.receive_json()
                        if msg.get("type") == "ready_to_stop":
                            break
                wmsg = watcher.receive_json()
                self.assertIn("lines", wmsg)
                self.assertEqual(wmsg["lines"][0]["text"], "今天天气真好。")

    def test_desktop_viewer_receives_final_snapshot_before_recorder_can_stop(self):
        srv = self.srv
        srv.MT_DEBOUNCE = 0.45
        _FakeAudioProcessor.scripted_frames = [{"lines": [
            {"speaker": 1, "start": "1", "text": "今天天气真好。"},
            {"speaker": 2, "start": "3", "text": "请确认明天的安排"},
        ]}]
        client, _ = self._make_client()
        sent = []
        deliver = srv.WebSocket.send_json

        async def record(socket, payload, *args, **kwargs):
            sent.append((socket.url.path, payload))
            await deliver(socket, payload, *args, **kwargs)

        with client, mock.patch.object(srv.WebSocket, "send_json", record):
            with client.websocket_connect("/watch?desktop=1&delta=1&patches=1") as viewer:
                with client.websocket_connect("/asr?desktop_source=system&delta=1") as recorder:
                    self.assertEqual(recorder.receive_json()["type"], "config")
                    recorder.send_bytes(b"")
                    final = None
                    while (msg := recorder.receive_json()).get("type") != "ready_to_stop":
                        final = msg
                    self.assertEqual(msg["untranslated"], 0)
                    ready = sent.index(("/asr", msg))
                    frames = [data for path, data in sent[:ready] if path == "/watch"]
                    self.assertEqual(frames[-1], final)
                    self.assertNotIn("lines_from", final)
                    self.assertEqual(len(final["lines"]), 2)
                    self.assertTrue(all(row.get("translation") and "preview" not in row for row in final["lines"]))
                    for expected in frames:
                        self.assertEqual(viewer.receive_json(), expected)
            with client.websocket_connect("/watch?desktop=1") as late:
                self.assertEqual(late.receive_json(), final)

    def test_incremental_frames_match_full_processing_and_rebuild_on_edit(self):
        from types import SimpleNamespace
        srv = self.srv
        state = srv.SessionState(epoch=srv.journal.next_session_epoch())
        delta = SimpleNamespace(query_params={"delta": "1"})
        legacy = SimpleNamespace(query_params={})
        rows = [
            {"speaker": 1, "text": "請核對", "start": "0", "end": "1"},
            {"speaker": 1, "text": "成本。", "start": "1", "end": "2"},
            {"speaker": -2, "text": ""},
            {"speaker": 1, "text": "第二段。"},
            {"speaker": 1, "text": "最后一句"},
        ]
        rendered = []

        def update():
            full = {"lines": [row.copy() for row in rows]}
            srv.postprocess_payload(full)
            for row in full["lines"][:-1]:
                if row["speaker"] != -2:
                    state.remember(srv._text_cache_key(row["text"]), "translated")
            frame = srv._prepare_frame(state, {"lines": [row.copy() for row in rows]})
            offset = srv._update_frame(state, frame)
            srv.fill_translations(full, state)
            self.assertEqual(state.latest_payload["lines"], full["lines"])
            if offset is not None:
                wire = srv._wire_frame(delta, state.latest_payload, offset)
                rendered[wire.get("lines_from", 0):] = wire["lines"]
                self.assertEqual(rendered, full["lines"])
                self.assertEqual(srv._wire_frame(legacy, state.latest_payload, offset)["lines"], rendered)
            return offset

        self.assertEqual(update(), 0)
        self.assertEqual((len(state.fixed_raw), len(state.fixed_lines), state.fixed_speech), (4, 3, 2))
        self.assertIsNone(update())
        rows[-1]["text"] += "。"
        self.assertEqual(update(), 3)
        self.assertEqual(len(srv.journal.all_records()), 3)
        self.assertEqual(srv.journal.all_records()[-1]["src"], rows[-1]["text"])
        rows[1]["text"] = "数量。"
        self.assertEqual(update(), 0)
        self.assertIn("数量", srv.journal.all_records()[0]["src"])
        with mock.patch.object(srv, "TARGET_LANG_FULL", "日语"):
            self.assertEqual(update(), 0)
        state.reset_prefix()
        self.assertFalse(state.fixed_lines)
        self.assertFalse(state.fixed_raw)

    def test_delta_replay_for_capture_watch_and_late_viewer(self):
        import asyncio

        srv = self.srv
        state = srv.SessionState(epoch=srv.journal.next_session_epoch())
        first = dict(speaker=1, start="0", end="2", text="第一句。")
        tail = dict(speaker=1, start="3", end="5", text="第二句")
        state.remember(srv._text_cache_key(first["text"]), "First.")

        class Socket:
            def __init__(self, delta):
                self.query_params = {"delta": delta}
                self.messages = []

            async def send_json(self, message):
                self.messages.append(message)

        active, watcher, legacy = Socket("1"), Socket("1"), Socket("0")
        srv._watchers.update((watcher, legacy))

        async def frames():
            yield _FakeResponse({"lines": [first, tail]})
            yield _FakeResponse({"lines": [first, dict(tail, text="第二句。")]})

        with mock.patch.object(srv, "schedule_translations"):
            asyncio.run(srv._stream_results(active, frames(), state))
        self.assertEqual(active.messages, watcher.messages)
        self.assertNotIn("lines_from", active.messages[0])
        self.assertEqual(active.messages[1]["lines_from"], 1)
        self.assertEqual(len(active.messages[1]["lines"]), 1)
        self.assertEqual(len(legacy.messages[1]["lines"]), 2)
        self.assertNotIn("lines_from", legacy.messages[1])
        client, _ = self._make_client()
        with client, client.websocket_connect("/watch?delta=1") as late:
            self.assertEqual(late.receive_json(), legacy.messages[-1])
        srv._watchers.clear()

    def test_delayed_translation_freezes_whole_source_split_and_tracks_missing_result(self):
        srv = self.srv
        state = srv.SessionState(epoch=srv.journal.next_session_epoch())
        text = "".join(f"第{i}项施工计划" for i in range(16)) + "。"
        text += "".join(f"第{i}项验收计划" for i in range(16)) + "。"
        raw = [{"speaker": 1, "text": text, "start": "0", "end": "30"},
               {"speaker": 1, "text": "未定稿", "start": "31"}]
        frame = srv._prepare_frame(state, {"lines": raw})
        self.assertEqual(len(frame["lines"]), 3)
        for i in (0, 1):
            state.remember(srv._text_cache_key(frame["lines"][i]["text"]), str(i))
            srv._update_frame(state, frame if not i else srv._refresh_frame(state))
            self.assertEqual(len(state.fixed_lines), 2)
            self.assertEqual(state.pending_lines, {} if i else {1: 1})
        self.assertEqual(len(state.fixed_raw), 1)
        self.assertEqual([row["dst"] for row in srv.journal.all_records()], ["0", "1", ""])

    def test_initial_prompt_echo_only_suppresses_uncommitted_draft(self):
        srv = self.srv
        state = srv.SessionState()
        echo = "用简体中文和规范标点。"
        frame = srv._prepare_frame(state, {"lines": [{"speaker": -2}], "buffer_transcription": echo})
        self.assertEqual(frame["buffer_transcription"], "")
        frame = srv._prepare_frame(state, {"lines": [], "buffer_transcription": "这项是简体中文和规范标点。"})
        self.assertEqual(frame["buffer_transcription"], "")
        frame = srv._prepare_frame(state, {"lines": [], "buffer_transcription": "我们讨论如何" + echo})
        self.assertEqual(frame["buffer_transcription"], "我们讨论如何" + echo)
        frame = srv._prepare_frame(state, {"lines": [{"speaker": 1, "text": echo}],
                                           "buffer_transcription": echo})
        self.assertEqual(frame["lines"][0]["text"], echo)
        self.assertEqual(frame["buffer_transcription"], echo)

    def test_history_revision_rewinds_to_previous_safe_boundary(self):
        srv = self.srv
        state = srv.SessionState(epoch=srv.journal.next_session_epoch())
        rows = [{"speaker": 1, "text": f"进度第{i}项。", "start": str(i * 3), "end": str(i * 3 + 2)}
                for i in range(60)]
        for row in rows:
            state.remember(srv._text_cache_key(row["text"]), "done")

        def update(raw):
            frame = srv._prepare_frame(state, {"lines": raw})
            offset = srv._update_frame(state, frame)
            self.assertEqual([r["text"] for r in state.latest_payload["lines"]], [r["text"] for r in raw])
            return offset

        self.assertEqual(update(rows), 0)
        rows[-2] = dict(rows[-2], end="177")
        with mock.patch.object(srv, "clean_asr_text", wraps=srv.clean_asr_text) as clean:
            self.assertEqual(update(rows), 58)
            self.assertEqual(clean.call_count, 2)
        self.assertEqual(state.latest_payload["lines"][-2]["end"], "177")
        self.assertEqual(update(rows[:7]), 6)
        rows[2] = dict(rows[2], text="原文已修订。")
        self.assertEqual(update(rows), 2)
        self.assertNotIn("translation", state.latest_payload["lines"][2])
        self.assertEqual(state.pending_lines, {2: 2})
        rows[2] = dict(rows[2], text="进度第2项。")
        self.assertEqual(update(rows), 2)
        self.assertFalse(state.pending_lines)
        self.assertEqual(len(state.boundaries), 59)

    def test_pending_history_scheduled_and_backfilled_without_resending_stable_lines(self):
        import asyncio
        from types import SimpleNamespace
        srv = self.srv
        state = srv.SessionState(epoch=srv.journal.next_session_epoch())
        raw = [{"speaker": -2}, {"speaker": 1, "text": "等待补译。"}]
        raw.extend({"speaker": 2, "text": f"已提交第{i}句。"} for i in range(32))
        for row in raw[2:]:
            state.remember(srv._text_cache_key(row["text"]), "ready")
        srv._update_frame(state, srv._prepare_frame(state, {"lines": raw}))
        self.assertEqual(state.pending_lines, {1: 0})
        self.assertEqual(len(state.active_frame()["lines"]), 1)
        self.assertTrue(srv._has_unscheduled_work(state.active_frame(), state,
                                                  include_tail=False, speech_offset=state.fixed_speech))
        previous = state.latest_payload
        tail_from = len(state.fixed_lines)
        with mock.patch.object(srv, "_launch_translation") as launch:
            srv.schedule_translations(state.active_frame(), state, speech_offset=state.fixed_speech)
            launch.assert_called_once()
            ctx = launch.call_args.kwargs["ctx"]
            self.assertEqual(ctx.stable_key, (srv.TARGET_LANG_FULL, "i:0"))
            self.assertTrue(ctx.is_committed)
        with mock.patch.object(srv, "translate_one", new=mock.AsyncMock(return_value="Delayed.")):
            asyncio.run(srv._translate_task(raw[1]["text"], state, ctx=ctx, allow_refine=False))
        edits = []
        offset = srv._update_frame(state, srv._refresh_frame(state), edits=edits)
        self.assertEqual(offset, 1)
        self.assertNotIn("translation", previous["lines"][1])
        self.assertFalse(state.pending_lines)
        self.assertEqual(srv.journal.all_records()[0]["dst"], "Delayed.")
        self.assertEqual(len(srv.journal.all_records()), len(raw) - 1)
        for query in ({}, {"delta": "1"}, {"delta": "1", "patches": "1"}):
            wire = srv._wire_frame(SimpleNamespace(query_params=query), state.latest_payload, offset,
                                   edits=edits, tail_from=tail_from)
            restored = previous["lines"].copy()
            for index, line in wire.get("line_edits", []):
                restored[index] = line
            restored[wire.get("lines_from", 0):] = wire["lines"]
            self.assertEqual(restored, state.latest_payload["lines"])
        self.assertEqual(len(wire["line_edits"]), 1)
        self.assertEqual(len(wire["lines"]), 1)
        self.assertIsNone(srv._update_frame(state, srv._refresh_frame(state)))
        state.reset_prefix()
        self.assertFalse(state.boundaries)

    def test_journal_replays_changes_compacts_and_recovers_incomplete_tail(self):
        journal = self.srv.LiveSessionJournal
        path = self.tmp_dir / "replay.jsonl"
        log = journal(path, max_bytes=4096)
        ep = log.next_session_epoch()
        log.upsert_payload_lines(ep, [{"text": "第一句"}, {"text": "第二句"}])
        for i in range(100):
            log.upsert_payload_lines(ep, [{"text": "第二句", "translation": str(i)}], speech_offset=1)
        self.assertLessEqual(path.stat().st_size, 4096)
        with path.open("ab") as f:
            f.write(b'{"k":')
        loaded = journal(path)
        self.assertEqual(loaded.all_records(), log.all_records())
        self.assertEqual(loaded.all_records()[1]["dst"], "99")
        loaded.upsert_payload_lines(loaded.next_session_epoch(), [{"text": "新会议"}])
        self.assertEqual(len(journal(path).all_records()), 3)
        loaded.clear()
        self.assertEqual(journal(path).all_records(), [])

    def test_shared_recording_writer_flushes_closes_and_survives_clear(self):
        journal = self.srv.LiveSessionJournal
        path = self.tmp_dir / "shared.jsonl"
        log = journal(path, max_bytes=4096)
        first, second = log.start_recording(), log.start_recording()
        try:
            for i in range(100):
                log.upsert_payload_lines(first, [{"text": "发言", "translation": str(i)}])
            self.assertEqual(journal(path).all_records(), log.all_records())
            self.assertLessEqual(path.stat().st_size, 4096)
            log.clear()
            self.assertEqual(journal(path).all_records(), [])
        finally:
            log.end_recording()
        try:
            log.upsert_payload_lines(second, [{"text": "清屏之后"}])
            self.assertEqual(journal(path).all_records()[0]["src"], "清屏之后")
        finally:
            log.end_recording()
        self.assertIsNone(log._writer)

    def test_native_reader_does_not_retain_a_mutable_list(self):
        from core.online_asr import _Frame
        rows = [{"speaker": 1, "text": "hello", "confirmed": False}]
        data = _Frame(rows).to_dict()
        rows.append({"speaker": 1, "text": "later"})
        self.assertEqual(len(data["lines"]), 1)
        self.assertFalse(data["lines"][0]["confirmed"])

    def test_loopback_mt_client_disables_system_proxy(self):
        self.assertTrue(self.srv._is_loopback_url("http://127.0.0.1:8080/v1/chat/completions"))
        self.assertTrue(self.srv._is_loopback_url("http://localhost:8080/v1/chat/completions"))
        self.assertFalse(self.srv._is_loopback_url("http://192.168.1.50:8080/v1/chat/completions"))
        client, _ = self._make_client()
        with client:
            pass
        # Verify httpx.AsyncClient was created with trust_env=False for loopback MT_URL
        # (re-verified directly via patch assertion)
        with mock.patch.object(self.srv, "TranscriptionEngine", return_value=object()), \
             mock.patch.object(self.srv.httpx, "AsyncClient") as async_cls:
            async_cls.return_value = mock.AsyncMock()
            with self.TestClient(self.srv.app):
                pass
            self.assertFalse(async_cls.call_args.kwargs.get("trust_env", True))

    def test_circuit_breaker_opens_after_consecutive_failures(self):
        _FakeAudioProcessor.scripted_frames = [
            {
                "lines": [
                    {"speaker": 1, "start": "0:00:01", "end": "0:00:02", "text": "第一句。"},
                    {"speaker": 1, "start": "0:00:03", "end": "0:00:04", "text": "第二句。"},
                    {"speaker": 1, "start": "0:00:05", "end": "0:00:06", "text": "第三句。"},
                    {"speaker": 1, "start": "0:00:07", "end": "0:00:08", "text": "第四句。"},
                ],
                "buffer_transcription": "",
                "buffer_translation": "",
            }
        ]

        async def fail_post(*args, **kwargs):
            raise RuntimeError("MT down")

        client, mock_client = self._make_client(mt_handler=fail_post)
        with client:
            with client.websocket_connect("/asr?mode=full") as ws:
                ws.receive_json()  # config
                ws.send_bytes(b"")
                while True:
                    msg = ws.receive_json()
                    if msg.get("type") == "ready_to_stop":
                        break
            h = client.get("/health").json()
            self.assertTrue(h["mt_degraded"])
            self.assertEqual(h["mt_failed"], 3)
            # Fourth sentence skipped because circuit opened at 3 failures
            self.assertEqual(mock_client.post.call_count, 3)

    def test_split_preserves_last_translation_and_exports_only_selected_meeting(self):
        srv = self.srv
        log = srv.journal
        client, _ = self._make_client()
        with client:
            self.assertEqual(client.post("/journal/split").status_code, 403)
            self.assertNotIn("parts", client.get("/export/defaults").json())
            client.get("/subtitle")
            self.assertEqual(client.post("/journal/split").status_code, 409)
            self.assertEqual(client.get("/export/defaults").json()["parts"], [])
            ids = []
            for name in ("甲场", "乙场"):
                ep = log.start_recording()
                line = {"text": name, "speaker": 1}
                log.upsert_payload_lines(ep, [line])
                self.assertEqual(client.post("/journal/split").status_code, 409)
                log.upsert_payload_lines(ep, [dict(line, translation="Translated")])
                log.end_recording()
                log.upsert_payload_lines(log.next_session_epoch(), [{"text": "再次收音"}])
                previous = srv._journal_revision
                srv._recent_context_tail = "old"
                part = client.post("/journal/split").json()
                self.assertTrue(part["ok"])
                self.assertEqual(part["journal_revision"], previous + 1)
                self.assertEqual(srv._recent_context_tail, "")
                self.assertEqual(srv._latest_desktop["lines"], [])
                self.assertEqual(log.all_records(), [])
                ids.append(part["part"]["id"])
                self.assertIn("2 条", part["part"]["label"])
            srv.journal = srv.LiveSessionJournal(log.path)
            srv.journal.upsert_payload_lines(srv.journal.next_session_epoch(), [{"text": "丙场"}])
            self.assertEqual([p["id"] for p in client.get("/export/defaults").json()["parts"]], ids[::-1])
            body = {"records": [{"src": "不可混入"}], "format": "txt", "directory": str(self.tmp_dir)}
            self.assertEqual(client.post("/journal/split", json={"revision": previous}).status_code, 409)
            self.assertEqual(client.post("/export", json=dict(body, revision=previous)).status_code, 409)
            for part_id, name in zip(ids + [""], ("甲场", "乙场", "丙场")):
                reply = client.post("/export", json=dict(body, part=part_id)).json()
                text = Path(reply["path"]).read_text("utf-8-sig")
                self.assertIn(name, text)
                self.assertNotIn("不可混入", text)
                self.assertEqual(reply["count"], 2 if part_id else 1)
                self.assertEqual("Translated" in text, bool(part_id))
            for bad in ("../bad", ids[0] + ".jsonl", "20010101-123456-000001-2", False, []):
                self.assertEqual(client.post("/export", json=dict(body, part=bad)).status_code, 400)
            client.post("/journal/clear")
            self.assertFalse(srv.journal.all_records())
            self.assertEqual(len(client.get("/export/defaults").json()["parts"]), 2)

    def test_split_failure_keeps_current_meeting_and_revision(self):
        srv = self.srv
        client, _ = self._make_client()
        with client:
            client.get("/subtitle")
            log = srv.journal
            log.upsert_payload_lines(log.next_session_epoch(), [{"text": "保留本场"}])
            rev = srv._journal_revision
            with mock.patch.object(Path, "rename", side_effect=PermissionError):
                self.assertEqual(client.post("/journal/split").status_code, 500)
            self.assertEqual(srv._journal_revision, rev)
            self.assertEqual(log.all_records()[0]["src"], "保留本场")
            self.assertEqual(srv.LiveSessionJournal(log.path).all_records(), log.all_records())
            self.assertEqual(client.get("/export/defaults").json()["parts"], [])

    def test_export_defaults_and_endpoints(self):
        client, _ = self._make_client()
        token = self.srv.ACCESS_TOKEN
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        records = [
            {
                "speaker": "发言人 1",
                "time": "0:00:01 – 0:00:03",
                "src": "Hello team.",
                "dst": "大家好。",
            }
        ]
        with client:
            client.get("/subtitle")
            d_resp = client.get("/export/defaults")
            self.assertEqual(d_resp.status_code, 200)
            d_json = d_resp.json()
            self.assertTrue(d_json["filename"].startswith("会议记录_"))
            self.assertTrue(d_json["filename"].endswith("时"))
            self.assertIn("docx", d_json["formats"])
            self.assertIn("txt", d_json["formats"])

            with tempfile.TemporaryDirectory() as tmp:
                # Token check when ACCESS_TOKEN is set
                with mock.patch.object(self.srv, "ACCESS_TOKEN", "secret-tok"):
                    unauth = client.post(
                        "/export",
                        json={"format": "txt", "directory": tmp, "records": records},
                    )
                    self.assertEqual(unauth.status_code, 403)

                # Empty records rejected
                bad = client.post(
                    "/export",
                    headers=headers,
                    json={"format": "txt", "directory": tmp, "records": []},
                )
                self.assertEqual(bad.status_code, 400)

                # Export txt and docx
                for fmt in ("txt", "docx", "md"):
                    resp = client.post(
                        "/export",
                        headers=headers,
                        json={"format": fmt, "directory": tmp, "records": records},
                    )
                    self.assertEqual(resp.status_code, 200)
                    payload = resp.json()
                    self.assertTrue(payload["ok"])
                    saved = Path(payload["path"])
                    self.assertTrue(saved.exists())
                    self.assertEqual(saved.suffix, f".{fmt}")

                with mock.patch.object(self.srv, "open_directory", return_value=Path(tmp)) as m_open:
                    o_resp = client.post(
                        "/export/open-dir",
                        headers=headers,
                        json={"directory": tmp},
                    )
                    self.assertEqual(o_resp.status_code, 200)
                    self.assertTrue(o_resp.json()["ok"])
                    m_open.assert_called_once_with(tmp)

                with mock.patch.object(self.srv, "pick_directory", return_value=tmp) as m_pick:
                    p_resp = client.post(
                        "/export/pick-dir",
                        headers=headers,
                        json={"directory": tmp},
                    )
                    self.assertEqual(p_resp.status_code, 200)
                    self.assertEqual(p_resp.json()["directory"], tmp)
                    self.assertFalse(p_resp.json()["cancelled"])
                    m_pick.assert_called_once_with(tmp)

    def test_merge_incomplete_lines_and_dynamic_context_prompt(self):
        # 未以句末标点结尾且间隔 <= 0.5s 的同一说话人碎片应自动合并
        lines = [
            {"speaker": 1, "start": "0:00:01", "end": "0:00:02", "text": "Today we will"},
            {"speaker": 1, "start": "0:00:02.3", "end": "0:00:04", "text": "review the plan."},
            {"speaker": 1, "start": "0:00:04.1", "end": "0:00:06", "text": "Second sentence."},
            {"speaker": 2, "start": "0:00:06.2", "end": "0:00:08", "text": "Sounds good"},
            {"speaker": 1, "start": "0:00:08.3", "end": "0:00:09", "text": "thanks"},
        ]
        merged = self.srv.merge_incomplete_lines(lines, max_gap_sec=0.5, max_chars=65)
        self.assertEqual(len(merged), 4)
        self.assertEqual(merged[0]["text"], "Today we will review the plan.")
        self.assertEqual(merged[0]["end"], "0:00:04")
        # 第二句已以句号结尾，不应合并到说话人2
        self.assertEqual(merged[1]["text"], "Second sentence.")
        # 不同说话人即使间隔 <= 0.5s 也不应跨说话人合并
        self.assertEqual(merged[2]["text"], "Sounds good")
        self.assertEqual(merged[3]["text"], "thanks")

        # 验证 postprocess_payload 更新动态上下文尾句并在 _tune_asr_engine 中注入 initial_prompt
        payload = {
            "lines": [
                {"speaker": 1, "start": "0:00:10", "end": "0:00:12", "text": "我们开始讨论发布时间表"},
            ]
        }
        self.srv.postprocess_payload(payload)
        captured_kwargs = {}

        class FakeModel:
            def transcribe(self, *args, **kwargs):
                captured_kwargs.update(kwargs)
                return [], None

        class FakeAsr:
            def __init__(self):
                self.transcribe_kargs = {}
                self.model = FakeModel()

        class FakeEng:
            def __init__(self):
                self.asr = FakeAsr()

        eng = FakeEng()
        self.srv._tune_asr_engine(eng)
        self.assertFalse(eng.asr.transcribe_kargs["vad_filter"])
        self.assertNotIn("hallucination_silence_threshold", eng.asr.transcribe_kargs)
        self.assertEqual(eng.asr.transcribe_kargs["vad_parameters"]["speech_pad_ms"], 380)
        self.assertEqual(eng.asr.transcribe_kargs["vad_parameters"]["min_silence_duration_ms"], 600)
        self.assertEqual(eng.asr.transcribe_kargs["no_speech_threshold"], 0.85)

        eng.asr.model.transcribe(b"", language="zh")
        self.assertFalse(captured_kwargs["condition_on_previous_text"])
        self.assertEqual(captured_kwargs["beam_size"], self.srv.ASR_BEAM_SIZE)
        self.assertIn("我们开始讨论发布时间表", captured_kwargs["initial_prompt"])

    def test_install_vac_preroll_preserves_soft_speech_onset_before_trigger(self):
        import asyncio
        import numpy as np
        from types import SimpleNamespace

        class FakeVac:
            def __init__(self):
                self.threshold = 0.5
                self.min_silence_samples = 1600.0
                self.speech_pad_samples = 480.0
                self.calls = 0

            def __call__(self, pcm):
                self.calls += 1
                if self.calls == 3:
                    return {"start": 3200}
                return None

        enqueued = []
        ended_at = []

        class FakeProc:
            def __init__(self):
                self.sample_rate = 16000
                self.total_pcm_samples = 0
                self.is_stopping = False
                self.current_silence = SimpleNamespace(start=0.0)
                self.vac = FakeVac()

            async def _end_silence(self, at_sample=None):
                ended_at.append(at_sample)
                self.current_silence = None

            async def _enqueue_active_audio(self, pcm):
                enqueued.append(pcm.copy())

        async def _run():
            proc = FakeProc()
            self.srv.install_vac_preroll(
                proc, preroll_ms=200, threshold=0.35, min_silence_ms=550, speech_pad_ms=250
            )
            self.assertEqual(proc.vac.threshold if hasattr(proc.vac, "threshold") else 0.35, 0.35)
            # 每块 1600 样本 (100ms)；第1块纯静音、第2块轻起音、第3块触发 VAC start
            c1 = np.full(1600, 0.01, dtype=np.float32)
            c2 = np.full(1600, 0.05, dtype=np.float32)
            c3 = np.full(1600, 0.25, dtype=np.float32)
            for c in (c1, c2, c3):
                res = proc.vac(c)
                if res and "start" in res and proc.current_silence is not None:
                    await proc._end_silence(at_sample=res["start"])
                if proc.current_silence is None:
                    await proc._enqueue_active_audio(c)
                proc.total_pcm_samples += len(c)

            # preroll_ms=200 -> 3200 samples ([c1, c2] 全被保住!)，silence 结束在 3200-3200=0
            self.assertEqual(ended_at, [0])
            self.assertEqual(len(enqueued), 2)
            self.assertTrue(np.allclose(enqueued[0], np.concatenate([c1, c2])))
            self.assertTrue(np.allclose(enqueued[1], c3))

        asyncio.run(_run())

    def test_mt_outage_and_recovery_update_viewers_even_without_new_speech(self):
        srv = self.srv
        state = srv.SessionState(epoch=1)
        raw = {"lines": [{"speaker": 1, "start": "0", "text": "原文继续保留。"}]}
        viewer = mock.Mock(query_params={"delta": "1"})
        viewer.send_json = mock.AsyncMock()
        source = mock.Mock(query_params={}, send_json=mock.AsyncMock())

        async def scenario():
            with mock.patch.object(srv, "_watchers", {viewer}):
                await srv._publish_frame(state, source, srv._prepare_frame(state, raw))
                srv.mt_state.degraded_until = srv.time.monotonic() + 60
                await srv._publish_frame(state, source, srv._refresh_frame(state))
                srv.mt_state.degraded_until = 0
                await srv._publish_frame(state, source, srv._refresh_frame(state))
                await srv._publish_frame(state, source, srv._refresh_frame(state))
            frames = [call.args[0] for call in viewer.send_json.await_args_list]
            self.assertEqual([frame["mt_degraded"] for frame in frames], [False, True, False])
            self.assertTrue(all(frame["lines"][0]["text"] == "原文继续保留。" for frame in frames))
        asyncio.run(scenario())

    def test_default_segmentation_preserves_long_english_clauses_and_merges_fragments(self):
        # 默认 merge_incomplete_lines 应按加权字数合并长达 ~200 字符的英文残句，不再被 65 raw chars 拦截
        frag_a = "And most corporate VC funds don't work very well because they're not incentivized properly"
        frag_b = "to make great investment decisions right now."
        merged = self.srv.merge_incomplete_lines([
            {"speaker": 1, "start": "0:06:05", "end": "0:06:10", "text": frag_a},
            {"speaker": 1, "start": "0:06:10.8", "end": "0:06:14", "text": frag_b},
        ])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["text"], f"{frag_a} {frag_b}")

        # 默认 split_long_lines 不应把 ~175 字符的英文连贯句按空格腰斩成 "use" | "cases"
        english_clause = (
            "Hopefully help Anthropic really understand what kind of developers and companies "
            "were building the really forefront of use cases across all enterprise software."
        )
        parts = self.srv.split_long_lines([
            {"speaker": 1, "start": "0:06:26", "end": "0:06:38", "text": english_clause}
        ])
        self.assertEqual(len(parts), 1)

    def test_postprocess_payload_assigns_speakers_after_splitting_long_monologue(self):
        import numpy as np
        from core.speaker import SpeakerDiarizer

        with mock.patch("core.speaker.find_speaker_onnx_path", return_value=None):
            diarizer = SpeakerDiarizer(enable=True)
        sr = 16000
        t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
        v1 = np.clip((0.35 * np.sin(2 * np.pi * 115 * t) + 0.2 * np.sin(2 * np.pi * 450 * t)) * 32767, -32768, 32767).astype("<i2").tobytes()
        v2 = np.clip((0.35 * np.sin(2 * np.pi * 265 * t) + 0.2 * np.sin(2 * np.pi * 980 * t)) * 32767, -32768, 32767).astype("<i2").tobytes()
        diarizer.feed_pcm16_bytes(v1)
        diarizer.feed_pcm16_bytes(v2)

        long_txt = (
            "First speaker talks continuously about architecture and tradeoffs for a while until finished."
            " " * 1 + "Second speaker jumps right in with a completely different viewpoint and follow up details."
        )
        # 用足够大的字符触发 split_long_lines 拆成两段
        with mock.patch.object(self.srv, "ASR_SPLIT_SOFT_CHARS", 30), \
             mock.patch.object(self.srv, "ASR_SPLIT_HARD_CHARS", 60):
            payload = {
                "lines": [{"speaker": 1, "start": "0:00:00", "end": "0:00:05", "text": long_txt}]
            }
            self.srv.postprocess_payload(payload, diarizer=diarizer)
        self.assertGreaterEqual(len(payload["lines"]), 2)
        self.assertEqual(payload["lines"][0]["speaker"], 1)
        self.assertEqual(payload["lines"][-1]["speaker"], 2)

    def test_text_fallback_cache_prevents_translation_flicker_on_timestamp_jitter(self):
        state = self.srv.SessionState()
        src = "which is what are the applications of this problem"
        state.remember(self.srv._text_cache_key(src), "即这个问题的应用场景是什么")

        # 当后续因 split 重新估算导致 start 抖动为 0:09:13 时，依然命中已译结果而不闪烁回"翻译中…"
        p_shifted = {"lines": [{"speaker": 1, "start": "0:09:13", "end": "0:09:29", "text": src}]}
        self.srv.fill_translations(p_shifted, state)
        self.assertEqual(p_shifted["lines"][0]["translation"], "即这个问题的应用场景是什么")

        # 仅估算时间戳变化而可见文本/说话人/译文一致时，帧签名相同不重复下发
        p_orig = {"lines": [{"speaker": 1, "start": "0:09:12", "end": "0:09:28", "text": src}]}
        self.srv.fill_translations(p_orig, state)
        self.assertEqual(self.srv._payload_signature(p_orig), self.srv._payload_signature(p_shifted))

    def test_chinese_input_skips_translation_and_keeps_refine_only(self):
        with mock.patch.object(self.srv, "SKIP_SAME_LANG", True):
            # 译为简体中文时，纯中文及中英混合专业词均不调用 MT
            self.assertTrue(self.srv._already_in_target_language("今天讨论发布计划", "简体中文"))
            self.assertTrue(self.srv._already_in_target_language("检查Wanzha和API接口", "简体中文"))
            self.assertFalse(self.srv._already_in_target_language("Please check the API", "简体中文"))
            self.assertTrue(self.srv._already_in_target_language("Please check the API", "不翻译"))

        _FakeAudioProcessor.scripted_frames = [
            {
                "lines": [{"speaker": 1, "start": "0:00:01", "end": "0:00:03", "text": "未来倒查Wanzha控制"}],
                "buffer_transcription": "",
                "buffer_translation": "",
            }
        ]
        self.srv.TARGET_LANG_FULL = "简体中文"
        self.srv.ASR_LANG = "auto"

        async def _fake_refine(txt):
            return "未来倒查，Wanzha 控制。"

        with mock.patch.object(self.srv, "refine_asr_text", side_effect=_fake_refine):
            client, mock_client = self._make_client()
            with client:
                with client.websocket_connect("/asr?mode=full") as ws:
                    ws.receive_json()
                    ws.send_bytes(b"")
                    snaps = []
                    while True:
                        msg = ws.receive_json()
                        if "lines" in msg:
                            snaps.append(msg)
                        if msg.get("type") == "ready_to_stop":
                            break
                # 0 次 MT 翻译调用，算力完全留给识别与润色
                mock_client.post.assert_not_called()
                final_line = snaps[-1]["lines"][0]
                self.assertTrue(final_line["same_lang"])
                self.assertEqual(final_line["translation"], "")
                self.assertEqual(final_line["refined_text"], "未来倒查，Wanzha 控制。")

    def test_fast_auto_detects_language_inside_each_decode_without_forcing_chinese(self):
        from types import SimpleNamespace

        srv = self.srv
        for fast, requested, multilingual_model, expected in (
            (True, None, True, True),
            (False, None, True, False),
            (True, "en", True, False),
            (True, "zh", True, False),
            (True, None, False, False),
        ):
            def transcribe(audio, language=None, multilingual=False, **kwargs):
                return language, multilingual, kwargs

            model = SimpleNamespace(transcribe=transcribe, model=SimpleNamespace(is_multilingual=multilingual_model))
            eng = SimpleNamespace(asr=SimpleNamespace(model=model, transcribe_kargs={}))
            with mock.patch.object(srv, "FAST_LIVE", fast), mock.patch.object(srv, "_asr_backend", "faster-whisper"):
                srv._tune_asr_engine(eng)
                language, auto, opts = model.transcribe(b"", language=requested, word_timestamps=True)
                self.assertEqual(auto, expected)
                if expected:
                    self.assertIsNotNone(language)  # Do not run a separate encoder for detection.
                else:
                    self.assertEqual(language, requested)
                self.assertTrue(opts["word_timestamps"])
                history = "我们在讨论会议的相关安排。" * 20
                _, _, options = model.transcribe(b"", language=requested, initial_prompt=history)
                self.assertEqual(options["initial_prompt"], history[-12:] if fast else history)
                self.assertEqual(options.get("no_repeat_ngram_size"), 10 if fast else None)
                unique = "上半场我们讨论了项目进度接下来请大家汇报仓库收货地址然后再看客户订单数量和培训安排"
                _, _, plain = model.transcribe(b"", language=requested, initial_prompt=unique)
                self.assertEqual(plain["initial_prompt"], unique[-36:] if fast else unique)
                self.assertNotIn("no_repeat_ngram_size", plain)

        def legacy(audio, language=None, **kwargs):
            self.assertNotIn("multilingual", kwargs)
            return language

        model = SimpleNamespace(transcribe=legacy, model=SimpleNamespace(is_multilingual=True))
        with mock.patch.object(srv, "FAST_LIVE", True):
            srv._tune_asr_engine(SimpleNamespace(asr=SimpleNamespace(model=model)))
            self.assertIsNone(model.transcribe(b"", language=None))

    def test_fast_window_discards_only_committed_audio_and_never_skips_a_short_stop(self):
        from types import SimpleNamespace

        srv = self.srv
        for boundary in ("start_silence", "finish", "continued"):
            calls, cuts = [], []
            def decode():
                calls.append("decode")
                return [], 0.64

            def cut(t):
                cuts.append(t)
                proc.buffer_time_offset = t

            proc = SimpleNamespace(
                SAMPLING_RATE=100, buffer_time_offset=0.0, committed=[],
                audio_buffer=srv.np.zeros(64), process_iter=decode, chunk_at=cut,
                start_silence=lambda: proc.process_iter(), finish=lambda: (["tail"], 0.64),
                get_audio_buffer_end_time=lambda: proc.buffer_time_offset + len(proc.audio_buffer) / 100,
            )
            owner = SimpleNamespace(transcription=proc, is_stopping=False)
            with mock.patch.object(srv, "FAST_LIVE", True), mock.patch.object(srv, "_asr_backend", "faster-whisper"):
                srv.install_live_window(owner)
            self.assertEqual(proc.process_iter(), ([], 0.64))
            self.assertFalse(calls)
            if boundary == "finish":
                self.assertEqual(proc.finish()[0], ["tail"])
            elif boundary == "start_silence":
                proc.start_silence()
            else:
                proc.audio_buffer = srv.np.zeros(150)
                proc.process_iter()
            self.assertEqual(calls, ["decode"])
            self.assertFalse(cuts)
            proc.audio_buffer = srv.np.zeros(570)
            proc.process_iter()
            self.assertFalse(cuts)  # WLK may still be negotiating all of the text.
            proc.committed = [SimpleNamespace(end=t, text="meeting") for t in (1.4, 2.8, 3.6, 4.3, 4.9)]
            proc.process_iter()
            self.assertEqual(cuts, [2.8])
            proc.buffer_time_offset = 0
            proc.committed[-1].text = "会"
            proc.process_iter()
            self.assertEqual(cuts, [2.8, 3.6])
            self.assertEqual(len(calls), 4)

    def test_profile_switch_restores_engine_after_error_and_rejects_active_audio(self):
        srv = self.srv

        async def scenario():
            request = mock.AsyncMock()
            request.json.return_value = {"asr_model": "x-asr-480"}
            with mock.patch.object(srv, "write_request_ok", return_value=True), \
                    mock.patch.object(srv.online_asr, "available", return_value=True), mock.patch.object(srv, "sessions", 1), \
                    mock.patch.object(srv, "TranscriptionEngine") as load:
                self.assertEqual((await srv.update_config(request)).status_code, 409)
                load.assert_not_called()
                srv.sessions = 0
                original = object()
                load.side_effect = [RuntimeError("bad model"), original]
                self.assertEqual((await srv.update_config(request)).status_code, 503)
                self.assertIs(srv.engine, original)
                self.assertEqual(srv.ASR_MODEL, "x-asr-160")
                load.side_effect = None
                self.assertEqual((await srv.update_config(request)).status_code, 200)
                self.assertIs(srv.engine, load.return_value)
                self.assertEqual(json.loads((await srv.health()).body)["asr_model"], "x-asr-480")
                request.json.return_value = {"asr_model": "../file"}
                self.assertEqual((await srv.update_config(request)).status_code, 400)
        asyncio.run(scenario())

    def test_streaming_translation_reports_partial_text_but_commits_only_a_finished_reply(self):
        srv = self.srv

        async def scenario():
            partials = []
            requests = []
            chunks = ['data: {"choices":[{"delta":{"content":"Project "}}]}\n\n',
                      'data: {"choices":[{"delta":{"content":"ready."},"finish_reason":"stop"}]}\n\n',
                      'data: [DONE]\n\n']
            def respond(request):
                params = json.loads(request.content)
                requests.append(params["stream"])
                if params["stream"]:
                    return srv.httpx.Response(200, text="".join(chunks), headers={"content-type": "text/event-stream"})
                return srv.httpx.Response(200, json={"choices": [{"message": {"content": "Complete reply"}}]})

            async with srv.httpx.AsyncClient(transport=srv.httpx.MockTransport(respond)) as client:
                with mock.patch.object(srv, "_mt_client", client), mock.patch.object(srv, "MT_STREAM", True):
                    result = await srv.translate_one("项目已准备好", on_partial=partials.append)
                    self.assertEqual(result, "Project ready.")
                    self.assertIn("Project", partials)
                    chunks[:] = chunks[:1]  # EOF before stop must not become a successful result.
                    self.assertEqual(await srv.translate_one("项目中断", on_partial=partials.append), "")
                    chunks[:] = ['data: {"choices":[{"delta":{"content":"Half"},"finish_reason":"length"}]}\n\n',
                                 'data: [DONE]\n\n']
                    self.assertEqual(await srv.translate_one("输出过长", on_partial=partials.append), "")
                    with mock.patch.object(srv, "MT_STREAM", False):
                        self.assertEqual(await srv.translate_one("项目全部完成", on_partial=partials.append),
                                         "Complete reply")
                    self.assertEqual(requests, [True, True, True, False])
        asyncio.run(scenario())

    def test_stream_interim_stays_out_of_journal_and_cannot_overwrite_a_correction(self):
        srv = self.srv

        async def scenario():
            state = srv.SessionState(epoch=105)
            wait = asyncio.Event()

            async def slow(text, *args, on_partial=None, **kwargs):
                if on_partial:
                    on_partial("Project status")
                await wait.wait()
                return "Project status confirmed"

            def update(text):
                frame = srv._prepare_frame(state, {"lines": [], "buffer_transcription": text})
                srv._update_frame(state, frame)

            with mock.patch.object(srv, "FAST_LIVE", True), mock.patch.object(srv, "MT_STREAM", True), \
                    mock.patch.object(srv, "translate_one", side_effect=slow):
                update("项目状态已确认")
                srv.schedule_translations(state.active_frame(), state)
                await asyncio.sleep(0)
                update("项目状态已确认")
                self.assertEqual(state.latest_payload["buffer_translation"], "Project status")
                self.assertEqual(state.latest_payload["buffer_translation_source"], "项目状态已确认")
                self.assertFalse(state.interim or state.text_translations or srv.journal.all_records())
                update("项目状态没有确认")
                self.assertFalse(state.latest_payload["buffer_translation"])
                srv.schedule_translations(state.active_frame(), state)
                wait.set()
                await asyncio.gather(*state.inflight, return_exceptions=True)
                self.assertFalse(state.text_translations or srv.journal.all_records())
        asyncio.run(scenario())

    def test_recent_speech_keeps_capacity_during_historical_backfill(self):
        srv = self.srv

        async def scenario():
            state = srv.SessionState()
            hold = asyncio.Event()
            launched = []
            async def delayed(src, *args, **kwargs):
                launched.append(src)
                await hold.wait()
                return "Ready"
            old = [{"text": f"较早的第{i}句。", "speaker": 1} for i in range(5)]
            payload = {"lines": old + [{"text": "本周计划。", "speaker": 1}]}
            with mock.patch.object(srv, "FAST_LIVE", True), mock.patch.object(srv, "MT_MAX_CONCURRENCY", 2), \
                    mock.patch.object(srv, "translate_one", side_effect=delayed):
                state.remember(srv._text_cache_key("本周计划。"), "Plan")
                srv.schedule_translations(payload, state)
                await asyncio.sleep(0)
                self.assertIn(old[0]["text"], launched)
                payload["buffer_transcription"] = "新的发言来了"
                srv.schedule_translations(payload, state)
                await asyncio.sleep(0)
                self.assertIn("新的发言来了", launched)
                self.assertLessEqual(len(launched), 2)
                hold.set()
                await asyncio.gather(*state.inflight)
        asyncio.run(scenario())

    def test_interim_translation_survives_confirmation_but_never_enters_export(self):
        srv = self.srv
        async def scenario():
            state = srv.SessionState(epoch=77)
            def frame(text="", committed=""):
                payload = {"lines": [{"speaker": 1, "text": committed}] if committed else [],
                           "buffer_transcription": text}
                return srv._update_frame(state, srv._prepare_frame(state, payload))

            with mock.patch.object(srv, "FAST_LIVE", True), \
                    mock.patch.object(srv, "translate_one", return_value="Tomorrow afternoon") as mt:
                frame("明天下午三。")
                srv.schedule_translations(state.active_frame(), state)
                await asyncio.sleep(0)
                mt.assert_awaited_once()
                self.assertEqual(mt.await_args.args[0], "明天下午")
                self.assertIsNotNone(frame("明天下午三。"))
                self.assertEqual(state.latest_payload["buffer_translation"], "Tomorrow afternoon")
                self.assertFalse(state.text_translations or state.finalized_results or srv.journal.all_records())
                frame("下午开会", "明天")
                self.assertEqual(state.latest_payload["buffer_translation"], "Tomorrow afternoon")
                frame("", "明天下午开会。")
                self.assertEqual(state.latest_payload["lines"][0]["preview"]["translation"], "Tomorrow afternoon")
                self.assertEqual(srv.journal.all_records()[0]["dst"], "")
                frame("不再开会", "明天下午")
                self.assertFalse(state.latest_payload.get("buffer_translation"))
                self.assertNotIn("preview", state.latest_payload["lines"][0])
                state.input_ended = True
                frame("明天下午")
                self.assertFalse(state.latest_payload["buffer_translation"])
        asyncio.run(scenario())

    def test_interim_rejects_stale_work_and_limits_its_gpu_use(self):
        srv = self.srv
        async def scenario():
            state = srv.SessionState()
            replies = asyncio.Event()
            async def delayed(*a, **kw):
                try:
                    await replies.wait()
                except asyncio.CancelledError:
                    pass  # Some transports still produce a response after cancellation.
                return "Send it today"

            def schedule(text):
                frame = {"lines": [], "buffer_transcription": text}
                srv._update_frame(state, srv._prepare_frame(state, frame))
                srv.schedule_translations(state.active_frame(), state)
            with mock.patch.object(srv, "FAST_LIVE", True), mock.patch.object(srv, "translate_one", side_effect=delayed) as mt:
                schedule("我")
                with mock.patch.object(srv, "TARGET_LANG_FULL", "不翻译"):
                    schedule("今天发送")
                with mock.patch.object(srv, "FAST_LIVE", False):
                    schedule("今天发送")
                await asyncio.sleep(0)
                mt.assert_not_awaited()
                schedule("今天发送")
                await asyncio.sleep(0)
                schedule("今天发送报告")
                schedule("今天发送报告给大家")
                await asyncio.sleep(0)
                self.assertEqual(mt.await_count, 1)
                schedule("")
                replies.set()
                await asyncio.gather(*state.inflight, return_exceptions=True)
                schedule("今天不发送")
                self.assertFalse(state.latest_payload["buffer_translation"])
                await srv._finish_translations(state)
                self.assertFalse(state.text_translations or state.finalized_results)
        asyncio.run(scenario())

    def test_matching_interim_skips_duplicate_prefix_and_still_drains_final(self):
        srv = self.srv
        async def scenario():
            state = srv.SessionState(epoch=2)
            def push(lines, text):
                srv._update_frame(state, srv._prepare_frame(state, {"lines": lines, "buffer_transcription": text}))
                srv.schedule_translations(state.active_frame(), state)
            with mock.patch.object(srv, "FAST_LIVE", True), \
                    mock.patch.object(srv, "translate_one", return_value="Today") as mt:
                push([], "今天")
                await asyncio.sleep(0)
                push([{"speaker": 1, "text": "今天"}], "开会")
                await asyncio.gather(*state.inflight)
                self.assertEqual(mt.await_count, 1)
                mt.return_value = "Meeting today"
                push([{"speaker": 1, "text": "今天开会。"}], "")
                await srv._finish_translations(state)
                srv._update_frame(state, srv._refresh_frame(state))
                self.assertEqual(srv.journal.all_records()[0]["dst"], "Meeting today")
                self.assertEqual(mt.await_count, 2)
        asyncio.run(scenario())

    def test_long_interim_reuses_safe_clause_breaks_without_shortening_source(self):
        srv = self.srv
        async def scenario():
            state = srv.SessionState()
            first = "仓库里还有一部分产品正在等待发货，"
            source = first + "所以我们需要尽快联系物流公司确认每个客户的收货地址"
            frame = {"lines": [], "buffer_transcription": source}
            with mock.patch.object(srv, "FAST_LIVE", True), mock.patch.object(srv, "translate_one", return_value="Goods are waiting") as mt:
                srv.schedule_translations(frame, state)
                await asyncio.gather(*state.inflight)
                self.assertEqual(mt.await_args.args[0], first)
                srv.fill_translations(frame, state)
                self.assertEqual(frame["buffer_translation"], "Goods are waiting")
                self.assertEqual(frame["buffer_transcription"], source)
                self.assertFalse(state.text_translations or state.finalized_results)
        asyncio.run(scenario())

    def test_weekday_survives_numeric_draft_trimming(self):
        srv = self.srv
        async def scenario():
            for source, good, wrong in (("星期五", "Friday", "Sunday"), ("周一", "Monday", "Friday"),
                                        ("礼拜三", "Wednesday", "Tuesday")):
                state = srv.SessionState()
                phrase = "交给经理的时间在" + source
                frame = {"lines": [], "buffer_transcription": phrase + "。"}
                with mock.patch.object(srv, "FAST_LIVE", True), mock.patch.object(srv, "translate_one", return_value=wrong) as mt:
                    srv.schedule_translations(frame, state)
                    await asyncio.gather(*state.inflight)
                    self.assertEqual(mt.await_args.args[0], phrase)
                    self.assertIsNone(state.interim)
                    self.assertTrue(srv._draft_facts_match(phrase, good, "英语"))
                    self.assertFalse(srv._draft_facts_match(good, "星期日", "简体中文"))
        asyncio.run(scenario())

    def test_fast_revisits_chinese_with_one_beam_but_preserves_explicit_settings(self):
        from types import SimpleNamespace
        import os

        srv = self.srv
        history = "之前已经确认的中文"
        transcribe = mock.Mock()
        model = SimpleNamespace(transcribe=transcribe)
        eng = SimpleNamespace(asr=SimpleNamespace(model=model))
        with mock.patch.object(srv, "FAST_LIVE", True), mock.patch.object(srv, "ASR_BEAM_SIZE", 2), \
                mock.patch.object(srv, "_asr_backend", "faster-whisper"), mock.patch.dict(os.environ):
            os.environ.pop("ASR_BEAM_SIZE", None)
            srv._tune_asr_engine(eng)
            for previous, expected in [("", 2), ("last phrase", 2), (history, 1)]:
                model.transcribe(b"", language=None, initial_prompt=previous)
                self.assertEqual(transcribe.call_args.kwargs["beam_size"], expected)
            os.environ["ASR_BEAM_SIZE"] = "2"
            model.transcribe(b"", language=None, initial_prompt=history)
            self.assertEqual(transcribe.call_args.kwargs["beam_size"], 2)

    def test_fast_decode_does_not_fall_back_to_multiple_passes(self):
        from types import SimpleNamespace
        srv = self.srv
        transcribe = mock.Mock(return_value=([], None))
        model = SimpleNamespace(transcribe=transcribe)
        eng = SimpleNamespace(asr=SimpleNamespace(model=model, transcribe_kargs={}))
        with mock.patch.object(srv, "FAST_LIVE", True), mock.patch.object(srv, "ASR_BEAM_SIZE", 2), \
                mock.patch.object(srv, "_asr_backend", "faster-whisper"):
            srv._tune_asr_engine(eng)
            eng.asr.model.transcribe(b"", language="zh", word_timestamps=True)
            options = transcribe.call_args.kwargs
            self.assertEqual(options["beam_size"], 2)
            self.assertEqual(options["temperature"], 0.0)
            eng.asr.model.transcribe(srv.np.zeros(32000, dtype=srv.np.float32), language="zh")
            self.assertEqual(transcribe.call_args.kwargs["max_new_tokens"], 41)
            eng.asr.model.transcribe(srv.np.zeros(96000, dtype=srv.np.float32), language="zh")
            self.assertEqual(transcribe.call_args.kwargs["max_new_tokens"], 92)
            eng.asr.model.transcribe(srv.np.zeros(208000, dtype=srv.np.float32), language="zh")
            self.assertNotIn("max_new_tokens", transcribe.call_args.kwargs)
            self.assertTrue(options["word_timestamps"])
            self.assertIn("简体中文", options["initial_prompt"])

    def test_nearby_clause_wins_over_late_cut_before_a_possessive_particle(self):
        srv = self.srv
        first = "下午还有一个小组讨论最后请各位经理在星期五之前把参加培训的人员名单交给人事部门"
        more = "如果还有其他问题可以在会议结束以后给我打电话谢谢大家"
        text = first + more
        with mock.patch.object(srv, "FAST_LIVE", True):
            saved = []
            for end in range(1, len(text) + 1):
                pieces = srv._live_zh_pieces(text[:end])
                self.assertEqual("".join(pieces), text[:end])
                self.assertEqual(pieces[:len(saved)], saved)
                saved = pieces[:-1]
            self.assertEqual(pieces, [first, more])

    def test_streaming_tokens_survive_matching_extension_then_disappear_on_cancellation(self):
        srv = self.srv

        async def scenario():
            state = srv.SessionState()
            gate = asyncio.Event()
            async def slow(text, *args, on_partial=None, **kwargs):
                on_partial("The customer")
                await gate.wait()
                return "The customer list"
            with mock.patch.object(srv, "FAST_LIVE", True), mock.patch.object(srv, "MT_STREAM", True), \
                    mock.patch.object(srv, "translate_one", side_effect=slow):
                payload = {"lines": [{"speaker": 1, "text": "客户名单"}]}
                srv.schedule_translations(payload, state)
                await asyncio.sleep(0)
                payload["lines"][0]["text"] += "交给人事部"
                srv.fill_translations(payload, state)
                self.assertEqual(payload["lines"][0]["preview"]["translation"], "The customer")
                payload["lines"][0]["text"] = "客户名单不能发"
                srv.fill_translations(payload, state)
                self.assertNotIn("preview", payload["lines"][0])
                srv._cancel_debounce(state)
                for task in state.inflight:
                    task.cancel()
                await asyncio.gather(*state.inflight, return_exceptions=True)
                self.assertFalse(state.streams or state.text_translations)
        asyncio.run(scenario())

    def test_draft_distinguishes_questions_and_quantifiers_from_rejections(self):
        matches = self.srv._draft_facts_match
        for src, dst in [
            ("大家给我们提了不少意见", "People gave us many suggestions."),
            ("看看有没有这一块的经验", "Check whether there is experience in this area."),
            ("有没有更好的建议", "Any better suggestions?"),
            ("请确认是否收到反馈", "Please confirm if you received feedback."),
        ]:
            self.assertTrue(matches(src, dst, "英语"), src)
            self.assertTrue(matches(dst, src, "简体中文"), src)
        for src, dst in [
            ("大家没有提出意见", "Everyone made suggestions."),
            ("所有没有付款的客户", "All paying customers."),
            ("有不少意见没有采纳", "Many suggestions were adopted."),
            ("不少于20个名额", "20 places."),
            ("有没有人不参加", "Is everyone attending?"),
            ("是否决议案", "The motion was passed."),
            ("没有更好的建议", "Any better suggestions?"),
        ]:
            self.assertFalse(matches(src, dst, "英语"), src)

    def test_polishing_does_not_invent_a_location_or_reverse_a_meeting_decision(self):
        safe = self.srv._safe_polish
        for src, changed in [
            ("右边是上", "右边是其他地区"),
            ("请各位经理在星期五前提交名单", "请各位经理在星期六前提交名单"),
            ("需要增加三个月的预算", "需要增加两个月的预算"),
            ("今天没有批准设备采购", "今天批准设备采购"),
            ("本次会议计划是5.1万元", "本次会议计划是51万元"),
        ]:
            self.assertFalse(safe(src, changed))
        self.assertTrue(safe("今天我们逃论发布计划", "今天我们讨论发布计划。"))
        self.assertTrue(safe("今天我们一起开会", "今天，我们一起开会。"))

    def test_longer_sentence_and_translation_window_keep_connected_details(self):
        srv = self.srv
        first = "今年我们要落实设备采购计划，"
        detail = "同时把现场检查和交付时间告诉客户。"
        text = first + detail
        with mock.patch.object(srv, "FAST_LIVE", True):
            self.assertEqual(srv._live_zh_pieces(text), [text])
            before = "今天我们需要和所有部门共同确认运输时间，然后请团队给每位客户发送最新的运输安排"
            self.assertGreater(srv._phrase_weight(before), 32)
            self.assertEqual(srv._phrase_weight(before), len(before) - 1)
            self.assertGreaterEqual(srv._phrase_limit(), 38)
            self.assertEqual(srv._live_zh_pieces("甲" * 31), ["甲" * 31])
        with mock.patch.object(srv, "FAST_LIVE", False):
            self.assertEqual(srv._phrase_limit(), 32)

    def test_fast_chinese_boundaries_are_stable_and_lossless(self):
        srv = self.srv
        phrases = ["我们先核对本周的工作进度，", "然后讨论下周的会议安排，", "最后请各位汇报进展。"]
        row = {"speaker": 1, "text": "".join(phrases), "start": "0", "end": "12"}
        with mock.patch.object(srv, "FAST_LIVE", True):
            parts = srv.split_long_lines([row])
            self.assertEqual([p["text"] for p in parts], [phrases[0] + phrases[1], phrases[2]])
            self.assertEqual(parts[0]["start"], "0:00:00")
            self.assertEqual(parts[-1]["end"], "0:00:12")
            self.assertTrue(all(a["end"] == b["start"] for a, b in zip(parts, parts[1:])))
            speech = ("我们先核对本周的工作进度然后讨论下周的会议安排请把已经完成的项目和还需要协调的事项"
                      "整理成一份报告我们会在周五下午把报告发给所有参会人员")
            prior = []
            for i in range(1, len(speech) + 1):
                texts = [p["text"] for p in srv.split_long_lines([dict(row, text=speech[:i])])]
                self.assertEqual("".join(texts), speech[:i])
                self.assertEqual(texts[:len(prior)], prior)
                prior = texts[:-1]
            self.assertGreaterEqual(len(texts), 3)
            self.assertIn("请把已经完成的项目和还需要协调的事项整理成一份报告", texts)
            self.assertLessEqual(max(map(len, texts)), 38)
            # A late comma/turn just past the fallback window cannot move an earlier cut.
            for speech in ("甲" * 38 + "，我们继续补充说明", "甲" * 38 + "然后继续补充说明"):
                prior = []
                for i in range(1, len(speech) + 1):
                    texts = [p["text"] for p in srv.split_long_lines([dict(row, text=speech[:i])])]
                    self.assertEqual("".join(texts), speech[:i])
                    self.assertEqual(texts[:len(prior)], prior)
                    prior = texts[:-1]
            english = dict(row, text="Please report the current status of the work, then check all documents with the client.")
            self.assertEqual(srv.split_long_lines([english]), [english])
            for intro in ("2026年12月12日", "第3项"):
                continuous = intro + "当前这个项目的工作计划仍然需要各个部门确认相关的任务负责人和安排人员进行必要的沟通协调工作"
                texts = [p["text"] for p in srv.split_long_lines([dict(row, text=continuous)])]
                self.assertEqual("".join(texts), continuous)
                self.assertTrue(texts[0].startswith(intro))
                self.assertGreaterEqual(len(texts), 2)
        with mock.patch.object(srv, "FAST_LIVE", False):
            self.assertEqual(srv.split_long_lines([row]), [row])

    def test_fast_split_keeps_short_asr_fragments_together(self):
        # ASR sometimes inserts full stops before the object of a sentence.
        first = "今天我们先讨论。一下目前的施工进度。"
        second = "然后请各位介绍。下周的工作计划。"
        third = "最后请把完成。的项目整理成一份报告。"
        with mock.patch.object(self.srv, "FAST_LIVE", True):
            parts = self.srv.split_long_lines([{"text": first + second + third}])
            self.assertEqual([p["text"] for p in parts], [first, second, third])

    def test_fast_split_keeps_terms_amounts_and_dates(self):
        from dataclasses import replace
        srv = self.srv
        term = "城市轨道交通牵引变电所"
        snapshot = replace(srv._get_glossary_snapshot(), entries=({"src": term, "dst": "traction substation"},))
        with mock.patch.object(srv, "FAST_LIVE", True), mock.patch.object(srv, "_get_glossary_snapshot", return_value=snapshot):
            for unit in (term, "1,250.75万元", "2026年12月12日", "十五点三十分", "3.14公里"):
                line = "今天我们需要核查项目建设的相关数据" + unit + "并且把采购计划整理成报告交给所有参会人员"
                parts = [p["text"] for p in srv.split_long_lines([{"text": line}])]
                self.assertGreater(len(parts), 1)
                self.assertEqual("".join(parts), line)
                self.assertTrue(any(unit in p for p in parts), parts)

    def test_fast_idle_row_starts_immediately_but_coalesces_revisions(self):
        srv = self.srv

        async def scenario():
            for delay in (0.18, 0.45):
                state = srv.SessionState(epoch=1)
                with mock.patch.object(srv, "FAST_LIVE", True), mock.patch.object(srv, "MT_DEBOUNCE", delay), \
                        mock.patch.object(srv, "translate_one", return_value="Today") as mt:
                    srv.schedule_translations({"lines": [{"speaker": 1, "text": "今天"}]}, state)
                    await asyncio.sleep(0)
                    self.assertEqual(mt.await_count, int(delay == 0.18))
                    srv.schedule_translations({"lines": [{"speaker": 1, "text": "今天我们"}]}, state)
                    await asyncio.sleep(0)
                    self.assertEqual(mt.await_count, int(delay == 0.18))
                    srv._cancel_debounce(state)
        asyncio.run(scenario())

    def test_fast_preview_bypasses_refine_then_drains_with_complete_translation(self):
        srv = self.srv
        state = srv.SessionState(epoch=1)
        text = "请确认会议安排"
        raw = {"speaker": 1, "text": text}

        async def scenario():
            with mock.patch.object(srv, "FAST_LIVE", True), \
                    mock.patch.object(srv, "translate_one", side_effect=["Check the plan", "Confirmed final"]) as mt, \
                    mock.patch.object(srv, "refine_asr_text", return_value=text + "。") as refine:
                srv._update_frame(state, srv._prepare_frame(state, {"lines": [raw]}))
                srv.schedule_translations(state.active_frame(), state)
                await asyncio.gather(*state.inflight)
                srv._update_frame(state, srv._refresh_frame(state))
                refine.assert_not_awaited()
                self.assertEqual(state.latest_payload["lines"][0]["preview"]["translation"], "Check the plan")
                self.assertEqual(srv.journal.all_records()[0]["dst"], "")
                await srv._finish_translations(state)
                self.assertEqual(refine.await_count, 1)
                self.assertEqual(mt.await_args_list[-1].args[0], text + "。")
                self.assertEqual(srv.journal.all_records()[0]["dst"], "Confirmed final")
        asyncio.run(scenario())

    def test_split_long_lines_natural_breaks_and_proportional_timestamps(self):
        long_text = (
            "我们前面刚刚装好批处理工具，默认有三个数据库。"
            "用哪一个都不适合独立项目，我们最好给它新建一个专用库叫textlab。"
            "另外连接数据库的时候还需要配置一个单独用户，安装时默认只有管理员用户superuser。"
            "如果建了这个新的数据库，管理员和业务服务可以分别授权访问，避免权限混用。"
        )
        lines = [{"speaker": 1, "start": "0:00:00", "end": "0:04:00", "text": long_text}]
        parts = self.srv.split_long_lines(lines, soft_chars=35, hard_chars=80)
        self.assertGreaterEqual(len(parts), 3)
        self.assertEqual(parts[0]["start"], "0:00:00")
        self.assertEqual(parts[-1]["end"], "0:04:00")
        for p in parts:
            self.assertLessEqual(len(p["text"]), 95)

        # 超长无句号文本也应按逗号/空格在 hard_chars 附近兜底分段
        no_period = "首先检查线上部署状态，接着核对数据库连接字符串，然后确认管理员账户密码，最后验证前端页面实时刷新是否正常"
        parts2 = self.srv.split_long_lines(
            [{"speaker": 1, "start": "0:00:00", "end": "0:00:30", "text": no_period}],
            soft_chars=25,
            hard_chars=28,
        )
        self.assertGreaterEqual(len(parts2), 2)

    def test_install_tail_flush_rescues_uncommitted_buffer_before_long_silence(self):
        from types import SimpleNamespace

        reset_called = []

        class FakeTrans:
            def __init__(self):
                self.transcript_buffer = SimpleNamespace(
                    buffer=[SimpleNamespace(text="尾部重要句子"), SimpleNamespace(text="不丢失")]
                )

            def end_silence(self, duration, offset):
                reset_called.append(duration)
                if duration >= 5.0:
                    self.transcript_buffer.buffer.clear()

        class FakeProc:
            def __init__(self):
                self.transcription = FakeTrans()
                self.state = SimpleNamespace(tokens=[], new_tokens=[])

        proc = FakeProc()
        self.srv.install_tail_flush(proc)
        # 短停顿 <5s 不强制抢救；长停顿 >=5s 重置前抢救末尾未提交 token
        proc.transcription.end_silence(2.0, 1.0)
        self.assertEqual(len(proc.state.tokens), 0)
        proc.transcription.end_silence(6.0, 3.0)
        self.assertEqual(reset_called, [2.0, 6.0])
        self.assertEqual([t.text for t in proc.state.tokens], ["尾部重要句子", "不丢失"])
        self.assertEqual([t.text for t in proc.state.new_tokens], ["尾部重要句子", "不丢失"])

    def test_single_file_journal_complete_export_even_when_dom_pruned(self):
        from core.journal import LiveSessionJournal

        jpath = self.tmp_dir / ".live_session.jsonl"
        j = LiveSessionJournal(jpath, max_bytes=4096)
        ep = j.next_session_epoch()
        many_lines = [
            {
                "speaker": 1,
                "start": f"0:{i // 60:02d}:{i % 60:02d}",
                "end": f"0:{(i + 1) // 60:02d}:{(i + 1) % 60:02d}",
                "text": f"第{i}句会议原文。",
                "translation": f"Sentence {i}.",
            }
            for i in range(40)
        ]
        j.upsert_payload_lines(ep, many_lines)
        # 目录中自始至终只有 1 个动态记录文件
        self.assertEqual([p.name for p in self.tmp_dir.glob("*.jsonl")], [".live_session.jsonl"])
        # 哪怕前端 DOM 因滑动窗口只保留最近 5 条，导出仍返回全部 40 条
        self.srv.journal = j
        client, _ = self._make_client()
        with client:
            client.get("/subtitle")
            resp = client.post(
                "/export",
                json={
                    "format": "md",
                    "directory": str(self.tmp_dir / "exports"),
                    "filename": "完整纪要",
                    "records": [{"speaker": "发言人 1", "time": "0:00:39 – 0:00:40", "src": "第39句会议原文。", "dst": "Sentence 39."}],
                },
            ).json()
            self.assertTrue(resp["ok"])
            self.assertGreaterEqual(resp["count"], 30)
            md_txt = Path(resp["path"]).read_text(encoding="utf-8")
            self.assertIn("Sentence 39.", md_txt)
            # 验证上限裁剪不会让文件无限制膨胀（用独立的临时文件避免污染 setUp 状态）
            j_cap = LiveSessionJournal(self.tmp_dir / ".cap_session.jsonl", max_bytes=4096)
            huge = [
                {"speaker": 1, "start": "0:00:00", "end": "0:00:01", "text": f"超长记录{i}-" + ("X" * 160), "translation": "T"}
                for i in range(60)
            ]
            j_cap.upsert_payload_lines(j_cap.next_session_epoch(), huge)
            self.assertLessEqual((self.tmp_dir / ".cap_session.jsonl").stat().st_size, 4096)

            # 清屏接口原地清空同一文件
            c_res = client.post("/journal/clear").json()
            self.assertTrue(c_res["ok"])
            self.assertEqual(j.all_records(), [])
            self.assertEqual(jpath.read_text(encoding="utf-8"), "")

    def test_refine_cache_short_skip_and_runtime_config_toggle(self):
        async def _check():
            fake_resp = mock.MagicMock()
            fake_resp.raise_for_status = mock.MagicMock()
            fake_resp.json.return_value = {
                "choices": [{"message": {"content": "今天我们讨论发布计划。"}}]
            }
            mock_client = mock.AsyncMock()
            mock_client.post.return_value = fake_resp

            self.srv._refine_cache.clear()
            with mock.patch.object(self.srv, "ASR_REFINE", True), \
                 mock.patch.object(self.srv, "REFINE_URL", "http://127.0.0.1:8081/v1/chat/completions"), \
                 mock.patch.object(self.srv, "_mt_client", mock_client):
                # 极短口水词直接跳过，不触发推理请求
                self.assertEqual(await self.srv.refine_asr_text("嗯"), "嗯")
                mock_client.post.assert_not_called()

                # 首次正常润色并写入缓存
                out1 = await self.srv.refine_asr_text("今天我们逃论发布计划")
                self.assertEqual(out1, "今天我们讨论发布计划。")
                self.assertEqual(mock_client.post.call_count, 1)

                # 相同句子第二次直接命中 LRU 缓存，不重复请求
                out2 = await self.srv.refine_asr_text("今天我们逃论发布计划")
                self.assertEqual(out2, "今天我们讨论发布计划。")
                self.assertEqual(mock_client.post.call_count, 1)

        import asyncio
        asyncio.run(_check())

        client, _ = self._make_client()
        with client:
            client.get("/subtitle")
            client.post("/config", json={"asr_refine": True})
            self.assertFalse(client.get("/health").json().get("asr_refine"))

    def test_is_compute_congested_idle_allows_backfill_and_option1_smart_refine(self):
        st = self.srv.MTState()
        st.latencies.extend([12.0, 18.0])
        # 关键修复：历史延迟高但当前无进行中翻译 (inflight=0) 时，绝不假锁死 flusher 补译
        self.assertFalse(st.is_compute_congested(0))
        self.assertTrue(st.is_compute_congested(1))

        # 方案一智能分流润色：纯外语与翻译态下的长句 CPU 润色应自动跳过；中文 GPU 态保留润色
        self.assertTrue(self.srv.should_skip_llm_refine("Please check the API throughput right now.", refine_ngl=99))
        self.assertFalse(self.srv.should_skip_llm_refine("今天我们检查一下接口吞吐量。", refine_ngl=99, target_lang="双语互译"))
        self.assertTrue(
            self.srv.should_skip_llm_refine(
                "今天我们要核对整套实时字幕系统在长会议中的连续断句与并发调度能力。",
                refine_ngl=0,
                target_lang="双语互译",
            )
        )
        self.assertFalse(
            self.srv.should_skip_llm_refine(
                "今天我们要核对整套实时字幕系统在长会议中的连续断句与并发调度能力。",
                refine_ngl=0,
                target_lang="不翻译",
            )
        )


if __name__ == "__main__":
    unittest.main()
