"""doctor.py 纯函数测试：pip 命令、.env 解析、汇总与报告格式化。"""
import sys
import tempfile
import unittest
from pathlib import Path

from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))
import doctor  # noqa: E402


class TestPipCommand(unittest.TestCase):
    def test_single_package(self):
        self.assertEqual(doctor.pip_command(["httpx"]), "python -m pip install httpx")

    def test_extra_spec_is_quoted(self):
        self.assertEqual(
            doctor.pip_command(["whisperlivekit[faster-whisper]"]),
            'python -m pip install "whisperlivekit[faster-whisper]"')

    def test_mirror_suffix(self):
        cmd = doctor.pip_command(["httpx", "uvicorn"], mirror=True)
        self.assertEqual(
            cmd,
            f"python -m pip install httpx uvicorn -i {doctor.PIP_MIRROR}")

    def test_empty_packages(self):
        self.assertEqual(doctor.pip_command([], mirror=True), "python -m pip install ")


class TestParseEnvFile(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_missing_file(self):
        self.assertEqual(doctor.parse_env_file(Path(self._tmp.name) / "absent"), {})

    def test_skips_comments_empty_and_invalid(self):
        path = Path(self._tmp.name) / ".env"
        path.write_text(
            "# KEY=ignored\n\nNO_SEPARATOR\nEMPTY=\n"
            'A="quoted value"\nB=\'single\'\nC=plain\n',
            encoding="utf-8",
        )
        self.assertEqual(
            doctor.parse_env_file(path),
            {"A": "quoted value", "B": "single", "C": "plain"})

    def test_does_not_modify_environment(self):
        path = Path(self._tmp.name) / ".env"
        path.write_text("SHIZHIMU_DOCTOR_SIDE_EFFECT=value\n", encoding="utf-8")
        doctor.parse_env_file(path)
        self.assertNotIn("SHIZHIMU_DOCTOR_SIDE_EFFECT", __import__("os").environ)


class TestMakeCheckAndSummarize(unittest.TestCase):
    def test_make_check_shape(self):
        check = doctor.make_check("x", "名称", doctor.OK, "详情")
        self.assertEqual(
            check,
            {"id": "x", "name": "名称", "status": doctor.OK, "detail": "详情", "fix": ""})

    def test_summarize_ready(self):
        checks = [
            doctor.make_check("python", "Python", doctor.OK, "3.13"),
            doctor.make_check("port.8000", "端口", doctor.WARN, "已占用", "修改端口"),
        ]
        summary = doctor.summarize(checks)
        self.assertTrue(summary["ready"])
        self.assertEqual(summary["blockers"], [])
        self.assertEqual(summary["warnings"], ["port.8000"])
        self.assertEqual(len(summary["next_steps"]), 1)
        self.assertIn("python start.py", summary["next_steps"][0])

    def test_summarize_blockers_and_dedup_fixes(self):
        checks = [
            doctor.make_check("dep.httpx", "httpx", doctor.MISSING, "未安装", "PIP_CMD"),
            doctor.make_check("dep.numpy", "numpy", doctor.MISSING, "未安装", "PIP_CMD"),
            doctor.make_check("gguf", "模型", doctor.MISSING, "未找到", "DOWNLOAD_CMD"),
        ]
        summary = doctor.summarize(checks)
        self.assertFalse(summary["ready"])
        self.assertEqual(summary["blockers"], ["dep.httpx", "dep.numpy", "gguf"])
        self.assertEqual(summary["warnings"], [])
        self.assertEqual(summary["next_steps"],
                         ["PIP_CMD", "DOWNLOAD_CMD",
                          "修复后运行 python doctor.py 复查，再执行 python start.py"])


class TestFormatReport(unittest.TestCase):
    def test_full_report_shows_status_fix_and_conclusion(self):
        checks = [
            doctor.make_check("python", "Python", doctor.OK, "3.13"),
            doctor.make_check("ffmpeg", "ffmpeg", doctor.MISSING, "未找到", "brew install ffmpeg"),
        ]
        summary = doctor.summarize(checks)
        report = doctor.format_report(checks, summary)
        self.assertIn("[OK] Python", report)
        self.assertIn("[缺失] ffmpeg", report)
        self.assertIn("建议：brew install ffmpeg", report)
        self.assertIn("[结论] 环境未就绪，缺失 1 项：ffmpeg", report)

    def test_quiet_report_hides_ok_items(self):
        checks = [
            doctor.make_check("python", "Python", doctor.OK, "3.13"),
            doctor.make_check("env", ".env", doctor.WARN, "未创建"),
        ]
        summary = doctor.summarize(checks)
        quiet = doctor.format_quiet(checks, summary)
        self.assertNotIn("Python", quiet)
        self.assertIn("[警告] .env", quiet)
        self.assertIn("[结论] 环境就绪。", quiet)


class TestPythonVersionStatus(unittest.TestCase):
    """版本判定用注入的元组测试，不依赖本机真实 Python 版本。"""

    def test_officially_supported_versions_are_ok(self):
        for version in ((3, 11, 0), (3, 12, 9), (3, 13, 14)):
            with self.subTest(version=version):
                status, detail, fix = doctor.python_version_status(version)
                self.assertEqual(status, doctor.OK)
                self.assertIn(".".join(str(v) for v in version), detail)
                self.assertEqual(fix, "")

    def test_3_14_is_warning_not_blocker(self):
        status, detail, fix = doctor.python_version_status((3, 14, 2))
        self.assertEqual(status, doctor.WARN)
        self.assertIn("3.14.2", detail)
        self.assertIn("3.13", detail)  # 说明官方支持范围
        check = doctor.make_check("python", "Python 版本", status, detail, fix)
        summary = doctor.summarize([check])
        self.assertTrue(summary["ready"])
        self.assertEqual(summary["blockers"], [])
        self.assertEqual(summary["warnings"], ["python"])

    def test_unsupported_versions_are_missing(self):
        for version in ((2, 7, 18), (3, 10, 13), (3, 15, 0), (4, 0, 0)):
            with self.subTest(version=version):
                status, detail, fix = doctor.python_version_status(version)
                self.assertEqual(status, doctor.MISSING)
                self.assertIn("3.11 ~ 3.14", detail)
                self.assertTrue(fix)

    def test_accepts_sys_version_info_like_sequence(self):
        status, _, _ = doctor.python_version_status((3, 14, 2, "final", 0))
        self.assertEqual(status, doctor.WARN)


if __name__ == "__main__":
    unittest.main()
