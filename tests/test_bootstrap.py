"""bootstrap.py 纯函数测试：依赖清单、分批安装、pip 命令生成与中断提示。

用 mock 替换 subprocess.check_call，不实际安装任何包。
"""
import argparse
import sys
import unittest
from unittest import mock

from tests._bootstrap import ROOT

sys.path.insert(0, str(ROOT))

import bootstrap  # noqa: E402


class TestPackageList(unittest.TestCase):
    def test_no_invalid_wlk_extra(self):
        for package in bootstrap.PKGS:
            with self.subTest(package=package):
                self.assertNotIn("[", package,
                                 "WLK 0.2.19 不提供 extra，勿写 whisperlivekit[...]")

    def test_required_packages_present_and_unique(self):
        for required in ("whisperlivekit", "faster-whisper", "fastapi",
                         "httpx", "uvicorn", "huggingface_hub"):
            self.assertIn(required, bootstrap.PKGS)
        self.assertEqual(len(bootstrap.PKGS), len(set(bootstrap.PKGS)))


class TestPipCommand(unittest.TestCase):
    def test_install_command_shape(self):
        self.assertEqual(
            bootstrap.pip_command(["httpx"], mirror=True),
            [sys.executable, "-m", "pip", "install", "httpx",
             "-i", bootstrap.PIP_MIRROR],
        )

    def test_upgrade_command_shape(self):
        self.assertEqual(
            bootstrap.pip_upgrade_command(),
            [sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
        )

    def test_first_attempt_does_not_upgrade_pip(self):
        with mock.patch("builtins.print"), \
                mock.patch.object(bootstrap, "is_installed", return_value=False), \
                mock.patch.object(bootstrap.subprocess, "check_call") as check_call:
            self.assertTrue(bootstrap.pip_install())
        self.assertEqual(check_call.call_count, 1)
        self.assertNotIn("--upgrade", check_call.call_args_list[0].args[0])

    def test_retry_upgrades_pip_and_uses_mirror(self):
        calls = []

        def fake_check_call(cmd):
            calls.append(cmd)
            if len(calls) == 1:
                raise bootstrap.subprocess.CalledProcessError(1, cmd)
            return 0

        with mock.patch("builtins.print"), \
                mock.patch.object(bootstrap, "is_installed", return_value=False), \
                mock.patch.object(bootstrap.subprocess, "check_call",
                                  side_effect=fake_check_call):
            self.assertTrue(bootstrap.pip_install())
        self.assertEqual(len(calls), 3)
        self.assertIn("--upgrade", calls[1])
        self.assertIn(bootstrap.PIP_MIRROR, calls[1])
        self.assertIn(bootstrap.PIP_MIRROR, calls[2])

    def test_mirror_failure_returns_false_without_infinite_retry(self):
        with mock.patch("builtins.print"), \
                mock.patch.object(bootstrap, "is_installed", return_value=False), \
                mock.patch.object(
                    bootstrap.subprocess, "check_call",
                    side_effect=bootstrap.subprocess.CalledProcessError(1, "pip"),
                ):
            self.assertFalse(bootstrap.pip_install())


class TestInterruptHint(unittest.TestCase):
    def test_keyboard_interrupt_gives_chinese_hint_and_exit_130(self):
        with mock.patch("builtins.print"), \
                mock.patch.object(bootstrap, "is_installed", return_value=False), \
                mock.patch.object(bootstrap.subprocess, "check_call",
                                  side_effect=KeyboardInterrupt):
            with self.assertRaises(SystemExit) as ctx:
                bootstrap.pip_install()
        self.assertEqual(ctx.exception.code, 130)
        self.assertIn("[中断]", bootstrap.INTERRUPT_HINT)
        self.assertIn("缓存", bootstrap.INTERRUPT_HINT)
        self.assertIn("重跑", bootstrap.INTERRUPT_HINT)


class TestBatchedInstall(unittest.TestCase):
    def test_batches_partition_all_packages_without_duplicates(self):
        self.assertEqual(bootstrap.LIGHT_PKGS + bootstrap.HEAVY_PKGS,
                         bootstrap.PKGS)
        self.assertFalse(set(bootstrap.LIGHT_PKGS) & set(bootstrap.HEAVY_PKGS))
        self.assertEqual(len(bootstrap.PKGS), len(set(bootstrap.PKGS)))

    def test_heavy_packages_are_in_heavy_batch(self):
        for required in ("whisperlivekit", "faster-whisper", "torchaudio"):
            self.assertIn(required, bootstrap.HEAVY_PKGS)
        self.assertIn("fastapi", bootstrap.LIGHT_PKGS)

    def test_heavy_hint_explains_wait_and_resume(self):
        hint = bootstrap.HEAVY_INSTALL_HINT
        for keyword in ("PyTorch", "3-10", "进度条", "Ctrl+C", "缓存", "重跑"):
            with self.subTest(keyword=keyword):
                self.assertIn(keyword, hint)

    def test_install_command_has_no_input_and_progress_bar(self):
        cmd = bootstrap.install_command(["httpx"], mirror=True)
        self.assertIn("--no-input", cmd)
        self.assertIn("--progress-bar", cmd)
        self.assertIn("on", cmd)
        self.assertIn(bootstrap.PIP_MIRROR, cmd)
        # 通用参数须位于 'install' 之后、包名之前。
        self.assertEqual(cmd[:6], [sys.executable, "-m", "pip", "install",
                                   "--no-input", "--progress-bar"])
        self.assertIn("httpx", cmd)

    def test_installed_packages_are_skipped(self):
        with mock.patch("builtins.print") as printed, \
                mock.patch.object(bootstrap, "is_installed",
                                  side_effect=lambda name: name == "httpx"), \
                mock.patch.object(bootstrap.subprocess, "check_call") as check_call:
            self.assertTrue(bootstrap.pip_install(["httpx", "uvicorn"]))
        self.assertEqual(check_call.call_count, 1)
        cmd = check_call.call_args.args[0]
        self.assertIn("uvicorn", cmd)
        self.assertNotIn("httpx", cmd)
        joined = " ".join(str(c.args[0]) for c in printed.call_args_list
                          if c.args)
        self.assertIn("[跳过]", joined)

    def test_all_installed_skips_pip_call_entirely(self):
        with mock.patch("builtins.print"), \
                mock.patch.object(bootstrap, "is_installed", return_value=True), \
                mock.patch.object(bootstrap.subprocess, "check_call") as check_call:
            self.assertTrue(bootstrap.pip_install(["httpx", "uvicorn"]))
        self.assertEqual(check_call.call_count, 0)

    def test_main_installs_light_batch_before_heavy_batch(self):
        args = argparse.Namespace(skip_model=True, skip_pip=False,
                                  mirror=False, tier="auto")
        hardware = mock.Mock()
        hardware.recommend.return_value = {"tier": "1.8b"}
        with mock.patch.object(bootstrap.argparse.ArgumentParser, "parse_args",
                               return_value=args), \
                mock.patch.object(bootstrap, "load_env", return_value=0), \
                mock.patch.object(bootstrap, "detect", return_value=hardware), \
                mock.patch.object(bootstrap, "describe", return_value=""), \
                mock.patch.object(bootstrap, "split_installed",
                                  return_value=(["whisperlivekit"], [])), \
                mock.patch.object(bootstrap, "pip_install",
                                  return_value=True) as pip_install, \
                mock.patch.object(bootstrap, "check_ffmpeg", return_value=True), \
                mock.patch.object(bootstrap, "find_llama_server",
                                  return_value=None), \
                mock.patch.object(bootstrap, "install_hint", return_value=""), \
                mock.patch("builtins.print") as printed:
            bootstrap.main()
        self.assertEqual(
            pip_install.call_args_list,
            [mock.call(bootstrap.LIGHT_PKGS, False,
                       label="[1/2] 轻量核心包"),
             mock.call(bootstrap.HEAVY_PKGS, False,
                       label="[2/2] 重型语音依赖")],
        )
        joined = " ".join(str(c.args[0]) for c in printed.call_args_list
                          if c.args)
        self.assertIn(bootstrap.HEAVY_INSTALL_HINT, joined)


if __name__ == "__main__":
    unittest.main()
