"""回归测试：所有 .bat 必须是纯 ASCII 字节。

中文 Windows 的 cmd.exe 按系统代码页（CP936/GBK）解析 bat 字节流；
一旦 bat 里混入 UTF-8 中文，命令分隔符会被乱码字节污染，导致命令被拆散。
此测试用于防止今后回退。
"""
import unittest

from tests._bootstrap import ROOT


class TestBatFilesAreAscii(unittest.TestCase):
    def test_all_bat_files_are_pure_ascii(self):
        bats = sorted(ROOT.glob("*.bat"))
        self.assertTrue(bats, "未找到任何 .bat 文件")
        for bat in bats:
            with self.subTest(bat=bat.name):
                data = bat.read_bytes()
                offenders = [b for b in data if b >= 128]
                self.assertEqual(
                    offenders, [],
                    f"{bat.name} 含非 ASCII 字节，前几个为：{offenders[:10]}")
                self.assertEqual(data.decode("ascii").encode("ascii"), data)

    def test_former_chinese_bats_are_ascii(self):
        """三个曾经的乱码源单独列明，便于定位失败原因。"""
        for name in ("命令行菜单.bat", "安装环境.bat", "启动字幕.bat"):
            with self.subTest(bat=name):
                data = (ROOT / name).read_bytes()
                self.assertTrue(all(b < 128 for b in data), f"{name} 仍有非 ASCII 字节")

    def test_console_launcher_delegates_to_menu_py(self):
        data = (ROOT / "命令行菜单.bat").read_bytes().decode("ascii")
        self.assertIn("menu.py", data)
        self.assertIn("chcp 65001", data)
        self.assertIn('cd /d "%~dp0"', data)

    def test_desktop_launchers_stay_in_the_project(self):
        from core import __version__
        launch = (ROOT / "启动字幕.bat").read_text("ascii")
        setup = (ROOT / "安装环境.bat").read_text("ascii")
        self.assertIn(f'dist\\*{__version__}', launch)
        self.assertIn("portable.json", launch)
        self.assertNotIn("whisperlivekit", launch.lower())
        for script in (launch, setup):
            self.assertIn('cd /d "%~dp0"', script)
            self.assertIn("desktop_app.py --install-dir .", script)
        self.assertIn("--setup", setup)


if __name__ == "__main__":
    unittest.main()
