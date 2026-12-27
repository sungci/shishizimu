# 实时字幕 3.1.0 本地版

<img src="assets/app_icon.svg" width="64" height="64" alt="实时字幕">

实时字幕在本机识别中英文会议语音，显示原文与译文，支持电脑声音与麦克风独立识别，可导出 Word、Markdown 和纯文本记录。

[下载 Windows x64 正式版](https://github.com/sungci/shishizimu/releases/latest) · [使用说明](使用说明.md) · [第三方声明](THIRD_PARTY_NOTICES.md)

## 3.1.0 本地词库升级

本地离线目录中的入口为 `实时字幕3.1.0.exe`。交通工程词库按专业分类。在“设置 → 启动配置 → 术语表”选“交通工程”时使用全部专业，也可按会议主题只选一个专业。选项后的数字是主词条数量，别名不重复计数。保留原有识别与翻译模型、双路处理方式和推理参数。

词表采用 UTF-8 文本，按 Tab 分列。前两列为中文词、首选英文。内置词表随后可填专业、中文别名、英文别名和歧义标记，同列别名用 `|` 分隔。自定义 CSV 仍支持原来的词对和备注。专业筛选只在内置表头声明 `# @categories: enabled` 时启用。选择专业后，词条增删限定于该专业。中英文整词按方向和长度匹配，首选词优先于别名。`guard` 需领域语境，`ambiguous` 对英文匹配额外要求专业语境，未能消除的同名歧义跳过。每次送译只提供当前话段的相关词，最多 12 条、220 字符，过长的词条整体跳过。原始识别内容保留。

本地词库含个人提供的参考资料整理结果，限本地使用，未随下方公开版本发布。对外分发前需单独确认授权范围。

公开的 3.0.0 版可下载便携 ZIP，完整解压后打开 `实时字幕3.0.0.exe`。发布附件不含模型，首次配置需要联网。升级前请退出旧版，备份 `portable.json`、`exports` 和 `glossaries`。可用 PowerShell 的 `Get-FileHash -Algorithm SHA256 <文件名>` 与 Release 中的 `SHA256SUMS.txt` 核对。

## 3.0.0 正式版

- 在支持 Windows CPU Sets 的混合架构处理器上优先使用性能核。启动引擎和每次开始收音时核对可用核心，尊重外部分配。系统不支持或申请失败时沿用系统调度。拥塞不再撤销性能核偏好，消费端异常退出或超时会释放收音会话。
- 识别保留双线程。快速档在句中提供预译，句末独立定稿。可选择 X-ASR 480 ms、双路独立识别和中英双语互译，具体设置见使用说明。
- 页面支持直接调整字号、锁定回看和返回最新字幕。查看故障时，使用本机的数字诊断日志，无需提交会议音频或转写。

## 运行链路

1. 浏览器或 `audio_agent.py` 输出 16 kHz PCM16。网页会议只分享所选标签页，客户端会议收集系统播放声音，网页和托管客户端的两路音频按系统声在左、麦克风在右交错传输。未声明 `channels=2` 的单声道接口保持兼容。
2. `core/online_asr.py` 用一个 CPU X-ASR 中英文转导器处理所有音频，独立模式下每路有单独的解码流、断句时钟和降噪状态。自动模式启动时实测 160 ms 档，仅麦克风时处理耗时超过音频时长 70% 就尝试 480 ms。默认音源有两路时，超过 37.5% 就先测速 480 ms，争取保留双路独立识别。选定档位的耗时占比不超过 37.5% 才默认双路独立，否则合并。数字是分块毫秒数，不能用作用户可见延迟。请在“启动配置”中选择识别档位和双路模式，停收后保存并重启。
3. `03_server.py` 直接读取增量原文，无需在首次收音时导入旧识别引擎。按完整句末标点断句，逗号和分号保留在句内，停顿、无标点超长发言和停收仍有收尾机制。声纹使用 CAMP++ 或轻量声学特征，配色由发言人编号决定。独立模式保留编号 8 给麦克风。同一音轨中重叠的多人仍难区分。
4. `core/translation_route.py` 按方向分派已确认的句子。默认英译中，中文夹杂常见缩写不翻译，混说时译文栏只翻译提取的英文短语。中译英和双语互译均可选。术语表启用时，单独出现且译法唯一的 HSR 等词可直接查表。英文匹配支持常见复数、连字符和专业别名。送译前只纠正白名单中的易混专业词。缩写区分大小写，AT 还需匹配供电语境。术语检查仅统计已确认译文中缺少首选译法的次数，见 `/metrics` 中的 `mt_term_misses`。语言判断使用文本规则，专名、短语、缩写存在歧义。
5. 默认使用 [StreamRevise 1.8B](https://huggingface.co/febilly/Hy-MT3-1.8B-StreamRevise-GGUF) 量化模型。快速档在每个声道维护一个在途预览和一个最新待译前缀。预览只在原文仍匹配时显示。句末独立翻译不传入预译文本，完整句子按原文、译向和术语版本缓存。只有定稿进入记录和导出。预览失败会暂停预览，仍可继续定稿。llama-server 使用两个并发槽，提示缓存上限为 256 MiB。7B 继续使用旧的整句路径。

## 本机使用

在开发目录中，双击 `启动字幕.bat` 使用 `dist/实时字幕3.1.0/实时字幕3.1.0.exe`。没有离线包时，该入口使用当前项目的源码和配置。源码调试可运行 `python -B desktop_app.py --install-dir .`，配置向导可用 `安装环境.bat` 打开。需要分步启动服务时使用 `命令行菜单.bat`。验证过程文件保存在 `build/`，本机发布附件在 `dist/github-v3.0.0/`。

从 [GitHub Releases](https://github.com/sungci/shishizimu/releases/latest) 下载 `RealtimeSubtitle-v3.0.0-portable-win64.zip`。完整解压到可写目录，运行其中的 `实时字幕3.0.0.exe`，公开附件不含模型，按网页引导联网补齐模型和运行组件。程序、模型和日志默认跟随解压目录，会议记录和导出文档默认保存到该目录下的 `exports`。移动时请先退出程序，再整体移动文件夹。

已有完整离线包时，模型齐全即可直接启动。使用 `--setup` 直接进入配置，`--check` 只检查组件，`--no-browser` 禁止自动打开浏览器。

如果本机已经准备好运行环境、音频组件、llama-server 和 HY-MT GGUF，可以用 `python start.py` 启动本机服务。默认网页为 `http://127.0.0.1:8000/subtitle`，端口占用时以启动输出为准。手动收音设备清单用 `python audio_agent.py --list-devices` 查看。Windows 启动器采用按版本隔离的配置索引。

## 模型与安装

- [X-ASR-zh-en 模型说明](https://huggingface.co/GilgameshWind/X-ASR-zh-en) 和 [sherpa-onnx 接入说明](https://k2-fsa.github.io/sherpa/onnx/x-asr/index.html)。`core/xasr.py` 固定下载版本、校验压缩包和解压文件。启动前检查模型哈希，安装和运行使用同一目录约定。
- `models/x-asr-160/` 和 `models/x-asr-480/` 各包含 encoder.int8.onnx、decoder.onnx、joiner.int8.onnx、tokens.txt。启动时只加载所选识别器。CPU 使用双线程贪心解码。
- 本机包默认使用 `models/Hy-MT3-1.8B-StreamRevise-Q4_K_M.gguf`。安装向导可选 7B，需额外下载。低功耗选择控制识别分块，翻译模型单独选择。
- 启动配置、术语表、模型和记录按安装目录隔离。更换电脑时优先经向导检查依赖，避免直接沿用旧的绝对路径。请妥善保管导出目录和本地会议记录。

## 开发验证

在项目根目录、已有 Python 依赖的环境执行下列检查。浏览器用例使用 Playwright 和无头 Chromium，注入测试音频或模拟响应。

```powershell
python -B -m unittest discover -s tests -t .
node tests/browser_properties.cjs
node tests/browser_tail.cjs
node tests/browser_smoke.cjs
node --test tests/test_subtitle_capture.js
```

`tests/` 内的浏览器用例用模拟消息验证分段、预译、滚动、停录和窄屏布局。运行 `python -B -m tests.benchmark_capture` 与 `python -B -m tests.benchmark_subtitles` 可另行检查采集和增量更新性能。仓库不分发真实会议录音、模型权重或私有诊断数据。

Windows 便携版使用 [上游引用计数修复](https://github.com/k2-fsa/sherpa-onnx/pull/4580) 所在的官方 CI 构建 `2fc80d54` 和匹配的 ONNX Runtime 1.32.0。请从[这次构建](https://github.com/k2-fsa/sherpa-onnx/actions/runs/51717132297)取得 Windows 2022 x64 的 Python 3.11–3.14 四个 ZIP，或从已校验的 3.0.0 便携包复用 `native-runtime`。首次从四个归档准备时运行 `python -B -m tools.prepare_native_runtime <ZIP目录> build/native-runtime`。随后用 `python -B build_exe.py --native-runtime build/native-runtime` 创建启动器。已准备好依赖、模型与程序组件时，用 `python -B build_offline.py <种子目录> --native-runtime build/native-runtime --output-dir dist/实时字幕3.0.0` 建立完整本地包。种子包含 `models`、`bin`。输出目录必须尚未存在。脚本执行启动检查、依赖诊断、CRC 校验，并写出 SHA-256。

## 本机接口

| 端点 | 用途 |
|------|------|
| `GET /health` | 含 `mt_degraded`、`mt_ok/mt_failed`、`asr_model`、`asr_rtf`、`dual_enabled`、`streamrevise`、`early_hits`、`target`、`denoise` |
| `GET /metrics` | MT 请求数、成功率、P50/P95 延迟、熔断状态 |
| `GET /config` / `POST /config` | 读取或运行时热切换 `asr_model`、`channel_mode`（`auto` / `dual` / `mix`）、`target_lang`、`denoise`、`agc` |
| `GET /terms` / `POST /terms` / `DELETE /terms` | 查看、运行时追加或删除术语 |
| `POST /journal/split` | 收音结束后保存本场，返回场次标识和当前记录版本。空场、仍在收音、保存失败时保留原场次 |
| `GET /export/defaults` / `POST /export` | 获取默认文件名、目录和授权会话可见的场次列表。导出时用 `part` 指定一个历史场次，省略或空串表示当前场次。支持 `.docx` / `.txt` / `.md` |
| `POST /export/pick-dir` / `POST /export/open-dir` | 弹出本地目录选择器 / 在资源管理器打开保存目录 |
| `WS /asr` / `WS /watch` | 音频识别双向流 / 只读广播推送流（供 `audio_agent` 同屏看字幕） |

> 默认在本机打开 `/subtitle` 后，浏览器会获得用于清空记录、配置、术语修改和导出的会话。API 客户端需配置 `ACCESS_TOKEN` 才能调用这些写接口。若需开放局域网访问，请配置 `ACCESS_TOKEN`，并使用 HTTPS。


## 开源声明

项目自有源代码和原创图标按 [Apache License 2.0](LICENSE) 授权，署名见 [NOTICE](NOTICE)。分发修改版本时请保留适用的许可和声明，并标明修改。随附运行库、第三方软件及另行下载的模型分别适用其自身条款，见 [第三方软件与模型声明](THIRD_PARTY_NOTICES.md)。用户会议数据不属于本项目的授权范围。
