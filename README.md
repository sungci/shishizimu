# 实时字幕 3.2.0

<img src="assets/app_icon.svg" width="64" height="64" alt="实时字幕">

实时字幕在本机识别中英文会议语音，显示原文与译文，支持电脑声音与麦克风独立识别，可导出 Word、Markdown 和纯文本记录。

[Windows x64 下载](https://github.com/sungci/shishizimu/releases/tag/v3.2.0) · [使用说明](使用说明.md) · [回归测试](tests/benchmarks/v3.2.0/README.md) · [第三方声明](THIRD_PARTY_NOTICES.md)

## Windows 安装

| 版本 | 适用场景 | 使用方式 |
| --- | --- | --- |
| [便携 ZIP](https://github.com/sungci/shishizimu/releases/download/v3.2.0/RealtimeSubtitle-v3.2.0-portable-win64.zip) | 希望直接使用随包 Python 和原生运行库 | 完整解压到可写目录，打开 `实时字幕3.2.0.exe`，程序和数据默认放在解压目录。 |
| [最简 EXE](https://github.com/sungci/shishizimu/releases/download/v3.2.0/RealtimeSubtitle-v3.2.0-win64.exe) | 希望由向导配置本机环境 | 双击单文件启动器，按向导选择安装目录、准备环境，再下载所需组件。 |

两种附件均不含模型、FFmpeg 或 llama-server。首次配置需联网。下载后可用 `Get-FileHash -Algorithm SHA256 <文件名>` 与 [SHA256SUMS.txt](https://github.com/sungci/shishizimu/releases/download/v3.2.0/SHA256SUMS.txt) 核对。

升级前停止收音、退出旧版并备份 `portable.json`、`exports` 和 `glossaries`。建议在新目录安装，避免旧配置或自定义词表覆盖新版资源。[历史版本](https://github.com/sungci/shishizimu/releases)

## 行业术语表

打开“设置 → 启动配置”。“术语表 · 行业场景”默认使用铁道工程（原交通工程），还可切换到交通工程（公路与城市交通）、ICT技术、工民建筑工程、商务洽谈、AI，或停用。括号里的数字仅统计主词条。切换场景立即生效，已定稿的内容保留。选择只在本次服务内生效。

选定场景后自动在该场景的完整词表内匹配，不混用其他场景的词表。调用 `GET /glossaries` 获取场景标识，再通过 `POST /config` 提交 `{"glossary":"铁道工程"}`。交通工程的标识为 `交通工程-通用`，停用时使用 `none`。

- 内置词表采用 UTF-8，按 Tab 分为中文、首选英文、专业、中文别名、英文别名及歧义标记。别名用 `|` 分隔。表头声明 `# @categories: enabled` 后，第三列参与专业分类。自定义 CSV 保持原有格式。
- 中英双向匹配支持别名、缩写、连字符和英文复数。短词、缩写、`guard`、`ambiguous` 受场景保护，无法消除的同名歧义跳过。每次只注入命中项，最多 12 条、220 字符。
- 铁道工程优先匹配完整术语。遇到多义词会检查同句的局部搭配。举例来说，货车之间的 coupler 优先译为车钩，光纤设备中的 optical coupler 则保留耦合器。铁路锁定轨温与中和轨温分别保留独立词条。
- 铁道工程对少数容易听错的说法另有提示规则。例如“受电工”同时伴随车辆段和升降试验时，可以提示 pantograph。这类推测每次最多使用一条，不改写送译文本、不作为后续专业证据，也不写回原文。英译中预览若出现与先前词义相反的新线索，会撤下失效预览，并在现有的下次翻译请求中放弃旧译文前缀。
- 英文近音纠偏只改送译副本。系统结合当前对象、动作和近期同轨语境，辨别读音相近、分词异常和缩写变体。复合词优先整体匹配。遇到证据不足、候选冲突或日常用法时会放弃纠偏。
- 内置行业表加载时预建离线拼音索引。保留既有固定纠错，新增拼音候选限 2 至 10 个汉字、等长且只差一字。同音优先，近音仅限至少四字且有专业线索的平翘舌或前后鼻音变化。遇到关键数字、否定字、冲突或已有完整词条时保守跳过。只调整送译副本，不修改识别原文。
- StreamRevise 在同一路最近 30 秒内取最多三条已确认的原文，从近到远按 4、2、1 分累计专业线索，合计不足 2 分忽略。前文只影响术语选择，不追加到模型的上下文。定稿独立重译，译文里若仍有单个可唯一确定的原文术语，按边界和别名检查后做局部补译。已有译法、引号及歧义词保留。不会为此追加推理。
- 拼音数据已内置，无需安装运行依赖。维护时可将官方 `pypinyin==0.55.0` wheel 路径传给 `python tools/build_syllables.py` 重新生成，工具先核对文件哈希。

两种安装包都将六个场景的词表内嵌在程序中。源码的 `glossaries/` 目录含整理后的词对、分类、别名和匹配标记。原始参考资料不随项目分发。

[术语诊断工具](tools/术语诊断.md)支持按会话、音轨、行号和修订号核对候选、纠偏及提示注入。日志保留在本机，词条编号可以用对应词表查回。

## 识别与字幕

- 在支持 Windows CPU Sets 的混合架构处理器上优先使用性能核。启动引擎和每次开始收音时核对可用核心，尊重外部分配。系统不支持或申请失败时沿用系统调度。拥塞不再撤销性能核偏好，消费端异常退出或超时会释放收音会话。
- 识别保留双线程。快速档在句中提供预译，句末独立定稿。可选择 X-ASR 480 ms、双路独立识别和中英双语互译，具体设置见使用说明。
- 页面支持直接调整字号、锁定回看和返回最新字幕。查看故障时，使用本机的数字诊断日志，无需提交会议音频或转写。

## 运行链路

1. 浏览器或 `audio_agent.py` 输出 16 kHz PCM16。网页会议只分享所选标签页，客户端会议收集系统播放声音，网页和托管客户端的两路音频按系统声在左、麦克风在右交错传输。未声明 `channels=2` 的单声道接口保持兼容。
2. `core/online_asr.py` 用一个 CPU X-ASR 中英文转导器处理所有音频，独立模式下每路有单独的解码流、断句时钟和降噪状态。自动模式启动时实测 160 ms 档，仅麦克风时处理耗时超过音频时长 70% 就尝试 480 ms。默认音源有两路时，超过 37.5% 就先测速 480 ms，争取保留双路独立识别。选定档位的耗时占比不超过 37.5% 才默认双路独立，否则合并。数字是分块毫秒数，不能用作用户可见延迟。请在“启动配置”中选择识别档位和双路模式，停收后保存并重启。
3. `03_server.py` 直接读取增量原文，无需在首次收音时导入旧识别引擎。按完整句末标点断句，逗号和分号保留在句内，停顿、无标点超长发言和停收仍有收尾机制。声纹使用 CAMP++ 或轻量声学特征，配色由发言人编号决定。独立模式保留编号 8 给麦克风。同一音轨中重叠的多人仍难区分。
4. `core/translation_route.py` 按方向分派已确认的句子。默认英译中，中文夹杂常见缩写不翻译，混说时译文栏只翻译提取的英文短语。中译英和双语互译均可选。术语表启用时，单独出现且译法唯一的 HSR 等词可直接查表。英文匹配支持常见复数、连字符和专业别名。送译副本使用上述保守纠偏。缩写区分大小写，AT 还需匹配供电语境。术语检查统计已确认译文中缺少首选译法及已知别名的句数，见 `/metrics` 中的 `mt_term_misses`。语言判断使用文本规则，专名、短语、缩写存在歧义。
5. 默认使用 [StreamRevise 1.8B](https://huggingface.co/febilly/Hy-MT3-1.8B-StreamRevise-GGUF) 量化模型。快速档在每个声道维护一个在途预览和一个最新待译前缀。预览只在原文仍匹配时显示。句末独立翻译不传入预译文本，完整句子按原文、译向和术语版本缓存。只有定稿进入记录和导出。预览失败会暂停预览，仍可继续定稿。llama-server 使用两个并发槽，提示缓存上限为 256 MiB。7B 继续使用旧的整句路径。

## 本机使用

在开发目录中，双击 `启动字幕.bat` 使用 `dist/实时字幕3.2.0/实时字幕3.2.0.exe`。没有离线包时，该入口使用当前项目的源码和配置。源码调试可运行 `python -B desktop_app.py --install-dir .`，配置向导可用 `安装环境.bat` 打开。需要分步启动服务时使用 `命令行菜单.bat`。验证过程文件保存在 `build/`。

程序、模型和日志默认跟随便携目录，记录和导出文档默认保存在 `exports`。移动时请先退出程序，再整体移动文件夹。

已有完整离线包时，模型齐全即可直接启动。使用 `--setup` 直接进入配置，`--check` 只检查组件，`--no-browser` 禁止自动打开浏览器。

如果本机已经准备好运行环境、音频组件、llama-server 和 HY-MT GGUF，可以用 `python start.py` 启动本机服务。默认网页为 `http://127.0.0.1:8000/subtitle`，端口占用时以启动输出为准。手动收音设备清单用 `python audio_agent.py --list-devices` 查看。Windows 启动器采用按版本隔离的配置索引。

## 模型与安装

- [X-ASR-zh-en 模型说明](https://huggingface.co/GilgameshWind/X-ASR-zh-en) 和 [sherpa-onnx 接入说明](https://k2-fsa.github.io/sherpa/onnx/x-asr/index.html)。`core/xasr.py` 固定下载版本、校验压缩包和解压文件。启动前检查模型哈希，安装和运行使用同一目录约定。
- `models/x-asr-160/` 和 `models/x-asr-480/` 各包含 encoder.int8.onnx、decoder.onnx、joiner.int8.onnx、tokens.txt。启动时只加载所选识别器。CPU 使用双线程贪心解码。
- 本机包默认使用 `models/Hy-MT3-1.8B-StreamRevise-Q4_K_M.gguf`。安装向导可选 7B，需额外下载。低功耗选择控制识别分块，翻译模型单独选择。
- 启动配置、术语表、模型和记录按安装目录隔离。更换电脑时优先经向导检查依赖，避免直接沿用旧的绝对路径。请妥善保管导出目录和本地会议记录。

## 开发验证

[3.2.0 回归基线](tests/benchmarks/v3.2.0/README.md)列出双路回放的预设口径、人工复核和延迟分布。可复用[六行业 248 条文本](tests/fixtures/industries/README.md)及[铁路 120 条目标语音的脚本与声道计划](tests/fixtures/rail_all/README.md)。实机录音、个人转写和原始日志不随仓库发布。

在项目根目录、已有 Python 依赖的环境执行下列检查。浏览器用例使用 Playwright 和无头 Chromium，注入测试音频或模拟响应。

```powershell
python -B -m unittest discover -s tests -t .
node tests/browser_glossary.cjs
node tests/browser_properties.cjs
node tests/browser_tail.cjs
node tests/browser_smoke.cjs
node --test tests/test_subtitle_capture.js
```

`tests/` 内的浏览器用例用模拟消息验证分段、预译、滚动、停录和窄屏布局。运行 `python -B -m tests.benchmark_capture` 与 `python -B -m tests.benchmark_subtitles` 可另行检查采集和增量更新性能。仓库不分发真实会议录音、模型权重或私有诊断数据。

Windows 便携版使用 [上游引用计数修复](https://github.com/k2-fsa/sherpa-onnx/pull/4580) 所在的官方 CI 构建 `2fc80d54` 和匹配的 ONNX Runtime 1.32.0。请从[这次构建](https://github.com/k2-fsa/sherpa-onnx/actions/runs/51717132297)取得 Windows 2022 x64 的 Python 3.11–3.14 四个 ZIP，或从已校验的 3.0.0 便携包复用 `native-runtime`。首次从四个归档准备时运行 `python -B -m tools.prepare_native_runtime <ZIP目录> build/native-runtime`。随后用 `python -B build_exe.py --native-runtime build/native-runtime` 创建启动器。已准备好依赖、模型与程序组件时，用 `python -B build_offline.py <种子目录> --native-runtime build/native-runtime --output-dir dist/实时字幕3.2.0` 建立完整本地包。种子包含 `models`、`bin`。输出目录必须尚未存在。脚本执行启动检查、依赖诊断、CRC 校验，并写出 SHA-256。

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
