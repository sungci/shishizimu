# 实时字幕 1.2.0

面向中英会议的本地语音识别、翻译与记录工具。Windows 用户先看 [使用说明](使用说明.md)。本轮测试、性能数据与适用范围见 [1.2.0 评审](REVIEW_1.2.0.md)。

桌面入口是 `desktop_app.py`，构建后为 `dist/实时字幕1.2.0.exe`。命令行仍兼容旧入口 `启动实时字幕1.0.bat`。常用字幕页为 `/subtitle`。

- `core/asr_runtime.py` 根据本地模型与可用 CUDA 运行库选择识别后端。自动模式下，有完整 faster-whisper 快照即可使用 LocalAgreement。只有具备匹配的 PyTorch CUDA、CTranslate2 CUDA 和通过 SHA256 检查的 Whisper 权重时，才自动组合两者使用 SimulStreaming。仅有匹配的 Whisper 权重时可以走独立 Whisper 后端。
- 便携安装的快速检查与完整检查都验证所选数据目录中的 HF 版本引用、权重、配置和分词器。完整性检查不能代替真实加载。强制 CPU 仅影响字幕识别进程。
- 单一字幕窗口管理后台服务、电脑收音和浏览器音源。新版字幕页观看时使用 `/watch?desktop=1`，仅显示桌面来源，普通 `/watch` 仍接收所有来源。音频代理通过 `desktop_source` 标记实际采集模式。
- 清屏仅作用于本窗口。清空会议记录需要在设置里二次确认。导出读取完整记录。原文随识别结果更新，尚未覆盖全段的译文会标记为“草译”。

### 阅读优化与启动

初次打开同一个 Web 窗口时会引导配置，后续复用已保存音源和模型。网页会议仍需手动选取共享标签页。默认值位于“设置 → 启动配置”，也可用 `--setup` 直达。查看或原样返回不会重启会议。修复、退出及目录入口位于“设置 → 运行状态”。关闭最后一个窗口后，控制服务会停止自己管理的收音进程与引擎。

`core/web_host.py` 只绑定本机，使用每个端口独立的会话和来源检查。首次配置界面不依赖已安装的识别引擎。管理请求使用 `/app/*`，音频和字幕 WebSocket 直连本地识别服务。单独运行 `start.py` 的页面只提供字幕控制，不管理外部进程。可通过 `--no-browser` 运行无头验证。

音源、识别语言、翻译模式、开始或停止、设置和导出集中在顶部。宽度达到 840 px 时排成一行，小窗口自动分行。固定草稿栏展示最新识别片段。正文从 1120 px 起左右对照，较窄时上下配对。发言人和时间在独立侧栏，620 px 以下独占一行。

- 正文收到原文就显示。浅青色文字为识别中的草稿。译文稍后在同一位置出现。原文正常续写时保留仍匹配的草译，数字修订、改口时撤下旧译文。若同一音频段发言人编号变化，仅对匹配的旧编号和草译保留最多 2.4 秒，最新原文仍然显示。
- 快速档中文通常在约 16 字后优先按标点或自然转折断句，连续无停顿时约 38 字开始寻找合适的回切位置，优先约 29 字。为保护数字、日期、单位和术语，部分段落会更长。快速草译最多参考约 40 个汉字或 20 个英语单词，首次显示无需等到这个长度。
- 快速档继续使用原模型。faster-whisper 在开头及英文段默认保留 2 条候选，有已确认中文上文时用 1 条候选追赶，显式设置的 `ASR_BEAM_SIZE` 优先。仅裁掉已确认的旧音频，保留语音重叠，中文回看最近 36 个字符的已确认上文。短音频按时长限制单次生成量，避免模型陷入重复生成。快速档可能增加同音字误识或漏掉反复强调的内容。
- 引擎有余量时，识别草稿中的短语可提前送译。临时译文只用于当前页面和观看通道，不写入正式翻译缓存、会议记录或导出。数字续写、否定和明显改口会使不再匹配的草译失效。草译可能误译或滞后，语音停稳、分段或停收后，正式翻译沿用润色设置和术语表。
- 使用默认设置且引擎空闲时，快速档每段首批已识别文字达到 2 个汉字或 1 个英文词即可立即尝试送译。其他档位约 12 个汉字或 6 个英文词时等待 0.06 秒。后续修订通常等待 0.18 秒，持续修订时约 0.6 秒尝试一次。已有 `MT_DEBOUNCE` 设置仍然有效。排队、推理和识别耗时另计。
- “分场”在草稿栏右侧。确认后停止收音并等待末句，保存本场，点击“开始字幕”记录下一场。普通停收、切换音源、清屏或重启不会自动分场。“导出记录”可以选择当前场次或单场历史。当前记录默认写在 `exports/.live_session.jsonl`，确认分场后同卷归档到同名的 `.parts` 目录。已保存场次独立保留，不受清空当前记录影响。当前场次每新增约 8 MiB 日志会合并重复修订，默认保留每句的最新内容，硬盘占用随会议增长。
- 桌面和网页混音前分别检测两路信号。静音不触发重试。检测到设备断开时仅尝试恢复原设备，保留可用音轨。浏览器权限失效或共享结束时提示重新选择。没有新增独立录音文件或第二条识别通道。
- 中英相对日期、单个明确数值或单位、部分明确动作的肯定与否定冲突会提示核对。新增检查只影响显示。复杂换算、多组数量、模糊表达可能跳过。
- “草译”和“译文优先”只影响显示。记录与导出使用完整原句对应的正式结果。界面回归运行 `node tests/browser_smoke.cjs` 和 `node tests/browser_tail.cjs`，需要 Playwright 与 Chromium。

## 流式中英试用包

顶部的“识别”可选“流式中英（试用）”，使用 Paraformer Online INT8 在 CPU 逐块识别中文和英文。切换前请停收。其他识别选项仍使用原来的 Whisper。这个选择保存在当前浏览器的本地站点中。首次使用、换浏览器或切换端口时请检查选项。首次启动仍会检查并加载 Whisper，切换时保留它以便恢复。两个引擎共用原有声纹、术语表、翻译、记录和导出通道。

“设置 → 字幕显示”中的“流式翻译”控制最新句是否边生成边显示。开启时优先保留已经可读且与原文相符的草译。正在补译的历史记录继续等待完整翻译。改口、金额变化、否定或说话人变化会撤回不再适用的草译。未完成的输出不会成为正式译文。

独立试用包附带 [Paraformer 中英 ONNX 权重](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-paraformer-bilingual-zh-en) 和 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)。离线运行时从数据目录的 `models/paraformer-zh-en` 加载 `encoder.int8.onnx`、`decoder.int8.onnx` 和 `tokens.txt`。安装目录下的 `native-runtime/sherpa_onnx` 包含兼容的扩展。缺少组件时保留 Whisper，不在后台下载。模型不会把会议音频发到外部服务。

## 一、结论先行

| 决策             | 选择                               | 依据                                                                                                                        |
| -------------- | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| 承载模型           | **Hy-MT3-1.8B Q4_K_M（1.35 GB）**  | 完整装入 RTX 4060 8GB 显存，GPU 全速推理；7B/30B 在本机无速度优势且挤占 ASR 显存                                                                   |
| 翻译引擎           | **llama-server（llama.cpp）**      | 连续批处理、缓存感知槽位调度、`--jinja` 内置模板、KV cache 量化；原生 OpenAI 兼容 API                                                                |
| ASR / 流式 / VAD | **WhisperLiveKit（WLK 0.2.19，实测版本）** | 内置 SimulStreaming(AlignAtt)、Silero VAD、说话人分离；省掉自写 VAD / WebSocket / 增量提交逻辑。原方案文档误写为 0.2.28，见「已知版本约束」                        |
| 应用封装           | **嵌入式 FastAPI + 异步翻译回填（v3）**     | WLK 的 MT 后端仅 `nllb`/`alignatt`/`mlx`，均不适配本机 + Hy MT3；用 `AudioProcessor` 官方 API，**草稿先推送，正文在页面内配对，后台继续补译**，避免阻塞 ASR 流水线（评审 RK-01） |
| 前端 | 本地双语字幕页与 WLK 自带页面 | 主页面支持增量字幕、译文优先、可恢复清屏和全量导出 |
| 音频采集（v4）       | **麦克风 / 标签页 / 双轨混合 / 本地环回代理**    | 覆盖线下、Web 端、应用端会议；服务端 `/asr` 来源无关，采集端按会议形态选择，见第四节                                                                          |
| 不引入            | vLLM / SGLang / LiteLLM / Ollama | GGUF 在 vLLM/SGLang 为实验性且冷启动重；单机单用户无路由需求；Ollama 默认串行，字幕场景不占优                                                               |

**延迟测量**  请分别记录首个草稿时间、说完到译文完成的等待时间，以及模型输出后的处理耗时。CPU、显卡、分句与初次加载都会影响结果。

---

## 二、总体架构

```
音频来源（按会议形态选择，见第四节）：
  线下 → 麦克风(getUserMedia)   Web → 标签页(getDisplayMedia) / 双轨混合
  应用端 → audio_agent.py(WASAPI 环回)
        │  统一为 PCM s16le 16kHz mono（WebSocket /asr）
        ▼
┌───────────────────────────────────────────────────────────┐
│  03_server.py  :8000   （嵌入式 WhisperLiveKit）            │
│   ├─ FastAPI /asr  —— 会话、鉴权、WebSocket                 │
│   ├─ AudioProcessor —— VAC/VAD、缓冲、增量提交              │
│   ├─ TranscriptionEngine —— faster-whisper small (GPU)     │
│   │      SimulStreaming / AlignAtt 流式策略                 │
│   └─ 【注入钩子】对每条已确认 line 调用 ↓ 并填 translation   │
└───────────────────────┬───────────────────────────────────┘
                        │  OpenAI 兼容 /v1/chat/completions
                        ▼
┌───────────────────────────────────────────────────────────┐
│  02_llama_server.bat  :8080                                │
│  llama-server -m Hy-MT3-1.8B-Q4_K_M.gguf -ngl 99 --jinja   │
│  -c 4096 -np 2 -ctk q8_0 -ctv q8_0                         │
│  词表：terms.txt 前置；只输出译文                            │
└───────────────────────────────────────────────────────────┘
                        │  JSON（原文 + 译文 + 说话人 + 时间戳）
                        ▼
               http://localhost:8000  （WLK 官方双语 UI）
               http://localhost:8000/subtitle （可选大字页）
```

**为什么需要注入钩子**：WhisperLiveKit 的 `--translation-backend` 只有三档——`nllb`（进程内小模型，中英质量弱于 Hy MT3）、`alignatt`（需独立 CUDA sidecar + 预校准的 Gemma/Qwen 模型，不支持自定义 GGUF）、`mlx-llm-mt`（仅 Apple Silicon）。本机 Windows + 指定 Hy MT3，因此采用官方嵌入式 API，在 `FrontData.to_dict()` 出栈前填入 `translation` 字段——前端无需任何改造即可显示双语。

---

## 三、可移植部署（v5 新增，先看这里）

一套代码可在任意 PC 部署：**无硬编码路径、无机器绑定配置、硬件自动选型**。

### 3.0.1 三平台一键部署

| 平台      | 引导                                     | 启动                                     |
| ------- | -------------------------------------- | -------------------------------------- |
| Windows | `01_setup.bat` 或 `python bootstrap.py` | `python start.py` 或 `02/03_server.bat` |
| macOS   | `bash bootstrap.sh`                    | `bash start.sh`                        |
| Linux   | `bash bootstrap.sh`                    | `bash start.sh`                        |

`bootstrap` 做四件事：探测硬件并推荐模型档位 → 安装依赖（失败自动切镜像重试）→ 下载 GGUF → 检查 ffmpeg 与引擎。`start.py` 统一编排两个服务、等待健康检查、Ctrl-C 一起停止。

### 3.0.2 硬件自适应选型

`core/hardware.py` 运行时探测 RAM / GPU / VRAM，按**字幕低延迟优先**自动选档：

| 条件                                   | 模型          | GPU 卸载        | ASR   |
| ------------------------------------ | ----------- | ------------- | ----- |
| GPU ≥3.5GB                           | 1.8B Q4_K_M | 全卸载 `-ngl 99` | small |
| 无 GPU、RAM ≥12GB                      | 1.8B        | CPU `-ngl 0`  | small |
| RAM 6–12GB                           | 1.8B        | CPU           | base  |
| RAM <6GB                             | 1.8B        | CPU           | tiny  |
| 显式质量优先（`--quality-first`）且 VRAM ≥6GB | 7B Q4_K_M   | 全卸载           | small |

> 默认选 1.8B 而非 7B：字幕场景延迟敏感，7B 单句延迟约翻倍。7B 仅在明确要求质量时启用。

### 3.0.3 配置（无需改代码）

复制 `.env.example` 为 `.env`，按需修改。`start.py` / `bootstrap.py` 自动加载，**真实环境变量优先于文件**。`MODELS_DIR` 可把模型放到外置大盘；`LLAMA_SERVER` / `GGUF` 可显式指定路径。

### 3.0.4 引擎二进制定位

`core/paths.py` 按序查找：`LLAMA_SERVER` / `FFMPEG_PATH` 环境变量 → `./bin/` → PATH → 平台常见安装位置（含 Docker Desktop 内置推理目录）。运行时自动将 `./bin/` 前置加入子进程 `PATH`，无需写入系统全局环境变量。未找到时打印平台安装指引或由桌面安装向导自动下载便携版本。

### 3.0.5 Windows 桌面端 exe 打包与可移植发行（Portable EXE）

提供 `desktop_app.py` + `core/portable.py` + `core/shortcut.py` + `build_exe.py`，将应用封装为可独立分发的 Windows 桌面软件：

```powershell
python -m pip install pyinstaller pillow
python build_exe.py                   # 输出 dist/实时字幕1.2.0.exe 与 dist/实时字幕1.2.0-便携版/
python build_exe.py --include-models  # 同时打入本地 models/ 与 bin/ 形成纯离线完整包
```

设计要点：
1. **轻量引导壳 + 按硬件就地装配**：`实时字幕1.2.0.exe`内置 Python 本机控制服务、网页向导与项目源码和资源，刻意排除 PyTorch/CUDA 等重库，运行后由 `core/portable.py` 探测目标 PC 硬件再安装匹配版本的 `.venv` 依赖。
2. **无 Python 环境兜底**：目标机无兼容 Python（3.11–3.14）时，向导优先尝试 `winget` 安装 Python 3.12，否则自动下载官方便携 `embeddable` 包并启用 `import site` 与 `pip`（免管理员权限）。
3. **目录可移植性**：`core/paths.py` 支持 `SHISHIZIMU_HOME` 覆盖及冻结态 `sys.executable` 同级目录定位；便携配置保存在安装目录 `portable.json`（辅以 `%LOCALAPPDATA%\RealtimeSubtitle\install.json` 索引），支持整夹拷贝迁移并在新 PC 上自动复检缺失组件。
4. **桌面应用体验**：`core/shortcut.py` 使用 PowerShell `-EncodedCommand`（UTF-16LE Base64）调用 `WScript.Shell` 生成中文桌面 `.lnk` 快捷方式；`desktop_app.py` 支持一键托管启停服务、Edge/Chrome `--app` 无地址栏窗口打开字幕页及界面内启停 `audio_agent.py`。

---

## 三、环境搭建（手动方式，等价于 bootstrap）

### 3.1 安装 Python 依赖

双击 `01_setup.bat`。等价命令：

```powershell
python -m pip install whisperlivekit faster-whisper httpx huggingface_hub uvicorn
```

> WLK 0.2.19 的 `Requires-Python` 为 `>=3.9`，但实际建议 Python 3.11–3.13：
> 3.14（含用户机 3.14.2）可安装，但 torch / ctranslate2 等重依赖的 wheel 覆盖不完整，
> 如遇安装失败请改用 3.13。WLK 0.2.19 **没有** `faster-whisper` 与 `funasr` extra
> （`faster-whisper` 已是基础依赖会自动安装）；也没有内置 FunASR/SenseVoice 后端，
> 需该能力须另接 ASR 方案。Diart 说话人分离需要 Python ≤3.12，本机请用默认的 Sortformer（若启用）。

### 3.1.1 已知版本约束（重要）

原方案文档按 **WLK 0.2.28** 编写，但 PyPI 实际最高版本为 **0.2.19**（`pip index versions whisperlivekit` 可核实），
不存在 0.2.28。代码已做**版本自适应**，`03_server.py` 通过 `core/wlk_compat.py` 按当前安装版本
实际支持的字段动态过滤配置，并对被忽略的字段打印中文 `[警告]`：

| 原方案字段 | 0.2.19 状态 | 降级行为 |
| -------- | --------- | ------ |
| `pause_segmentation_seconds` | 不存在 | 无按停顿时长切句参数；切句由 `frame_threshold`（SimulStreaming）或 `buffer_trimming(_sec)`（LocalAgreement）控制，回退 WLK 默认值 |
| `max_buffered_audio` | 不存在 | 回退到 WLK 内部缓冲策略 |
| `retention_seconds` | 不存在 | 长会话内存约束回退到 WLK 默认行为 |

其他已核实约束：

- `AudioProcessor` 在传入 `transcription_engine` 实例后会忽略 `language` / `mode` / `context` 额外参数，
  因此**每会话 `?language=` 与 `?context=` 提示不生效**，识别语言取服务端 `ASR_LANG`。
- `create_tasks()` / `process_audio()` / `cleanup()` 均为异步，服务端调用方式与之匹配。
- `FrontData.to_dict()` 的 `lines[]` 含 `speaker` / `text` / `start` / `end`，可注入 `translation`；
  `buffer_transcription` / `buffer_translation` 字段存在，翻译回填链路与之匹配。

### 3.2 安装 llama.cpp（GPU 版）

两种方式：

```powershell
# 方式 A：winget（最简单，但可能是不带 GPU 加速的构建）
winget install llama.cpp

# 方式 B：手动下载 CUDA 预编译包（推荐，确保用上 RTX 4060）
# 1) 打开 https://github.com/ggml-org/llama.cpp/releases
# 2) 下载 llama-bXXXX-bin-win-cuda-13.x-x64.zip 及同名 cudart-llama-bin-win-cuda-13.x-x64.zip
# 3) 两个包解压到同一目录，例如 D:\llama-cpp\
# 4) 验证：
D:\llama-cpp\llama-server.exe --version
```

> CUDA 12.4 构建在部分机器上缺失 DLL 会静默回退 CPU；建议选 CUDA 13.x。

### 3.3 下载模型

```powershell
python download_model.py
```

脚本会查询 `tencent/Hy-MT3-1.8B-GGUF` 仓库，自动定位 `Q4_K_M` 文件并下载到 `models/`。国内网络可先设置镜像：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python download_model.py
```

### 3.4 显存预算（RTX 4060 8GB）

| 组件                             | 占用          | 说明                 |
| ------------------------------ | ----------- | ------------------ |
| Hy-MT3-1.8B Q4_K_M             | ~1.35 GB    | `-ngl 99` 全卸载至 GPU |
| KV cache（`-c 4096 -np 2`，q8_0） | ~0.2 GB     | 量化后减半              |
| faster-whisper small（float16）  | ~0.8 GB     | 可改 int8 更低         |
| 运行时开销                          | ~0.3 GB     | CUDA context 等     |
| **合计**                         | **~2.6 GB** | 4 GB 有余量           |

若 OOM：把 WLK 的 `ASR_MODEL` 改为 `base` 或 `tiny`，或设 `ASR_DEVICE=cpu`（牺牲 ASR 延迟，保留 GPU 给翻译）。

---

## 四、启动

**推荐（v5，一条命令）** — `start.py` 自动起两个服务、等健康检查、Ctrl-C 一起停：

```powershell
python start.py            # Windows；macOS/Linux 用 bash start.sh
python start.py --tier 7b  # 强制质量优先（需 VRAM ≥6GB）
```

**手动（旧方式，仍兼容）** — 两个终端分别运行 `02_llama_server.bat` / `03_server.bat`；二者现在是 `start.py --only-mt` / `--no-mt` 的薄包装。

**验证**

```powershell
curl http://localhost:8080/health
curl http://localhost:8000/health
```

浏览器打开 `http://localhost:8000/subtitle`（自定义大字页，带音频来源选择器）或 `http://localhost:8000`（WLK 官方 UI）。默认识别中文、翻译为英语。

## 四·补、音频来源：覆盖 Web 端与应用端会议（v4）

服务端 `/asr` 只接收 16 kHz 单声道 PCM，**不关心音频来自哪里**。因此按会议形态选择采集端即可，服务端零改动。

| 会议形态                                  | 采集方式    | 操作                                    | 覆盖                |
| ------------------------------------- | ------- | ------------------------------------- | ----------------- |
| 线下 / 本机发言                             | 麦克风     | 大字页选「麦克风」，点击开始                        | ✅ 原生              |
| **Web 端会议**（腾讯会议 Web / Meet / 飞书 Web） | 标签页音频   | 大字页选「浏览器标签页」，共享时勾选「分享标签页音频」           | ✅ 原生（Chrome/Edge） |
| Web 端双方字幕                             | 双轨混合    | 大字页选「麦克风 + 标签页」                       | ✅ 原生              |
| **应用端会议**（腾讯会议 / Zoom / Teams 客户端）    | 本地环回代理  | 安装依赖后运行 `audio_agent.py --source mix` | ✅ 原生（Windows）     |
| 录播回放 / 外置硬件                           | 需文件输入端点 | 本版不支持                                 | ❌ 后续版本            |

### 4.1 浏览器采集（P0，无需额外依赖）

字幕页顶部的音源菜单提供三种来源。

- **麦克风（现场会议）** 通过 `getUserMedia` 采集本机声音。
- **标签页 + 麦克风（网页会议）** 使用 `getDisplayMedia` 捕获所选标签页的音频，在浏览器中与麦克风混音。手动停止共享会结束这一路字幕。
- **电脑声音 + 麦克风（客户端会议）** 采集整台电脑的播放声音和麦克风，包含网页。切换时先提示停止收音，等末句确认后才改变选项。

> 兼容性：`getDisplayMedia` 的音频捕获在 Chrome / Edge 可用；Firefox 对标签页音频支持有限。`getUserMedia` 约束失败时自动降级为无约束音频请求。

### 4.2 本地环回代理（P1，应用端会议）

安装依赖并查看设备：

```powershell
python -m pip install soundcard numpy websockets
python audio_agent.py --list-devices
```

启动采集（三种模式）：

```powershell
python audio_agent.py --source mix     # 系统输出 + 麦克风（推荐，双方字幕）
python audio_agent.py --source system  # 仅系统输出（只要对方声音）
python audio_agent.py --source mic     # 仅麦克风
```

指定设备与增益（多声卡 / 音量不平衡时）：

```powershell
python audio_agent.py --source mix --speaker "CABLE Output" --mic "麦克风阵列" --gain-system 1.0 --gain-mic 0.7
```

代理把系统输出（WASAPI loopback）与麦克风混音为 16 kHz 单声道，推送到 `ws://127.0.0.1:8000/asr`，字幕显示在同一浏览器页面。原理与「立体声混音 / VB-Cable」一致，但由程序完成，无需手工配置虚拟声卡路由。

> 边界：`soundcard` 的环回依赖 Windows WASAPI；非 Windows 平台需改用 BlackHole（macOS）或 PulseAudio monitor（Linux），本版未覆盖。  
> 合规：采集对方声音前应告知与会者并取得同意。详见 `REVIEW.md` 第六节与第十节。

---

## 五、配置

全部通过环境变量，可在 `03_server.bat` 中修改：

| 变量                           | 默认                                          | 说明                                       |
| ---------------------------- | ------------------------------------------- | ---------------------------------------- |
| `SOURCE_LANG`                | `中文`                                        | 源语言全称（WLK 侧用 `zh`）                       |
| `TARGET_LANG`                | `英语`                                        | 目标语言**全称**——官方硬性要求，不要写 `en`              |
| `ASR_LANG`                   | `zh`                                        | WLK 识别语言代码；`auto` 可用但偏英语                 |
| `ASR_MODEL`                  | `small`                                     | faster-whisper 规格：tiny/base/small/medium |
| `MT_URL`                     | `http://127.0.0.1:8080/v1/chat/completions` | llama-server 端点                          |
| `MT_MODEL`                   | `hy-mt3`                                    | 仅作 API 标识，llama-server 忽略                |
| `MT_MAX_TOKENS`              | `128`                                       | 单句译文上限；字幕句短，无需 4096                      |
| `FRAME_THRESHOLD`            | `18`                                        | AlignAtt 帧阈值，越小越快、越大越准（默认 25）            |
| `PAUSE_SEGMENTATION_SECONDS` | `2.0`                                       | 停顿超过该秒数即完成一句（默认 5.0）                     |

### 术语库（`terms.txt`）

```
# 源词<TAB>目标词<TAB>备注
法力涌动	Mana Surge	技能名
冷却缩减	Cooldown Reduction	属性
```

服务启动时加载，前置到每条翻译 prompt。**注意**：WLK 0.2.19 的 `AudioProcessor` 不消费 `?context=`
参数，因此术语表仅作用于 Hy MT3 译文侧；试图靠 `?context=` 提升 ASR 专有名词识别在当前版本不生效
（代码已不再向前端宣称支持该能力）。

### 官方 Prompt 规范（`03_server.py` 内已实现）

```
参考下面的翻译：
{术语表}
将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：
{原文}
```

- 语言名必须全称；模型无默认 system prompt，指令写全；"只输出译文"这句不能删。

---


## 六、延迟调优

### 长会议更新

字幕页和桌面收音端默认使用增量更新。服务端复用稳定的原文，单独跟踪待补译的句子。历史被识别引擎修订时，从修改点之前最近的完整分段重新处理。切换目标语言或清空记录时重建相关状态。会议记录在采集期间复用文件句柄，每次变更立即追加并刷新。读取时同一会话、同一句序以最后一条为准，达到容量上限时合并旧版本。导出仍使用完整的逐句记录。

第三方客户端默认继续接收完整快照。`/asr` 和 `/watch` 可通过查询参数 `delta=1` 启用增量推送。收到 `lines_from` 时，保留此前下标小于该值的行，用本帧 `lines` 整体替换其余行。下标从 0 开始，包含静音行。没有 `lines_from` 的字幕帧为完整快照。新接入的观看端会先拿到完整快照。

支持按行补译的客户端可以传入 `delta=1&patches=1`。若帧中有 `line_edits`，先按其中的 `[下标, 完整行]` 替换旧行，再应用 `lines_from` 和 `lines`。这些下标都小于 `lines_from`。仅传 `delta=1` 时，服务端仍从最早变动行开始推送整个尾段。

[增量候选版验证报告](REVIEW_INCREMENTAL.md) 分列服务端处理、浏览器显示与模型回放数据。项目根目录可运行以下命令。测试使用生成的输入与独立记录目录，无需打开日常字幕程序。

```powershell
python -B -X utf8 -m unittest discover -s tests
python -B -X utf8 -m tests.pending_replay --wlk --samples 60
node --test tests/test_subtitle_capture.js
node tests/browser_properties.cjs
```

在项目根目录运行 `python -m tests.benchmark_subtitles` 可复测长会更新。测试使用临时账本，预热 5 帧，再统计 60 帧的中位耗时、P95 和最后一帧的 JSON 字节数。计时包含后处理、译文回填、去重、记录写入和 JSON 编码。`WLK=True` 还包含 WhisperLiveKit 输出转换。模型推理、音频采集、网络传输与浏览器绘制需单独测量。

| 场景 | 测量内容 |
| --- | --- |
| `tail` | 历史已译完，只更新尾句 |
| `timestamp` / `text` | 更新尾句，同时修订倒数第二句的时间戳或文字 |
| `gap` | 第三句尚未译完，其余历史已完成，持续更新尾句 |
| `backfill` | 模拟 25 条历史译文逐条就绪，测量每条从通知到编码完成的时间，核对还原的字幕和导出记录 |

### 识别和翻译参数

| 手段               | 操作                                                | 代价                      |
| ---------------- | ------------------------------------------------- | ----------------------- |
| 更早提交             | `FRAME_THRESHOLD=10`                              | 可能截断词                   |
| 更快切句             | `FRAME_THRESHOLD=10`（原 `PAUSE_SEGMENTATION_SECONDS` 在 0.2.19 不生效） | 句子变碎                    |
| 更少 ASR 调用        | `--asr-coalesce-min-s 0.5`（在 bat 中加）              | 更新节奏变慢                  |
| ASR 换 SenseVoice | WLK 0.2.19 无 `funasr` extra / 内置后端，需另接 ASR 方案 | 不可直接切换，需自行扩展 |
| 翻译侧              | 已是 1.8B + GPU 全卸载，无需再调                            | —                       |

**先测再调**：`FrontData` 的 `remaining_time_transcription` 字段即 ASR 积压秒数。若它持续大于译文生成耗时，说明瓶颈在 ASR 侧，调翻译参数无效。

---

## 七、验收清单

> 可执行的质量验收：`python 07_acceptance.py`（12 条样本，检验术语一致 / 只输出译文 / 延迟 P95≤1500ms）。完整契约见 `REVIEW.md` 第五节；异常用例见第七节（基础）与第十一·5 节（音频采集，TC-11~17）。

| 项         | 方法                                                                                                                                                   | 期望                                |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- |
| 翻译引擎      | `curl localhost:8080/health`                                                                                                                         | `{"status":"ok"}`                 |
| 字幕服务      | `curl localhost:8000/health`                                                                                                                         | `{"engine":true}`                 |
| OpenAI 端点 | `curl localhost:8080/v1/chat/completions -d '{"model":"hy-mt3","messages":[{"role":"user","content":"将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n今天天气真好。"}]}'` | 只返回译文，无解释                         |
| 实时字幕      | 打开 `localhost:8000` 说中文                                                                                                                              | 记录原文和译文到达时间                 |
| 术语一致      | 说「法力涌动」                                                                                                                                              | 译文为 `Mana Surge`                  |
| GPU 卸载    | 看 llama-server 日志                                                                                                                                    | `offloaded 100/... layers to GPU` |
| 大字页       | 打开 `localhost:8000/subtitle`                                                                                                                         | 双语分色显示，含音频来源选择器                |
| 麦克风来源    | 大字页选「麦克风」并发声                                                                                                                                   | 验证双语字幕与收尾                         |
| 标签页来源    | 选「浏览器标签页」共享 Web 会议并勾选音频                                                                                                                        | 对方语句出字幕；无音频轨时明确报错               |
| 应用端来源    | 运行 `python audio_agent.py --source mix`                                                                                                             | 终端与页面显示双方字幕                       |

---

## 八、已知边界

1. **分句延迟**  译文随语音分段提交。纯 CPU 运行时需要评估整场积压风险。
2. **只翻译已确认句**：不稳定 buffer 不翻译，避免译文反复改写；代价是译文滞后原文半句。
3. **麦克风权限**：`localhost` 属安全上下文，Chrome/Edge 可直接授权；若从其他设备访问需 HTTPS（`wss://`）。
4. **模型量化有损**：Q4_K_M 在部分语向有轻微质量损失。可用自己的语料对照 Q8_0 复测。
5. **多说话人**：WLK 的 Sortformer 需额外下载模型并启用 `--diarization`（在 `03_server.bat` 的 config 中设置 `diarization=True`）。
6. **标签页音频仅限标签页**：`getDisplayMedia` 勾选「分享标签页音频」时，须选择浏览器标签页；共享整个屏幕或应用窗口通常不含音频轨。
7. **环回代理仅 Windows**：`audio_agent.py` 依赖 WASAPI；macOS / Linux 需 BlackHole / PulseAudio monitor，本版未覆盖。
8. **回声风险**：双轨混合时若用扬声器外放，麦克风会采到对方声音形成回声，建议佩戴耳机或改用 `--source system`。

---

## 附录 A：故障排查

- **`llama-server` 启动即退出**：GGUF 路径不对，或 CUDA DLL 未与主包放同一目录。
- **WLK 报 `faster-whisper not installed`**：重装 `pip install whisperlivekit faster-whisper`（0.2.19 无该 extra）。
- **安装被 Ctrl+C 中断**：已下载的包会缓存，直接重跑菜单 [1] 即可从缓存继续，不会重下全部依赖。
- **启动报 `unexpected keyword argument`**：多为方案旧字段与当前 WLK 版本不匹配；
  `03_server.py` 已自动过滤并打印 `[警告]`，若仍失败请按错误中的「当前支持字段」核对配置。
- **字幕只有原文没有译文**：检查 8080 是否存活；看 `03_server.py` 日志中的 `MT error`。
- **识别乱码**：确认输入为 16 kHz 单声道；`pcm_input=True` 时前端 AudioWorklet 必须启用。
- **延迟超过 3 秒**：先看 `remaining_time_transcription`，大概率是 ASR 而非翻译。
- **标签页模式无音频**：共享时须勾选「分享标签页音频」并选择标签页；系统音频（扬声器输出）在 Chrome 中需勾选「分享系统音频」。
- **代理报「找不到播放设备」**：运行 `python audio_agent.py --list-devices`，用 `--speaker` / `--mic` 指定准确设备名。
- **代理采不到对方声音**：会议软件可能走独立音频设备；用 `--speaker` 指向会议软件的输出设备，或改用 `--source mic` 配合虚拟声卡。
- **字幕行重复堆积**：已修复（前端按源文本去重）；若仍出现，检查是否混用了旧版 `subtitle.html`。

## 附录 B：文件清单

| 文件                               | 用途                      |
| -------------------------------- | ----------------------- |
| `README.md` / `使用说明.md`      | 技术方案文档 / 桌面版与命令行快速上手 |
| **桌面端打包与可移植发布**       |                         |
| `desktop_app.py`                 | Web 窗口与后台进程管理，配合 `core/web_host.py`、`core/web_setup.py` 运行 |
| `build_exe.py` / `assets/app_icon.ico` | PyInstaller 单文件 exe 与便携版构建 / 应用图标 |
| `core/portable.py` / `core/shortcut.py` | PC 环境扫描、自动装依赖/便携运行时、桌面快捷方式生成 |
| **跨平台引导与配置**             |                            |
| `bootstrap.py` / `bootstrap.sh`   | 跨平台引导：探测硬件 + 装依赖 + 下模型 + 检查环境 |
| `start.py` / `start.sh` / `doctor.py` | 跨平台一键启动 / 环境自检 |
| `core/paths.py` / `core/hardware.py` / `core/env.py` | 路径/引擎探测、硬件选型、`.env` 加载 |
| `.env.example`                   | 配置模板（复制为 `.env` 使用）    |
| **服务、导出与前端**             |                            |
| `03_server.py`                   | 嵌入式 WLK + 翻译注入 + 配置/导出 API（:8000） |
| `core/exporter.py`               | 会议记录导出（`.docx` / `.txt` / `.md` + 目录选择/打开） |
| `core/audio_prep.py` / `core/asr_post.py` / `core/zh_conv.py` | 音频前级降噪 AGC / ASR 清洗 / 繁简转换 |
| `subtitle.html`                  | 大字双语页（`/subtitle`，含来源选择、术语库与导出面板） |
| `audio_agent.py`                 | 跨平台环回代理（应用端会议音频） |
| `download_model.py`              | 下载 Q4_K_M GGUF，支持 `--model 1.8b/7b` |
| `terms.txt`                      | 术语库模板                   |
| `REVIEW.md`                      | 两轮评审报告（联合评审表 / 风险 / AI 六模块 / RTM） |
| `07_acceptance.py`               | 可执行质量验收集（12 条样本 + 延迟阈值） |
| **Windows 批处理入口**           | `启动实时字幕1.0.bat` / `01_setup.bat` / `02_llama_server.bat` / `03_server.bat` |

> 已移除：`02_translate_file.py`、`03_live_subtitle.py`（自写 WS/VAD）、`Modelfile-*`、`04_llama_server.bat`、`05_upgrade_packages.bat`——文档翻译链路与被现成框架替代的冗余脚本不再需要。

## 附录 C：运维端点

| 端点 | 用途 |
|------|------|
| `GET /health` | 含 `mt_degraded`、`mt_ok/mt_failed`、`asr_model`、`target`、`denoise` |
| `GET /metrics` | MT 请求数、成功率、P50/P95 延迟、熔断状态 |
| `GET /config` / `POST /config` | 读取或运行时热切换 `asr_lang`、`target_lang`、`denoise`、`agc` |
| `GET /terms` / `POST /terms` / `DELETE /terms` | 查看、运行时追加或删除术语 |
| `POST /journal/split` | 收音结束后保存本场，返回场次标识和当前记录版本。空场、仍在收音、保存失败时保留原场次 |
| `GET /export/defaults` / `POST /export` | 获取默认文件名、目录和授权会话可见的场次列表。导出时用 `part` 指定一个历史场次，省略或空串表示当前场次。支持 `.docx` / `.txt` / `.md` |
| `POST /export/pick-dir` / `POST /export/open-dir` | 弹出本地目录选择器 / 在资源管理器打开保存目录 |
| `WS /asr` / `WS /watch` | 音频识别双向流 / 只读广播推送流（供 `audio_agent` 同屏看字幕） |

> 默认在本机打开 `/subtitle` 后，浏览器会获得用于清空记录、配置、术语修改和导出的会话。API 客户端需配置 `ACCESS_TOKEN` 才能调用这些写接口。若需开放局域网访问，请配置 `ACCESS_TOKEN`，并使用 HTTPS。
