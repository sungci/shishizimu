# 第三方软件与模型声明

实时字幕的自有代码按 [Apache License 2.0](LICENSE) 发布，项目署名见 [NOTICE](NOTICE)。第三方代码、二进制文件、证书集合与模型权重各自适用上游条款。项目名称和链接仅用于识别相关组件及其来源。

## Windows 启动器

| 组件 | 用途与授权 | 随附文件 |
| --- | --- | --- |
| [CPython](https://docs.python.org/3/license.html) 与 Tcl/Tk | 桌面启动器和配置窗口。Python 使用 PSF 许可，Windows 运行库和 Tcl/Tk 等组件另有许可与声明。 | `THIRD_PARTY_LICENSES.txt` 中的 CPython 部分，含 Windows 附加条款与组件许可。 |
| [PyInstaller](https://pyinstaller.org/en/stable/license.html) | 单文件打包。启动加载器适用 GNU GPL v2 或后续版本及 PyInstaller 的 Bootloader Exception。 | `THIRD_PARTY_LICENSES.txt` 中保留打包所用版本的 `COPYING.txt`。 |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/blob/master/LICENSE) | 流式语音识别与说话人特征提取，Apache-2.0。3.0.0 至 3.2.0 使用含[上游修复 #4580](https://github.com/k2-fsa/sherpa-onnx/pull/4580) 的 [2.0.4 构建](https://github.com/k2-fsa/sherpa-onnx/commit/2fc80d5496508485582ea1d2f3595c4e6b0f6afe)。 | `native-runtime/NOTICE.txt`、`native-runtime/LICENSE-sherpa-onnx.txt` |
| [Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) | 语音模型推理，1.32.0，MIT。内含组件的条款单独列出。 | `native-runtime/ONNX-Runtime-LICENSE.txt`、`native-runtime/ONNX-Runtime-ThirdPartyNotices.txt` |

从源码打包时，`tools/collect_licenses.py` 从构建用的 Windows Python 和 PyInstaller 读取上游许可，生成 `THIRD_PARTY_LICENSES.txt`。原生库及其许可由 `tools/prepare_native_runtime.py` 准备。单文件启动器内含相关文件，便携 ZIP 可直接查阅。

## 便携 ZIP 的 Python 环境

实际版本以 `runtime/packages.json` 和各软件包的 `METADATA` 为准。解释器许可见 `runtime/LICENSE.txt`。第三方包的许可、版权和内含库声明保留在 `runtime/Lib/site-packages/` 下的包目录或 `*.dist-info/licenses/` 中。

| 用途 | 组件 |
| --- | --- |
| 音频、数值计算与推理 | SoundCard、CFFI、pycparser、NumPy、SciPy、ONNX Runtime、FlatBuffers、protobuf |
| 本机 Web 服务与网络通信 | FastAPI、Starlette、Uvicorn、websockets、AnyIO、h11、HTTPX、httpcore、httpx2、httpcore2、idna、certifi、truststore |
| 模型下载与文件管理 | huggingface_hub、hf-xet、filelock、fsspec、tqdm、PyYAML |
| 参数校验、命令行及其他依赖 | Pydantic、pydantic_core、annotated-doc、annotated-types、typing_extensions、typing-inspection、packaging、Click、colorama、opentelemetry-api |

- NumPy 和 SciPy 所用数学库及其他内含组件的许可随相应包提供。ONNX Runtime 包另含 `onnxruntime/LICENSE` 与 `onnxruntime/ThirdPartyNotices.txt`。
- [FlatBuffers](https://github.com/google/flatbuffers) 的 Python 源文件保留 Google 的版权声明，适用 Apache-2.0。许可全文见根目录 [LICENSE](LICENSE)。
- [certifi](https://github.com/certifi/python-certifi) 的 CA 证书集合及 [tqdm](https://github.com/tqdm/tqdm) 中标明适用 [MPL 2.0](https://www.mozilla.org/en-US/MPL/2.0/) 的部分按各自许可提供。ZIP 内含对应 Python 源文件和证书集合，来源与具体条款见各自的 `LICENSE` 或 `LICENCE`。

## 安装时另行取得的工具

GitHub 的 Windows 正式版附件不含 `bin/` 工具集或模型权重。安装向导可以使用本机已有工具或从上游获取所需文件。重新制作含工具的离线包时，请按实际构建版本保留相应授权、版权声明和适用的源码获取信息。

- [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) 提供 `llama-server` 和 ggml 推理后端，项目使用 MIT 许可。Vulkan、CUDA 等后端取决于本机驱动与所选构建，相关驱动和附加运行库各有授权。
- [FFmpeg](https://ffmpeg.org/legal.html) 的具体许可取决于构建选项，可能适用 LGPL 或 GPL。Windows 下载来源包括 [Gyan.dev](https://www.gyan.dev/ffmpeg/builds/) 和 [BtbN](https://github.com/BtbN/FFmpeg-Builds/releases)。可用 `ffmpeg -L` 与 `ffmpeg -buildconf` 核对本机版本。

## 模型权重

下表列出主要下载来源。模型卡及对应版本的许可文件适用于权重的使用、修改和再分发。切换模型时需要重新核对，特别是研究用途与商业使用的区别。

| 用途 | 模型与上游 |
| --- | --- |
| 中英识别 | [X-ASR-zh-en](https://huggingface.co/GilgameshWind/X-ASR-zh-en) 模型卡标注 Apache-2.0。项目使用 [sherpa-onnx 提供的 160 ms / 480 ms 量化版本](https://k2-fsa.github.io/sherpa/onnx/x-asr/index.html)。 |
| 说话人识别 | [3D-Speaker](https://github.com/modelscope/3D-Speaker) 的 CAM++ 中英文说话人模型，由 [sherpa-onnx 说话人模型发布页](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) 提供 ONNX 版本。 |
| 翻译 | [Hy-MT3-1.8B-StreamRevise-GGUF](https://huggingface.co/febilly/Hy-MT3-1.8B-StreamRevise-GGUF) 与 [Hy-MT3-7B-GGUF](https://huggingface.co/tencent/Hy-MT3-7B-GGUF) 的模型卡均标注 Apache-2.0。前者的文件版本和校验值见 `core/streamrevise.py`。 |
| 可选文本校正 | [Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) 标注 Apache-2.0。[Qwen2.5-3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/blob/main/LICENSE) 标注 **Qwen Research License**，请单独核对其使用限制。 |

用户的会议音频、转写记录、导出文件和外部测试视频均不属于本项目随附的开源材料。

## 3.2.0 内置行业词库

铁道工程词表参考 GB/T 50262、GB/T 13317、铁路工程建设标准英语版翻译指南、工程英语术语汇编、铁路通信信息及信号、施工等资料整理，包含规范化词对、专业分类、别名和匹配标记。词库用于辅助实时翻译，正式工程文件须按适用标准和项目要求复核。来源资料及其相关权利归各自权利人，项目自有代码的 Apache-2.0 许可不代表对第三方资料的授权。项目仅提供整理后的术语表。两种 Windows 安装包都将其内嵌在程序中，不单独提供词表附件，不分发原始参考资料。

原交通工程词表在 3.2.0 中改名为铁道工程。交通工程、ICT技术、工民建筑工程、商务洽谈和 AI 是另行编写的常用词对，未作为行业标准译名核定。

## 离线汉语读音数据

`core/_syllables.py` 源于 [pypinyin 0.55.0](https://pypi.org/project/pypinyin/0.55.0/) 的单字读音数据，按 MIT 许可证使用。完整版权和许可文本随生成文件提供。`tools/build_syllables.py` 只在重新生成表时使用 wheel，运行时无需安装 pypinyin。
