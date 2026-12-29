# 铁路工程双路语音回归集

这组 473 秒的原创英文测试音频覆盖 12 个专业方向。每个方向包含 5 个专业句和 5 个日常对照句。两路交替承载两种句子，避免将某个输入设备与某种场景绑定。声音用 Windows SAPI 的 Microsoft Zira Desktop 本机合成，语速参数为 0，不做倍速处理。音频使用 16 kHz 双声道有符号 16 位小端 PCM。左声道对应系统音频，右声道对应麦克风。

## 资料与介绍视频

以下页面用于了解课程主题与用词。测试文本和译名标签独立编写，没有复制视频原声、字幕或会议记录。课程页和技术说明不代表对所有中文译法的背书。

| 专业 | 编号 | 参考资料 |
| --- | --- | --- |
| 勘察与线路测设 | 01–05 | [Network Rail 检测列车与激光扫描](https://www.networkrail.co.uk/our-work/looking-after-the-railway/our-fleet-machines-and-vehicles/new-measurement-train-nmt/) · [NPTEL 线路平纵断面与曲线课程目录](https://nptel.ac.in/courses/105107123?tab=lessons) |
| 路基与排水 | 06–10 | [Network Rail 路堑边坡及路堤](https://www.networkrail.co.uk/our-work/looking-after-the-railway/earthworks-cutting-slopes-and-embankments/) |
| 桥梁与支承 | 11–15 | [Network Rail 桥隧及高架桥介绍，含桥梁更换延时视频](https://www.networkrail.co.uk/our-work/looking-after-the-railway/bridges-tunnels-and-viaducts/) |
| 隧道开挖与支护 | 16–20 | [英国 HS2 伯明翰隧道贯通介绍及视频](https://mediacentre.hs2.org.uk/news/hs2-celebrates-final-birmingham-tunnel-breakthrough) |
| 轨道与道岔 | 21–25 | [NPTEL 道岔与交叉设备视频课](https://nptel.ac.in/courses/105107463/lesson/28095?semester=jan2027) |
| 站场与调车 | 26–30 | [NPTEL 车站、站场及平交道口视频课](https://nptel.ac.in/courses/105107463/lesson/28110?semester=jan2027) |
| 机务车辆 | 31–35 | [NPTEL 轮轴、机车及货车视频课](https://nptel.ac.in/courses/105107463/lesson/28056?semester=jan2027) |
| 牵引与制动 | 36–40 | [NPTEL 牵引能力课程目录](https://nptel.ac.in/courses/105107123?tab=lessons) · [铁路制动能量回收案例](https://www.hitachirail.com/media/wgedchys/ansaldo-sts-esg-report-2012.pdf#page=56) |
| 牵引供电 | 41–45 | [Network Rail 电气化及接触网安装视频](https://www.networkrail.co.uk/our-work/living-by-the-railway/electrification/) |
| 信号与联锁 | 46–50 | [Network Rail 轨道电路与列车检测](https://www.networkrail.co.uk/stories/track-circuits-explained/) |
| 铁路通信 | 51–55 | [Network Rail 铁路无线通信系统](https://www.networkrail.co.uk/industry-and-commercial/gsm-r-communicating-on-the-railway/) |
| 运营与工务养护 | 56–60 | [NPTEL 铁路工程课程目录中的养护单元](https://nptel.ac.in/courses/105107463/lesson/28110?semester=jan2027) · [Network Rail 监测与巡检](https://www.networkrail.co.uk/our-work/looking-after-the-railway/our-fleet-machines-and-vehicles/new-measurement-train-nmt/) |

## 评分约定

- 共 60 对目标，按最主要的困难分成 14 对跨句、22 对复合词、12 对读音相关、12 对词义区分。读音相关表示存在同音、近音或分词混淆的可能，不能假设识别必定出错。
- 28 个带前文的目标前各有一句同轨引导语，与目标句间隔 2.5 秒。部分日常反例特意先引入铁路话题，以测试话题切换。引导语不计入术语命中率。专业句和反例在同一时段成对播放，换组至少留 3 秒，两路不共享上下文。
- source.tsv 沿用旧评测的竖线分列，依次为专业、标签、正负类型、英文词、可接受译名、冲突译名、目标句和可选前文。斜线分隔同字段的备选项。专业命中要求定稿包含可接受译名且没有冲突译名。缺失行按未命中计算。日常场景的禁用提示与译文错义分别统计。中文标签采用规范化子串匹配，不能替代完整译文的人工复核。
- 使用双路回放器生成的 frames.jsonl、calls.jsonl 和 corrections.jsonl 复核。实际发送的预览和定稿改写按各自原文与标注的编辑距离变化评估，平局、未发送、未归属和未计分的引导句改写应单独复核。误改率请同时报告样本数与实际发生的改写数。实际提示命中或禁用提示以定稿请求记录为准。
- 首次原文及首译延迟相对已标定音频起点计时，定稿延迟相对该句音频结尾计时。观察点是字幕服务的双路输出帧，不包括硬件收音和页面绘制。分位数采用线性插值，统计时需同步检查有效样本数。固定单一合成声线和独立短句不能代表真实会议的噪声、口音和长语境表现。

## 复现

在项目根目录使用 Python 3.11 或更新版本。首次生成需要 Windows、PowerShell 7、System.Speech 和本机已安装的 Microsoft Zira Desktop。已有本次固定 PCM 时直接从第二条开始，生成器拒绝覆盖原音频。

```powershell
python -B -X utf8 tests/fixtures/rail_all/generate.py
python -B -X utf8 tests/fixtures/rail_all/generate.py --verify
python -B -X utf8 tests/fixtures/rail_all/test_score.py
```

生成物放在 build/g32/eng/railall 下。两臂须分别使用完全相同的 rail.pcm 和 plan.json，回放日志按 build/g32/eng/运行编号/rail 组织。下面的运行编号是示例，执行前需要准备对应的回放结果。

```powershell
python -B -X utf8 tests/fixtures/rail_all/score.py RY5 RZ5
```

输出按运行编号命名，含 summary.json、details.json 和 trials.csv。by_discipline 按专业分组，by_tag 按题型分组。评分器校验双路模式、程序参数、回放清单中的模型哈希、词表、回放完整性、音频和计划哈希，不会调用任何在线服务。fixture-plan.json 是音频时轴和每段校验码的固定副本，供没有安装语音引擎的环境检查标注与时序。

| 资产 | SHA-256 |
| --- | --- |
| source.tsv，UTF-8、LF | 559442788d104e4fda5a34b2e608ba684a29cc5fcb2e3b05db04a48faf528b74 |
| plan.json | c490ca3ca84b7dbd154b6b4135bcbe74365c890eb582b73893d263da325259bd |
| rail.pcm，30,272,000 字节 | 13c1fe86c34388bad68fbb6138ddbc822c769db4582eab002d8ee6c09fd9e0fe |

不同系统语音版本的渲染结果可能不同。若重建后的哈希有差异，请保留原基准并单独标识新数据，避免混用两组结果。
