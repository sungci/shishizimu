"""Bounded phonetic corrections for the MT copy. No inference or I/O on the audio path."""
from __future__ import annotations

import re
from functools import lru_cache

from ._syllables import READINGS

_HAN = re.compile(r"[\u4e00-\u9fff]{2,}")
_SPECIAL = re.compile(
    r"捣固|道砟|扣件|吊弦|站场|站台|股道|进路|轮对|车钩|转向架|铁|轨|岔|隧|砟|梁|桥|转辙|枕|道床|涵洞|接触网|钢筋|车站|列车|限界|"
    r"闭塞|衬砌|支护|围岩|牵引|勘测|路基|道口|锚杆|承台|桩基|墩|拱|"
    r"曲线|信号机|调车|制动|高程|纵坡|里程|变电|接地|受电弓|绝缘|道钉|悬臂|接头|"
    r"地质|路面|车道|隧洞|匝道|交通|交叉口|人行道|剪力墙|混凝土|基坑|防水|预应力|"
    r"路由|光纤|交换机|基站|机房|防火墙|服务器|网络|协议|芯片|天线|带宽|传输|"
    r"梯度|模型|推理|训练|编码器|向量|神经|机器学习|注意力|合同|招标|投标|违约|付款")
# Never reinterpret a number, polarity, time, modal verb or a person marker.
_PROTECTED = frozenset("零一二三四五六七八九十百千万亿两半点年月日时分秒周星期元没有无非不否未别须应可会要我你他她它们是和的了吧吗呢在请再还但就也又后前上下左右")
_STOP = re.compile(r"人名|姓名|同音|拼音|怎么写|叫做|网名|昵称|谐音|错别字|举个例子|游戏|专辑|歌词|栅栏|窗帘|推拉窗")
_CUES = re.compile(r"镟轮|连挂|联锁|机车|轨排|编组|清筛|捣固|铺设|施工|检测|检修|安装|浇筑|验收|拆除|加固|预制|测量|设计|调试|更换|焊接|监测|封锁|勘察|开挖|巡检")
# Short words are only eligible with a separate, specific engineering cue.
_SHORT_CUES = {word: re.compile(pattern) for word, pattern in {
    "道床": "捣固|清筛|轨枕|钢轨|道砟|扣件|道岔|轨排|铺轨",
    "道砟": "捣固|清筛|轨枕|轨排|道床|铺轨",
    "扣件": "轨枕|钢轨|轨道板|道床|轨下垫板|轨排",
    "站台": "车站|列车|地铁|安全线|候车|到发线|屏蔽门",
    "站场": "列车|铁路|车站|编组|股道|道岔",
    "股道": "列车|车站|编组|站场|调车|到发线",
    "轮对": "车轴|轮缘|轮径|踏面|转向架|轴箱|镟轮",
    "车钩": "车厢|机车|车体|连挂|钩舌|解编",
    "调车": "编组|机车|车辆段|车站|货场|站场",
    "吊弦": "接触网|接触线|承力索|受电弓", "线岔": "接触网|接触线|承力索|受电弓",
    "进路": "信号机|联锁|接车|发车|调车|道岔|列车",
}.items()}
# Common polyphones with technical readings, resolved identically for key and query.
_PHRASES = {"行车":"xing che", "运行":"yun xing", "行驶":"xing shi", "通行":"tong xing",
            "银行":"yin hang", "行业":"hang ye", "长途":"chang tu", "长度":"chang du",
            "重载":"zhong zai", "重庆":"chong qing", "调整":"tiao zheng", "调车":"diao che",
            "调度":"diao du", "曲线":"qu xian", "荷载":"he zai", "混凝土":"hun ning tu"}
_POLY = re.compile("|".join(_PHRASES))


# Everyday words are valid even in a station. Require an adjacent railway
# operation, not a distant reference to a train or to departure times.
_COMMON_WORDS = {
    "近路": re.compile(r"(?:接车|发车|调车|办理|联锁|锁闭)近路|近路(?:锁闭|解锁|排列|信号机|联锁)"),
    "古道": re.compile(r"(?:接车|发车|到发|调车|占用)古道|古道(?:编号|占用|有效长|接发车)"),
}


# The recognizer does not mark Chinese word boundaries. For a changed edge
# syllable in a short term require a grammatical boundary, a known adjacent
# term, or a common engineering modifier. Do not span a literal match.
_LEFT = re.compile(
    r"(?:[把从向对到在跟和并与按由给将为是用有的着了新老旧各每组个根条副块座处台套段次型动换看装做查修测铺建拆]$|"
    r"检查|更换|调整|清理|安装|设计|施工|测量|检测|确认|需要|发现|发现了|控制|铁路|地铁|高铁|车站|列车|轨道|信号|道岔|桥梁|隧道|捣固|检修)$")
_RIGHT = re.compile(
    r"[的了是在有和及与也把将被都已要会能应需从按向上中下内外里旁边处前后吗呢啊或还就再未不没这那很更太较高低长宽厚度]|"
    r"如何|怎么|是否|可以|必须|需要|已经|正在|安全|位置|数量|间距|中心|尺寸|误差|质量|长度|高度|距离|"
    r"系统|区段|线路|设备|装置|基础|结构|施工|设计|检测|检查|检修|试验|运行|维护|作业|安装|更换|调整|加固|连接|故障|损坏|磨损|断裂|变形|超限")


def _safe_edge(word, pos, end, changed, start, stop, exact_ranges):
    if any(a < start < b or a < stop < b for a, b in exact_ranges):
        return False
    size = end - pos
    if changed == 0 and pos:
        if word[pos-1] == word[pos]:
            return False
        if (size <= 3 and not _LEFT.search(word[max(0, pos-4):pos])
                and not any(b == start for a, b in exact_ranges)
                and not (word[pos:end] in _COMMON_WORDS and word[:pos].endswith(("接车", "发车", "到发", "调车")))):
            return False
    if changed == size - 1 and end < len(word):
        if word[end] == word[end-1]:
            return False
        if size <= 3 and not _RIGHT.match(word, end) and not any(a == stop for a,b in exact_ranges):
            return False
    return True


def protected(text):
    return bool(_STOP.search(text) or re.search(r'[“”「」‘’"]|不是.+而是|而不是|并非.+(?:是|而)', text))


def syllables(word):
    phones = [READINGS[ord(ch) - 0x4e00] for ch in word]
    for m in _POLY.finditer(word):
        phones[m.start():m.end()] = _PHRASES[m[0]].split()
    return phones


@lru_cache(maxsize=512)
def _loose(p):
    # Initial retroflex and final nasal confusions only. No insertion/deletion.
    onset = re.sub(r"^([zcs])h", r"\1", p)
    return re.sub(r"([aei]n)g$", r"\1", onset)


def _near(left, right):
    return (_loose(left) == _loose(right) and abs(len(left) - len(right)) == 1
            and (left.replace("h", "", 1) == right or right.replace("h", "", 1) == left
                 or left + "g" == right or right + "g" == left))


class PhoneticIndex:
    """One lookup per plausible span. Keep all collisions to reject ambiguous sound-alikes."""
    def __init__(self, entries):
        buckets, self.terms = {}, set()
        for item in entries:
            word = item["src"]
            if not 2 <= len(word) <= 10 or not _HAN.fullmatch(word):
                continue
            phones = tuple(syllables(word))
            if "-" in phones:
                continue
            self.terms.add(word)
            if word not in _SHORT_CUES and not _SPECIAL.search(word) and (len(word) < 4 or item.get("risk")):
                continue
            key = tuple(map(_loose, phones))
            buckets.setdefault(key[0], {}).setdefault(len(word), {}).setdefault(key, []).append(
                (word, phones, item.get("note", "")))
        self.buckets = {p: sorted(lengths.items(), reverse=True) for p, lengths in buckets.items()}

    def repair(self, text, exact_ranges, recent, active):
        if not self.buckets:
            return text
        local = active or bool(_CUES.search(text))
        if not (local or recent or any(rx.search(text) for rx in _SHORT_CUES.values())):
            return text
        count, output = 0, []
        for span in _HAN.finditer(text):
            word = span[0]
            phones = syllables(word)
            loose = tuple(map(_loose, phones))
            pos = 0
            while pos + 1 < len(word) and count < 2:
                for size, lookup in self.buckets.get(loose[pos], ()):
                    end = pos + size
                    if end > len(word):
                        continue
                    bucket = lookup.get(loose[pos:end])
                    if not bucket:
                        continue
                    raw = word[pos:end]
                    if raw in self.terms:
                        continue
                    required = _COMMON_WORDS.get(raw)
                    if required and not required.search(word[max(0, pos-2):end+4]):
                        continue
                    start = span.start() + pos
                    stop = start + size
                    # No change inside an existing canonical term or registered alias.
                    if any(a <= start and b >= stop for a, b in exact_ranges):
                        continue
                    candidates = []
                    for canonical, expected, category in bucket:
                        diff = [i for i in range(size) if raw[i] != canonical[i]]
                        if len(diff) != 1:
                            continue
                        i = diff[0]
                        if raw[i] in _PROTECTED or canonical[i] in _PROTECTED:
                            continue
                        if not _safe_edge(word, pos, end, i, start, stop, exact_ranges):
                            continue
                        if any(a <= start + i < b for a, b in exact_ranges):
                            continue
                        prior = recent.get(category, 0)
                        cue = _SHORT_CUES.get(canonical)
                        reinforced = bool(required or (cue and cue.search(word)))
                        if not (local or reinforced or prior >= 4):
                            continue
                        observed = tuple(phones[pos:end])
                        near = observed != expected
                        if near:
                            if size < 4 or not local or not _SPECIAL.search(canonical):
                                continue
                            if not _near(phones[pos+i], expected[i]):
                                continue
                            if any(observed[k] != expected[k] for k in range(size) if k != i):
                                continue
                        if size == 2 and not reinforced:
                            if not (_SPECIAL.search(canonical) and _SPECIAL.search(raw) and (active or prior >= 4)):
                                continue
                        # A recent topic cannot outrank an exact syllable match.
                        score = (12 if not near else 4) + min(prior, 4)
                        candidates.append((score, canonical))
                    if not candidates:
                        continue
                    candidates.sort(reverse=True)
                    if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 2:
                        continue
                    if not output:
                        output = list(text)
                    output[start:stop] = candidates[0][1]
                    count += 1
                    pos = end
                    break
                else:
                    pos += 1
        return "".join(output) if output else text
