"""Local railway senses and conservative ASR hints for the active full table.

All decisions are per occurrence. A hint refers to a live glossary entry, never
changes the transcript, and never contributes to the next sentence's history.
"""
from __future__ import annotations

import re


def _words(pattern):
    # Mixed Chinese/English captions often have no space at a language boundary.
    return re.compile(r"(?<![a-z0-9])(?:" + pattern + r")(?![a-z0-9])", re.I)


_BREAK = re.compile(r"[。！？；!?.;\n]")
_WINDOW = 72


def _around(text, start, end):
    """Do not transfer clues across sentences or distant clauses."""
    left = text[max(0, start - _WINDOW):start]
    right = text[end:end + _WINDOW]
    return _BREAK.split(left)[-1], _BREAK.split(right, maxsplit=1)[0]


# Fail closed on overloaded words, even if the sentence mentions a train.
_MEASURE = _words(r"rail(?:way)?s?|tracks?|sleepers?|ballast|turnouts?|ties")
_INSTRUMENT = _words(r"pressure|tire|tyre|fuel|pump|temperature|water|oil|meter|sensor|race|athletics|stadium|interest|demand|response")
_POINTS = _words(r"branch line|main line|point machine|interlocking|sidings?|turnouts?|switch rails?|shunting")
_SCORE = _words(r"bonus|loyalty|points? of view|reward|scored?|percentage|discussion|arguments?|talking|data|control points?")
_BLOCK = _words(r"trains?|track circuits?|interlocking|block signals?|signall?ing|railway|signal section")
_OCCUPY = _words(r"occup\w+|clears?|cleared|signall?ing|interlocking|permissive|automatic|fixed|moving|section|vacant")
_NON_BLOCK = _words(r"street|city|building|apartment|code|data|software|memory|concrete")
_NOUN = re.compile(r"\b(?:the|a|an|this|that|these|those|each|both|next|previous|first|second|last|standard|narrow|broad|wide|fixed|moving|automatic|railway|signal|track|rail|facing|trailing|switch|approach|occupied|two|three|several)\s+$", re.I)
_VERB = re.compile(r"\s+(?:to|towards?|out|demand|interest|public|support|the|our|an?|of\s+(?:view|interest))\b", re.I)
_VEHICLE = _words(r"wagons?|locomotives?|railcars?|carriages?|rail vehicles?|rolling stock|trains?|shunting|freight cars?|coaches|coach|bogies|bogie|wheelsets?")
_COUPLING = _words(r"optical|directional|acoustic|antenna|rf|waveguide|radio|inductive|capacitive|ethernet|fiber|fibre|cable|connector|router|network|microstrip|hydraulic")
_NO_FLAT = _words(r"tires?|tyres?|bicycle|bike|puncture|bus|apartments?|carpet|battery|lay|lays|laid|place|put|table")
_SIGNAL = _words(r"semaphore|aspect|driver|braking distance|approach|railway|interlocking|home signal|trains?")
_RADIO = _words(r"wireless|radio|satellite|wifi|mobile|beacon|camera|broadcast|receiver|antenna")
_POWER = _words(r"substations?|station|catenary|voltage|electrification|overhead|pantographs?|trains?|traction|railway|power supply")
_HEADWAY = _words(r"timetables?|train services?|railways?|trains?|metro|commuter|departures?|signall?ing|platforms?")
_PROGRESS = _words(r"contract|negotiations?|project|progress|software|(?:make|made|making) (?:\w+ ){0,2}headway")
_FROG = _words(r"turnouts?|wing rails?|flangeways?|switch rails?|frog nose|nose of (?:a |the )?frog")
_ANIMAL = _words(r"pond|garden|animal|amphibian|specimen|wildlife|biology|jump\w*|croak\w*")
_DRAW = _words(r"artist|artwork|illustrator|poster|drawing board|copying|engraving|lettering|enlarge|copy (?:a |the )?drawing")
_HANDRAIL = _words(r"balcon(?:y|ies)|stairs?|staircase|handrails?|curtains?|wardrobe|porch|deck railing|fence|towel|shower")
_OFFICE = _words(r"test bench|lab bench|laboratory bench|park bench|workbench|wooden bench")
_TRACK_HARDWARE = re.compile(r"钢轨|轨道板|轨枕|轨底|扣压力|弹条|道岔|轨排|铺轨")
_POWER_ZH = re.compile(r"断电|降弓|断路器|合闸|跳闸|受电弓|接触网|牵引供电|机车|动车组")
_SWITCH = re.compile(r"密贴|转辙|滑床板|道岔|基本轨|辙叉|岔尖|钢轨|锁闭")
_WEAR = re.compile(r"打磨|磨耗|巡线|波长|轨道|钢轨|轨面|轮轨|噪声")
_DENTAL = _words(r"dentist(?:s)?|dental|tooth|teeth|dentures?|orthodontist|molars?")
_BRIDGE_SITE = _words(r"railway|road|river|canal|viaduct|girder|pier|abutment|footbridge|deck")
_ORBIT = re.compile(r"卫星|行星|航天|太空|绕地|公转|空间站|天体|原子|电子轨道|地球同步")
_ENDORSEMENT = re.compile(r"品牌|代言|拉票|助阵|候选人|开业|造势|发布会")
_WAITING = re.compile(r"进站|车站|乘客|旅客|车厢|候车|站台门|站台边|站台上|站台下|客运|到发|站台层|站台长|站台宽|地铁|火车")
# Only veto a short form where the neighboring word owns part of the span.
# Longer technical compounds are considered independently by the normal index.
_OVERLAPS = {
    "到站": re.compile(r"到站台(?!账|帐)"),
    "接触网": re.compile(r"(?:初次|开始|刚|第一次|首次|从未)接触网$|接触网(?:球(?!形|状)|络|游|站|课|购|红|店|贷|民|页|文|吧|约车)"),
    "高铁": re.compile(r"提高铁|高铁(?:元素|血红蛋白|含量|食物|饮食|食品|离子|锅)"),
    "供电": re.compile(r"提供电"),
    "编组": re.compile(r"(?:主编|总编|小编|责编)组织"),
    "机车": re.compile(r"(?:相机|手机|摄影机|摄像机|无人机|打印机|计算机|耳机|司机)车"),
    "列车": re.compile(r"(?:只列|罗列|所列|一系列|下列|并列|排列)车(?:费|型|牌|辆|款|次|主|票)|列车费.{0,4}(?:餐费|住宿费|报销)"),
    "站台": re.compile(r"(?:网站|基站|电站|泵站)台(?:账|帐|数|式|标)|网站台$"),
}


def _overlap(key, left, right):
    # Require the conflicting phrase to straddle this occurrence, not a namesake
    # later in the sentence.
    prefix = left[-4:]
    for m in _OVERLAPS[key].finditer(prefix + key + right[:10]):
        if m.start() <= len(prefix) and m.end() >= len(prefix) + len(key):
            return True
    return False


_RAIL_KEYS = frozenset((
    *_OVERLAPS, "轨道", "bridge", "bridges",
    "points", "block", "blocks", "frog", "frogs", "coupler", "couplers",
    "flat", "flats", "flat spot", "flat spots", "wheel flat", "wheel flats", "headway", "headways",
    "distant signal", "distant signals", "neutral section", "neutral sections", "route", "routes",
    "bench", "benches", "pantograph", "pantographs", "rail", "rails", "pocket track", "pocket tracks",
    "station track", "station tracks", "switch point", "switch points",
    "轮对", "闭塞", "过分相", "波磨", "尖轨", "辙叉",
))


def sense(text, start, end, recent):
    """Return a preferred source, '' to abstain, or None for normal ranking."""
    key = text[start:end].lower()
    if key not in _RAIL_KEYS:
        return None
    left, right = _around(text, start, end)
    local = left + text[start:end] + right
    if key in _OVERLAPS and _overlap(key, left, right):
        return ""
    if key == "列车" and re.search(r"报销|费用清单|账单", left) and (not right or right.startswith("费")):
        return ""
    if key == "站台" and _ENDORSEMENT.search(local) and not _WAITING.search(local):
        return ""
    if key == "轨道" and _ORBIT.search(local) and not re.search(r"铁路|钢轨|轨道交通|轨道板|轨道车|轨道电路|轨道检查", local):
        return ""
    if key in ("bridge", "bridges") and _DENTAL.search(local) and not _BRIDGE_SITE.search(local):
        return ""
    if key in ("points", "block", "blocks"):
        if not _NOUN.search(left) or _VERB.match(right):
            return ""
        if key == "points":
            if _SCORE.search(local):
                return ""
            if _POINTS.search(local) or re.search(r"\bstation\b.*\bpoints\s+(?:won't|fail|are|were|will not)\s+(?:move|locked|set|stuck)", local, re.I):
                return "道岔"
            return ""
        if _BLOCK.search(local) and _OCCUPY.search(local) and not _NON_BLOCK.search(local):
            return "闭塞分区"
        return None
    if key in ("coupler", "couplers"):
        if _COUPLING.search(local):
            return "耦合器"
        return "车钩" if _VEHICLE.search(local) else ""
    if "flat" in key:
        if _NO_FLAT.search(local):
            return ""
        wheels = re.search(r"\b(?:wheels?|tread|wheelsets?)\b", local, re.I)
        if wheels and (_VEHICLE.search(local) or key.startswith("wheel ") or re.search(r"\btread\b", local, re.I)):
            return "车轮擦伤"
        return ""
    if key.startswith("frog"):
        if _ANIMAL.search(local):
            return ""
        if _FROG.search(local) and re.search(r"wear|crossing|rail|gauge|flangeway|turnout|grind|weld|replac", local, re.I):
            return "辙叉"
        if (recent.get("轨道", 0) >= 4 or _MEASURE.search(local)) and re.search(
                r"\b(?:wear|worn|crossing|flangeway|switch|gauge|grinding)\b", local, re.I):
            return "辙叉"
        return ""
    if key.startswith("distant signal"):
        if _RADIO.search(local):
            return ""
        if _SIGNAL.search(local):
            return "预告信号" if re.search(r"\b(?:aspect|indication)\b", local, re.I) else "预告信号机"
    if key.startswith("neutral section"):
        if re.search(r"\b(?:report|essay|article|opinion|paint|wall|radio|broadcast)\b", local, re.I):
            return ""
        if _POWER.search(local):
            return "中性段"
    if key.startswith("headway"):
        return "行车间隔" if _HEADWAY.search(local) and not _PROGRESS.search(local) else ""
    if key.startswith("station track") and re.search(
            r"\b(?:occupied|vacant|clear|arrivals?|departures?|allocated|assign\w*|freight train|passenger train)\b", local, re.I):
        return "股道"
    if key.startswith("switch point") and re.search(
            r"\b(?:stock rails?|tight|contact|blades?|closes?|moving|moves?)\b", local, re.I):
        return "尖轨"
    if key.startswith("route") and re.search(r"\b(?:interlocking|shunting|route setting)\b", local, re.I):
        return "进路"
    if key.startswith("pocket track") and re.search(r"\b(?:audio|album|music|playlist|song|recorder)\b", local, re.I):
        return ""
    if key.startswith("bench") and _OFFICE.search(local):
        return ""
    if key.startswith("pantograph") and _DRAW.search(local):
        return ""
    if key in ("rail", "rails") and (_HANDRAIL.search(local) or
            (re.fullmatch(r"\s+(?:on|by|near|of) (?:the|a)\s*", right, re.I) and not _FROG.search(left)) or
            (re.search(r"\bloose\s+$", left, re.I) and not re.search(r"\b(?:track|railway|sleeper|turnout|ballast)\b", local, re.I))):
        return ""
    if key == "轮对" and (re.search(r"(?:一|这|上|下|每|本|几|第[一二三四五六七八九十\d]+)$", left)
                         and re.match(r"外|话|接|比|应|账|阵|于|抗|手", right)):
        return ""
    if key == "闭塞" and re.search(r"(?:交通|消息|信息|耳目|偏远|地处|鼻腔|血管|动脉)闭塞", local):
        return ""
    if key == "过分相":
        if re.match(r"[似同近信关像]", right) or not _POWER_ZH.search(local):
            return ""
        return "过分相"
    if key == "尖轨" and _SWITCH.search(local):
        return "尖轨"
    if key == "辙叉" and re.search(r"道岔|尖轨|轮缘槽|翼轨|磨耗|磨损|心轨", local):
        return "辙叉"
    if key == "波磨" and not (_WEAR.search(local) or recent.get("轨道", 0) >= 4):
        return ""
    return None


# Only these ambiguous forms also occur in the raw cross-sentence cue list.
_TOPIC_WORDS = re.compile(r"\b(?:rails?|pantographs?|bridges?)\b|轮对|闭塞|接触网|供电|站台|机车|轨道|列车|高铁", re.I)


def mask_rejected_topics(text):
    def mask(m):
        return " " * len(m[0]) if sense(text, *m.span(), {}) == "" else m[0]
    return _TOPIC_WORDS.sub(mask, text)


def fastening(text):
    return bool(_TRACK_HARDWARE.search(text) and not re.search(r"脚手架|钢管|模板|背包|塑料|皮带", text))


# The surface form is never an unconditional dictionary alias. A request can only
# offer the registered target, with nearby evidence, independently of the topic.
_HEARD_ZH = {
    "互轨": ("护轨", r"桥头|桥上|桥梁|桥面|道岔", r"铺|安装|增设|拆换"),
    "钢轨波膜": ("轨头波纹磨损", r"钢轨", r"发现|巡线|打磨|检查|磨损|区段|噪声"),
    "受电工": ("受电弓", r"升降|降弓|弓网|滑板|升弓", r"车辆段|动车|机车|接触网|检修|试验"),
    "过分像": ("过分相", r"断电|断路器|合闸|降弓", r"自动|机车|受电弓|动车|列车|牵引"),
    "轮队": ("轮对", r"换下|拆下|拆卸|车辆段|转向架|车轴", r"送检|探伤|镟修|踏面|轴箱|轮缘"),
    "到发现有效常": ("到发线有效长度", r"改造|站场|扩建|车站|股道|接发车", r"增加|延长|多少|米"),
}
_HEARD_EN = {
    "distance signal": ("预告信号机", r"\b(?:driver|semaphore|railway|trains?|home signal)\b",
                        r"\b(?:fail\w*|aspect|braking|approach|fault\w*)\b"),
    "ADP": ("列车超速防护", r"\b(?:onboard|on board|locomotive|trains?|railway)\b",
            r"\b(?:brakes?|braking|overspeed|emergency stop)\b"),
}
HEARD_TERMS = frozenset(r[0] for r in (*_HEARD_ZH.values(), *_HEARD_EN.values()))
_ZH_FORMS = re.compile("|".join(map(re.escape, _HEARD_ZH)))
_EN_FORMS = _words("|".join(map(re.escape, _HEARD_EN)))
_HEARD_CUES = {
    word: (term, re.compile(first, re.I), re.compile(second, re.I))
    for word, (term, first, second) in {**_HEARD_ZH, **_HEARD_EN}.items()
}


def heard_terms(text, to_zh):
    for match in (_EN_FORMS if to_zh else _ZH_FORMS).finditer(text):
        form = match[0]
        if to_zh and form != "ADP":
            form = form.lower()
        if form not in _HEARD_CUES:
            continue
        left, right = _around(text, *match.span())
        local = left + form + right
        if to_zh and (_RADIO.search(local) or re.search(r"\b(?:payroll|employees?|payments?|software|data)\b", local, re.I)):
            continue
        if form == "受电工" and (left.endswith("接") or not re.match(
                r"的?(?:升降(?!机)|降弓|升弓|滑板|弓网|受流|检修|更换|试验|故障)", right.lstrip())):
            continue
        if form == "过分像" and right and not re.match(
                r"的?时候|时|前|后|期间|过程|没有|自动|应当|需要|必须|要|[，,\s]", right):
            continue
        if form == "到发现有效常" and right.startswith("数"):
            continue
        term, first, second = _HEARD_CUES[form]
        if first.search(local) and second.search(local):
            yield match.start(), match.end(), term


def reset_preview(previous, current):
    """A contradicting suffix can make the old draft unsafe for one revision."""
    if not previous or len(current) <= len(previous):
        return False
    for subject, contrary in _CONFLICTS:
        if subject.search(previous) and contrary.search(current) and not contrary.search(previous):
            return True
    return False


_CONFLICTS = (
    (_words("bridges?"), _DENTAL),
    (_words("rails?"), _HANDRAIL),
    (_words("pantographs?"), _DRAW),
    (_words("frogs?"), _ANIMAL),
    (_words("couplers?"), _COUPLING),
    (_words("headways?"), _PROGRESS),
    (_words("gauges?"), _INSTRUMENT),
)
