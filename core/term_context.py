"""Small per-track window of confirmed source cues. Never mix tracks or guessed corrections."""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
import re

from . import term_senses

SCENES = ("铁道工程", "交通工程-通用", "ICT技术", "工民建筑工程", "商务洽谈", "AI")
CUES = {
    "交通工程-通用": r"道路|交通|车道|路网|信号灯|路口|停车|匝道|交叉口|路面|车流|公路|车速|\b(?:traffic|highway|lanes?|roadways?|motorway|freeway|roundabout junction|pedestrian|intersections?)\b",
    "ICT技术": r"通信|网络|网关|路由|交换机|基站|光纤|带宽|协议|机房|传输|服务器|数据中心|\b(?:telecom|networks?|fiber|fibre|ethernet|routers?|packet|servers?|protocol|broadband|wireless|bandwidth|5G|LTE)\b",
    "工民建筑工程": r"建筑|施工|浇筑|梁柱|墙体|结构|钢筋|混凝土|地基|承重|剪力墙|桩基|基坑|楼板|给排水|\b(?:concrete|construction|reinforced|foundation|reinforcement|floor slab|structural|masonry|building|HVAC)\b",
    "商务洽谈": r"询价|报价|合同|招标|投标|付款|交货|赔偿|违约|发票|采购|谈判|供应商|\b(?:contract|negotiation|freight|invoices?|payment|supplier|price quotation|sales quotation|tender|procurement|bidder|warranty)\b",
    "AI": r"模型|推理|神经|训练|微调|机器学习|人工智能|向量|梯度|词元|语料|分词|大语言|\b(?:AI|LLM|RAG|GPU|models?|validation set|precision and recall|neural|training|per token|token budget|model inference|inference speed|fine tuning|embeddings?|language model|transformer|machine learning)\b",
}
SCENE_CUES = {k: re.compile(pattern, re.I) for k, pattern in CUES.items()}
# Seed detection must also run for explicit references missing from
# the coarse domain cues. These do not license other guarded terms.
_REFERENCE_CUES = {scene: re.compile(pattern, re.I) for scene, pattern in {
    "交通工程-通用": r"路肩|信号配时|信号相位|\b(?:(?:road|hard) shoulders?|signal (?:timing|phases?|cycles?)|lane capacity|traffic (?:signals?|lights?))\b",
    "ICT技术": r"数据包|丢包|交换机|\b(?:data packets?|core switches|core switch|access switches|access switch|network ports?|switch ports?|wireless access points?)\b",
    "工民建筑工程": r"地面沉降|沉降观测|\b(?:ground settlement|settlement monitoring|reinforcement cover|floor slabs?|composite slabs?|flat slab floor system)\b",
    "商务洽谈": r"利润率|投标保证金|损害赔偿|\b(?:profit margins?|bid (?:security|bonds?)|liquidated damages|letters? of credit|documentary credit|performance (?:bonds?|guarantees?)|(?:gross|net) margins?)\b",
    "AI": r"智能体|提示词|提示工程|\b(?:intelligent agents?|(?:system|user) prompts?|prompt engineering|(?:multi[ -]?head|causal|self) attention|attention (?:heads?|masks?))\b",
}.items()}
OFF_TOPIC = re.compile(
    r"天窗玻璃|开车|汽车天窗|财务|专辑|合同报价|数据库|日常|软件平台|选举|推拉窗|"
    r"\b(?:album|guitarist|song|jazz|fence|election|voter|clients?|database|software|revenue|renewal|hiring|coffee|refunds?)\b", re.I)
RAIL_TOPICS = {key: re.compile(pattern, re.I) for key, pattern in {
    "轨道":r"道岔|钢轨|轨枕|轨距|道床|铺轨|扣件|轨道|\b(?:turnouts?|sleepers?|switch rails?|point machines?|(?:track|railway|standard|broad|narrow) gauges?|ballast|rails?)\b",
    "隧道":r"隧道|围岩|衬砌|仰拱|初期支护|\b(?:tunnels?|lining|shotcrete)\b",
    "桥涵":r"桥梁|桥墩|桥台|墩台|涵洞|主跨|\b(?:bridges?|viaducts?|piers?|abutments?)\b",
    "信号":r"信号机|联锁|闭塞|列控|区间占用|\b(?:CTCS|ETCS|interlocking|track circuit|block sections?|occupied blocks?|signall?ing)\b",
    "旅客运输":r"站台|月台|客运|候车|旅客|\b(?:station platform|boarding passengers|passenger train|passenger service)s?\b",
    "站场":r"站台|站场|车站|股道|到发线|\b(?:railway station|station platform|marshalling yard)\b",
    "供电与接触网":r"供电|接触网|接触线|变电所|受电弓|\b(?:catenary|substation|pantograph|contact wire)\b",
    "线路":r"曲线半径|纵坡|坡道|设计速度|线形|\b(?:chainage|design speed|railway routes?|railway alignment|level crossings?)\b",
    "路基":r"路基|路堑|路堤|边坡|填筑|\b(?:subgrade|embankment)\b",
    "机务车辆":r"车轮|车辆段|转向架|动车组|机车|轮对|\b(?:locomotives?|bogies?|wheelsets?|shunting|freight wagons?|rolling stock)\b",
    "铁路综合":r"铁路|高铁|列车|动车|\b(?:railways?|railroads?|(?:loading|structure|construction) gauges?|HSR|locomotive)\b",
}.items()}


@dataclass(frozen=True)
class ScopedTerms:
    """A lightweight projection. No copying or rebuilding of a full dictionary per line."""
    base: tuple
    recent: tuple = ()

    @property
    def lookup(self):
        return self.base.lookup

    @property
    def scene(self):
        return self.base.scene

    def __len__(self):
        return len(self.base)

    def __iter__(self):
        return iter(self.base)

    def __getitem__(self, n):
        return self.base[n]


def scope(terms, *, recent=()):
    base = terms.base if isinstance(terms, ScopedTerms) else terms
    return ScopedTerms(base, tuple(recent)) if recent else base


def topic_scores(previous):
    """Oldest to newest. Recent sentences count 4, 2 and 1. Maximum three rows."""
    totals = Counter()
    for weight, topics in zip((4, 2, 1), reversed(previous)):
        for topic in topics:
            totals[topic] += weight
    return tuple(sorted((k, v) for k, v in totals.items() if v >= 2))


def cues(text, terms):
    return _profile(text, terms)[0]


def _profile(text, terms):
    from .glossary import match_terms_for_text, railway_evidence
    scene = getattr(terms, "scene", "")
    if scene not in SCENES or (scene == SCENES[0] and OFF_TOPIC.search(text)):
        return (), ()
    found = set()
    if scene == SCENES[0]:
        evidence = railway_evidence(text)
        if not evidence.strip():
            return (), ()
        found.update(name for name, rx in RAIL_TOPICS.items() if rx.search(evidence))
    elif not SCENE_CUES[scene].search(text) and not _REFERENCE_CUES[scene].search(text):
        return (), ()
    target = "英语" if re.search("[一-鿿]", text) else "中文"
    # Use exact raw-source evidence only, without past context or phonetic reconstruction.
    matches = match_terms_for_text(text, scope(terms), target, correct=False, max_terms=12)
    for entry in matches[:6]:
        if not entry.get("risk") and not entry.get("hypothesis") and len(entry["src"]) >= 3 and entry["note"]:
            found.add(entry["note"])
    return tuple(sorted(found)), term_senses.anchors(text, matches, scene)


def _seconds(value):
    try:
        if isinstance(value, str) and ":" in value:
            h, m, s = value.split(":")
            return int(h)*3600 + int(m)*60 + float(s)
        return float(value)
    except (TypeError, ValueError):
        return None


class ClauseContexts:
    """Bounded by sentence positions. Revisions replace their suffix before any later lookup."""
    def __init__(self):
        self.revision = None
        self.rows = OrderedDict()
        self.before = {}
        self.pending = {}

    def remember_pending(self, idx):
        if self.before.get(idx):
            self.pending[idx] = self.before[idx]

    def lookup(self, idx):
        return self.before.get(idx, self.pending.get(idx))

    def prepare(self, lines, offset, revision, entries):
        if self.revision != revision:
            self.revision = revision
            self.rows.clear()
            self.before.clear()
            self.pending.clear()
        if getattr(entries, "scene", "") not in SCENES:
            return
        end = offset + len(lines)
        while self.rows and next(reversed(self.rows)) >= end:
            i, _ = self.rows.popitem()
            self.before.pop(i, None)
        for i, line in enumerate(lines[-96:], max(offset, end - 96)):
            track = line.get("track", "system")
            confirmed = line.get("confirmed") is True
            text = line.get("text", "").strip() if confirmed else ""
            stamp = (track, confirmed, text, line.get("start"), line.get("end") if confirmed else None)
            old = self.rows.get(i)
            if old and old[0] == stamp:
                continue
            while self.rows and next(reversed(self.rows)) >= i:
                stale, _ = self.rows.popitem()
                self.before.pop(stale, None)
            start = _seconds(line.get("start"))
            history = []
            events = ()
            for last, topics, names, stops, reset, prior_events in reversed(self.rows.values()):
                if last[0] != track or not last[1]:
                    continue
                stop = _seconds(last[4])
                age = start - stop if start is not None and stop is not None else 0
                if reset or age < -1 or age > 60:
                    break
                if not history:
                    events = prior_events
                history.append((topics, names, stops, age))
                if len(history) == 8:
                    break
            # Retain the existing three-row topic score. Only independently
            # resolved terms can carry a specific reading across a longer gap.
            topics = [row[0] for row in history[:3] if row[3] <= 30]
            self.before[i] = topic_scores(topics[::-1]) + term_senses.prior(history, events)
            current, names = _profile(text, entries) if text else ((), ())
            stops = term_senses.barriers(entries.scene, text, names) if text else ()
            reset = bool(term_senses.TOPIC_SHIFT.search(text) or
                         (entries.scene == SCENES[0] and OFF_TOPIC.search(text)))
            # Record once on confirmation. Interim ASR changes must not
            # repeatedly invalidate a preview or create evidence for itself.
            events = term_senses.events(entries.scene, text) if text and not reset else ()
            self.rows[i] = (stamp, current, names, stops, reset, events)
            while len(self.rows) > 96:
                stale, _ = self.rows.popitem(last=False)
                self.before.pop(stale, None)
