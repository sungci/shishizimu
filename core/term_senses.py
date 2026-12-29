"""Resolve a short form only when the selected scene, meaning and usage agree.

The key is always a glossary translation, never a generated string. Only direct
source evidence can establish a sense. An inherited hint cannot renew itself.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from .rail_terms import _around, _words


@dataclass(frozen=True)
class Rule:
    target: str
    topic: str
    anchor: re.Pattern
    conflict: re.Pattern
    usage: re.Pattern | None
    strict: bool = False
    related: str = ""


# (glossary, source form) -> constrained reading. Longer index entries still win.
_RULES: dict[tuple[str, str], Rule] = {}
_SEEDS: dict[tuple[str, str], str] = {}
_DISCIPLINE: dict[str, str] = {}


def _rule(forms, target, topic, anchor, conflict, usage, *, scene="铁道工程", seeds=(), strict=False, related=""):
    item = Rule(target, topic, _words(anchor), _words(conflict), _words(usage) if usage else None,
                strict, related)
    for word in (forms.split() if isinstance(forms, str) else forms):
        _RULES[scene, word] = item
    _DISCIPLINE[target] = topic
    if not usage:
        return  # Single-occurrence rules never establish or inherit a sense.
    for name in (target, *seeds):
        _SEEDS[scene, name] = target


_rule("gauge gauges", "轨距", "轨道",
      r"rail(?:way|road)?s?|tracks?|sleepers?|ballast|turnouts?|railheads?|ties|"
      r"(?:broad|standard|narrow|mixed|dual|uniform) gauges?|gauge (?:conversion|policy|widening)|"
      r"(?:1435|1520|1524|1676|1067|1000|762)\s*(?:mm|millimet(?:er|re)s?)",
      r"pressure|tyres?|tires?|fuel|pumps?|sensors?|oil|water|temperature|rain|strain|vacuum|dial|"
      r"wire|wires|steel sheet|thickness|ammunition|shotgun|knitting|needle|battery|psi|barometer|"
      r"athletics|race|demand|interest|reaction|response|opinion|confidence|public|"
      r"(?:loading|structure|construction|vehicle|clearance|rolling stock|feeler|check) gauges?|gauge face",
      r"unchanged|changed|same|common|uniform|definition|defined?|defining|select(?:ion|ing|ed)?|types?|different|multiple|various|variet(?:y|ies)|"
      r"distances?|spacing|countr(?:y|ies)|world|policy|particular|adopt\w*|conversion|widen\w*|wider|narrower|smaller|larger|feet|inches|millimet(?:er|re)s?|mm|"
      r"(?:two|three|more|these|those|other) gauges|(?:one|two|three|four|five|six|seven|eight|nine|zero)(?: (?:m|mm))? (?:of the )?gauge|discuss(?:ion)?|cent(?:er|re)(?:ed)? around",
      seeds=("统一轨距", "统一轨距政策", "标准轨距", "窄轨距", "宽轨距", "米制轨距", "双轨距", "轨距加宽", "标准轨距铁路"))
_rule("points", "道岔", "轨道",
      r"turnouts?|sidings?|point machine|switch rails?|shunting|interlocking|branch line|main line|stock rails?",
      r"bonus|rewards?|loyalty|card|accounts?|mileage|redeem\w*|collect\w*|flight\w*|scores?|score\w*|won|earn\w*|quiz|team|match|game|percent\w*|"
      r"arguments?|discussion|talking|data|control points?|points? of view|decimal|presentation|bullet|speech|debate|summary",
      r"set|sets? of points|throw\w*|thrown|move\w*|revers\w*|lock\w*|jam\w*|stuck|blade\w*|fail\w*|detect\w*", seeds=("尖轨",))
_rule("block blocks", "闭塞分区", "信号",
      r"track circuits?|signall?ing|interlocking|block signals?|railway|trains?|axle counters?|occupied block|block occupancy",
      r"streets?|city|building|ice|wood|memory|apartments?|software|code|data|concrete|traffic|road|writer|flats",
      r"braking distance|block length|occup\w*|vacant|train\w*|enter\w*|clear\w*|leav\w*|free|release\w*|signals?|ahead|proceed")
_rule("cant", "超高", "线路",
      r"rails?|railway|tracks?|superelevation|curves?|transition curve|outer rail|railhead",
      r"cant (?:be|see|hear|make|do|believe|tell|go|wait|find|afford|get|take|use|even|stop)|jargon|slang|hypocrisy",
      r"adjust\w*|excess|deficiency|measure\w*|applied|maximum|radius|speed|increase\w*|reduc\w*|mm")
_rule("formation formations", "路基面", "路基",
      r"ballast|subgrade|embankment|sub ballast|track bed|trackbed|railway formation|(?:single|double) track|earthworks?",
      r"cloud\w*|birds?|flying|flight|rock\w*|geolog\w*|team|in formation|military|train formation|"
      r"danc\w*|parade|choreograph\w*|squad\w*|players?|soldiers?|aircraft|jets?|team|troops?|"
      r"company|group|government|habit|formation of|sediment\w*|strata|football|soccer",
      r"compact\w*|drain\w*|width|level\w*|earthwork\w*|soft|slope\w*|settlement|prepared|prepare",
      seeds=("路基面高程",))
_rule("alignment alignments", "线形", "线路",
      r"railway|railroad|track centreline|chainage|transition curves?|design speed|rail line|curve radius",
      r"text|print\w*|politic\w*|goals?|strateg\w*|teams?|wheels?|tyres?|tires?|teeth|paragraph|"
      r"business|stakeholders?|cells?|columns?|headings?|typography|pages?|indent\w*|fonts?|frames?|lasers?|shaft|spine|values|model|data",
      r"adjust\w*|revise\w*|proposed|radius|curve\w*|survey\w*|design\w*|speed|horizontal|vertical|change\w*",
      seeds=("平面线形", "竖向线形"))
_rule("level levels", "水准仪", "勘察测绘",
      r"levelling staff|leveling rod|tripod|surveyor|surveying instrument|backsight|foresight|telescope",
      r"confidence|noise|water|oil|fuel|grade|ground|risk|safety|sea|stress|sound|quality|service|speed|"
      r"level (?:of|crossing|with|ground|grade)|high level|low level|top level|above|below",
      r"calibrat\w*|set up|mount\w*|focus\w*|adjust\w*|tripod|sight\w*|instrument")
_rule("joint joints", "钢轨接头", "轨道",
      r"fishplates?|rails?|rail ends?|joint bars?|track bolts?",
      r"knees?|hip|elbow|finger|ankle|wrist|bone|pain|medical|ventures?|committee|statement|meeting|"
      r"research|effort|jointly|agreement|project|cooperation|expansion|concrete|welded pipe|bridge",
      r"tighten\w*|loose|bolts?|gap|inspect\w*|weld\w*|damaged|crack\w*|replace\w*")
_rule("coupler couplers", "车钩", "机务车辆",
      r"wagons?|locomotives?|railcars?|carriages?|trains?|shunting|coaches|freight cars?|rolling stock",
      r"optic\w*|directional|radio|acoustic|antenna|fiber|fibre|hydraulic|rf|connector|cable|ethernet|network|inductive",
      r"lock\w*|replac\w*|detach\w*|break|broke\w*|engage\w*|height|inspect\w*|knuckle|damaged")
_rule("platform platforms", "站台", "旅客运输",
      r"railway|passengers?|metro|station|trains?|subway|boarding",
      r"media|software|cloud|digital|online|politic\w*|marketplace|ecommerce|internet|computer|data|web|gaming|"
      r"browser|party|oil|drilling|work platform|technology|mobile|distribution|service platform",
      r"depart\w*|arriv\w*|board\w*|edge|length|long|height|wait\w*|extend\w*|extension|crowd\w*|platform \d+")
_rule("headway headways", "行车间隔", "信号",
      r"timetables?|train services?|railways?|trains?|metro|commuter|departures?|signall?ing|platforms?",
      r"ma(?:de|ke|king|kes) (?:\w+ ){0,2}headway|progress|project|contracts?|negotiations?|software|talks",
      r"reduc\w*|shorten\w*|increase\w*|minimum|seconds?|minutes?|peak|intervals?|capacity")
_rule("route routes", "进路", "信号",
      r"interlocking|shunting|route setting|signal box|route locking|track circuit",
      r"buses?|bus|hiking|delivery|flight|tourist|road|network|traffic|internet|walking|routing|travel|bicycle",
      r"lock\w*|release\w*|cancel\w*|set|conflict\w*|clear\w*|establish\w*|overlap\w*", seeds=("敌对进路",))
_rule("frog frogs", "辙叉", "轨道",
      r"turnouts?|wing rails?|flangeways?|switch rails?|point rails?|stock rails?|check rails?|"
      r"railway frogs?|turnout frogs?|frog nose|nose of (?:a |the )?frog|frog juicers?|"
      r"(?:rails?|tracks?).{0,32}(?:powered|power|polarity|jumpers?|wiring)|"
      r"(?:power\w*|polarity|jumpers?|wiring).{0,32}(?:rails?|tracks?)",
      r"pond|garden|animal\w*|amphibian\w*|specimen|wildlife|biology|jump(?:s|ed|ing)?|croak\w*|pet|legs?|"
      r"tadpoles?|aquarium|green frog|lil(?:y|ies)|tongue|sitting|caught|frogs? (?:in|on) the water",
      r"wear|worn|crossing|flangeway|grind\w*|nose of (?:the |a )?frog|replace\w*|inspect\w*|damage\w*|"
      r"power\w*|wire[ds]?|wiring|polarity|insulat\w*|conductiv\w*|jumpers?|electri\w*|juicers?|"
      r"point rails?|wing rails?|switch rails?|check rails?|stock rails?|rail joints?|frog length|frog end",
      seeds=("辙叉尖端", "辙叉号数", "翼轨", "轮缘槽"))
_rule(("electrofrog", "electrofrogs", "electro frog", "electro frogs"), "辙叉", "轨道",
      r"electro ?frogs?", r"toys?|pond|garden|animal\w*|tadpoles?|amphibian\w*|aquarium", None)
_rule("crossing crossings", "道口", "线路",
      r"railways?|railroad|level crossing|crossing gates?|trains?",
      r"ferry|pedestrian|zebra|river|border|ocean|sea|road crossing|traffic lights?|street|wildlife",
      r"barriers?|gates?|warning|unattended|unmanned|guarded|flashing|bell|alarms?",
      seeds=("平面交叉", "平交道口"))
_rule("switch switches", "转辙器", "轨道",
      r"turnouts?|stock rails?|switch rails?|shunting|switch blades?|sidings?|freight|train movement|yard crew|train can move",
      r"lights?|network|ethernet|electri\w*|power|software|toggle|button|wall|keyboard|circuit|ports?|"
      r"switch (?:on|off|to|from|between|the|tracks?|trains?|languages?)",
      r"blade\w*|throw\w*|thrown|lock\w*|jammed|lined?|set|reverse\w*|position|inspect\w*")
_rule("grade grades", "坡度", "线路",
      r"uphill|downhill|steep\w*|gradient|climbing|ruling grade|descending|incline",
      r"school|class|exam|scores?|student|steel|quality|material|concrete|grade crossing|medical|grade of",
      r"percent|maximum|steep\w*|rise|fall|climb\w*|downhill|uphill|descending|ruling")

_rule("token tokens", "词元", "大语言模型与提示", r"LLM|tokenizer|language models?|context window|token budget",
      r"subway|arcade|gym|security|access|auth\w*|crypto\w*|coin|gift|appreciation|gesture|login|station",
      r"count\w*|limit\w*|per second|input|output|generat\w*|predict\w*|context|decode\w*", scene="AI")
_rule("inference", "模型推理", "推理优化与部署", r"GPU|LLM|neural|batch size|model inference",
      r"draw\w*|drew|logical|evidence|conclusion|argument|statistical",
      r"latency|batch\w*|throughput|speed|quantiz\w*|accelerat\w*", scene="AI")
_rule("handover handovers", "小区切换", "移动通信与无线接入", r"5G|LTE|cellular|base stations?|mobile network|radio cells?|cell towers?|radio access network",
      r"shift|staff|work|documents?|project|property|keys|office|duties|management",
      r"fail\w*|success\w*|latency|interrupt\w*|rate|trigger\w*|delay\w*", scene="ICT技术")
_rule("quotation quotations", "报价单", "询价报价与采购", r"supplier|procurement|price quotation|bids?",
      r"novel|books?|quotation marks?|poem|speech|author|article|quote from|literary|essay",
      r"revis\w*|submit\w*|valid\w*|send|price|expir\w*|accept\w*|update\w*", scene="商务洽谈")
_rule("roundabout roundabouts", "环形交叉口", "交叉口与互通", r"traffic|intersection|junction|lanes?|highway",
      r"answer|excuse|explanation|indirect|roundabout (?:way|manner|method)",
      r"exit\w*|enter\w*|approach\w*|turn\w*|yield\w*|drive|driving", scene="交通工程-通用")


# Bare aliases are much less specific than registered full forms. Require an
# independent anchor here, or a recent named referent and a compatible use.
_rule("stock stocks", "机车车辆", "机务车辆",
      r"rolling stock|rail(?:way|road)? fleet|rail vehicles?|trainsets?|shunting|bogies",
      r"shares?|markets?|prices?|exchange|options?|invest\w*|broker\w*|dividend\w*|equity|trading|"
      r"inventory|supplies|shelves?|in stock|out of stock|stock (?:up|rails?|levels?|photos?|footage)|"
      r"broth|chicken|beef|vegetable|soup|store|livestock|warehouse|buy|sell|portfolio",
      r"in (?:continuous )?use|utili[sz]\w*|maintain\w*|maintenance|depot|overhaul\w*|service life|regular service|"
      r"idle|in service|out of service|refurbish\w*|mobilis\w*|deploy\w*|inspect\w*",
      strict=True)
_VEHICLES = (r"railways?|railroads?|freight trains?|passenger trains?|locomotives?|shunting|"
             r"carriages?|rolling stock|bogies|couplers?|rail yard|trainsets?|train consist")
_rule("wagon wagons", "货车", "机务车辆",
      _VEHICLES + r"|freight wagons?|shunt\w*|goods trains?|rail wagons?|wagon loads?",
      r"horses?|ponies|oxen|covered wagon|red wagon|station wagon|toy|children|kids?|farm|circus|"
      r"wooden|prairie|pioneer\w*|westward|off the wagon|bandwagon|shopping|pull\w* by hand",
      r"load\w*|unload\w*|coupl\w*|detach\w*|empty|axles?|coaches|depot|yard|brakes?|differ\w*",
      strict=True, related="机车车辆")
# Whole compounds compete before their head nouns. Only registered forms
# are eligible. A conflict vetoes both the compound and a bare fallback.
_COACH_OTHER = (r"teams?|sports?|personal|fitness|training|trainer|football|basketball|soccer|"
                r"swimming|cricket|baseball|tennis|children|running coach\w*|warm up|athlet\w*|"
                r"(?:life|executive|career|wellness|business) coach\w*|teach\w*|students?|bus|buses|"
                r"motor coach|tour\w*|driver|airline|economy class|mentor\w*|certif\w*|accredit\w*|"
                r"credential\w*|career|counsel\w*|federation|tournament\w*")
for _prefix, _car in (("icf", "ICF型客车"), ("lhb", "LHB型客车")):
    _rule((_prefix + " coach", _prefix + " coaches"), _car, "机务车辆",
          _prefix + r" coach(?:es)?", _COACH_OTHER, None)
_rule("coach coaches", "客车", "机务车辆",
      _VEHICLES + r"|train coaches|(?:attach|couple|detach)\w*.*train|coaches (?:of|on) (?:the |a )?train|"
      r"wheelsets?|bogies?|coach bod(?:y|ies)|coach axles?|rail coach(?:es)?",
      _COACH_OTHER + r"|players?",
      r"attach\w*|detach\w*|coupl\w*|wagons?|depot|axles?|carriage\w*|berths?|seating capacity|differ\w*|"
      r"suspension|springs?|coils?|corrosion|wheels?|brakes?|passengers?|speed|ventilation|design\w*|"
      r"refurbish\w*|manufactur\w*|fabricat\w*|overhaul\w*|(?:ICF|LHB|HB) coach(?:es)?",
      strict=True, related="机车车辆", seeds=("ICF型客车", "LHB型客车"))
_rule(("empty movement", "empty movements", "empty running"), "空车走行", "行车运输",
      _VEHICLES + r"|wagons?|trains?|freight|rail yards?",
      r"danc\w*|exercise\w*|workout|ballet|choreograph\w*|artistic|gestures?",
      r"cost\w*|reduc\w*|avoid\w*|mileage|distance|kilomet\w*|return\w*|trips?",
      strict=True, related="机车车辆")
_rule("activity activities", "活度", "综合",
      r"radionuclides?|radioactiv\w*|isotopes?|becquerels?|(?:m|k|g)?bq|thermodynamic|chemical activity|activity coefficient",
      r"maintenance|daily|inspection|construction|recreational|business|work|physical|projects?", None)
_rule("period periods", "周期", "通信信息",
      r"oscillation|resonance|frequency|recurrence|periodic|cyclic|vibration|waveform|sampling period",
      r"long|short|period of|time period|years?|months?|weeks?|days?|hours?|construction|maintenance", None)

_rule("agent agents", "智能体", "知识检索与智能体",
      r"AI agents?|LLM|autonomous agents?|agentic|language models?|tool calling|multi agents?",
      r"travel|estate|insurance|sales|customer service|secret|police|FBI|CIA|rental|chemical|ticket\w*|talent|human",
      r"tools?|plan\w*|reason\w*|orchestrat\w*|retriev\w*|tasks?|environment|invoke\w*|memory",
      scene="AI", strict=True)
_rule("weight weights", "神经网络权重", "神经网络与模型架构",
      r"neural networks?|model weights?|LLM|layers?|gradients?|backpropagation",
      r"body|diet|lifting|lift\w*|gym|pounds?|kilos?|kilograms?|kg|los[et]\w*|gain\w*|exercise|athletes?|heavy|freight",
      r"quantiz\w*|quantis\w*|prun\w*|freez\w*|frozen|initiali[sz]\w*|fine tun\w*|trainable|precision|checkpoint",
      scene="AI", strict=True)
_rule("prompt prompts", "提示词", "大语言模型与提示",
      r"LLM|language models?|chatbot|AI|tokens?|generat\w*|GPT|system prompt|user prompt",
      r"prompt (?:service|payment|delivery|response|action|attention|decision|reply|assistance|arrival|support|me|him|her|us|them)|"
      r"command prompt|prompts? (?:you|the model) to",
      r"edit\w*|rewrit\w*|optim\w*|templ\w*|inject\w*|length|format\w*",
      scene="AI", strict=True, seeds=("系统提示词", "用户提示词", "提示模板", "提示工程"))

_rule("channel channels", "无线信道", "移动通信与无线接入",
      r"wireless channels?|Wi[ -]?Fi|WLAN|LTE|5G|radio frequenc\w*|wireless access points?|MHz|GHz",
      r"TV|television|broadcast\w*|radio stations?|podcasts?|news|shows?|movies?|sports?|cooking|YouTube|streaming|"
      r"team|chat|Slack|private|social|messages?|retail|sales|distribution|marketing|ferry|shipping|boats?|river|water|"
      r"left|right|speakers?|sound|audio|stereo|memory|RAM|optical|fib(?:er|re)|wavelengths?|analog\w*|websocket|beta",
      r"shares?|shared|sharing|busy|interferen\w*|devices?|congest\w*|assignment|assign\w*|switch\w*|overlap\w*|"
      r"select\w*|scan\w*|frequenc\w*|different|same|adjacent|width|transmi\w*|reconnect\w*|collisions?",
      scene="ICT技术", strict=True)
_rule("switch switches", "网络交换机", "网络架构与协议",
      r"ethernet|network switch\w*|VLANs?|uplinks?|MAC addresses?|PoE|SFP|LANs?|router ports?",
      r"light\w*|power switch|electri\w*|toggle|flip\w*|wall|keyboards?|gaming|Nintendo|"
      r"switch (?:on|off|to|from|between|the|our|your)|switches (?:from|to|on|off)",
      r"reboot\w*|ports?|configure\w*|firmware|forward\w*|bandwidth|reset|packets?|trunk\w*",
      scene="ICT技术", strict=True, seeds=("核心交换机", "二层交换机", "三层交换机", "汇聚交换机", "接入交换机"))
_rule("packet packets", "数据包", "网络架构与协议",
      r"data packets?|TCP|UDP|Ethernet|IPv[46]|routers?|firewall|packet loss|packet capture|packets? per second",
      r"sugar|salt|food|tea|chips|sauce|ketchup|seeds?|snacks?|mail|envelope|delivery|cigarettes?|packet of",
      r"loss|drop\w*|transmit\w*|retransmit\w*|bytes?|header\w*|forward\w*|corrupt\w*|encrypt\w*|rout\w*",
      scene="ICT技术", strict=True, seeds=("丢包率",))

_rule("cover covers", "钢筋保护层", "结构与抗震",
      r"concrete cover|reinforcement cover|rebar|reinforcing steel",
      r"book|magazine|album|sheet|report|insurance|cover (?:the|these|our|with|a|for)|cloth|lid|drain|manhole",
      r"minimum|required|thickness|depth|(?:milli|centi)met(?:er|re)s?|mm|cm|insufficient",
      scene="工民建筑工程", strict=True)
_rule("settlement settlements", "地面沉降", "岩土与地基基础",
      r"ground settlement|soil|subsoil|footings?|subsiden\w*|foundation settlement|piles?",
      r"legal|claims?|lawsuit|payments?|billing|agreement|parties|compensation|negotiations?|village|out of court|dispute\w*",
      r"monitor\w*|measure\w*|uneven|allowable|millimet(?:er|re)s?|mm|rate|exceed\w*",
      scene="工民建筑工程", strict=True, seeds=("沉降观测",))
_rule("bond bonds", "投标保证金", "招标与项目合作",
      r"bid bonds?|tender bonds?|bidder\w*|bid security",
      r"governments?|yields?|treasury|stocks?|invest\w*|savings?|municipal|corporate|chemical|family|"
      r"emotional|friendship|interest rate|performance bonds?",
      r"expir\w*|valid\w*|forfeit\w*|bid\w*|submit\w*|refund\w*|return\w*|guarantee\w*",
      scene="商务洽谈", strict=True)
_rule("damages", "损害赔偿", "合同条款与风控",
      r"liab\w*|breach|court|compensation|claim\w*|award\w*|liquidated|punitive|payable",
      r"damages (?:the|our|your|my|their|a|his|her|its)|water damages|storm damages",
      r"pay\w*|recover\w*|award\w*|claim\w*|compensat\w*", scene="商务洽谈", strict=True,
      seeds=("违约金", "违约责任"))
_rule("shoulder shoulders", "路肩", "公路与城市道路",
      r"(?:hard|road|highway|paved) shoulders?|freeway|motorway",
      r"neck|arms?|pain|backpack|bags?|injur\w*|joint|surgery|sleeves?|shrug\w*|responsibilit\w*|burden|cold shoulder",
      r"park\w*|stopp\w*|emergency|vehicles?|trucks?|cars?|width|widen\w*|pav\w*|lane\w*",
      scene="交通工程-通用", strict=True, seeds=("硬路肩",))
_rule("phase phases", "信号相位", "信号控制与交通管理",
      r"signal phases?|green phases?|traffic lights?|traffic signals?",
      r"construction|projects?|contract|design|development|trial|research|voltage|current|lunar|moon|baking|planning|launch",
      r"vehicles?|pedestrians?|cycles?|red|green|turning|clearance|crossing|junction",
      scene="交通工程-通用", strict=True, related="交通信号灯")
_rule("margin margins", "利润率", "财务与投资",
      r"profit margins?|operating margins?",
      r"line spacing|paper|print\w*|pages?|document|text|error|safety|victory|loan|lending|interest|trading|deposit|collateral|broker",
      r"percentage points?|basis points?|percent|revenues?|sales|costs?|earnings",
      scene="商务洽谈", strict=True)
_rule("volume volumes", "交通流量", "交通流与通行能力",
      r"traffic volumes?|vehicle counts?|road traffic|traffic counts?|hourly traffic|passenger cars? per hour",
      r"radio|sound|music|speakers?|audio|television|TV|books?|liquid|sales|storage|cubic|water|muted?|noise|"
      r"turn (?:up|down)|volume (?:up|down|control)|hear\w*|concrete|asphalt|soil|earthworks?|freight|tonnes?|"
      r"weight|lit(?:er|re)s?|runoff|tanks?|pages?|chapters?|(?:first|second|third) volume",
      r"peaks?|peaked|vehicles?|hourly|daily|rush hours?|per lane|per hour|pcu|vph|lanes?|intervals?|diversions?|"
      r"northbound|southbound|eastbound|westbound|weekday\w*|approach\w*|cameras?|detectors?",
      scene="交通工程-通用", strict=True)
_rule("signal signals", "交通信号灯", "信号控制与交通管理",
      r"traffic signals?|intersections?|pedestrian crossings?|stop line|red light",
      r"mobile|phones?|cellular|network|radio|wireless|GPS|weak|noisy|digital|analogu?e?|waveform|antenna|WiFi|train|railway|hand signal|turn signal",
      r"red|green|amber|yellow|cycle|phase|pedestrian|flashing|junction|timing",
      scene="交通工程-通用", strict=True, seeds=("信号配时",))


# A short head noun can be shared by unrelated industries. Limit the
# full-phrase alternative to its own scene and require evidence for the noun.
_YARD_OTHER = (
    r"back yards?|front yards?|farm|dogs?|toys?|garden\w*|lawn\w*|houses?|fences?|patio|driveway|"
    r"yard (?:sale|waste|work|sign|tools?|gates?)|yards? (?:away|long|wide|of|from|apart|per|out)|"
    r"(?:\d+|two|three|four|five|six|seven|eight|nine|ten|twenty|fifty|hundred|square|cubic) yards|"
    r"scrap yards?|ships?|warehouse|construction yard|prison|school yard|shipyard|football|touchdown")
_YARD_VERB = (r"|yard leads (?:to|into|out|through|back|up|down)|"
              r"(?:does|will|could|would|can) (?:the|your|this|that|a) yard lead|"
              r"yard lead (?:directly|straight) (?:to|into|out|through|back|up|down)")
_rule(("yard lead", "yard leads"), "牵出线", "站场",
      r"yard leads?", _YARD_OTHER + _YARD_VERB, None)
_rule(("hump yard", "hump yards"), "驼峰调车场", "站场", r"hump yards?", _YARD_OTHER, None)
_rule("yard yards", "车场", "站场",
      r"freight trains?|goods trains?|rail(?:way|road)? yards?|shunt\w*|sidings?|classification tracks?|"
      r"marshalling|switching tracks?|(?:passenger|junction|division point|interchange|receiving|departure) yards?|"
      r"(?:arrival|departure|transfer|storage|ladder) tracks?|(?:railcars?|freight cars?)|"
      r"yards?.{0,56}(?:tracks|turnouts?|eastbound|westbound|northbound|southbound)|"
      r"(?:turnouts?|branch line|classification tracks?|railroads?).{0,44}yards?|industry support yards?",
      _YARD_OTHER,
      r"dispatch\w*|sort\w*|capacity|sidings?|hold\w*|arriv\w*|departure\w*|trains?|tracks?|wagons?|"
      r"large[rs]?|small(?:er)?|layout|operat\w*|industr\w*|branch|divisions?|build\w*|size|types?|full|"
      r"access|classif\w*|serv\w*|interchang\w*|connections?|railroads?",
      strict=True, seeds=("编组站", "调车场", "驼峰调车场", "调车线", "牵出线", "到发线", "到发场",
                          "车场线", "交换场", "机车绕行线"))
_RUN_LOOP_OTHER = _words(r"laps?|practice|exercis\w*|stadiums?|athlet\w*|jog\w*|sprint\w*|race\w*|marathon|minutes per mile")
_rule("runaround runarounds", "机车绕行线", "站场",
      r"locomotives?|freight cars?|shunt\w*|sidings?|railroads?|turnouts?|yard leads?|"
      r"trains?|tracks?|railcars?|couplers?|switching moves?",
      r"giv\w*|gave|got|get\w*|bureaucr\w*|excuses?|office|customer service|phone|delay\w*|"
      r"exercise|laps?|jogg\w*|athlet\w*|runaround car",
      r"extra|long\w*|short\w*|separate|install\w*|layout|tracks?|cars?|ends?|locomotives?|clearance",
      strict=True, related="车场")

# Related items authorize a specific local operation, never an arbitrary
# occurrence of the short form merely because a scene was selected.
_rule("capacity", "道路通行能力", "交通流与通行能力",
      r"vehicles? per (?:hour|minute)|(?:pcu|vehicles?) per lane|veh/h|vph|freeways?|motorways?|"
      r"highways?|traffic flow|traffic lanes?|roadway capacity",
      r"batter\w*|lit(?:er|re)s?|tanks?|load\w*|weight|cubic|buses|passengers?|seats?|"
      r"parking|storage|memory|data|electric\w*|production|warehouse|reservoirs?|engine|legal|mental",
      r"vehicles?|throughput|per hour|lanes?|rush hour|vph|traffic|congestion",
      scene="交通工程-通用", strict=True, seeds=("车道通行能力", "通行能力分析"))
_rule("cycle cycles", "信号周期", "信号控制与交通管理",
      r"traffic lights?|traffic signals?|green phases?|signal timing|red phases?|signal cycles?",
      r"bicycl\w*|cycling|bikes?|wash\w*|machine|laundry|spin|sleep|life cycle|economic|seasons?|"
      r"production|battery|menstrual|cycle (?:to|along|for|around|through|the)|riding|exercise",
      r"seconds?|red|green|phase\w*|length|pedestrian\w*|turning|intersection|timing",
      scene="交通工程-通用", strict=True, related="交通信号灯", seeds=("周期时长", "信号相位"))
_PORT_OTHER = (r"wine\w*|harbou?rs?|ship\w*|vessels?|boats?|sea|cargo|river|port side|airport|"
               r"games?|gaming|Nintendo|USB|charging|HDMI|audio|headphones?|power cord|"
               r"port (?:of|the|our|this|to|from)|software port")
_rule("port ports", "网络端口", "网络架构与协议",
      r"routers?|ethernet|VLANs?|firewalls?|TCP|UDP|network switches?|uplink|PoE|SFP|port forwarding",
      _PORT_OTHER,
      r"enabl\w*|disabl\w*|block\w*|forward\w*|trunk\w*|tagged|untagged|"
      r"connect\w*|negotia\w*|speeds?|Mbps|Gbps|open|closed|listen\w*|bind\w*",
      scene="ICT技术", strict=True, related="网络交换机", seeds=("交换机端口",))
_rule(("switch port", "switch ports", "ethernet switch port", "ethernet switch ports"),
      "交换机端口", "网络架构与协议", r"switch ports?", _PORT_OTHER, None, scene="ICT技术")
_rule(("access point", "access points"), "无线接入点", "移动通信与无线接入",
      r"Wi ?Fi|wireless|WLAN|SSID|802 11|MHz|GHz|wireless channels?|radio interference",
      r"roads?|entrances?|doors?|ramps?|gates?|vehicles?|buildings?|venues?|fire exits?|emergency access",
      r"roam\w*|channels?|transmit\w*|clients?|handsets?|bandwidth|signal strength",
      scene="ICT技术", strict=True, related="无线信道")
_rule("slab slabs", "楼板", "结构与抗震",
      r"suspended slabs?|floor slabs?|reinforced slabs?|post tensioned slabs?|precast floor|floor joists?",
      r"slab of|chocolate|cheese|meat|marble|countertops?|granite|stone|pavement|roads?|"
      r"foundation slabs?|ground slabs?|slab on grade|concrete roads?|bridge decks?|roofs?|track",
      r"columns?|supported|supports?|rebar|thickness|deflection|reinforc\w*|punching shear|spans?|formwork",
      scene="工民建筑工程", strict=True, seeds=("现浇楼板", "叠合板", "无梁楼盖"))
_rule("credit credits", "信用证", "付款结算与税务",
      r"documentary credits?|letter of credit|irrevocable credit|advising bank|issuing bank.*beneficiary",
      r"credit (?:limit|rating|risk|card\w*|score|line|facility|period|history|report|balance|union|terms)|"
      r"loan\w*|tax|courses?|classes?|scholarship|academic|university|degree|movies?|film|give\w*|deserve\w*|"
      r"credits? (?:the|me|him|her|us|them|you|our|your|for|to|with)",
      r"amend\w*|expir\w*|beneficiar\w*|issu\w*|confirm\w*|negotia\w*|sight|documents?|extend\w*|validity",
      scene="商务洽谈", strict=True, seeds=("即期信用证", "远期信用证", "不可撤销信用证"))
_rule("head heads", "注意力头", "神经网络与模型架构",
      r"attention heads?|multi ?head attention|transformer layers?|key value heads?|query heads?",
      r"department\w*|teams?|humans?|people|body|face\w*|child\w*|hair|injur\w*|aches?|"
      r"heads? (?:of|the|to|for|towards?|back|up|down|out)|shower|printer|company|division|leaders?|state",
      r"prun\w*|mask\w*|dimensional\w*|dimensions?|attention|projections?|concatenat\w*|key value|quantiz\w*",
      scene="AI", strict=True, seeds=("自注意力头", "多头注意力", "分组查询注意力", "多查询注意力"))
_rule("mask masks", "注意力掩码", "神经网络与模型架构",
      r"attention mask\w*|causal masks?|transformer decoder|padding tokens?",
      r"faces?|surgical|N95|respirator\w*|hospital\w*|doctors?|wear\w*|filters?|dust|"
      r"paint\w*|pixels?|segmentation|image\w*|mask (?:the|a|this|our|my|your|their|his|her|all|any)",
      r"tokens?|causal|padding|positions?|upper triangular|broadcast\w*|attention",
      scene="AI", strict=True, related="注意力头", seeds=("自注意力", "因果注意力"))
_WHEEL_OTHER = (r"steering|spinning|toys?|bicycles?|bikes?|automotive|trucks?|in motion|"
                r"wheel set (?:the|my|a|an|us|our|them|it|up|off|by|in|to)")
_rule(("wheel set", "wheel sets"), "轮对", "机务车辆",
      r"axles?|bogies|rolling stock|locomotives?|railcar\w*|wheel flanges?|railway|tread wear",
      _WHEEL_OTHER, r"reprofil\w*|inspect\w*|replac\w*|worn|bearings?|treads?", strict=True)
_rule("median medians", "中央分隔带", "公路与城市道路",
      r"divided highway|carriageways?|oncoming traffic|crash barriers?|median barriers?|traffic lanes?|guardrails?|raised median",
      r"median (?:of|value|age|income|price|speed|width|time|salary|length|height|distance|cost|rent)|"
      r"mean|average|percentile\w*|sampl\w*|data|statistic\w*|calculat\w*|distribution|scores?|numbers?|triangle|nerve",
      r"width|wide\w*|barriers?|pav\w*|landscap\w*|cross\w*|openings?|plant\w*|curb\w*|kerb\w*",
      scene="交通工程-通用", strict=True)
_rule("order orders", "订单", "询价报价与采购",
      r"customer orders?|sales orders?|order fulfil\w*|supplier|shipment|backorder\w*|order number",
      r"orders? (?:of|to|the|a|some|out|by)|in order|reverse|court|police|judge|legal|military|alphabetical|"
      r"sequence|sort\w*|chronolog\w*|names?|ranking|command\w*|out of order|restaurant|menu|pizza|executive|law",
      r"ship\w*|dispatch\w*|deliver\w*|fulfil\w*|invoice\w*|cancel\w*|quantity|amend\w*",
      scene="商务洽谈", strict=True, seeds=("采购订单", "订单确认"))
_LIGHT = r"laser\w*|light\w*|photon\w*|electron\w*|optical|radio|ray\w*|antenna\w*|flash\w*|sunlight|radiation|smil\w*"
_rule("beam beams", "结构梁", "结构与抗震",
      r"steel beams?|concrete beams?|floor joists?|girders?|reinforc\w*|structural|(?:support|span)\w*.*columns?|load bearing",
      _LIGHT, r"span\w*|deflection|bending|shear|support\w*|flexur\w*|crack\w*|load\w*",
      scene="工民建筑工程", strict=True, seeds=("主梁", "次梁", "框架梁", "连梁", "悬挑梁"))
_rule("column columns", "结构柱", "结构与抗震",
      r"steel columns?|concrete columns?|girders?|structural columns?|(?:span|support)\w*.*beams?|beam\w*.*span\w*",
      _LIGHT + r"|news\w*|editor\w*|articles?|tables?|rows?|cells?|text|print\w*|spreadsheets?|data|water|smoke|spine|column of",
      r"buckl\w*|shear|load\w*|reinforc\w*|brac\w*|cast\w*|axial|stirrups?",
      scene="工民建筑工程", strict=True, seeds=("框架柱", "构造柱"))
_rule("pile piles", "基桩", "岩土与地基基础",
      r"(?:concrete|bored|driven|foundation|friction|precast|bearing|steel pipe) piles?|pile caps?|pile heads?|pile shafts?",
      r"piles? (?:of|up|on|the|them|into)|books?|papers?|towels?|clothes|laundry|rubbish|trash|heap\w*|carpets?|fabric|batteries",
      r"driv\w*|embed\w*|penetrat\w*|bearing|capacity|toe|integrity|bedrock|stratum|layers?|strata|settlement|shaft|depth",
      scene="工民建筑工程", strict=True, seeds=("桩基础", "桩承台", "钻孔灌注桩", "预制桩", "端承桩", "摩擦桩"))


# Some short forms stand for several named concepts in the same scene.
# Keep evidence separate. A switch to a named sibling invalidates the rest,
# while an unresolved tie cannot supply a bare alias for any of them.
_SIBLINGS = {
    ("商务洽谈", "投标保证金"): ("投标保证金", "履约保函"),
    ("商务洽谈", "利润率"): ("利润率", "毛利率", "净利率"),
}
for (_scene, _base), _family in _SIBLINGS.items():
    for _name in _family:
        _SEEDS[_scene, _name] = _name
        _DISCIPLINE[_name] = _DISCIPLINE[_base]
_DISCIPLINE["轨道"] = "轨道"

def sibling(scene, base, target):
    """Allow only a registered short form in a family with a qualified reading."""
    return target in _SIBLINGS.get((scene, base), ())


# The strongest evidence comes from a matching phrase in this occurrence.
# Never use the previous translation as evidence, even if it looks plausible.
_VERB_LEFT = re.compile(r"\b(?:to|will|would|can|could|should|must|may|might|please|we|they|you|i|he|she|it|let us)\s+$", re.I)
_OBJECT = re.compile(r"\s+(?:the|our|my|their|an?|your|its|public|to|towards?|out)\b", re.I)
_NOUN = re.compile(r"\b(?:the|a|an|this|that|these|those|next|first|second|third|last|each|another|both|two|three|its|new)\s+$", re.I)
_SUBJECT = re.compile(r"\b(?:i|we|they|you|he|she|it|who)\s+$", re.I)
_VERBS = {"gauge", "gauges", "points", "block", "blocks", "switch", "switches", "grade", "grades", "route", "routes",
          "coach", "coaches", "cover", "covers", "prompt", "prompts", "signal", "signals", "stock",
          "order", "orders", "beam", "beams", "pile", "piles"}
_EXCLUSIVE = {"水准仪", "线形", "路基面", "超高", "转辙器", "坡度", "钢轨接头"}
TOPIC_SHIFT = _words(r"change (?:the )?(?:subject|topic)|unrelated|different (?:subject|topic)|switching topics|换个话题|切换话题")
_PASSENGER = _words(r"overnight|night train|berths?|cabins?|compartments?|"
                    r"sleepers? (?:for|tickets?|accommodation|reservation|available)|"
                    r"(?:book\w*|reserv\w*) (?:a |the |two )?sleepers?|bunks?|sleeping car")
_HARDWARE = _words(r"concrete|timber|wooden|prestressed|fasteners?|ballast|crack\w*|rail seats?")
_LAYOUT = {"horizontal alignment", "horizontal alignments", "vertical alignment", "vertical alignments"}
_TRACKS = {"single track": "单线", "single tracks": "单线", "double track": "双线", "double tracks": "双线"}
_RAILWAY = _words(r"railways?|railroads?|trains?|rails?|electrification|sidings?|ballast|turnouts?|formation|single track.*double track|double track.*single track")
_TRACK_RIVALS = r"song|album|race|racing|sound|bike|trail|music|audio|vocal|recording|playlist|studio|mixing|mind"
_RECORDING = _words(_TRACK_RIVALS + r"|policy")
_TRACK_MEDIA = _words(_TRACK_RIVALS)
# A bare track can be a verb, a recording or a running surface. Reject
# those before considering either current hardware or a related referent.
_TRACK_OTHER = _words(r"athlet\w*|sprinters?|fields?|stadium|run around|laps?|marathon|"
                      r"running tracks?|dance|concert|project|progress|trends?|shipments?|"
                      r"track (?:record\w*|team|and field|meet)|(?:keep\w*|lost|los\w+) track|tracks? (?:to|into) the woods")
_TRACK_ACTION = _words(r"lay\w*|laid|replac\w*|switch\w*|curve\w*|align\w*|derail\w*|main line|"
                       r"length|longer|shorter|spacing|install\w*|station|power\w*|polarity|clearance|"
                       r"rebuild\w*|extend\w*|parallel|add\w*|more track|occupied|electrif\w*|sidings?")
_TRACK_RAIL = _words(r"railway\w*|railroads?|rails?|turnouts?|shunting|signal box|freight trains?|"
                     r"ballast|locomotives?|sleeper\w*|catenary|trainsets?|flangeways?|bogies|wheelsets?|rolling stock")
_FACE = _words(r"rail(?:way)?s?|tracks?|railheads?|flanges?|turnouts?")
_METER = _words(r"fuel|pressure|oil|instrument|dial|pump|temperature|sensor")
_CHANNEL_OBJECT = re.compile(
    r"\s+(?:all|both|the|our|this|their|my|your|an?|some|any|data|packets?|signals?|funds?)\b", re.I)
_GAUGE_OBJECT = re.compile(r"\s+(?:how|whether|if|what|why|when|their|his|her|its|my|your|customer|market|performance)\b", re.I)
_CLAUSE = re.compile(r"[,，]|\b(?:and|but|whereas|while|versus)\b", re.I)
_WORD = re.compile("[a-z]+", re.I)


# A literal mention and a rival meaning veto even a complete dictionary
# phrase. Keep the veto local so other technical terms remain available.
_MENTION = re.compile(r"\b(?:letters?|initials|spell(?:ing)?(?: out)?|characters?)\s*[:\-]?\s*$", re.I)
_RIVAL = {
    ("铁道工程", "run around track"): _RUN_LOOP_OTHER,
    ("铁道工程", "run around loop"): _RUN_LOOP_OTHER,
    ("铁道工程", "switching track"): _RECORDING,
    ("ICT技术", "network switch port"): _words(_PORT_OTHER),
    ("铁道工程", "turnout"): _words(r"crowds?|attendance|charit\w*|rally|concert|fundrais\w*|audience|fans?|festival|vote\w*"),
    ("铁道工程", "icf coach"): _words(_COACH_OTHER),
    ("铁道工程", "lhb coach"): _words(_COACH_OTHER),
    ("铁道工程", "yard lead"): _words(_YARD_OTHER + _YARD_VERB),
    ("ICT技术", "switch port"): _words(_PORT_OTHER),
    ("铁道工程", "wheel set"): _words(_WHEEL_OTHER),
    ("AI", "cnn"): _words(r"news|headlines?|anchor|broadcast\w*|reports?|reporter|watched|journalist|TV|television"),
    ("AI", "fine tuning"): _words(r"pianos?|violins?|guitars?|orchestra|instruments?|concert|strings?"),
    ("工民建筑工程", "stirrup"): _words(r"horses?|boots?|feet|foot|riders?|saddle|ponies|stable|equestrian"),
    ("交通工程-通用", "weaving area"): _words(r"wool|textile\w*|looms?|fabric\w*|yarn\w*|linen|threads?"),
    ("铁道工程", "ballast"): _words(r"ships?|hulls?|boats?|sailboats?|tanker|vessels?|submarines?|sailing|maritime|fluorescent|lamps?"),
    ("铁道工程", "track circuit"): _words(r"athlet\w*|jog\w*|sprinters?|runners?|marathon|laps?|racers?|stadium"),
}
_RIVAL.update({(scene, word + ("es" if word.endswith("coach") else "s")): rx for (scene, word), rx in _RIVAL.items()
               if word not in ("cnn", "fine tuning", "ballast")})


def _veto(scene, text, start, end, word):
    rival = _RIVAL.get((scene, word))
    if rival:
        left, right = _around(text, start, end)
        if rival.search(left + " " + right):
            return True
    return (2 <= len(word) <= 8 and text[start:end].isupper() and word.isalpha()
            and bool(_MENTION.search(text[max(0, start - 38):start])))


def conflicts_with_extension(scene, previous, current):
    """Invalidate the preview exactly when an explicit conflict arrives."""
    if not previous or len(current) <= len(previous):
        return False
    for (domain, phrase), conflict in _RIVAL.items():
        if domain == scene and phrase in previous.lower() and conflict.search(current) and not conflict.search(previous):
            return True
    for match in _WORD.finditer(previous):
        rule = _RULES.get((scene, match[0].lower()))
        if rule and rule.conflict.search(current) and not rule.conflict.search(previous):
            return True
    return False


def resolve(scene, text, start, end, recent):
    """A veto is final. None leaves the existing glossary and local rules in charge."""
    word = text[start:end].lower()
    if _veto(scene, text, start, end, word):
        return ""
    # Check competing meanings on the compound itself. Longest-match
    # priority alone cannot distinguish typography from track geometry.
    if scene == "铁道工程" and word in _LAYOUT:
        left, right = _around(text, start, end)
        if _RULES[scene, "alignment"].conflict.search(left + word + right):
            return ""
    if scene == "铁道工程" and word in ("sleeper", "sleepers"):
        left, right = _around(text, start, end)
        span = left + word + right
        if _PASSENGER.search(span) and not _HARDWARE.search(span):
            return ""
    if scene == "铁道工程" and word in ("track", "tracks"):
        left, right = _around(text, start, end)
        span = left + word + right
        if (_TRACK_MEDIA.search(span) or _TRACK_OTHER.search(span) or _VERB_LEFT.search(left)
                or (not _NOUN.search(left) and _OBJECT.match(right))):
            return ""
        if _TRACK_RAIL.search(span):
            return "轨道"
        linked = max(recent.get(k, 0) for k in ("@道岔", "@车场", "@轨距", "@钢轨接头", "@辙叉"))
        if "!轨道" not in recent and linked >= 3 and _TRACK_ACTION.search(span):
            return "轨道"
    if scene == "铁道工程" and word in _TRACKS:
        left, right = _around(text, start, end)
        span = left + word + right
        if _RECORDING.search(span):
            return ""
        if _RAILWAY.search(span) or max(recent.get(t, 0) for t in ("轨道", "铁路综合", "线路", "@轨距")) >= 2:
            return _TRACKS[word]
    if scene == "铁道工程" and word in ("gauge face", "gauge faces"):
        left, right = _around(text, start, end)
        span = _CLAUSE.split(left)[-1] + word + _CLAUSE.split(right, maxsplit=1)[0]
        return "钢轨工作边" if _FACE.search(span) and not _METER.search(span) else ""
    rule = _RULES.get((scene, word))
    if not rule:
        return None
    left, right = _around(text, start, end)
    local = left + word + right
    # A qualifying phrase on the other side of a conjunction belongs to
    # that occurrence. Do not let it veto or license this one.
    if local.lower().count(word) > 1:
        left = _CLAUSE.split(left)[-1]
        right = _CLAUSE.split(right, maxsplit=1)[0]
        local = left + word + right
    if rule.conflict.search(local):
        if rule.target == "车钩":
            return None  # the existing optical/electrical coupler rule
        if rule.target == "路基面" and re.search(r"\b(?:geology|geological|strata|rock)\b", local, re.I):
            return "组(地层单位)"
        return ""
    noun = bool(_NOUN.search(left))
    if word in _VERBS and (_VERB_LEFT.search(left) or (not noun and _OBJECT.match(right))):
        return ""
    if word in ("channel", "channels") and (_VERB_LEFT.search(left) or (not noun and _CHANNEL_OBJECT.match(right))):
        return ""
    if word in ("gauge", "gauges") and _GAUGE_OBJECT.match(right):
        return ""
    if word == "cant" and _SUBJECT.search(left):
        return ""
    direct = bool(rule.anchor.search(local))
    if rule.usage is None:
        return rule.target if direct else ""
    usage = bool(rule.usage.search(local))
    memory = recent.get("@" + rule.target, 0)
    topic = 0 if "!" + rule.target in recent else recent.get(rule.topic, 0)
    if rule.target == "辙叉":
        if "!辙叉" not in recent and usage and max(
                memory, recent.get("@道岔", 0), recent.get("@转辙器", 0)) >= 3:
            return rule.target
        # Weak traces cannot authorize electrical terminology after a gap.
        memory = 0
    if rule.target == "道岔" and noun and "!道岔" not in recent:
        turnout = max(memory, recent.get("@转辙器", 0))
        if turnout >= 3 and re.search(r"\b(?:check|inspect|test|repair)\w*\b", local, re.I):
            return rule.target
    if rule.strict:
        if not direct and not usage:
            return ""
        if not direct and (family := _SIBLINGS.get((scene, rule.target))):
            choices = [name for name in family if recent.get("@" + name, 0) >= 3]
            return choices[0] if len(choices) == 1 else ""
        if rule.related and "!" + rule.target not in recent:
            memory = max(memory, recent.get("@" + rule.related, 0))
        # Only a qualified referent and a compatible current action can
        # unlock a short form. Topic votes alone are insufficient.
        return rule.target if direct or (usage and memory >= 3) else ""
    if rule.target == "闭塞分区" and not noun and not re.search(r"\b(?:fixed|moving|automatic|signal|occupied|vacant)\s+$", left, re.I):
        return ""
    if rule.target == "轨距":
        # Distance, dimensions and standards, not an unconditional default for gauges.
        if direct or (memory and usage) or (memory >= 3 and noun):
            return rule.target
        railway = "!轨距" not in recent and recent.get("铁路综合", 0) >= 2
        if (topic >= 2 and (usage or (noun and topic >= 3))) or (usage and railway):
            return rule.target
        return ""
    if direct and (usage or rule.target not in {"闭塞分区", "钢轨接头", "辙叉", "转辙器", "水准仪"}):
        return rule.target
    # Specific meaning outlasts a general discipline. Retain a weak older
    # mention only alongside a compatible action or dimension.
    # A determiner identifies a noun, never the noun's meaning. A short
    # reference needs an independent compatible use in the current clause.
    if usage and (memory or topic >= 2):
        return rule.target
    if rule.target in _EXCLUSIVE:
        if rule.target == "钢轨接头" and re.search(r"\b(?:rock|soil|geology)\b", local, re.I):
            return "节理"
        return ""
    return None


def anchors(text, matches, scene):
    """Learn only meanings independently identified in the confirmed raw row."""
    found = set()
    for entry in matches:
        name = _SEEDS.get((scene, entry["src"]))
        if not name or entry.get("hypothesis"):
            continue
        if entry["src"] in text and len(text.strip()) > len(entry["src"]):
            # Bilingual speakers often give the Chinese name before using
            # the English short form. Only accept the literal source spelling.
            found.add(name)
            continue
        if not _WORD.search(text):
            continue
        key = entry.get("matched", entry["dst"]).lower()
        rule = _RULES.get((scene, key))
        if rule and (rule.conflict.search(text) or not rule.anchor.search(text)):
            continue
        found.add(name)
    return tuple(sorted(found))


# Two independent cues can identify what was being counted, constructed or
# operated even when the prior caption never named the object. Keep these
# weaker than explicit names. They are not prompts or broad topic votes.
def _event(target, subject, action, exclude):
    return target, _words(subject), _words(action), _words(exclude)


_EVENTS = {
    "交通工程-通用": (
        _event("中央分隔带", r"highways?|motorways?|freeways?|carriageways?|expressways?",
               r"lanes?|divided|opposing|directions?|oncoming traffic|barriers?", r"medians?|averages?|data|statistic\w*"),
        _event("交通流量",
               r"vehicles?|cars?|trucks?|lanes?|roadside|traffic|roundabouts?|stop lines?|intersections?|approaches?",
               r"count(?:s|ed|ers?|ing)?|survey\w*|record\w*|loop detectors?|inductive loops?|roadside cameras?|vehicle flows?|logg\w*",
               r"volumes?|audio|music|sales|storage|sound|water|tonnes?|parking|inventor\w*"),
    ),
    "ICT技术": (
        _event("无线信道",
               r"wireless|Wi[ -]?Fi|radios?|WLAN|routers?|access points?|base stations?|cellular|RF|spectrum|satellite uplinks?",
               r"interfer\w*|frequenc\w*|transmi\w*|bands?|bandwidth|GHz|MHz|gigahertz|megahertz|antennas?|handsets?|"
               r"roam\w*|hear each other|coverage|repeater\w*",
               r"channels?|audio|speakers?|music|broadcast\w*|TV|television|podcasts?|news|optical|wavelength\w*"),
    ),
    "工民建筑工程": (
        _event("基桩", r"foundations?|footings?|piling",
               r"bedrock|concrete|drill\w*|bore\w*|soil\w*|bearing|groundwater|strata",
               r"piles? of|charit\w*|grants?|trustees?|makeup"),
        _event("结构梁", r"structural steel|steel frames?|concrete frames?|floor joists?",
               r"design\w*|construction|erect\w*|reinforc\w*|load\w*|fabricat\w*", r"beams?|lasers?|light"),
        _event("钢筋保护层", r"reinforcing (?:bars?|steel)|rebars?|reinforcement",
               r"concrete|spacers?|corrosion|pour\w*|formwork", r"covers?|insurance"),
        _event("过梁", r"masonry|brick\w*|stonework|precast|steel angles?",
               r"window\w*|door\w*|openings?|jambs?|arch(?:es)?", r"food|soup|seeds?|beans?|lentils?"),
        _event("楼板", r"post[ -]tension\w*|concrete|reinforc\w*|suspended",
               r"tendons?|floors?|deck\w*|slabs?", r"laborator\w*|calibrat\w*|test rigs?"),
        _event("模板", r"concrete|formwork|shuttering",
               r"pour\w*|cast\w*|bracing|panels?|walls?|columns?|stripping|soffits?",
               r"forms?|documents?|manuals?|software|words?"),
    ),
    "商务洽谈": (
        _event("订单", r"buyers?|customers?|clients?|suppliers?|vendors?",
               r"purchas\w*|ship\w*|delivery|procurement|quantity|invoice\w*", r"orders?|menus?|restaurant|food"),
        _event("投标保证金", r"bids?|bidders?|tenders?|tenderers?",
               r"guarantees?|security|securities|surety|deposits?", r"bonds?|performance|treasury|shares?|loans?"),
    ),
    "AI": (
        _event("神经网络权重", r"neural networks?|transformers?|LLMs?|language models?",
               r"train\w*|gradients?|fine[ -]?tun\w*|quantiz\w*|backpropagation|checkpoints?",
               r"weights?|lifting|exercise|fitness"),
    ),
    "铁道工程": (
        _event("客车", r"(?:express|intercity|passenger|commuter|overnight|regional) trains?",
               r"full|crowd\w*|book\w*|seats?|reserv\w*|occupancy|boarding|capacity|tickets?",
               r"coaches|sports?|team|buses|practice|training"),
        _event("货车", r"(?:freight|cargo|goods|coal|container) trains?",
               r"terminals?|coal|arriv\w*|depart\w*|sidings?|load\w*|unload\w*|cargo|depot|marshalling",
               r"wagons?|farm|horses?|toys?"),
        _event("机车车辆", r"locomotives?|trainsets?|railcars?|passenger carriages?|freight wagons?",
               r"overhaul\w*|depot\w*|refurbish\w*|shunt\w*|maintenance|coupl\w*",
               r"stocks?|shares?|markets?|retail|inventor\w*"),
    ),
}


_EVENT_MENTION = _words(r"spell(?:ed|ing)?|translate|quoted?|pronounc\w*|typos?|grammar|example sentence")


def events(scene, text):
    """Use confirmed source only. Never combine clues across a sentence break."""
    if not _WORD.search(text) or _EVENT_MENTION.search(text):
        return ()
    found = []
    for target, subject, action, exclude in _EVENTS.get(scene, ()):
        for m in subject.finditer(text):
            left, right = _around(text, m.start(), m.end())
            left = _CLAUSE.split(left)[-1]
            right = _CLAUSE.split(right, maxsplit=1)[0]
            if (action.search(left) or action.search(right)) and not exclude.search(left + m[0] + right):
                found.append(target)
                break
    return tuple(found)


def barriers(scene, text, names=()):
    """A contrary use cancels inheritance for this term, not every term on the channel."""
    words = set(_WORD.findall(text.lower()))
    stops = {item.target for word in words
             if (item := _RULES.get((scene, word))) and item.conflict.search(text)}
    if scene == "铁道工程" and words.intersection(("track", "tracks")):
        if _TRACK_OTHER.search(text) or _TRACK_MEDIA.search(text):
            stops.add("轨道")
    for (domain, base), family in _SIBLINGS.items():
        if domain == scene and (base in stops or any(name in names for name in family)):
            stops.update(name for name in family if name not in names)
    return stops


def prior(history, events=()):
    """Newest first. Bound retained facts by both audio time and row count."""
    values = {}
    blocked = set()
    newer_topics = set()
    support = set()
    for age, (topics, names, stops, elapsed) in enumerate(history):
        blocked.update(stops)
        for name in stops:
            # A conflicting use blocks older anchors. A more recent, independently
            # established discipline may still support a new usage in this row.
            if age < 3 and "@" + name not in values and _DISCIPLINE[name] not in newer_topics:
                values["!" + name] = 1
        if age < 2 and elapsed <= 30:
            newer_topics.update(topics)
        weight = 4 if age < 2 and elapsed <= 20 else 3 if age < 4 and elapsed <= 35 else 1
        for name in names:
            if name not in blocked:
                key = "@" + name
                values.setdefault(key, weight)
                # Two explicit, independently resolved source rows can bridge
                # a few more short fragments. Never extend the 35 second TTL.
                if age < 6 and elapsed <= 35:
                    if name in support:
                        values[key] = max(3, values[key])
                    support.add(name)
    # Inferred events may license the very next confirmed-track turn only.
    # Keep a newer explicit conflict authoritative, but let a new event
    # re-establish a meaning after an older topic has ended.
    if events and history and history[0][3] <= 20:
        for name in events:
            if name not in history[0][2]:
                values.pop("!" + name, None)
                key = "@" + name
                values[key] = max(3, values.get(key, 0))
    return tuple(sorted(values.items()))
