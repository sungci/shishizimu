"""Bounded English sound matches for a single completed translation clause.

Only registered names with independent evidence participate. The rules describe
technical uses, not misspelled aliases. Never train the next line on a repair.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
import re

from .term_diagnostics import note
from .english_phonetic import _BOUNDARY, _FIXED, _STOP, _WORD, _one_edit, _sound, _verb_use
from .term_senses import TOPIC_SHIFT


def _words(pattern):
    return re.compile(r"\b(?:" + pattern + r")\b", re.I)


@dataclass(frozen=True)
class _Use:
    targets: str
    groups: tuple
    exclude: re.Pattern


def _use(targets, objects, actions, qualities, exclusions):
    return _Use(targets, tuple(_words(s) for s in (objects, actions, qualities)), _words(exclusions))


# Evidence groups count distinct roles. Two synonyms for an object are one vote.
_USES = {
    "工民建筑工程": (
        _use("lintel",
             r"door\w*|windows?|openings?|jambs?|arches|archway\w*|fireplaces?|masonry|brick\w*|facades?",
             r"install\w*|replac\w*|bear\w*|span\w*|support\w*|crack\w*|sag\w*|inspect\w*|prop\w*|repair\w*|load\w*",
             r"steel|timber|wooden|mason\w*|bricks?|precast|stone|reinforced|concrete|millimet\w*",
             r"food|soup|stew|beans?|salad|kitchen|dish\w*|meal\w*|flour|seeds?|pulses?|sacks?|plants?|"
             r"curry|harvest\w*|cook\w*|lunch|diet\w*|rice|grains?|recipes?|eat\w*|ate|dinner|crop\w*|"
             r"vegetarian|protein|sorter\w*|bins?|pack\w*|bags?|menu|pattern|motif|logo|paint\w*|green|farm\w*"),
        _use("formwork|scaffolding",
             r"concrete|cement|columns?|walls?|beams?|slabs?|piers?|foundations?|soffit\w*|tie rods?|panels?",
             r"pour\w*|cast\w*|strip\w*|erect\w*|hardening|brace\w*|bracing|cure\w*|curing|dismantl\w*|"
             r"shoring|reinforc\w*|release oil|align\w*|tighten\w*|install\w*|square metres?",
             r"carpenters?|cranes?|ties|shutter\w*|scaffolds?|reinforcement|pressure|moulds?|supports?|strength",
             r"permit|consent|documents?|grammar|terms?|exercise|nouns?|verb\w*|submit\w*|registration|"
             r"application|survey form|incident|warranty|tender|portal|word for word|text|online|offline|"
             r"microsoft|language|file\w*|word limit|form work (?:well|for|on|with|better|again|as)|"
             r"(?:will|does|did|would|can|could|might) (?:\w+ ){0,4}form work"),
        _use("floor slab",
             r"columns?|walls?|beams?|supports?|joists?|tendons?|joints?|flooring|girders?|racks?|openings?|"
             r"mesh|ducts?|foundations?|levels?|ceilings?|vapou?r barriers?|steel deck|storeys?",
             r"crack\w*|loads?|span\w*|deflect\w*|pour\w*|cast\w*|spall\w*|grind\w*|penetrat\w*|drill\w*|"
             r"joint\w*|transmit\w*|sag\w*|rest\w*|reinforc\w*|thick\w*|fire rating|openings?|suspend\w*",
             r"concrete|construction|precast|cement|reinforcement|prestressed|rebar|post[- ]tension\w*|"
             r"millimet\w*|mm|heavy|polished|flooring|residential|separating|ground",
             r"laborator\w*|technician\w*|university|research\w*|experiment\w*|samples?|students?|test\w*|"
             r"equipment|measur\w*|actuator\w*|calibrat\w*|instrument\w*|reports?|sensors?|data|facility|"
             r"engineers? (?:in|at|from)|biomech\w*|load cells?|department|booking|booked|rig|"
             r"(?:from|to|inside|at) (?:the |our )?force lab|lab (?:needs|team|staff|opens|sent|building|closed)|"
             r"lab (?:on|in|next to|belongs|has|runs)|lab is (?:next to|near|in|on|located|open|closed)"),
    ),
    "铁道工程": (
        _use("rolling stock",
             r"railways?|railroads?|rail vehicles?|locomotives?|freight trains?|passenger trains?|"
             r"bogies|coaches|track structure|trainsets?|rail depots?",
             r"maintenance|maintain\w*|overhaul\w*|refurbish\w*|depot|procure\w*|repair\w*|fleet|"
             r"suspension|renew\w*|haul\w*|utili[sz]\w*|operating costs?",
             r"axles?|brakes?|wheelsets?|electrification|gauges?|traction",
             r"shoes?|footwear|puppets?|dolls?|laundry|wool\w*|feet|foot|clothes|wear\w*|drawers?|"
             r"pair of|costumes?|bags?|lost|toys?|knit\w*|kids?|children|stockings?|"
             r"shares?|stocks?|portfolio|investment\w*|prices?|markets?|retail|sales?|grocer\w*|inventory|"
             r"rolling (?:stop|rock|stack|stick|stone|store)|stalks? of|plants?|corn|wheat|garden|farms?"),
        _use("sleeper|ballast|turnout|bogie|contact wire",
             r"rails?|railway\w*|trains?|tracks?|fasteners?|turnouts?|wheelsets?|catenary|bogies?",
             r"maint\w*|replac\w*|inspect\w*|tamp\w*|crack\w*|repair\w*|install\w*|align\w*|weld\w*|renew\w*",
             r"concrete|precast|timber|axles?|gauge|electrification|pantographs?|overhead|fishplates?",
             r"shoes?|feet|clothes|clothing|bedrooms?|passengers?|walking|socks?|sandals?|lost|wear\w*|"
             r"golf|election|voters?|ships?|boats?|hull|beds?|night|sleep\w*|hotels?"),
    ),
    "交通工程-通用": (
        _use("sidewalk|intersection|traffic signal|signal phase|parking lot|pedestrian crossing",
             r"vehicles?|cars?|roads?|streets?|lanes?|highways?|traffic|junctions?|crosswalks?|intersections?",
             r"build\w*|built|cross\w*|park\w*|install\w*|widen\w*|pav\w*|timing|redesign\w*|improv\w*|repair\w*",
             r"pedestrians?|cyclists?|kerb\w*|curbs?|ramps?|pavement|red light|signal timing|commuters?|clearance intervals?",
             r"music|radio|television|mobile|phones?|games?|literature|shops?|bedrooms?|retail|"
             r"(?:other|left|right|one|which) side walk|side walk (?:to|away|from|along)"),
    ),
    "ICT技术": (
        _use("router|ethernet|network protocol|network switch|data center|base station|uplink",
             r"networks?|ethernet|servers?|routers?|modems?|gateways?|packets?|firewalls?|ip|tcp|dns|wireless",
             r"connect\w*|forward\w*|rout\w*|configur\w*|transmi\w*|reboot\w*|ping\w*|deploy\w*|broadcast\w*",
             r"cable\w*|bandwidth|latency|switch\w*|subnet\w*|interfaces?|wi[- ]?fi|fib(?:er|re)|ports?|coverage|cover(?:s|ing)?",
             r"drains?|tool\w*|plumb\w*|sewer\w*|fans?|team|plants?|gardens?|woodwork\w*|"
             r"wrench\w*|doctor|sports?|audio|financial|office switch|health"),
    ),
    "商务洽谈": (
        _use("bidder|quotation|bid security|warranty period|purchase order|profit margin",
             r"tenders?|bidding|bids?|suppliers?|procurement|warrant\w*|contracts?|prices?|buyers?|sales",
             r"submi\w*|award\w*|sign\w*|win\w*|winning|negotiat\w*|qualif\w*|expir\w*|purchas\w*",
             r"documents?|proposals?|deposits?|liabilit\w*|deliver\w*|payments?|bonds?|percent\w*",
             r"taste\w*|sweet|coffee|beer|chocolate|bitter (?:about|at|over|towards?|after|dispute|fight|"
             r"rival\w*|complaint\w*|experience|loss|argument)|(?:very|remained|was|felt|is|seemed) bitter|"
             r"poems?|literat\w*|novels?|speech|books?|pages?|printing"),
    ),
    "AI": (
        _use("decision tree|neural network|model training|attention mechanism|training set|training data|loss function|learning rate",
             r"models?|datasets?|data sets?|neural|classifiers?|tokens?|features?|labels?|networks?|samples?",
             r"train\w*|predict\w*|classif\w*|evaluat\w*|fit\w*|prun\w*|optimi[sz]\w*|fine[- ]tun\w*",
             r"epochs?|layers?|accuracy|inference|overfit\w*|hyperparameters?|gradient\w*|regression|nodes?",
             r"late (?:at|in|for|last)|meetings?|board|management|weeks?|days?|times|years?|months?|options?|hours?|minutes?|"
             r"decisions? (?:one|two|three|four) (?:of|out|on)|courses?|jobs?|clothes|fashion|vacations?"),
    ),
}

_BREAK = re.compile(r"[.!?;:。！？；]|\b(?:but|whereas|however)\b", re.I)


def _consonants(phrase):
    return "".join(_sound(word).replace(".", "") for word in phrase.split())


def _variants(value):
    yield value
    for i in range(len(value)):
        yield value[:i] + value[i+1:]


def _near(raw, key):
    # Exact concatenation handles a split or fused word. Other boundary shifts
    # must preserve a long edge and differ by at most one consonant.
    a, b = raw.replace(" ", ""), key.replace(" ", "")
    if a == b:
        return True
    if a[:1] != b[:1] or abs(len(a) - len(b)) > 1:
        return False
    if " " not in raw and " " not in key:
        return (len(a) == len(b) and a[-1] == b[-1] and _sound(a) == _sound(b)
                and sum(x != y for x, y in zip(a, b)) <= 2)
    if a[:4] == b[:4] and _one_edit(a, b):
        return True
    return (a[-2:] == b[-2:] and len(a) >= 8 and len(raw.split()) == len(key.split())
            and _one_edit(_consonants(raw), _consonants(key)))


# Glossary-derived compounds use two distinct roles outside the candidate.
# A subject and operation may be separated by the noisy phrase itself.
_GAPS = {
    "铁道工程": _use("",
        r"railways?|railroads?|trains?|locomotives?|track circuits?|ballast|catenary|turnouts?|rail depots?|"
        r"dispatchers?|overhead contact lines?|track layout|signall?ing|rail yards?|rolling stock|rail tracks?",
        r"install\w*|inspect\w*|maintain\w*|overhaul\w*|shunt\w*|renew\w*|replac\w*|weld\w*|align\w*|repair\w*|"
        r"depart\w*|arriv\w*|coupl\w*|braking|draws? power|suppl(?:y|ies|ied)|electrifi\w*|energi[zs]\w*",
        r"axles?|sleepers?|bogies|railheads?|pantographs?|sidings?|branch lines?|passenger service|timetables?|interlocking",
        r"toys?|children|sports?|clothes|plants?|album|music|recording|retail|shares?|market|recipes?"),
    "交通工程-通用": _use("",
        r"highways?|intersections?|roundabouts?|motorways?|lanes?|expressways?|roads?|crosswalks?",
        r"measur\w*|survey\w*|count\w*|pav\w*|widen\w*|monitor\w*|resurfac\w*|install\w*",
        r"pedestrians?|vehicles?|cars?|trucks?|buses|commuters?|congestion|peak hours?|traffic signals?|routes?|lane widths?",
        r"books?|music|photographs?|clothing|movie\w*|games?|shopping|restaurants?|toys?"),
    "ICT技术": _use("",
        r"routers?|firewalls?|gateways?|ethernet|wireless|packets?|servers?|subnets?|switch ports?|VLANs?|"
        r"brokers?|optical transceivers?|modems?|optical fibres?|optical fibers?|access points?|patch panels?",
        r"configur\w*|deploy\w*|connect\w*|transmi\w*|rout(?:e|ed|ing)|reboot\w*|forward\w*|ping\w*",
        r"bandwidth|latency|uplinks?|TCP|UDP|IPv[46]|LAN|Wi[ -]?Fi|GHz|MHz|memory|subscribers?|antennas?|interfaces?",
        r"pockets?|bags?|trousers|clothing|furniture|plants?|trees?|gardens?|music|television|games?"),
    "工民建筑工程": _use("",
        r"concrete|rebars?|foundations?|formwork|footings?|steel|columns?|slabs?|girders?|joists?|architects?|roofs?",
        r"inspect\w*|install\w*|assembl\w*|erect\w*|reinforc\w*|cast\w*|pour\w*|excavat\w*|measur\w*",
        r"buckl\w*|crack\w*|shear|beam\w*|load bearing|axial|prestressed|seismic|deflection|screed\w*|site coverage|ceilings?",
        r"furniture|trustees?|schools?|funds?|loans?|papers?|fabrics?|curtains?|laborator\w*"),
    "商务洽谈": _use("",
        r"suppliers?|buyers?|bidders?|vendors?|sellers?|contracts?|tenders?|procurement|invoices?|"
        r"companies|defendants?|commercial offers?|agreements?|litigation",
        r"negotia\w*|sign\w*|submi\w*|deliver\w*|expir\w*|purchas\w*|amend\w*|award\w*|"
        r"terminat\w*|acquir\w*|draft\w*|revis\w*|revok\w*|approv\w*",
        r"warrant\w*|liabilit\w*|discount\w*|payments?|tax\w*|pricing|deposits?|freight|dispute resolution|arbitration",
        r"foods?|recipes?|restaurant\w*|family|shipping address|phone numbers?|contact (?:details|person|lens|terms)"),
    "AI": _use("",
        r"neural networks?|language models?|models?|datasets?|GPU|classifiers?|deep learning|transformers?|LLMs?|feature vectors?",
        r"train\w*|predict\w*|fine[ -]?tun\w*|prun\w*|optimi[sz]\w*|quantiz\w*|decod\w*|"
        r"extract\w*|freez\w*|froze\w*|initiali[sz]\w*|retriev\w*|index\w*|generat\w*",
        r"tokens?|prompt\w*|inference|accuracy|regression|gradients?|epochs?|embeddings?|overfitting",
        r"famil\w*|husband|death|stories|story|courses?|schools?|students?|clothes|sports?|security tokens?"),
}

# These are split initialisms, not an expansion or a letter substitution.
# All letters must already be uppercase, in order and supported by the scene.
_INITIALS = {
    "铁道工程": (
        ("CWR LWR", r"rails?|railways?|weld\w*|ballast|sleepers?|track buckling"),
        ("CTCS ATC", r"train protection|trains?|signall?ing|interlocking|braking"),
        ("LHB ICF", r"trains?|bogies|trainsets?|railways?|carriages?|axles?|brakes?|suspension|wheelsets?"),
    ),
    "交通工程-通用": (
        ("BRT", r"bus(?:es)?|transit|passengers?|busways?"),
        ("PCU VMS", r"vehicles?|traffic|highways?|motorways?|lanes?"),
    ),
    "ICT技术": (
        ("VPN VLAN BGP", r"tunnels?|firewalls?|networks?|routers?|subnets?|packets?|switch\w*"),
        ("DNS HTTP", r"servers?|domain\w*|requests?|addresses?|network\w*"),
    ),
    "工民建筑工程": (
        ("HVAC", r"air conditioning|ventilation|ducts?|heating|chillers?"),
        ("BIM", r"models?|buildings?|clash detection|construction"),
    ),
    "商务洽谈": (
        ("RFP RFQ", r"bids?|bidders?|suppliers?|procurement|tenders?|proposals?|quotations?"),
        ("FOB CIF", r"shipping|freight|ports?|insurance|shipments?|vessels?"),
    ),
    "AI": (
        ("LLM NLP CNN RNN", r"tokens?|prompts?|inference|neural|networks?|train\w*|classif\w*|layers?"),
        ("GPU CPU", r"inference|memory|VRAM|training|batch size|compute"),
    ),
}
_ACRONYM_CUES = {scene: {code: _words(rx) for codes, rx in items for code in codes.split()}
                 for scene, items in _INITIALS.items()}
_SPLIT = re.compile(r"(?<![\w/])(?=([A-Z]{1,3} [A-Z]{1,3})(?![\w/]))")
_MENTION = _words(r"letters?|initials?|quotes?|labels?|labelled|labeled|characters?|team|sports?|"
                  r"swimming|players?|football|basketball|fitness|trainers?|students?|"
                  r"certifications?|credentials?|broadcast\w*|news|headlines?|journalists?|channels? on TV")
_PAIR = re.compile(r"[a-z]{4,18} [a-z]{4,18}")


# Do not turn common prepositions into technical nouns (e.g. with -> width).
_FUNCTION = frozenset(
    "about above after almost along among around before behind below beside between both could "
    "during each else every except from have having here into just like many more most near onto "
    "only other over place plus same some such than that their them then there these they this "
    "those through under upon very want were what when where which while will with within would your".split()
)
# A one-way sound confusion still needs an intact partner, an exact glossary
# entry and local semantic support. These are not global substitutions.
_HOMOPHONE = {
    "bass": "base", "brake": "break", "break": "brake", "cash": "cache",
    "sell": "cell", "chord": "cord", "coarse": "course", "cue": "queue",
    "dew": "due", "duel": "dual", "fair": "fare", "faze": "phase",
    "flew": "flue", "lair": "layer",
    "pear": "pair", "peek": "peak", "plain": "plane", "plane": "plain",
    "principal": "principle", "principle": "principal",
    "prophet": "profit", "rode": "road", "role": "roll", "sails": "sales",
    "sealing": "ceiling", "sighs": "size", "site": "sight", "sight": "site",
    "stationery": "stationary", "steal": "steel",
    "sweet": "suite", "tale": "tail", "tied": "tide",
    "wait": "weight", "waits": "weights", "weigh": "way", "weak": "week",
    "whole": "hole", "write": "right",
}
_LITERAL = _words(r"sing\w*|songs?|audible|recordings?|radio shows?|music|musical|instruments?|"
                 r"pronounc\w*|posters?|letters?|paintings?|jokes?|rhym\w*|word for word|poems?")


def _segments(parts):
    """Only shift one space or replace one sound, never both."""
    if len(parts) == 1:
        token = parts[0]
        if len(token) >= 10:
            for i in range(4, len(token)-3):
                yield token[:i] + " " + token[i:]
        return
    for i, part in enumerate(parts):
        replacement = _HOMOPHONE.get(part)
        if replacement and any(j != i and len(w) >= 4 for j, w in enumerate(parts)):
            yield " ".join((*parts[:i], replacement, *parts[i+1:]))
        if i and len(parts) > 2 and min(len(part), len(parts[i-1])) >= 3:
            yield " ".join((*parts[:i-1], parts[i-1] + part, *parts[i+1:]))


def _dropped_consonant(heard, key, forms):
    left, right = key.split()
    if heard.startswith(left):
        part, full = heard[len(left):], right
    elif heard.endswith(right):
        part, full = heard[:-len(right)], left
    else:
        return False
    # A real glossary word, a grammatical ending or an initial cannot be
    # overridden by an edit-distance match.
    if (len(part) < 4 or part in forms or part in _FIXED or part in _FUNCTION
            or part[0] != full[0]):
        return False
    for i, ch in enumerate(part):
        if ch != full[i]:
            return full[i] not in "aeiouy" and part[i:] == full[i+1:]
    return False


def _around(text, start, end):
    return (_BREAK.split(text[max(0, start-96):start])[-1],
            _BREAK.split(text[end:end+96], maxsplit=1)[0])


class FinalEvidence:
    """Scene-local, collision-aware keys. Lookup never scans the whole glossary."""

    def __init__(self, scene, forms, entries):
        self.buckets = {}
        self.rules = {}
        self.forms = forms
        for rule in _USES.get(scene, ()):
            for name in rule.targets.split("|"):
                ids = {i for kind, i, label in forms.get(name, ()) if kind >= 2 and not label.isupper()}
                if len(ids) != 1:
                    continue
                self.rules[name] = rule, entries[next(iter(ids))]["src"]
                for variant in _variants(_consonants(name)):
                    self.buckets.setdefault((name[0], variant), set()).add(name)
        self.sound_initials = {name[0] for name in self.rules}
        self.gaps = {}
        self.acronyms = _ACRONYM_CUES.get(scene, {})
        self.names = tuple(entry["src"] for entry in entries)
        # Compact index shared by both shifted boundaries and omitted sounds.
        # Keys encode the observed (one consonant shorter) compact length.
        if scene in _GAPS:
            for name, rows in forms.items():
                if (not 10 <= len(name) <= 25 or not _PAIR.fullmatch(name)
                        or not any(kind >= 2 and not label.isupper() for kind, _, label in rows)):
                    continue
                self.gaps.setdefault((len(name)-2, name[0], name[-1]), []).append(name)
        self.gap_rule = _GAPS.get(scene)
        self.initials = self.sound_initials | {key[1] for key in self.gaps} | {w[0] for w in _HOMOPHONE}

    def _registered(self, key, uppercase=False):
        ids = {i for kind, i, label in self.forms.get(key, ()) if kind >= 2 and label.isupper() == uppercase}
        if len(ids) == 1:
            return self.names[next(iter(ids))]
        if ids:
            note("phonetic_final", "collision")
        return None

    def candidates(self, raw):
        if raw in self.forms or raw in _BOUNDARY:
            return ()
        names = set()
        if raw[0] in self.sound_initials:
            value = _consonants(raw)
            choices = set()
            for part in _variants(value):
                choices.update(self.buckets.get((raw[0], part), ()))
            names.update(key for key in choices if _near(raw, key))
        flat = raw.replace(" ", "")
        keys = self.gaps.get((len(flat), raw[0], raw[-1]), ())
        if len(keys) <= 32:
            names.update(key for key in keys if _dropped_consonant(flat, key, self.forms))
        if len(flat) >= 8:
            names.update(key for key in _segments(raw.split()) if key in self.forms)
        return tuple(names)

    def _letters(self, text):
        if not self.acronyms:
            return
        for match in _SPLIT.finditer(text):
            start, end = match.span(1)
            code = match[1].replace(" ", "")
            cue = self.acronyms.get(code)
            if not cue:
                continue
            left, right = _around(text, start, end)
            if code in ("ICF", "LHB"):
                # A coach type is a compound, not a meaning for isolated letters.
                tail = re.match(r" (coaches|coach)\b", right, re.I)
                if not tail:
                    continue
                target = self._registered(code.lower() + tail[0].lower())
            else:
                target = self._registered(code.lower(), uppercase=True)
            if not target:
                continue
            nearby = left + " " + right
            if _MENTION.search(nearby):
                note("phonetic_final", "conflict", target)
            elif cue.search(nearby):
                yield start, end, code, target
            else:
                note("phonetic_final", "no_evidence", target)

    def _phrases(self, text, recent):
        words = list(_WORD.finditer(text))
        for i, token in enumerate(words):
            if token[0][0].lower() not in self.initials or token[0].isupper():
                continue
            start = token.start()
            for last in words[i:i+3]:
                end = last.end()
                raw = text[start:end]
                if not 5 <= len(raw) <= 24 or not re.fullmatch(r"[A-Za-z]+(?: [a-z]+){0,2}", raw):
                    continue
                heard = raw.lower()
                if any(w in _FIXED for w in heard.split()):
                    continue
                names = self.candidates(heard)
                if not names:
                    continue
                if len(names) != 1:
                    note("phonetic_final", "ambiguous")
                    continue
                name = names[0]
                if name in self.rules:
                    rule, target = self.rules[name]
                else:
                    rule, target = self.gap_rule, self._registered(name)
                    if not target:
                        continue
                left, right = _around(text, start, end)
                nearby = left + raw + right
                if (rule.exclude.search(nearby) or _LITERAL.search(nearby)
                        or _verb_use(heard, left, right)
                        or (heard.endswith((" wait", " waits")) and
                            re.match(r"\s+(?:for|to|until|on|at|while|here|there|again|almost)\b", right, re.I))
                        or (heard.startswith("write ") and
                            re.search(r"\b(?:to|i|we|you|they|will|may|can|must|should|not)\s+$", left, re.I))):
                    note("phonetic_final", "conflict", target)
                    continue
                surrounding = left + " " + right
                evidence = {j for j, pattern in enumerate(rule.groups) if pattern.search(surrounding)}
                # One object and a separate use/material, or an explicit recent
                # referent plus a current action. Topic votes alone never suffice.
                if not ((0 in evidence and len(evidence) >= 2) or
                        (1 in evidence and recent.get("@" + target, 0) >= 3)):
                    note("phonetic_final", "no_evidence", target)
                    continue
                yield start, end, name.capitalize() if raw[0].isupper() else name, target

    def repair(self, text, recent, registered):
        if (len(text) > 512 or _STOP.search(text) or TOPIC_SHIFT.search(text)
                or any(c in text for c in '"“”‘’@/_') or not text.isascii()):
            note("phonetic_final", "protected")
            return text
        proposal = None
        spans = None
        for start, end, value, target in chain(self._letters(text), self._phrases(text, recent)):
            if spans is None:
                spans = tuple(registered)
            if any(lo < start < hi or lo < end < hi or (lo == start and hi == end)
                   for lo, hi in spans):
                note("phonetic_final", "collision", target)
                continue
            if proposal is not None:
                lo, hi, prior, _ = proposal
                if text[:lo] + prior + text[hi:] == text[:start] + value + text[end:]:
                    continue  # Nested phrases agree on the same correction.
                note("phonetic_final", "ambiguous", target)
                return text
            proposal = start, end, value, target
        if proposal is None:
            return text
        start, end, value, target = proposal
        note("phonetic_final", "accepted", target)
        return text[:start] + value + text[end:]
