"""Conservative English ASR repairs for the MT copy only.

Spelling and pronunciation keys are candidate generators. A registered,
unambiguous phrase and independent, local evidence are both mandatory.
"""
from __future__ import annotations

from functools import lru_cache
import re

from .term_context import SCENE_CUES
from .term_senses import TOPIC_SHIFT
from .term_diagnostics import note

_RAIL = "铁道工程"
_WORD = re.compile(r"(?<![\w/@.])([a-zA-Z]{2,26})(?![\w/@]|\.[a-zA-Z])")
_PHRASE = re.compile(r"[a-z]{3,20}(?: [a-z]{2,20}){1,3}")
_STOP = re.compile(
    r"\b(?:spell(?:ing|ed)?|literal(?:ly)?|quoted?|named?|called|pronounc\w*|homophones?|"
    r"misspell\w*|typo|instead of|rather than|do not replace|lyrics|brand|username)\b|"
    r"https?://|www\.|[@_\x60]|(?<!\w)'[^']{2,60}'(?!\w)", re.I)
_FIXED = frozenset(
    "zero one two three four five six seven eight nine ten hundred thousand million "
    "first second third fourth minus plus not never neither nor without false true "
    "can cannot could should would must will shall may might need shall none".split())
_RAIL_CUE = re.compile(
    r"\b(?:railways?|railroads?|freight|tracks?|locomotives?|bogies|trainsets?|"
    r"trains?|wagons?|rail yards?|shunting|rail cars?|rolling stock|sleepers?|"
    r"(?:meter|metre|broad|standard|narrow) gauges?|track circuits?)\b", re.I)
_LOCAL = {
    _RAIL: re.compile(r"\b(?:1435|1676|1067|station|rail way network)\b", re.I),
    "交通工程-通用": re.compile(r"\b(?:road junctions?|road intersections?|crosswalks?|vehicles?|"
                             r"congestion|commuters?|carriageway|pedestrians?|pavement|cyclists?|median strip)\b", re.I),
    "ICT技术": re.compile(r"\b(?:subnets?|switch ports?|IPv[46]|gateway|firewall|latency|TCP|UDP|DNS|uplink|"
                       r"antenna|cellular|radio access|IP addresses?|datagrams?)\b", re.I),
    "AI": re.compile(r"\b(?:optimi[sz]er|backpropagation|classifiers?|embeddings?|layers?|epochs?|"
                     r"predictions?|hyperparameters?|fine[- ]tun\w*|inference|overfit\w*|validation|"
                     r"foundation model|transformers?|tokens?|datasets?|test set|encoder|decoder)\b", re.I),
    "工民建筑工程": re.compile(r"\b(?:rebar|formwork|storeys?|load paths?|shear|beams?|columns?|joists?|"
                          r"reinforcing|excavation|footings?|slabs?|piles?|geotechnical|cement)\b", re.I),
    "商务洽谈": re.compile(r"\b(?:bidders?|sellers?|buyers?|vendors?|deliverables?|reimburse\w*|liability|"
                        r"quotation|refund|purchase orders?|deliveries|tenders?|bidding|discounts?|pricing)\b", re.I),
}
_VETO = {
    _RAIL: r"stocks?|invest\w*|share prices?|portfolio|food|shop\w*|retail|sells?|market|groceries|tricks?|toys?|magic|"
           r"wheat|corn|plants?|flowers?|leaves|crops?|grows?|stems?|stalks? of|garden|farms?|grass|field of|"
           r"robbery|suspect|crimes?|murder|revenge|police|child\w*|baby|athlete\w*|"
           r"sheet|pressure|temperature|water|wire|fuel|oil|needle|thickness|dial|"
           r"weapons?|barometer|tire|tyre|interest|opinion|software|connector",
    "工民建筑工程": r"cliffs?|rock|climb\w*|fabric|curtains?|mountains?|natural|canyon",
    "ICT技术": r"music|wireless speaker|pockets? of|pocket money|cloth\w*|coat|pants|jacket|dress|bag|game",
    "商务洽谈": r"odou?r (?:remov\w*|control|filters?|eliminat\w*)|perfume|deodorant|smell\w*",
    "AI": r"lair in|cave|mountain|stoves?|fireplace|metal grate|fire grate|sewer|guitar|weight loss",
    "交通工程-通用": r"games?|beer|mobile app|edition|lite version|clothing",
}
_CONFLICT = {k: re.compile(r"\b(?:" + v + r")\b", re.I) for k, v in _VETO.items()}
_OPERATIONS = re.compile(
    r"\b(?:maintenance|fleet|overhaul\w*|utili[sz]\w*|idle|depot|operating|repair\w*|"
    r"conver[st]\w*|passengers?|round trip|line capacity|transshipment|axles?|"
    r"network equipment|calibrat\w*|bandwidth|reinforc\w*|epochs?|procurement)\b", re.I)
# Word-boundary shifts or substitutions that a single token key cannot explain.
# Values reference the spelling actually looked up in the active glossary.
_BOUNDARY = {
    "rolling store": "rolling stock", "local motive": "locomotive",
    "local motives": "locomotives", "standing age": "standard gauge",
    "metal gauge": "metre gauge", "meta gauge": "metre gauge",
    "abroad gauge": "broad gauge", "broadgage strain": "broad gauge",
    "broad gauge strain": "broad gauge", "meter gauge strain": "meter gauge",
    "metre gauge strain": "metre gauge", "rod gau strain": "broad gauge",
    "real network": "rail network", "purchase odor": "purchase order",
    "purchase odour": "purchase order", "learning grate": "learning rate",
    "gradient decent": "gradient descent", "deep earning": "deep learning",
    "price sealing": "price ceiling", "contact terms": "contract terms",
}
_VARIANT = re.compile(r"(?:ling|led|ler|lings|lers|re|er|ou?r|[sz]ation|i[sz]e[sd]?)$")
_VOWELS = re.compile("[aeiouy]+")
_REPEAT = re.compile(r"([a-z])\1+")
_SPELLING = {"gage": "gauge", "gages": "gauges", "lite": "light", "stalk": "stock",
             "rooting": "routing", "baring": "bearing", "flour": "flow",
             "axel": "axle", "wait": "weight", "lost": "loss", "sails": "sales",
             "claws": "clause", "sight": "site", "peek": "peak", "pear": "pair",
             "threw": "through", "cue": "queue", "lair": "layer", "raid": "rate"}
# Adjacent consonants in these groups differ mainly in voicing.
_VOICING = str.maketrans("bdgvz", "ptkfs")


@lru_cache(8192)
def _sound(word):
    w = _SPELLING.get(word, word)
    w = w.replace("ph", "f").replace("ck", "k").replace("qu", "kw").replace("igh", "i")
    w = re.sub(r"sc(?=[eiy])", "s", w)
    w = re.sub(r"c(?=[eiy])", "s", w).replace("c", "k").translate(_VOICING)
    return _VOWELS.sub(".", _REPEAT.sub(r"\1", w.removesuffix("e")))


def _one_edit(left, right):
    """One insertion, omission, or substitution inside a content word."""
    if len(left) > len(right):
        left, right = right, left
    if len(right) - len(left) > 1 or len(left) < 4:
        return False
    for i, char in enumerate(left):
        if char != right[i]:
            return left[i + (len(left) == len(right)):] == right[i+1:]
    return True


def _near_component(left, right):
    if left == right or left in _FIXED or right in _FIXED:
        return False
    if _SPELLING.get(left) == right:
        return True
    if min(len(left), len(right)) < 3 or abs(len(left) - len(right)) > 2:
        return False
    plural = left.removesuffix("s") == right or right.removesuffix("s") == left
    if (plural and not (left.endswith("ss") or right.endswith("ss"))) or left.replace("ll", "l") == right.replace("ll", "l"):
        return False
    a, b = _sound(left), _sound(right)
    if a == b:
        return _close(left, right) or (len(a) >= 4 and left[:1] == right[:1])
    if left[0] != right[0] or not _one_edit(left, right):
        return False
    return a.strip(".") == b.strip(".") or _one_edit(a, b)


def _close(left, right):
    if left == right:
        return False
    if left in _FIXED or right in _FIXED or min(len(left), len(right)) < 4:
        return False
    if (_VARIANT.search(left) and _VARIANT.search(right)
            and left.replace("ll", "l").replace("our", "or") == right.replace("ll", "l").replace("our", "or")):
        return False
    if _SPELLING.get(left) == right:
        return True
    # Require a stable onset and one small sound/spelling change, not just
    # similar consonants. In particular, leave real dictionary collisions alone.
    if left[0] != right[0] or abs(len(left) - len(right)) > 2:
        return False
    a, b = (_REPEAT.sub(r"\1", re.sub(r"sc(?=[eiy])", "s", re.sub("ee|ea", "ee", w))) for w in (left, right))
    return a == b or (len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1)


def _verb_use(heard, left, right):
    """Treat competing verb readings the same in both correction stages."""
    if heard in ("lost function", "lost functions"):
        return (not re.search(r"\b(?:the|a|our|this|its|my|new)\s+$", left, re.I)
                or bool(re.match(r"\s+(?:of|after|because|due|in)\b", right, re.I)))
    if heard.startswith("threw "):
        return bool(re.search(r"\b(?:he|she|they|we|you|who|i)\s+$", left, re.I))
    if heard.startswith("steal "):
        return not re.search(r"\b(?:a|an|the|of|with|new|is)\s+$", left, re.I)
    return False


class EnglishIndex:
    """Immutable per glossary. Lookup work is bounded by the sentence length."""
    def __init__(self, scene, forms, entries=()):
        self.scene = scene
        self.names = tuple(entry['src'] for entry in entries)
        self.forms = forms
        self.cues = _RAIL_CUE if scene == _RAIL else SCENE_CUES[scene]
        self.conflict = _CONFLICT[scene]
        self.long = {}
        self.pairs = {}
        self.joined = {}
        self.neighbours = {}
        for key, rows in forms.items():
            if (10 <= len(key) <= 24 and key.isascii() and key.islower() and key.isalpha()
                    and any(kind == 2 and not form.isupper() for kind, _, form in rows)):
                sound = _sound(key)
                self.long[sound] = None if sound in self.long else key
            if not _PHRASE.fullmatch(key) or not any(kind >= 2 and not form.isupper()
                                                      for kind, _, form in rows):
                continue
            words = key.split()
            if len(words) == 2:
                sound = tuple(map(_sound, words))
                self.pairs.setdefault(sound, []).append(key)
            else:
                for i, word in enumerate(words):
                    others = tuple(words[:i] + words[i+1:])
                    if sum(len(x) >= 3 for x in others) >= 2:
                        self.neighbours.setdefault((i, others), []).append(key)
            flat = key.replace(" ", "")
            if len(flat) >= 9:
                self.joined[flat] = None if flat in self.joined else key

    def _registered(self, key):
        ids = {idx for kind, idx, form in self.forms.get(key, ())
               if kind >= 2 and not form.isupper()}
        if len(ids) != 1:
            if ids:
                note("phonetic", "collision")
            return None
        return self.names[next(iter(ids))] if self.names else ""

    def _candidate(self, words):
        heard = " ".join(words)
        if heard in self.forms or any(w in _FIXED for w in words):
            return None
        if heard in _BOUNDARY:
            return _BOUNDARY[heard]
        normalized = [_SPELLING.get(w, w) for w in words]
        flat = "".join(normalized)
        if len(words) == 1 and flat.endswith("gage"):
            flat = flat[:-4] + "gauge"
        joined = self.joined.get(flat)
        if joined:
            return joined
        if len(words) == 1:
            if len(flat) < 10:
                return None
            key = self.long.get(_sound(flat))
            if (key and len(key) == len(flat) and key[:2] == flat[:2] and key[-3:] == flat[-3:]
                    and sum(a != b for a, b in zip(key, flat)) <= 2):
                return key
            return None
        if len(words) > 4:
            return None
        found = None
        if len(words) >= 3:
            for i, word in enumerate(words):
                others = tuple(words[:i] + words[i+1:])
                choices = self.neighbours.get((i, others), ())
                if len(choices) > 8:
                    continue
                for key in choices:
                    if _near_component(word, key.split()[i]):
                        if found:
                            note("phonetic", "ambiguous")
                            return None
                        found = key
            return found
        for key in self.pairs.get(tuple(map(_sound, words)), ()):
            target = key.split()
            delta = [(a, b) for a, b in zip(words, target) if a != b]
            if len(delta) == 1 and _close(*delta[0]):
                if found:
                    note("phonetic", "ambiguous")
                    return None
                found = key
        return found

    def _supported(self, heard, key, left, right, recent):
        context = left + " " + right
        if _verb_use(heard, left, right):
            return False
        # A single valid-looking long word has no unchanged neighbour.
        # Require a named, recent referent in addition to any domain cue.
        if " " not in heard and " " not in key and not any(
                name.startswith("@") and score >= 3 for name, score in recent.items()):
            return False
        if heard.startswith("purchase od") and re.search(r"\b(?:to|can|will|should|must|may|we|you|they|please)\s+$", left):
            return False
        if heard == "price sealing" and re.match(r"\s+(?:materials?|services?|products?|tape)\b", right):
            return False
        if heard == "contact terms" and not re.search(r"\b(?:contract|signing|negotiat\w*)\b", context):
            return False
        if heard == "sheer wall" and re.match(r"\s+of\b", right):
            return False
        if heard == "rail way network" and key == "railway network":
            return True
        if self.scene == _RAIL:
            if heard == "local motive" and re.match(r"\s+(?:for|to|behind)\b", right):
                return False
            if heard == "rolling store" and not _OPERATIONS.search(context):
                return False
            if key in ("locomotive", "locomotives") and len(heard.split()) == 1:
                return recent.get("@机车车辆", 0) >= 3 or bool(self.cues.search(context))
            if key == "standard gauge" and heard == "standing age":
                if not re.search(r"\b(?:1435|mm|millimet\w*|tracks?|gauges?|one four three five)\b", context):
                    return False
            if heard == "real network":
                return (bool(re.search(r"\b(?:railways?|railroads?)\b", context))
                        and bool(re.search(r"\b(?:lines?|expan\w*|routes?|construct\w*|connectivity)\b", context))
                        and not re.search(r"\b(?:traffic|connection|wifi|data|server|routers?)\b", context))
            if (heard == "rolling stalk" and recent.get("@轨距", 0)
                    and re.search(r"\b(?:idle|waste[ds]?|utili[sz]\w*|haul\w*|freight|maintenance)\b", context)):
                return True
            if key == "rolling stock" and not self.cues.search(context):
                return bool((recent.get("机务车辆", 0) >= 4 or recent.get("@机车车辆", 0) >= 3)
                            and _OPERATIONS.search(context))
            if "gauge" in key:
                if heard in ("metal gauge", "meta gauge", "abroad gauge"):
                    if re.search(r"\b(?:calibrat\w*|customers?|clearance|metering|tools?|measurements?)\b", context):
                        return False
                    # A second gauge joined by a comparison is independent evidence
                    # only if a railway referent was already established.
                    other = re.search(r"\b(?:metal|abroad|broad|standard|narrow|metre|meter) gauge\b", context)
                    return bool(other and (self.cues.search(context) or recent.get("@机车车辆", 0) >= 3
                                           or recent.get("@轨距", 0) >= 3))
                if heard.endswith(" strain") and re.match(r"\s+(?:the|an?|our|their|your|its|his|her)\b", right):
                    return False
                if "strain" in heard and re.search(r"\b(?:loads?|stress|strain gauge|sensors?|tensile)\b", context):
                    return False
                if re.search(r"\b(?:1435|1676|1067|train|coaches|station|railways?|tracks?)\b", context):
                    return True
                if recent.get("@轨距", 0) >= 3 and _OPERATIONS.search(context):
                    return True
        # A pure word-boundary error in a long, unique phrase changes no
        # letters. The registered sequence itself can provide the evidence.
        if (key.count(" ") >= 2 and len(key) >= 16 and
                heard.replace(" ", "") == key.replace(" ", "")):
            return True
        return self._has_cue(context)

    def _has_cue(self, text):
        local = _LOCAL.get(self.scene)
        return bool(self.cues.search(text) or (local and local.search(text)))

    def repair(self, text, recent, registered):
        if len(text) > 768 or _STOP.search(text) or TOPIC_SHIFT.search(text):
            note("phonetic", "protected")
            return text
        lower = text.lower()
        if len(lower) != len(text) or self.conflict.search(lower.replace("rolling stock", "")):
            note("phonetic", "conflict")
            return text
        has_context = bool(recent or self._has_cue(lower))
        if not has_context and not re.search(r"[a-z]{8}|[a-z]{4,} [a-z]{2,} [a-z]{2,} [a-z]{4,}", lower):
            return text
        tokens = list(_WORD.finditer(text))
        exact = None
        edits = []
        i = 0
        while i < len(tokens) and len(edits) < 2:
            start = tokens[i].start()
            for n in range(min(5, len(tokens) - i), 0, -1):
                end = tokens[i+n-1].end()
                phrase = lower[start:end]
                words = phrase.split(" ")
                if len(words) != n or not all(w.isalpha() for w in words):
                    continue
                if not has_context and (len(phrase) < 14 or
                                        not self.joined.get(phrase.replace(" ", ""))):
                    continue
                if phrase in self.forms and n > 1:
                    i += n - 1
                    break
                if n == 1 and len(phrase) < 9:
                    continue
                key = self._candidate(words)
                if not key:
                    continue
                target = self._registered(key)
                if target is None:
                    continue
                if (any(t[0].isupper() for t in tokens[i:i+n])
                        or any(t[0].istitle() for t in tokens[i+1:i+n])):
                    note("phonetic", "protected", target)
                    continue
                left = re.split(r"[.!?;。！？；]", lower[max(0, start-100):start])[-1]
                right = re.split(r"[.!?;。！？；]", lower[end:end+100], maxsplit=1)[0]
                if not self._supported(phrase, key, left, right, recent):
                    note("phonetic", "no_evidence", target)
                    continue
                # Delay the original-coordinate scan until a repair is likely.
                if exact is None:
                    exact = tuple(registered)
                if any(lo < start < hi or lo < end < hi for lo, hi in exact):
                    note("phonetic", "collision", target)
                    continue
                replacement = key
                if phrase == "abroad gauge":
                    replacement = "a " + key
                elif phrase.endswith(" strain"):
                    replacement += " train"
                if text[start].isupper():
                    replacement = replacement.capitalize()
                note("phonetic", "accepted", target)
                edits.append((start, end, replacement))
                i += n - 1
                break
            i += 1
        for start, end, replacement in reversed(edits):
            text = text[:start] + replacement + text[end:]
        return text
