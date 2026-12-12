"""Flag explicit bilingual contradictions without rewriting meeting text."""
import re
import unicodedata
from decimal import Decimal

_ZH = ("前天", "昨天", "今天", "明天", "后天")
_EN = ("the day before yesterday", "yesterday", "today", "tomorrow", "the day after tomorrow")
_DAYS = dict(zip(_ZH, _EN))
_DAYS.update(dict(zip(_EN, _EN)))
_DAYS.update(dict.fromkeys(("this morning", "this afternoon", "this evening", "tonight"), "today"))
_EN_DAYS = re.compile(r"\b(?:the day before yesterday|the day after tomorrow|yesterday|today|"
                      r"tomorrow|this morning|this afternoon|this evening|tonight)\b", re.I)
_ZH_DAYS = re.compile(r"(?<!大)前天|昨天|今天|明天|(?<!大)后天")


def conflicting_day(source: str, translation: str, target: str) -> tuple[str, str] | None:
    """Return a glossary hint only when each side has one unambiguous, different day."""
    to_en = target in ("英语", "English")
    if not to_en and target not in ("中文", "简体中文"):
        return None
    src_re, dst_re = (_ZH_DAYS, _EN_DAYS) if to_en else (_EN_DAYS, _ZH_DAYS)
    src = src_re.findall(source)
    if len(src) != 1:
        return None
    dst = dst_re.findall(translation)
    day = _DAYS[src[0].lower()]
    if len(dst) != 1 or _DAYS[dst[0].lower()] == day:
        return None
    return src[0], day if to_en else _ZH[_EN.index(day)]


_NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_SCALE_OR_TIME = re.compile(
    r"^(?:[十百万亿兆年月日号点时分秒周天°]|千(?!克|米)|个?(?:月|小时|工作日)|季度|"
    r"(?:k|b|hundred|thousand|million|billion|trillion|a\.?m|p\.?m|o['’]clock|"
    r"sec(?:ond)?s?|min(?:ute)?s?|h|hrs?|hours?|days?|weeks?|months?|years?)\b)"
)
_CALENDAR = re.compile(
    r"星期|礼拜|凌晨|上午|下午|晚上|"
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b"
)
_CURRENCY = re.compile(r"(?P<usd>美元|美金|\$|usd)|(?P<cny>人民币|¥|cny|rmb)")
_UNIT = re.compile(
    r"(?P<km>公里|千米|km|kilomet(?:er|re)s?)|(?P<m>米|公尺|met(?:er|re)s?|m)|"
    r"(?P<cm>厘米|公分|cm|centimet(?:er|re)s?)|(?P<mm>毫米|mm|millimet(?:er|re)s?)|"
    r"(?P<kg>公斤|千克|kg|kilograms?)|(?P<g>克|grams?|g)|(?P<t>吨|tonnes?|tons?|t)|"
    r"(?P<percent>%|百分比|per\s*cent)|(?P<usd>美元|美金|(?:us\s+)?dollars?|usd)|"
    r"(?P<cny>人民币|元|yuan|cny|rmb)"
)


def _quantity(text: str, *, chinese: bool) -> tuple[Decimal, str | None] | None:
    """Only compare a single literal amount. Don't infer scales, dates or identifiers."""
    numbers = _NUMBER.findall(text)
    if len(numbers) != 1 or _CALENDAR.search(text):
        return None
    raw = numbers[0]
    left, _, right = text.partition(raw)
    suffix = right.lstrip()
    if _SCALE_OR_TIME.match(suffix) or re.search(r"(?:\b(?:at|by|until)|[周第#十百千万亿])\s*$", left):
        return None
    currency = _CURRENCY.search(left.rstrip())
    prefix = currency.lastgroup if currency and currency.end() == len(left.rstrip()) else None
    unit = _UNIT.match(suffix)
    if unit and re.match(r"[a-z0-9]", suffix[unit.end():]):
        unit = None
    if unit and re.match(r"\s*(?:/|每|per\b)", suffix[unit.end():]):
        return None
    if (not prefix and re.search(r"[a-z_.]$", left)) or (not unit and re.match("[a-z]", right)):
        return None
    if prefix and unit and prefix != unit.lastgroup:
        return None
    if not prefix and not unit:
        # Unknown units can be a valid conversion. Bare numbers or simple counts only.
        if re.fullmatch(r"(?:19|20)\d\d", raw):
            return None
        if chinese and suffix and not re.match(r"[\W个件人名台次份本张只家箱笔组套座辆位条项批段种页处]", suffix):
            return None
    return Decimal(raw.replace(",", "")), prefix or (unit.lastgroup if unit else None)


# A missing negative word alone is weak evidence. Require the same action on
# both sides and a single negation directly governing that action.
_ACTIONS = (
    (r"批准|获批", r"approv(?:e|es|ed)"),
    (r"完成|完工", r"complet(?:e|es|ed)|finish(?:es|ed)?"),
    (r"同意", r"agree(?:s|d)?"),
    (r"接受", r"accept(?:s|ed)?"),
    (r"需要", r"need(?:s|ed)?|require(?:s|d)?"),
    (r"允许", r"allow(?:s|ed)?|permit(?:s|ted)?"),
    (r"继续", r"proceed(?:s|ed)?|continue(?:s|d)?"),
    (r"开始|开工", r"start(?:s|ed)?|begin(?:s)?|began|begun"),
    (r"支付|付款", r"pay(?:s)?|paid"),
    (r"交付", r"deliver(?:s|ed)?"),
)
_ZH_ACTION = re.compile("|".join(f"({zh})" for zh, _ in _ACTIONS))
_EN_ACTION = re.compile(r"\b(?:" + "|".join(f"({en})" for _, en in _ACTIONS) + r")\b")
_ZH_NEG = re.compile(r"(?:没有|没|未|不|无法)(?:能|会|被|获|得|予|再)?$")
_EN_NEG = re.compile(r"(?:\bnot|\bnever|\bcannot|n['’]t)(?:\s+(?:be|been|being|yet|fully))*\s+$")
_AMBIGUOUS = re.compile(
    r"[,;?？]|是否|可能|并非|如果|不得不|不仅|不但|未必|无需|拒绝|取消|待|打算|难以|"
    r"\b(?:if|unless|whether|without|no|pending|unable|waiting|yet to|to be|"
    r"(?:fail|decline|refuse|reject|cancel)(?:s|d|ed)?|not only|not necessarily)\b"
)


def _opposite_action(zh: str, en: str) -> bool:
    first = _ZH_ACTION.search(zh)
    if not first:
        return False
    second = _EN_ACTION.search(en)
    if not second or first.lastindex != second.lastindex:
        return False
    if _AMBIGUOUS.search(zh) or _AMBIGUOUS.search(en):
        return False
    if _ZH_ACTION.search(zh, first.end()) or _EN_ACTION.search(en, second.end()):
        return False
    zh_neg = _ZH_NEG.search(zh[:first.start()].rstrip())
    en_neg = _EN_NEG.search(en[:second.start()])
    if bool(zh_neg) == bool(en_neg):
        return False
    # An extra negative elsewhere can reverse the meaning again.
    return (len(re.findall(r"不|没|未|无法|非|无", zh)) == int(bool(zh_neg))
            and len(re.findall(r"\b(?:not|never|cannot)\b|n['’]t\b", en)) == int(bool(en_neg)))


def fact_warning(source: str, translation: str, target: str) -> str:
    """Return one display-only reason, or an empty string when the evidence is weak."""
    if not source or not translation:
        return ""
    if target in ("英语", "English"):
        zh, en = source, translation
    elif target in ("中文", "简体中文"):
        zh, en = translation, source
    else:
        return ""
    zh = unicodedata.normalize("NFKC", zh).lower()
    en = unicodedata.normalize("NFKC", en).lower()
    left = _quantity(zh, chinese=True)
    right = _quantity(en, chinese=False) if left else None
    if left and right:
        if left[1] == right[1] and left[0] != right[0]:
            return "数字"
        # Different magnitudes and units together may be a valid conversion.
        if left[0] == right[0] != 0 and left[1] and right[1] and left[1] != right[1]:
            return "单位"
    return "否定" if _opposite_action(zh, en) else ""
