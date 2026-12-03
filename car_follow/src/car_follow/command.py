"""The user's sentence for the demo program (scripts/demo_app.py): accept only the expressions the system was checked
on (docs/demo1.md 1.4) and give them in the exact form the VLM was trained and evaluated on.

Checked expressions, English and Korean:
    lane    follow the <colour> <type> in the <lane>        <차선>의 <색> <차종>을/를 따라가
    front   follow the <colour> <type> furthest ahead       가장 앞에 있는 <색> <차종>을/를 따라가
    back    follow the <colour> <type> furthest back        가장 뒤에 있는 <색> <차종>을/를 따라가

Colours are the nine families of the trials, types the seven target types of configs/vehicle_types.json, lanes the
names trials.lane_name gives (2 to 5 lanes). Small surface differences are accepted and normalised (case, spaces,
end punctuation, 'grey', 'farthest', '따라가 줘', '따라가세요', the object particle); anything else is refused with
the reason, so the demo never claims a result for an expression that was not evaluated.
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TYPES_PATH = ROOT / "configs" / "vehicle_types.json"
FAMILIES = ("white", "gray", "black", "red", "orange", "yellow", "green", "blue", "purple")
COLOR_KO = {"white": "흰색", "gray": "회색", "black": "검은색", "red": "빨간색", "orange": "주황색",
            "yellow": "노란색", "green": "초록색", "blue": "파란색", "purple": "보라색"}   # trials.COLOR_KO
COLOR_ALIASES_EN = {"grey": "gray"}
COLOR_ALIASES_KO = {"하얀색": "흰색", "흰": "흰색", "검정색": "검은색", "까만색": "검은색", "빨강색": "빨간색",
                    "파랑색": "파란색", "노랑색": "노란색", "녹색": "초록색", "회색빛": "회색"}
FAMILY_OF_KO = {v: k for k, v in COLOR_KO.items()}
HANGUL = re.compile(r"[가-힣]")


def lane_name(index_from_left, lanes, language):
    """trials.lane_name (trials.py needs the simulator's module)."""
    if language == "en":
        if lanes == 2:
            return ("left lane", "right lane")[index_from_left]
        if lanes == 3:
            return ("left lane", "middle lane", "right lane")[index_from_left]
        ordinal = ("", "second", "third", "fourth")
        if index_from_left == 0:
            return "leftmost lane"
        if index_from_left == lanes - 1:
            return "rightmost lane"
        if index_from_left < lanes / 2:
            return f"{ordinal[index_from_left]} lane from the left"
        return f"{ordinal[lanes - 1 - index_from_left]} lane from the right"
    if lanes == 2:
        return ("왼쪽 차선", "오른쪽 차선")[index_from_left]
    if lanes == 3:
        return ("왼쪽 차선", "가운데 차선", "오른쪽 차선")[index_from_left]
    ordinal = ("", "두 번째", "세 번째", "네 번째")
    if index_from_left == 0:
        return "맨 왼쪽 차선"
    if index_from_left == lanes - 1:
        return "맨 오른쪽 차선"
    if index_from_left < lanes / 2:
        return f"왼쪽에서 {ordinal[index_from_left]} 차선"
    return f"오른쪽에서 {ordinal[lanes - 1 - index_from_left]} 차선"


def lane_names(language):
    return sorted({lane_name(i, n, language) for n in range(2, 6) for i in range(n)}, key=len, reverse=True)


def target_types(path=TYPES_PATH):
    """{english type: (korean type, korean type with its object particle)} of the target types."""
    vehicles = json.loads(Path(path).read_text(encoding="utf-8"))["vehicles"]
    return {v["type"]: (v["ko"], v["ko_obj"]) for v in vehicles.values() if v.get("target")}


@dataclass
class Command:
    language: str          # "en" or "ko"
    family: str            # colour family (English)
    type: str              # vehicle type (English)
    expression: str        # lane, front or back
    lane: str = None       # the lane's name in the sentence's language (lane only)
    sentence: str = ""     # the checked form given to the VLM

    def describe(self):
        where = {"front": "가장 앞", "back": "가장 뒤"}.get(self.expression, self.lane)
        return f"{COLOR_KO[self.family]} {target_types()[self.type][0]}, {where} ({self.expression})"


class Refused(ValueError):
    """The sentence is outside the checked expressions; the message says why and what is accepted."""


SUPPORTED = ("영어: follow the <색> <차종> in the <차선> / furthest ahead / furthest back\n"
             "한국어: <차선>의 <색> <차종>을 따라가 / 가장 앞에 있는 <색> <차종>을 따라가 / 가장 뒤에 있는 <색> <차종>을 따라가\n"
             "색: " + ", ".join(f"{e}({k})" for e, k in COLOR_KO.items()) + "\n"
             "차종: SUV, coupe(쿠페), hatchback(해치백), minivan(미니밴), sedan(세단), sports car(스포츠카), van(승합차)\n"
             "차선: left/right/middle lane, leftmost lane, second lane from the left 등 (왼쪽·오른쪽·가운데 차선, "
             "맨 왼쪽 차선, 왼쪽에서 두 번째 차선 등)")


def parse(text):
    text = " ".join(str(text).strip().split())
    if not text:
        raise Refused("문장이 비어 있습니다.")
    return _parse_ko(text) if HANGUL.search(text) else _parse_en(text)


def _parse_en(text):
    s = text.lower().rstrip(".!? ")
    s = re.sub(r"^please\s+", "", s)
    s = re.sub(r"\s+please$", "", s)
    s = s.replace("farthest", "furthest")
    for a, b in COLOR_ALIASES_EN.items():
        s = re.sub(rf"\b{a}\b", b, s)
    m = re.fullmatch(r"follow the (\w+) (.+?) (in the (.+)|furthest ahead|furthest back)", s)
    if not m:
        raise Refused("확인된 영어 표현이 아닙니다.\n" + SUPPORTED)
    colour, car, tail = m.group(1), m.group(2), m.group(3)
    types = target_types()
    car = {t.lower(): t for t in types}.get(car)
    if colour not in FAMILIES:
        raise Refused(f"확인된 색 이름이 아닙니다: '{m.group(1)}'.\n" + SUPPORTED)
    if car is None:
        raise Refused(f"확인된 차종이 아닙니다: '{m.group(2)}'.\n" + SUPPORTED)
    if tail.startswith("in the "):
        lane = m.group(4)
        if lane not in lane_names("en"):
            raise Refused(f"확인된 차선 이름이 아닙니다: '{lane}'.\n" + SUPPORTED)
        return Command("en", colour, car, "lane", lane, f"follow the {colour} {car} in the {lane}")
    expression = "front" if tail.endswith("ahead") else "back"
    return Command("en", colour, car, expression, None, f"follow the {colour} {car} {tail}")


def _parse_ko(text):
    s = text.rstrip(".!? ")
    s = re.sub(r"따라\s*가\s*(줘|주세요|세요|라)?$", "따라가", s)
    for a, b in COLOR_ALIASES_KO.items():
        s = re.sub(rf"(^|\s){a}(?=\s)", rf"\g<1>{b}", s)
    if not s.endswith(" 따라가"):
        raise Refused("확인된 한국어 표현이 아닙니다('... 따라가'로 끝나야 합니다).\n" + SUPPORTED)
    body = s[:-len(" 따라가")]
    types = target_types()
    ko_types = sorted(((ko, en) for en, (ko, _) in types.items()), key=lambda x: len(x[0]), reverse=True)
    car = next(((ko, en) for ko, en in ko_types if re.search(rf"{re.escape(ko)}(을|를)?$", body)), None)
    if car is None:
        raise Refused("확인된 차종이 아닙니다(문장 끝 '... <차종>을 따라가').\n" + SUPPORTED)
    body = re.sub(rf"\s*{re.escape(car[0])}(을|를)?$", "", body)
    colour = next((c for c in sorted(FAMILY_OF_KO, key=len, reverse=True) if body.endswith(c)), None)
    if colour is None:
        raise Refused("확인된 색 이름이 아닙니다(차종 바로 앞).\n" + SUPPORTED)
    family, en = FAMILY_OF_KO[colour], car[1]
    where = body[:-len(colour)].strip()
    obj = types[en][1]
    noun = f"{colour} {obj}"
    if where in ("가장 앞에 있는", "맨 앞에 있는", "가장 앞의"):
        return Command("ko", family, en, "front", None, f"가장 앞에 있는 {noun} 따라가")
    if where in ("가장 뒤에 있는", "맨 뒤에 있는", "가장 뒤의"):
        return Command("ko", family, en, "back", None, f"가장 뒤에 있는 {noun} 따라가")
    lane = where[:-1].strip() if where.endswith("의") else None
    if lane is None or lane not in lane_names("ko"):
        raise Refused(f"확인된 위치 표현이 아닙니다: '{where}'.\n" + SUPPORTED)
    return Command("ko", family, en, "lane", lane, f"{lane}의 {noun} 따라가")
