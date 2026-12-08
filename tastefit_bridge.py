"""TasteFit_AI(팀원 웹사이트)와 우리 한식 계산기·요청 해석·LLM을 잇는 연결 모듈. 표준 라이브러리만 쓴다.

팀원 저장소 contracts.py의 다섯 함수(parse_recipe, taste_vector, parse_request, write_recipe, check_recipe)와
optimizer.rebalance가 받는 함수(taste_vector, contributions)를 채운다. 데이터는 export_bundle.py가 만든 묶음 하나다.

app.py에서 쓰는 법(이 파일과 묶음을 app.py 옆에 둔다)
    from tastefit_bridge import Bridge
    bridge = Bridge.load("tastefit_bundle.json")
    MASTER, RECIPES = bridge.master(), bridge.recipes(demo=True)
    target = bridge.parse_request("덜 짜고 감칠맛은 더", recipe)          # contracts.TargetSpec
    result = rebalance(recipe, target, MASTER, bridge.taste_vector, bridge.substitutions,
                       bridge.additions_for(recipe, target), bridge.contributions)
    writeup = bridge.write_recipe(recipe, result)                       # contracts.RecipeWriteup
    issues = bridge.check_recipe(writeup, result)
JSON으로 잇기: adapters.JsonTeammateAdapter(bridge.call)

LLM(선택): OpenAI 호환 주소를 환경 변수로 주면, 규칙으로 못 읽은 요청을 해석하고 조리 순서를 다듬는 데 쓴다.
    TASTEFIT_LLM_BASE_URL=http://localhost:11434/v1   TASTEFIT_LLM_MODEL=<모델 이름>
없으면 규칙 해석과 틀 문장만 쓴다. 재료 g과 맛 변화 숫자는 언제나 계산기 값이고, LLM이 바꾼 글은 check_recipe로 검사한다.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import asdict, is_dataclass

AXES = ("sweet", "salty", "sour", "bitter", "umami")  # contracts.Axis 값
CALC = ("salty", "sweet", "umami", "sour")  # 계산하는 맛. 쓴맛은 계산하지 않는다
KO = {"salty": "짠맛", "sweet": "단맛", "umami": "감칠맛", "sour": "신맛", "bitter": "쓴맛"}
UNIT = {"salty": ("나트륨", " mg"), "sweet": ("당류", " g"), "umami": ("감칠맛 지수", ""), "sour": ("유기산", " g")}
DEFAULT_CHANGE = 0.20
_WATER = "__물__"  # 감칠맛 기여도 계산용(성분 0)


def _v(x):
    return getattr(x, "value", x)


def _plain(x):
    """dataclass·Enum·tuple → JSON 자료."""
    if is_dataclass(x) and not isinstance(x, type):
        x = asdict(x)
    if isinstance(x, dict):
        return {_v(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return _v(x)


def _contracts():
    import contracts  # 팀원 저장소(app.py와 같은 폴더)의 contracts.py
    return contracts


def _batchim(word: str) -> int:
    """0: 받침 없음, 1: 받침 있음, 2: ㄹ 받침. 'g'로 끝나면 '그램'으로 읽는다."""
    c = (word or "가").rstrip()[-1]
    if c in "gG":
        return 1
    if "가" <= c <= "힣":
        k = (ord(c) - 0xAC00) % 28
        return 0 if k == 0 else 2 if k == 8 else 1
    return 0


def _eul(w): return w + ("을" if _batchim(w) else "를")
def _eun(w): return w + ("은" if _batchim(w) else "는")
def _ro(w): return w + ("으로" if _batchim(w) == 1 else "로")
def _g(x: float) -> str: return f"{x:.2f}".rstrip("0").rstrip(".") + " g"


# ---------------------------------------------------------------- LLM (선택)
class LLM:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 60):
        self.base_url, self.model, self.api_key, self.timeout = base_url.rstrip("/"), model, api_key, timeout

    @classmethod
    def from_env(cls) -> "LLM | None":
        url, model = os.environ.get("TASTEFIT_LLM_BASE_URL"), os.environ.get("TASTEFIT_LLM_MODEL")
        return cls(url, model, os.environ.get("TASTEFIT_LLM_API_KEY")) if url and model else None

    def chat(self, system: str, user: str, max_tokens: int = 600) -> str:
        body = {"model": self.model, "temperature": 0, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "chat_template_kwargs": {"enable_thinking": False}}  # vLLM에서 Qwen 생각 모드 끔. 모르는 서버는 무시한다
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _json_in(text: str):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------- 요청 해석(규칙)
AXIS_RE = {
    "salty": r"짠\s*맛|짜[게고지운다요]|짜$|짭짤|간이|간을|간은|간도|염도|나트륨|염분|싱겁|싱거|소금\s*맛|소금기",
    "sweet": r"단\s*맛|달[게고지아다]|달$|달콤|달달|달짝|당도|당분|당류",
    "umami": r"감칠|풍미|깊은\s*맛",
    "sour": r"신\s*맛|시[게큼]|새콤|새큼|산미|시큼|상큼",
    "bitter": r"쓴\s*맛|쓰[게고]|씁쓸|쌉싸름",
}
LEVER_ING = {"salty": r"간장|소금|된장|고추장|액젓|굴소스|쌈장|춘장", "sweet": r"설탕|꿀|물엿|올리고당|시럽|조청"}
DOWN_RE = r"덜|줄[여이었일]|줄게|낮[춰추게아]|약하|약화|약해|싱겁|싱거|적게|연하|순하|내려|감소|담백|않게|안\s|절반"
UP_RE = r"더|올려|올리|높[여이게]|세[게지]|강하|강화|진하|살려|살리|풍부|늘[려리]|키워|짜게|달게|새콤하게|시게|짭짤하게|달콤하게"
KEEP_RE = r"그대로|유지|바꾸지\s*말|바꾸지\s*않|변하지|건드리지"
SMALL1_RE = r"아주\s*(조금|살짝|약간)"
SMALL_RE = r"조금|살짝|약간|한\s*단계|소폭"
LARGE_RE = r"훨씬|확\s|많이|크게|대폭|두\s*단계|아주|매우|엄청|확실히|절반"
PCT_RE = r"(\d+(?:\.\d+)?)\s*(?:%|퍼센트|프로)"
CAP_RE = r"염도[가는를은]?\s*(\d+(?:\.\d+)?)\s*%\s*[를을]?\s*(?:넘지|이하|미만|아래|안으로|까지)"
EXCL_RE = r"빼|넣지\s*않|넣지\s*말|없이|제외|쓰지\s*않|쓰지\s*말|추가하지\s*않|더하지\s*않"
SPLIT_RE = r",|그리고|하되|되\s|지만|면서|(?<=[가-힣])고\s"
NO_SWAP_RE = r"(다른\s*재료로|대체)\S*\s*(바꾸지|대체하지|하지)\s*않"


def _mentions(name: str, clause: str) -> bool:
    if len(name) == 1:  # '밥', '파'처럼 한 글자 재료는 낱말로 나올 때만
        return re.search(rf"(?<![가-힣]){name}(?=\s|[은는이가을를과와도만의양]|$)", clause) is not None
    return name in clause or name in clause.replace(" ", "")


def rule_parse(text: str, ingredient_names: list[str], addition_names: list[str], swap_names: list[str]) -> dict | None:
    """한국어 맛 요청 → TargetSpec 자료. 맛도 제약도 못 찾으면 None(LLM에 넘긴다)."""
    t = re.sub(r"\s+", " ", text.strip())
    changes, fixed, excluded, cap = {}, [], [], None
    m = re.search(CAP_RE, t)
    if m:
        cap = float(m.group(1))
        t = t[:m.start()] + t[m.end():]
    no_swap = bool(re.search(NO_SWAP_RE, t))
    names = sorted(set(ingredient_names) | set(addition_names), key=len, reverse=True)
    found = no_swap or cap is not None
    for c in (x.strip() for x in re.split(SPLIT_RE, t)):
        if not c:
            continue
        hit = [n for n in names if _mentions(n, c)]
        if "버섯" in c:  # '버섯을 넣지 않고' → 버섯이 든 재료 모두(표고버섯가루 포함)
            hit += [n for n in names if "버섯" in n and n not in hit]
        axes = sorted({a for a, p in AXIS_RE.items() if re.search(p, c)}, key=lambda a: re.search(AXIS_RE[a], c).start())
        if hit and re.search(EXCL_RE, c):
            excluded += [n for n in hit if n not in excluded]
            found = True
        elif hit and not axes and re.search(r"그대로|고정|유지|건드리지", c):
            fixed += [n for n in hit if n not in fixed]
            found = True
        if not axes:  # '간장을 절반으로 줄여'처럼 양념 이름만 있을 때
            axes = [a for a, p in LEVER_ING.items() if re.search(p, c) and re.search(DOWN_RE, c) and not re.search(EXCL_RE, c)]
        if not axes:
            if "맛" in c and re.search(KEEP_RE, c):
                found = True  # '기존 맛을 그대로' → 바꿀 맛 없음
            continue
        found = True
        sign = -1 if re.search(DOWN_RE, c) else 1 if re.search(UP_RE, c) else 0 if re.search(KEEP_RE, c) else None
        if sign is None:
            continue
        p = re.search(PCT_RE, c)
        size = (float(p.group(1)) / 100 if p else 0.10 if re.search(SMALL1_RE, c) else 0.15 if re.search(SMALL_RE, c)
                else 0.30 if re.search(LARGE_RE, c) else DEFAULT_CHANGE)
        for a in axes:
            if sign == 0:
                changes.setdefault(a, 0.0)
            else:
                changes[a] = round(sign * min(size, 0.9), 4)
    if no_swap:
        excluded += [n for n in swap_names if n not in excluded]
    if not found:
        return None
    return {"changes": changes, "fixed_ingredients": [n for n in fixed if n not in excluded],
            "excluded_ingredients": excluded, "max_salinity_pct": cap}


LLM_REQ_SYSTEM = ("사용자의 맛 요청을 JSON 하나로 바꿔라. 형식: {\"changes\": {\"salty\": -0.2}, \"fixed_ingredients\": [], "
                  "\"excluded_ingredients\": [], \"max_salinity_pct\": null}. 맛 이름은 sweet, salty, sour, bitter, umami만 쓴다. "
                  "변화율은 -0.5~0.5이고 '조금'은 0.15, '많이'는 0.3, 말이 없으면 0.2다. 재료 이름은 주어진 목록에 있는 것만 쓴다.")


# ---------------------------------------------------------------- 연결 모듈
class Bridge:
    def __init__(self, bundle: dict, reference: str | None = None, llm: "LLM | None | bool" = None):
        self.bundle = bundle
        self.reference = bundle["reference"][reference or bundle.get("default_reference", "demo10")]
        self.per100 = {n: p["per_100g"] for n, p in bundle["ingredient_master"].items()}
        self.per100[_WATER] = dict.fromkeys(["sodium_mg", "sugars_g", "free_glutamate_mg", "imp_mg", "gmp_mg", "organic_acids_g"], 0.0)
        self.substitutions = {k: tuple(v) for k, v in bundle["substitutions"].items()}
        self.addition_by_axis = dict(bundle["additions"])
        self.llm = LLM.from_env() if llm is None else (llm or None)
        self._last_original_steps: list[str] = []
        self._last_original_items: dict[str, float] = {}

    @classmethod
    def load(cls, path: str, **kw) -> "Bridge":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f), **kw)

    # ---- 계산기(src/kr_calc.vector와 같은 식) ----
    def values(self, items) -> dict:
        """items: [(이름, g)] → 요리 100 g당 나트륨(mg)·당류(g)·EUC·유기산(g), 총량, 성분 모르는 질량 비율."""
        tot, s, unknown = 0.0, [0.0] * 6, 0.0
        for name, grams in items:
            p = self.per100.get(name)
            tot += grams
            if p is None:
                unknown += grams
                continue
            if p["sodium_mg"] is None or p["sugars_g"] is None:
                unknown += grams
            for k, key in enumerate(["sodium_mg", "sugars_g", "free_glutamate_mg", "imp_mg", "gmp_mg", "organic_acids_g"]):
                s[k] += grams * (p[key] or 0.0) / 100
        if tot <= 0:
            return {"salty": 0.0, "sweet": 0.0, "umami": 0.0, "sour": 0.0, "mass": 0.0, "unknown_share": 1.0}
        na, sugar, glu, imp, gmp, acid = (x / tot * 100 for x in s)
        g, i, m = glu / 1000, imp / 1000, gmp / 1000
        return {"salty": na, "sweet": sugar, "umami": g + 1218 * g * (i + 2.3 * m), "sour": acid, "mass": tot,
                "unknown_share": unknown / tot}

    @staticmethod
    def _items(recipe) -> list[tuple[str, float]]:
        return [(i["name"], float(i["grams"])) for i in _plain(recipe)["ingredients"]]

    def taste_dict(self, recipe) -> dict:
        v = self.values(self._items(recipe))
        miss = v["unknown_share"]
        note = "성분표·문헌표 계산" + (f"(성분 모르는 재료 {miss:.0%})" if miss > 0.005 else "")
        ratios = {a: (v[a] / self.reference[a]["value"]) if a in CALC and self.reference[a]["value"] else None for a in AXES}
        return {"ratios": ratios, "confidence": {a: note if a in CALC else "계산하지 않음" for a in AXES},
                "salinity_pct": v["salty"] * 2.54 / 1000, "sugars_g_per_100g": v["sweet"], "missing_mass_fraction": miss}

    def contrib_dict(self, recipe) -> dict:
        items = self._items(recipe)
        out = {a: {} for a in AXES}
        for a, key in [("salty", "sodium_mg"), ("sweet", "sugars_g"), ("sour", "organic_acids_g")]:
            amt = {n: g * ((self.per100.get(n) or {}).get(key) or 0.0) for n, g in items}
            tot = sum(amt.values())
            out[a] = {n: x / tot for n, x in amt.items() if x > 0} if tot > 0 else {}
        full = self.values(items)["umami"]
        drops = {}
        for k, (n, g) in enumerate(items):  # 그 재료의 감칠 성분만 뺐을 때 줄어드는 EUC(같은 무게의 물로 바꿔 농도 기준 유지)
            rest = [(mm, h) for j, (mm, h) in enumerate(items) if j != k] + [(_WATER, g)]
            drops[n] = max(0.0, full - self.values(rest)["umami"]) if full > 0 else 0.0
        tot = sum(drops.values())
        out["umami"] = {n: x / tot for n, x in drops.items() if x > 0} if tot > 0 else {}
        return out

    # ---- 요청 해석 ----
    def target_dict(self, request: str, recipe) -> dict:
        names = [n for n, _ in self._items(recipe)]
        swaps = [alt for n in names for alt in self.substitutions.get(n, ())]
        spec = rule_parse(request, names, list(self.addition_by_axis.values()), swaps)
        if spec is None and self.llm:
            raw = _json_in(self.llm.chat(LLM_REQ_SYSTEM, f"재료: {', '.join(names)}\n요청: {request}", 300)) or {}
            cap = raw.get("max_salinity_pct")
            spec = {"changes": {a: max(-0.9, min(0.9, float(x))) for a, x in (raw.get("changes") or {}).items()
                                if a in AXES and isinstance(x, (int, float))},
                    "fixed_ingredients": [n for n in raw.get("fixed_ingredients") or [] if n in names],
                    "excluded_ingredients": [n for n in raw.get("excluded_ingredients") or [] if n in names],
                    "max_salinity_pct": cap if isinstance(cap, (int, float)) else None}
        if spec is None:
            raise ValueError("요청에서 바꿀 맛을 찾지 못했어요. 예: '조금 덜 짜게', '감칠맛은 더'")
        return spec

    def additions_for(self, recipe, target) -> dict:
        """파이프라인 D와 같은 규칙: 올리는 맛마다 그 맛의 재료 하나를, 총량의 10%까지."""
        t = _plain(target)
        mass = sum(g for _, g in self._items(recipe))
        excluded = set(t.get("excluded_ingredients") or [])
        return {self.addition_by_axis[a]: 0.1 * mass for a, x in t["changes"].items()
                if x and x > 0 and a in self.addition_by_axis and self.addition_by_axis[a] not in excluded}

    # ---- 글쓰기와 검사 ----
    def write_dict(self, original, result, feedback=()) -> dict:
        o, r = _plain(original), _plain(result)
        self._last_original_steps = list(o.get("steps") or [])
        self._last_original_items = {i["name"]: float(i["grams"]) for i in o["ingredients"]}
        before = {i["name"]: i["grams"] for i in o["ingredients"]}
        after = {i["name"]: i["grams"] for i in r["ingredients"]}
        swaps = {a: b for a, b in r.get("substitutions") or []}
        steps = []
        for s in o.get("steps") or []:
            for a, b in swaps.items():
                s = s.replace(a, b)
            steps.append(s)
        added = [n for n in after if n not in before and n not in swaps.values()]
        removed = [n for n in before if n not in after and n not in swaps]
        steps += [f"마지막에 {n} {_eul(_g(after[n]))} 넣고 고루 섞어요." for n in added]
        if removed:
            steps.append(f"{_eun(', '.join(removed))} 넣지 않아요.")
        if self.llm and steps:
            steps = self._polish_steps(o, steps, swaps, added, removed, feedback) or steps
        reasons = [f"{_eul(a)} {_ro(b + ' ' + _g(after.get(b, 0)))} 바꿨어요(나트륨이 적은 제품)." for a, b in swaps.items()]
        reasons += [f"{_eul(n)} {_g(before[n])}에서 {_ro(_g(g))} 조절했어요." for n, g in after.items()
                    if n in before and abs(g - before[n]) > 0.005]
        reasons += [f"{_eul(n + ' ' + _g(after[n]))} 더했어요." for n in added]
        reasons += [f"{_eul(n)} 뺐어요." for n in removed]
        v0, v1 = self.values(list(before.items())), self.values(list(after.items()))
        for a in CALC:
            if v0[a] > 1e-9 and abs(v1[a] / v0[a] - 1) >= 0.01:
                nm, unit = UNIT[a]
                reasons.append(f"{KO[a]}({nm}): 요리 100 g당 {v0[a]:.3g}{unit} → {v1[a]:.3g}{unit} ({v1[a] / v0[a] - 1:+.0%}, 계산값)")
        name = o["name"] if o["name"].endswith("(조정)") else f"{o['name']} (조정)"
        recipe = {"name": name, "recipe_id": f"{o.get('recipe_id') or 'recipe'}-adjusted",
                  "ingredients": [{"name": i["name"], "amount": i.get("amount") or _g(i["grams"]), "grams": i["grams"],
                                   "amount_source": i.get("amount_source") or "조정 결과"} for i in r["ingredients"]],
                  "steps": steps}
        return {"recipe": recipe, "reasons": reasons}

    def _polish_steps(self, o, steps, swaps, added, removed, feedback) -> list[str] | None:
        sys_msg = ("조리 순서를 자연스럽게 다듬어라. 재료 이름과 g 숫자는 주어진 그대로 쓰고 새 재료나 숫자를 만들지 마라. "
                   "답은 JSON {\"steps\": [\"...\"]}만 쓴다.")
        user = (f"요리: {o['name']}\n바꾼 재료: {json.dumps(swaps, ensure_ascii=False)}\n더한 재료: {added}\n뺀 재료: {removed}\n"
                f"지금 순서: {json.dumps(steps, ensure_ascii=False)}" + (f"\n고칠 점: {list(feedback)}" if feedback else ""))
        try:
            out = _json_in(self.llm.chat(sys_msg, user, 700)) or {}
        except Exception:  # LLM 서버가 없거나 실패하면 틀 문장을 쓴다
            return None
        new = [s for s in out.get("steps") or [] if isinstance(s, str) and s.strip()]
        return new or None

    def check_list(self, writeup, result) -> list[str]:
        """글이 계산 결과와 맞는지 본다. 문제가 없으면 빈 목록."""
        w, r = _plain(writeup), _plain(result)
        issues = []
        wi = {i["name"]: float(i["grams"]) for i in w["recipe"]["ingredients"]}
        ri = {i["name"]: float(i["grams"]) for i in r["ingredients"]}
        if set(wi) != set(ri):
            issues.append(f"재료 목록이 계산 결과와 달라요(빠짐 {sorted(set(ri) - set(wi))}, 더해짐 {sorted(set(wi) - set(ri))}).")
        issues += [f"{n}의 중량이 계산 결과({_g(ri[n])})와 달라요." for n in set(wi) & set(ri)
                   if abs(wi[n] - ri[n]) > max(0.01, 0.005 * ri[n])]
        steps = " ".join(w["recipe"].get("steps") or [])
        issues += [f"조리 순서에 바꾼 재료 {b}가 없어요." for _, b in r.get("substitutions") or [] if b not in steps]
        before = set()
        for s in self._last_original_steps:
            before |= set(re.findall(r"\d+(?:\.\d+)?", s))
        allowed = before | {f"{x:.2f}".rstrip("0").rstrip(".") for x in ri.values()}
        new_nums = {x for x in re.findall(r"(\d+(?:\.\d+)?)\s*g", steps)} - allowed
        if new_nums:
            issues.append(f"조리 순서에 계산 결과에 없는 중량이 있어요: {sorted(new_nums)} g")
        reasons = " ".join(w.get("reasons") or [])
        orig = self._last_original_items  # write_recipe에서 본 원래 재료(없으면 이 검사는 건너뛴다)
        changed = {n for n in ri if orig and (n not in orig or abs(ri[n] - orig[n]) > 0.005)}
        changed |= {a for a, _ in r.get("substitutions") or []} | {n for n in orig if n not in ri}
        issues += [f"설명에 {n}의 변화가 없어요." for n in sorted(changed) if n not in reasons]
        return issues

    # ---- 팀원 contracts 형식(dataclass) ----
    def taste_vector(self, recipe):
        C = _contracts()
        d = self.taste_dict(recipe)
        return C.TasteVector({C.Axis(a): x for a, x in d["ratios"].items()}, {C.Axis(a): x for a, x in d["confidence"].items()},
                             d["salinity_pct"], d["sugars_g_per_100g"], d["missing_mass_fraction"])

    def contributions(self, recipe):
        C = _contracts()
        return {C.Axis(a): shares for a, shares in self.contrib_dict(recipe).items()}

    def parse_request(self, request: str, recipe):
        C = _contracts()
        d = self.target_dict(request, recipe)
        return C.TargetSpec({C.Axis(a): x for a, x in d["changes"].items()}, tuple(d["fixed_ingredients"]),
                            tuple(d["excluded_ingredients"]), d["max_salinity_pct"])

    def write_recipe(self, original, result, feedback=()):
        C = _contracts()
        d = self.write_dict(original, result, feedback)
        return C.RecipeWriteup(self._recipe_dc(d["recipe"]), tuple(d["reasons"]))

    def check_recipe(self, writeup, result) -> tuple[str, ...]:
        return tuple(self.check_list(writeup, result))

    def _recipe_dc(self, r: dict):
        C = _contracts()
        return C.RecipeDraft(r["name"], tuple(C.IngredientAmount(i["name"], i["amount"], float(i["grams"]), i["amount_source"])
                                              for i in r["ingredients"]), tuple(r.get("steps") or ()), r.get("recipe_id", ""))

    def master(self):
        C = _contracts()
        return {n: C.IngredientProfile(p["per_100g"], p.get("unit_grams") or {}, tuple(p["quantity_ratio_bounds"]), p.get("sources") or {})
                for n, p in self.bundle["ingredient_master"].items()}

    def recipes(self, demo: bool = True):
        keep = set(self.bundle["demo_recipe_ids"]) if demo else None
        return tuple(self._recipe_dc(r) for r in self.bundle["recipes"] if keep is None or r["recipe_id"] in keep)

    # ---- 팀원 adapters.JsonTeammateAdapter(call)용 ----
    def call(self, name: str, payload: dict) -> dict:
        if name == "parse_recipe":
            return self.parse_recipe_dict(payload["text"])
        if name == "taste_vector":
            return self.taste_dict(payload["recipe"])
        if name == "parse_request":
            return self.target_dict(payload["request"], payload["recipe"])
        if name == "write_recipe":
            return self.write_dict(payload["original"], payload["result"], tuple(payload.get("feedback") or ()))
        if name == "check_recipe":
            return {"issues": self.check_list(payload["writeup"], payload["result"])}
        raise ValueError(f"모르는 함수: {name}")

    def parse_recipe_dict(self, text: str) -> dict:
        """'재료 이름 숫자g' 꼴을 읽는다(식약처 레시피 글 형식). 숫자가 없는 긴 줄은 조리 순서로 본다."""
        items, steps, title = {}, [], None
        for line in str(text).splitlines():
            line = line.strip()
            if not line:
                continue
            found = re.findall(r"([가-힣A-Za-z][가-힣A-Za-z ]*?)\s*(\d+(?:\.\d+)?)\s*(kg|g|ml|L)\b", line)
            for n, num, unit in found:
                n = re.sub(r"[^가-힣a-zA-Z]", "", n)
                g = float(num) * (1000 if unit.lower() in ("kg", "l") else 1)
                if n and g > 0:
                    items[n] = items.get(n, 0.0) + g
            if not found:
                if title is None and len(line) <= 30:
                    title = line
                elif len(line) >= 6:
                    steps.append(re.sub(r"^\d+[.)]\s*", "", line))
        if not items:
            raise ValueError("재료와 중량(g)을 찾지 못했어요. 예: '간장 15g, 설탕 5g'")
        return {"name": title or "입력한 레시피", "recipe_id": "user-input",
                "ingredients": [{"name": n, "amount": _g(g), "grams": g, "amount_source": "사용자 입력"} for n, g in items.items()],
                "steps": steps}
