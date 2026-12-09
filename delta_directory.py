# -*- coding: utf-8 -*-
"""
delta_directory.py
بيانات هيئة التدريس وأماكن المعهد (عام 2026/2027) + البحث فيها بالمكتبات المدمجة بس.
المكتبات المستخدمة: re و difflib فقط (مفيش أي تثبيت).

الاستخدام:
    from delta_directory import directory_answer
    reply = directory_answer("فين معمل الكيمياء؟")   # نص الإجابة، أو None لو مفيش تطابق
"""
import re
from difflib import SequenceMatcher

# ══════════════════════════════════════════════════════════════
#  1) البيانات
# ══════════════════════════════════════════════════════════════
B1, B2 = "المبنى الأول", "المبنى الثاني"

# الأقسام: اسم القسم + رئيس القسم (من ملف أماكن الأقسام) 
DEPARTMENTS = {
    "comm":  {"label": "الاتصالات والإلكترونيات", "head": "مروة متولي"},
    "basic": {"label": "العلوم الأساسية",          "head": None},
    "civil": {"label": "الهندسة المدنية",          "head": "باسم اوسامي"},
    "arch":  {"label": "الهندسة المعمارية",        "head": "رشا علي"},
}

# كلمات بيكتبها الطالب علشان يقصد القسم (بعد التوحيد)
DEPT_WORDS = {
    "comm":  {"اتصالات", "الكترونيات", "كهرباء"},
    "basic": {"اساسيه", "اعدادي", "اعداديه"},
    "civil": {"مدني", "مدنيه"},
    "arch":  {"عماره", "معماري", "معماريه"},
}

# هيئة التدريس: (الاسم، الدرجة، الحالة، الوظيفة الإدارية)  — حسب بيان 2026/2027
_P, _AP, _L = "أستاذ", "أستاذ مساعد", "مدرس"
FACULTY = {
    "comm": [
        ("محمد أحمد محمد سعيد",            _P,  "منتدب كليًا", "عميد المعهد"),
        ("مروة متولي عبده عيد",            _AP, "معين",        "رئيسة قسم الاتصالات والإلكترونيات"),
        ("شيرين حسن علي عبد العزيز",       _AP, "معين",        None),
        ("السيد محمد توفيق القناوي",       _AP, "معين",        None),
        ("ريهام علي محمود عرنوس",          _AP, "معين",        None),
        ("شيماء عطية حسين عطية",           _AP, "معين",        None),
        ("لبنى عبد العزيز عثمان فوزي",     _L,  "معين",        None),
        ("أحمد كمال عبد السلام",           _L,  "معين",        None),
        ("محمد عبد العزيز أحمد الطوخي",    _L,  "معين",        None),
        ("سلمى رزق محمد علي",              _L,  "معين",        None),
        ("آلاء مصطفى محمد الجرايحي",       _L,  "معين",        None),
    ],
    "basic": [
        ("السيد محمد حسن حسن",             _AP, "معين",        "وكيل المعهد"),
        ("فاطمة زيدان المتولي المتولي",    _AP, "معين",        None),
        ("إيهاب مصطفى محمد محمد",          _AP, "معين",        None),
        ("منى أحمد عوض سليمان",            _AP, "معين",        None),
        ("محمد إبراهيم يوسف شحاته",        _L,  "معين",        None),
        ("محمد جمعة محمد المحجوب",         _L,  "معين",        None),
        ("هاني عبد الهادي عبد الرحمن",     _L,  "معين",        None),
        ("حمدي عبد الحميد علي عمارة",      _L,  "معين",        None),
        ("إحسان هانئ محمد نصر",            _L,  "معين",        None),
    ],
    "civil": [
        ("منال حسن محمد جاد",              _AP, "معين",        "وكيلة المعهد"),
        ("هناء محمد عبد الحليم",           _AP, "معين",        None),
        ("باسم اوسامي سعيد راجح",          _AP, "معين",        "رئيس قسم الهندسة المدنية"),
        ("شيرين عثمان أحمد شقدف",          _AP, "معين",        None),
        ("إسلام علي محمود السيد",          _AP, "معين",        None),
        ("رأفت محمد عبد الحميد مرسي",      _L,  "معين",        None),
        ("أحمد هانئ زكي المصري",           _L,  "معين",        None),
        ("إيمان مجدي إبراهيم يوسف",        _L,  "معين",        None),
        ("رغدة ساهر رأفت إبراهيم",         _L,  "معين",        None),
        ("سميرة محمد حسنين أحمد",          _L,  "معين",        None),
        ("هشام عزت محمد عبد الغني",        _L,  "معين",        None),
        ("هلال عزت هلال محمد",             _L,  "معين",        None),
        ("جالا عصمت منير الغريب",          _L,  "معين",        None),
        ("ريهام إبراهيم حامد محمود خليفة", _L,  "معين",        None),
        ("بسمة فوزي أمين الشحات",          _L,  "معين",        None),
        ("سارة السيد عبد الغني المتولي",   _L,  "معين",        None),
    ],
    "arch": [
        ("رشا علي حسن العشماوي",           _AP, "منتدب كليًا", "رئيسة قسم الهندسة المعمارية"),
        ("هبة محمد حامد محمد",             _L,  "معين",        None),
        ("نورا محمد أحمد المتولي",         _L,  "معين",        None),
        ("كريستين عزت دانيال",             _L,  "معين",        None),
        ("رغدة عبد القادر محمود",          _L,  "معين",        None),
    ],
}

# مكاتب أعضاء هيئة التدريس: (جزء مميز من الاسم الكامل) -> المكان
OFFICES = {
    "مروة متولي": f"{B1} - الدور الثاني علوي",
    "السيد أبو الليف": f"{B1} - الدور الثاني علوي",     # مش موجود في بيان هيئة التدريس
    "حمدي عبد الحميد": f"{B1} - الدور الثاني علوي",
    "إحسان هانئ": f"{B1} - الدور الأول علوي",
    "محمد عبد العزيز أحمد الطوخي": f"{B1} - الدور الأول علوي",
    "هشام عزت": f"{B1} - الدور الأول علوي",
    "هاني عبد الهادي": f"{B1} - الدور الثالث علوي",
    "رأفت محمد": f"{B1} - الدور الثالث علوي",
    "محمد إبراهيم يوسف": f"{B1} - الدور الثالث علوي",
    "محمد جمعة": f"{B1} - الدور الثالث علوي",
    "سلمى رزق": f"{B1} - الدور الثالث علوي",
    "منى أحمد عوض": f"{B2} - الدور الأول علوي",
    "آلاء مصطفى": f"{B2} - الدور الأول علوي",
    "شيماء عطية": f"{B2} - الدور الأول علوي",
    "فاطمة زيدان": f"{B2} - الدور الأول علوي",
    "شيرين حسن": f"{B2} - الدور الأول علوي",
    "رغدة ساهر": f"{B2} - الدور الأول علوي",
    "منال حسن": f"{B1} - الدور الثاني علوي",
}

# أشخاص من بره هيئة التدريس
EXTRA_PEOPLE = [
    {"name": "حاتم خليفة", "prefix": "م.", "role": "رئيس مجلس الإدارة", "dept": None,
     "office": f"{B1} - الدور الثاني علوي"},
    {"name": "السيد أبو الليف", "prefix": "د.", "role": None, "dept": None,
     "office": OFFICES["السيد أبو الليف"]},
]

# الأماكن: الاسم -> (المكان، [أسماء تانية])
PLACES = {
    "قسم العمارة": (f"{B1} - الدور الأخير", ["قسم الهندسة المعمارية"]),
    "معمل الكيمياء": (f"{B1} - الدور الثاني علوي", []),
    "معمل الفيزياء": (f"{B1} - الدور الأول علوي", []),
    "معمل الإلكترونيات": (f"{B1} - الدور الأول علوي", []),
    "معمل حاسب (أ)": (f"{B1} - الدور الثاني علوي", ["معمل كمبيوتر أ"]),
    "معمل حاسب (ب)": (f"{B2} - الدور الأول علوي", ["معمل كمبيوتر ب"]),
    "معمل ميكانيكا الجوامد": (f"{B2} - الدور الأرضي", ["معمل الجوامد", "معمل ميكانيكا"]),
    "معمل مقاومة وخواص المواد": (f"{B2} - الدور الأرضي", ["معمل خواص المواد", "معمل المواد", "معمل مقاومة المواد"]),
    "صالة رسم 1": (f"{B2} - الدور الأول علوي", []),
    "صالة رسم 2": (f"{B2} - الدور الثاني علوي", []),
    "قاعة 3": (f"{B2} - الدور الأول علوي", []),
    "قاعة 4": (f"{B2} - الدور الثاني علوي", []),
    "قاعة 5": (f"{B2} - الدور الثاني علوي", []),
    "قاعة 6": (f"{B2} - الدور الثاني علوي", []),
    "قاعة 7": (f"{B2} - الدور الثاني علوي", []),
    "قاعة 8": (f"{B2} - الدور الثاني علوي", []),
    "قاعة 9": (f"{B2} - الدور الثالث علوي (الأخير)", []),
    "قاعة 10": (f"{B2} - الدور الثالث علوي (الأخير)", []),
    "قاعة 11": (f"{B2} - الدور الثالث علوي (الأخير)", []),
    "قاعة 12": (f"{B2} - الدور الثالث علوي (الأخير)", []),
    "مدرج 1": (f"{B2} - الدور الثالث علوي (الأخير)", []),
    "مدرج 2": (f"{B2} - الدور الثالث علوي (الأخير)", []),
    "مدرج 12": (f"{B1} - الدور الثالث علوي", []),
    "مدرج 13": (f"{B1} - الدور الرابع علوي", []),
    "مدرج 407": (f"{B1} - الدور الثالث علوي", []),
    "قاعة 507": (f"{B1} - الدور الرابع علوي", []),
    "مدرج 512": (f"{B1} - الدور الرابع علوي", []),
    "الكنترول": (f"{B1} - الدور الثالث علوي", []),
    "مكتب العميد": (f"{B1} - الدور الثاني علوي", []),
    "المكتبة": (f"{B1} - الدور الأرضي", []),
    "الخزنة": (f"{B1} - الدور الأرضي", ["الخزينة"]),
    "شؤون الطلاب": (f"{B2} - الدور الأرضي", ["شئون الطلاب", "شون الطلاب", "شؤن الطلاب", "شئون الطلبة"]),
    "مكاتب المعيدين": (f"{B1}: الدور الأول علوي. {B2}: الدور الأول والثاني والثالث علوي", []),
}

# ══════════════════════════════════════════════════════════════
#  2) أدوات التوحيد والمطابقة (re + difflib)
# ══════════════════════════════════════════════════════════════
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_PLURALS = {"مدرجات": "مدرج", "قاعات": "قاعه", "معامل": "معمل", "مكاتب": "مكتب",
            "دكاتره": "دكتور", "دكاتر": "دكتور", "مدرسين": "مدرس", "مدرسون": "مدرس",
            "مساعدين": "مساعد", "مساعدون": "مساعد", "اساتذه": "استاذ", "رؤساء": "رئيس"}


def norm(text):
    """توحيد الإملاء العربي: أ/إ/آ→ا، ة→ه، ى→ي، حذف التشكيل والرموز."""
    t = re.sub(r"[\u064B-\u0652\u0640]", "", text.lower().translate(_DIGITS))
    t = re.sub("[أإآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي").replace("ء", "")
    t = t.replace("شيون", "شوون")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t)).strip()


_PLURALS = {norm(k): norm(v) for k, v in _PLURALS.items()}


def tokens(text):
    out = []
    for w in norm(text).split():
        if w.startswith("ال") and len(w) > 4:
            w = w[2:]
        out.append(_PLURALS.get(w, w))
    return out


def same(a, b, minlen=4):
    """نفس الكلمة؟ (تطابق تام أو قريب جدًا للكلمات الطويلة)"""
    if a == b:
        return True
    if a.isdigit() or b.isdigit() or min(len(a), len(b)) < minlen:
        return False
    return SequenceMatcher(None, a, b).ratio() >= 0.84


def has(q, words):
    return any(tokens(w)[0] in q for w in words if tokens(w))


# ══════════════════════════════════════════════════════════════
#  3) بناء الفهرس من القواميس
# ══════════════════════════════════════════════════════════════
def S(*words):
    """مجموعة كلمات بعد التوحيد (نفس شكل كلمات السؤال)."""
    return {t for w in words for t in tokens(w)}


_PREFIX = {_P: "أ.د.", _AP: "أ.م.د.", _L: "د."}
PEOPLE = []
for _d, _rows in FACULTY.items():
    for _name, _rank, _status, _role in _rows:
        _nt = tokens(_name)
        _office = next((o for k, o in OFFICES.items() if all(any(same(w, x, 6) for x in _nt) for w in tokens(k))), None)
        PEOPLE.append({"name": _name, "prefix": _PREFIX[_rank], "rank": _rank, "dept": _d,
                       "status": _status, "role": _role, "office": _office})
PEOPLE += [dict(p, rank=None, status=None) for p in EXTRA_PEOPLE]
for _p in PEOPLE:
    _p["toks"] = tokens(_p["name"])
    if _p["role"] == "عميد المعهد":
        _p["office"] = PLACES["مكتب العميد"][0]

# الكلمات المنتشرة في أسماء كتير (محمد، علي، حسن...) نعتبرها ضعيفة
_freq = {}
for _p in PEOPLE:
    for _t in set(_p["toks"]):
        _freq[_t] = _freq.get(_t, 0) + 1
WEAK = {t for t, c in _freq.items() if c >= 4}

PLACE_INDEX = []   # (الاسم الأصلي، المكان، tokens)
for _n, (_loc, _alts) in PLACES.items():
    for _s in [_n] + _alts:
        PLACE_INDEX.append((_n, _loc, tokens(_s)))

DEPT_TOK = {k: S(*v) for k, v in DEPT_WORDS.items()}
TYPES = S("قاعة", "مدرج", "معمل", "صالة", "قسم", "مكتب")
TITLE = S("دكتور", "دكتورة", "د", "استاذ", "استاذة", "ام", "م", "مهندس", "مهندسة", "مدرس")
CUE = S("دكتور", "دكتورة", "د", "استاذ", "استاذة", "مكتب", "مكتبه")
WHERE_W = S("فين", "اين", "مكان", "مكانه", "مكانها", "موقع", "اروح", "اوصل", "طابق", "دور")
TINY = S("يا", "باشا", "لو", "سمحت", "من", "فضلك")
# كلمات حشو مسموحة جوه سؤال عن شخص أو مكان
FILL = S("يا", "باشا", "بيه", "غالي", "معلم", "بوت", "لو", "سمحت", "من", "فضلك", "ممكن", "عايز", "عاوز", "عايزه",
         "محتاج", "محتاجه", "اعرف", "قولي", "قوللي", "تقولي", "عرفني", "ازاي", "اوصل", "اروح", "انا", "في", "ده",
         "دي", "كده", "عن", "ولا", "او", "هو", "هي", "هل", "ما", "ماذا", "مين", "ايه", "اسم", "بتاع", "بتاعه",
         "هنا", "معهد", "قسم", "فين", "اين", "مكان", "مكانه", "مكانها", "موقع", "مكتب", "مكتبه", "طابق", "دور",
         "درجته", "درجه", "وظيفته", "وظيفه", "لقبه", "شغلته", "بيشتغل", "تخصص") | TITLE
LIST_W = S("اعضاء", "هيئة", "تدريس", "استاذ", "مدرس", "مساعد", "اسماء", "قائمة", "كام", "عدد", "كل", "دكتور")
ROLE_W = S("عميد", "وكيل", "وكيلة", "رئيس", "رئيسة", "مجلس", "اداره", "قسم")


def _dept_of(t):
    if t == "عمره":                  # "المعهد عمره كام" مش قصده قسم العمارة
        return None
    for key, words in DEPT_TOK.items():
        if any(same(t, w) for w in words):
            return key
    return None


def _show(p):
    return f"{p['prefix']} {p['name']}"


def _profile(p):
    bits = []
    if p["rank"]:
        bits.append(p["rank"])
    if p["dept"]:
        bits.append("بقسم " + DEPARTMENTS[p["dept"]]["label"])
    line = _show(p) + (" — " + " ".join(bits) if bits else "")
    if p["status"] == "منتدب كليًا":
        line += " (منتدب كليًا)"
    if p["role"]:
        line += f"، {p['role']}"
    line += "."
    if p["office"]:
        line += f"\nالمكتب: {p['office']}."
    return line


# ══════════════════════════════════════════════════════════════
#  4) المحرك: السؤال → الإجابة
#  القاعدة: الكود بيجاوب بس لو *كل* كلمات السؤال مفهومة (اسم/مكان/كلمة حشو).
#  لو فيه كلمة غريبة بيرجع None والبوت يكمل بالبحث العادي.
# ══════════════════════════════════════════════════════════════
def _roles(q, dept, office_q):
    left = [t for t in q if t not in FILL and t not in ROLE_W and _dept_of(t) is None]
    if left:
        return None
    if "عميد" in q:
        holders = [p for p in PEOPLE if p["role"] and "عميد" in p["role"]]
    elif "وكيل" in q or "وكيله" in q:
        holders = [p for p in PEOPLE if p["role"] and "وكيل" in p["role"]]
    elif "رييس" in q or "رييسه" in q:
        if "مجلس" in q or "اداره" in q:
            holders = [p for p in PEOPLE if p["role"] == "رئيس مجلس الإدارة"]
        elif dept:
            holders = [p for p in PEOPLE if p["dept"] == dept and p["role"] and p["role"].startswith("رئيس")]
            if not holders:
                return f"اسم رئيس قسم {DEPARTMENTS[dept]['label']} مش موجود في البيانات اللي معايا."
        elif "قسم" in q:
            holders = [p for p in PEOPLE if p["role"] and p["role"].startswith("رئيس") and "قسم" in p["role"]]
        else:
            return None
    else:
        return None
    if not holders:
        return None
    if len(holders) == 1:
        p = holders[0]
        if office_q:
            return f"مكتب {_show(p)} ({p['role']}): " + (p["office"] or "مش متسجل عندي") + "."
        return f"{p['role']}: {_show(p)}."
    if office_q:
        return "\n".join(f"- {_show(p)} ({p['role']}): " + (p["office"] or "المكتب مش متسجل عندي") for p in holders)
    return "\n".join(f"- {_show(p)}: {p['role']}" for p in holders)


def _person(q, office_q):
    qs = [t for t in q if t not in FILL and _dept_of(t) is None]
    if not qs:
        return None
    cands = []
    for p in PEOPLE:
        miss = [t for t in qs if not any(same(t, n, 6) for n in p["toks"])]
        if not miss:                                   # كل كلمات السؤال موجودة في اسم الشخص
            hit = [t for t in qs if t not in WEAK]
            cands.append((len(hit), p))
    if not cands:
        return None
    has_cue = any(t in CUE for t in q)
    if len(qs) == 1 and not has_cue:                   # اسم واحد من غير "دكتور/مكتب": مش كفاية
        return None
    strong = max(c[0] for c in cands)
    if strong == 0 and not has_cue:
        return None
    cands = [p for n, p in cands if n == strong] if strong else [p for _, p in cands]
    if len(cands) > 8:
        return "فيه أكتر من دكتور بنفس الاسم، اكتب الاسم الثاني أو الثالث كمان علشان أحدد مين."
    if len(cands) > 1:
        return "ممكن تقصد مين فيهم؟ اكتب الاسم بشكل أوضح:\n" + "\n".join(f"- {_show(p)}" for p in cands)
    p = cands[0]
    if office_q:
        return f"مكتب {_show(p)}: {p['office']}." if p["office"] else f"مكان مكتب {_show(p)} مش متسجل عندي."
    return _profile(p)


def _place(q, where):
    qset, allowed = set(q), (FILL if where else TINY)
    qtypes = qset & TYPES
    found = {}
    for name, loc, ptoks in PLACE_INDEX:
        spec = [t for t in ptoks if t not in TYPES]
        types = set(ptoks) & TYPES
        if not spec:
            continue
        used, fuzzy, ok = set(), False, True
        for sp in spec:
            m = sp if sp in qset else None
            if m is None:
                m = next((t for t in q if same(t, sp)), None)
                fuzzy = fuzzy or m is not None
            if m is None:
                ok = False
                break
            used.add(m)
        if not ok:
            continue
        if qtypes and types and not (qtypes & types):
            continue
        if types and (all(x.isdigit() for x in spec) or fuzzy) and not (qtypes & types):
            continue                      # رقم لوحده أو كلمة قريبة بس: لازم نوع المكان (قاعة/معمل...)
        used |= qtypes & types
        if [t for t in q if t not in used and t not in allowed]:
            continue
        found[name] = (2 * len(spec) + len(qtypes & types), loc)
    if found:
        top = max(v[0] for v in found.values())
        best = [n for n, v in found.items() if v[0] == top]
        if len(best) == 1:
            return f"{best[0]}: {found[best[0]][1]}."
        return "\n".join(f"{n}: {found[n][1]}." for n in best)
    if where and qtypes:                  # "معمل حاسب" من غير أ/ب: نطلع الاحتمالات
        part = {}
        for name, loc, ptoks in PLACE_INDEX:
            spec = [t for t in ptoks if t not in TYPES]
            if len(spec) >= 2 and (qtypes & set(ptoks)) and sum(t in qset for t in spec) >= 1 \
                    and not [t for t in q if t not in set(ptoks) and t not in FILL]:
                part[name] = loc
        if len(part) > 1:
            return "تقصد أنهي واحد؟\n" + "\n".join(f"- {n}: {l}" for n, l in part.items())
    return None


def _dept_list(q, dept):
    if "مدرس" in q and "مساعد" in q and "استاذ" not in q:
        return None                  # المدرسين المساعدين مش في القوايم دي، إجابتهم في knowledge.txt
    left = [t for t in q if t not in FILL and t not in LIST_W and _dept_of(t) is None]
    if left or not any(t in LIST_W for t in q):
        return None
    members = [p for p in PEOPLE if p["dept"] == dept]
    want = _AP if "مساعد" in q else (_L if "مدرس" in q else None)
    if want:
        members = [p for p in members if p["rank"] == want]
    label = DEPARTMENTS[dept]["label"]
    if "كام" in q or "عدد" in q:
        names = {_P: "أساتذة", _AP: "أساتذة مساعدين", _L: "مدرسين"}
        by = {r: sum(p["rank"] == r for p in members) for r in (_P, _AP, _L)}
        parts = [f"{names[r]}: {n}" for r, n in by.items() if n]
        return f"قسم {label} فيه {len(members)} من أعضاء هيئة التدريس ({'، '.join(parts)})."
    lines = [f"أعضاء هيئة التدريس بقسم {label} ({len(members)}):"]
    for r in (_P, _AP, _L):
        grp = [p for p in members if p["rank"] == r]
        if grp:
            lines.append(f"{r}:")
            lines += [f"- {_show(p)}" + (f" ({p['role']})" if p["role"] else "") for p in grp]
    return "\n".join(lines)


def directory_answer(question):
    """بيرجع الإجابة المطابقة من القواميس، أو None لو السؤال مش عن هيئة التدريس/الأماكن."""
    q = tokens(question)
    if not q:
        return None
    dept = next((d for d in map(_dept_of, q) if d), None)
    where = any(t in WHERE_W for t in q)
    office_q = where or "مكتب" in q or "مكتبه" in q

    for ans in (_roles(q, dept, office_q), _person(q, office_q)):
        if ans:
            return ans
    if dept:
        ans = _dept_list(q, dept)
        if ans:
            return ans
    return _place(q, where)


if __name__ == "__main__":          # تجربة سريعة من التيرمينال
    while True:
        s = input("سؤالك: ").strip()
        if not s:
            break
        print(directory_answer(s) or "— مفيش تطابق (البوت هيكمل بالبحث العادي) —", "\n")
