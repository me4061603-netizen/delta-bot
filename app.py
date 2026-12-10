import re
import random
import os
from difflib import SequenceMatcher
import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from delta_directory import directory_answer  # بيانات هيئة التدريس والأماكن

_LOGO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")
st.set_page_config(
    page_title="Delta Bot | المرشد الأكاديمي",
    page_icon=_LOGO if os.path.exists(_LOGO) else "🎓",
    layout="centered",
    initial_sidebar_state="collapsed",
)
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap');
html{color-scheme:dark;}
html, body, .stApp, .stApp *{font-family:'Cairo',sans-serif;}
.stApp{direction:rtl;text-align:right;background:radial-gradient(circle at 15% 0%,#5c2b0e 0%,#0b0e17 62%) fixed;color:#fff7ed;}
.stApp p, .stApp li, .stApp label, [data-testid="stMarkdownContainer"] *{color:#fff7ed;}
.stApp a{color:#fb923c;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"], #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDeployButton"]{display:none !important;}
[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:820px;padding-top:1.5rem;padding-bottom:6rem;}
.hero{background:linear-gradient(135deg,#431407 0%,#ea580c 55%,#f97316 100%);color:#fff;border-radius:20px;padding:26px 26px 20px;margin-bottom:18px;box-shadow:0 10px 30px rgba(0,0,0,.45);}
.hero h1{margin:0 0 8px 0;font-size:1.65rem;color:#fff;font-weight:700;line-height:1.6;padding:0;}
.hero p{margin:0;opacity:.95;font-size:1rem;color:#fff;}
.hero small{display:block;margin-top:12px;opacity:.75;font-size:.8rem;color:#fff;}
[data-testid="stChatMessage"]{border-radius:16px;padding:12px 16px;margin-bottom:10px;background:#151926;border:1px solid #2b3248;box-shadow:0 4px 14px rgba(0,0,0,.35);}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){background:#4a230b;border-color:#f97316;}
[data-testid^="stChatMessageAvatar"], [data-testid^="stChatMessageAvatar"] *{background:transparent !important;background-color:transparent !important;box-shadow:none !important;border:none !important;}
[data-testid="stBottom"], [data-testid="stBottom"] > div{background:transparent !important;}
[data-testid="stChatInput"], [data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea{background:#151926 !important;color:#fff7ed !important;}
[data-testid="stChatInput"]{border:1px solid #f97316;border-radius:16px;}
[data-testid="stChatInput"] textarea::placeholder{color:#c7b29e;}
.stSpinner *{color:#ffedd5;}
.stButton>button{border-radius:999px;border:1px solid #2b3248;background:#151926;color:#fff7ed;font-weight:600;padding:.4rem 1rem;transition:all .15s;}
.stButton>button:hover{background:#ea580c;color:#fff;border-color:#ea580c;}
</style>""", unsafe_allow_html=True)

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
W_EMB, W_LEX = 0.4, 0.6  # وزن الفهم بالمعنى مقابل التطابق في الحروف


def norm(t):
    """توحيد الإملاء العربي: أ/إ/آ→ا، ة→ه، ى→ي، وحذف التشكيل والرموز."""
    # A و A- و B+ تقديرات مختلفة: لازم نحافظ على العلامة قبل حذف الرموز
    t = re.sub(r"(?<![A-Za-z])([A-Da-d])\s*\+", r"\1plus", t)
    t = re.sub(r"(?<![A-Za-z])([A-Da-d])\s*[-−](?![A-Za-z0-9])", r"\1minus", t)
    t = re.sub(r"[\u064B-\u0652\u0640]", "", t)
    t = re.sub("[أإآ]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------- الردود الاجتماعية (تحية، شكر، مجاملة، إساءة...) من social.txt ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FILLER_WORDS = ["يا باشا", "يا بيه", "يا غالي", "يا دكتور", "يا هندسه", "يا صاحبي", "يا معلم", "يا بوت",
                "لو سمحت", "من فضلك", "لو تكرمت", "ياريت", "بالله عليك", "يا استاذ", "يا فندم"]


def norm_st(t):
    t = norm(t.lower())
    return re.sub(r"([^\W\d_])\1{2,}", r"\1", t)  # ازييييك → ازيك (حروف بس، مش الأرقام)


FILLERS = r"(?<!\S)(?:" + "|".join(
    re.escape(norm(w)) for w in sorted(FILLER_WORDS, key=len, reverse=True)) + r")(?!\S)"


def strip_fillers(t):
    return re.sub(r"\s+", " ", re.sub(FILLERS, " ", t)).strip()


def parse_social(path=None):
    """يقرأ social.txt (تنسيق [INTENT] + MODE/KEYWORDS/EXACT/QUIET/RESPONSE)."""
    path = path or os.path.join(BASE_DIR, "social.txt")
    intents, cur = {}, None
    with open(path, encoding="utf-8-sig") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            m = re.match(r"^\[([A-Z0-9_]+)\]$", line)
            if m:
                cur = intents.setdefault(
                    m.group(1), {"mode": "lead", "quiet": False, "kw": [], "exact": [], "resp": []})
                continue
            if cur is None:
                continue
            key, _, val = line.partition(":")
            key, val = key.strip().upper(), val.strip()
            if key == "MODE":
                cur["mode"] = val.lower()
            elif key == "QUIET":
                cur["quiet"] = val.lower() in ("yes", "true", "1")
            elif key == "KEYWORDS":
                cur["kw"] += [x.strip() for x in val.split("|") if x.strip()]
            elif key == "EXACT":
                cur["exact"] += [x.strip() for x in val.split("|") if x.strip()]
            elif key == "RESPONSE" and val:
                cur["resp"].append(val)
    return intents


SOCIAL = parse_social()
_SPECIAL = {"INSULT_REPEAT_1", "INSULT_REPEAT_2", "INSULT_REPEAT_3", "DEFAULT_FALLBACK"}
LEAD, CONTAINS, EXACT = [], [], {}
for _name, _it in SOCIAL.items():
    if _name in _SPECIAL or not _it["resp"]:
        continue
    for _k in _it["kw"]:
        _n = norm_st(_k)
        if _n:
            (CONTAINS if _it["mode"] == "contains" else LEAD).append((_n, _name))
    for _k in _it["exact"]:
        _n = norm_st(_k)
        if _n:
            EXACT.setdefault(_n, _name)
LEAD.sort(key=lambda x: -len(x[0]))      # العبارة الأطول الأول
CONTAINS.sort(key=lambda x: -len(x[0]))


def say(name):
    return random.choice(SOCIAL[name]["resp"]).replace("\\n", "\n")


def social_match(text):
    """يرجع None لو مفيش كلام اجتماعي، أو (الرد, باقي السؤال, هل الرسالة كلام عادي بس؟, هل إساءة؟)."""
    base = norm_st(text)
    if not base:  # إيموجي أو رموز بس
        if any(ord(c) > 0x2000 for c in text):
            return say("CASUAL_LAUGH"), "", True, False
        return None
    padded = f" {base} "
    # 1) إساءة / تهديد / ضيق (أولوية قصوى) - من غير ما نحسب إساءة لو بيسأل عن معنى كلمة
    asking_meaning = any(w in padded for w in (" يعني ايه ", " معني ", " معنى "))
    for trig, name in CONTAINS:
        if f" {trig} " in padded:
            if name == "INSULT_DIRECT":
                if asking_meaning:
                    continue
                return "", "", True, True
            return say(name), "", True, False
    stripped = strip_fillers(base) or base
    # 2) عبارات لازم تكون الرسالة كلها (تمام، ماشي، ههه...)
    for cand in (base, stripped):
        if cand in EXACT:
            return say(EXACT[cand]), "", True, False
    # 3) عبارات في أول الرسالة (أو آخرها لعبارات الشكر والوداع)
    rest, hits, progress = stripped, [], True
    while rest and progress:
        progress = False
        for trig, name in LEAD:
            if rest == trig or rest.startswith(trig + " "):
                hits.append(name)
                rest, progress = rest[len(trig):].strip(), True
                break
        else:
            for trig, name in LEAD:
                if SOCIAL[name]["mode"] == "lead+trail" and rest.endswith(" " + trig):
                    hits.append(name)
                    rest, progress = rest[:-len(trig)].strip(), True
                    break
    if not hits:
        return None
    replies, seen = [], set()
    for name in hits:
        if name in seen or (rest and SOCIAL[name]["quiet"]):
            continue
        seen.add(name)
        replies.append(say(name))
    return " ".join(replies[:2]), rest, not rest, False


# ---------- نطاق التخصص: رد لبق على الأسئلة اللي برّه المعهد ----------
DOMAIN = [norm(w) for w in [
    "معهد", "الدلتا", "دلتا", "قسم", "اقسام", "تخصص", "قبول", "تنسيق", "تقديم", "اقدم", "اوراق",
    "مصاريف", "مصروفات", "رسوم", "دراسه", "ساعات", "ساعه", "معتمده", "تخرج", "خريج", "امتحان",
    "جدول", "نتيجه", "دكتور", "دكاتره", "عميد", "طالب", "طلاب", "شؤون", "تدريب", "شهاده", "ماده",
    "مواد", "مقرر", "ترم", "فصل", "لائحه", "كليه", "هندسه", "اتصالات", "مدني", "معماره", "عماره",
    "تواصل", "عنوان", "تليفون", "نشاط", "انشطه", "مكتبه", "معمل", "معامل", "اعتماد", "جوده",
    "بحث", "مؤتمر", "ارشاد", "حضور", "غياب", "مرشد",
]]

OFFTOPIC = [
    ([norm(w) for w in ["كوره", "كره", "لاعب", "ماتش", "مباراه", "الاهلي", "الزمالك", "ميسي", "رونالدو", "الدوري", "منتخب"]],
     ["سؤال كروي جميل 😂 بس أنا تخصصي هنا هو معهد الدلتا، أقدر أساعدك تعرف أي حاجة عن الدراسة أو الأقسام أو الخدمات الطلابية 🎓"]),
    ([norm(w) for w in ["python", "بايثون", "برمجه", "جافا", "java", "html", "كود", "c++"]],
     ["اختيار جميل والله! 😄 لكن دوري هنا إني أساعدك في كل ما يخص معهد الدلتا. تحب تعرف حاجة عن الأقسام أو المواد الدراسية؟"]),
    ([norm(w) for w in ["نكته", "نكت", "اضحكني", "هزار", "فكهني"]],
     ["😂 شكلك داخل تفصل شوية من المذاكرة! أنا موجود علشان أساعدك في استفسارات المعهد، وعندي استعداد أجاوبك على أي سؤال يخصه."]),
]
GENERIC_REDIRECT = [
    "سؤال حلو 😊 بس تخصصي هنا هو معهد الدلتا فقط. اسألني عن الأقسام أو القبول أو الدراسة أو الخدمات الطلابية وأنا تحت أمرك 🎓",
    "ده بعيد شوية عن تخصصي 😅 أنا المرشد الأكاديمي لمعهد الدلتا، وأقدر أفيدك في أي حاجة تخص المعهد. تحب تعرف عن إيه؟",
]
CLARIFY = SOCIAL["DEFAULT_FALLBACK"]["resp"]
_CONTACT = (
    "الأفضل تتوجه للمعهد وهيفيدوك بكل التفاصيل:\n"
    "- العنوان: المنصورة - طلخا - أول طريق المنصورة دمياط السريع\n"
    "- التليفون: 0502529808 - 0502529809\n"
    "- البريد الإلكتروني: info@dhiet.edu.eg\n\n"
    "تحب أساعدك في حاجة تانية؟ 😊"
)
NO_INFO = [
    "للأسف معنديش إجابة مؤكدة على السؤال ده حاليًا 🙏\n" + _CONTACT,
    "سؤال مهم، بس المعلومة دي مش موجودة عندي، ومش حابب أقولك حاجة مش متأكد منها 😊\n" + _CONTACT,
]
# ترحيب قصير قبل الإجابة، وعرض مساعدة بعدها
FIRST_OPENERS = ["أهلاً بيك في معهد الدلتا 👋 اتفضل:", "أهلاً وسهلاً بيك 😊 اتفضل:"]
OPENERS = ["أكيد يا هندسة 😊 اتفضل:", "تحت أمرك 🙏", "بكل سرور 🌟 اتفضل:", "حاضر من عينيا 😊"]
CLOSERS = [
    "تحب أساعدك في حاجة تانية؟ أنا تحت أمرك 😊",
    "لو محتاج أي تفاصيل تانية، قولي وأنا معاك 🌟",
    "أقدر أساعدك في إيه كمان؟ 😊",
]


def warm(answer, opener=True):
    """ترحيب قصير + الإجابة + عرض المساعدة."""
    ss = st.session_state
    turns = ss.get("turns", 0)
    ss.turns = turns + 1
    parts = []
    if opener and "مش متوفر" not in answer:
        pool = FIRST_OPENERS if turns == 0 else [o for o in OPENERS if o != ss.get("last_opener")]
        ss.last_opener = random.choice(pool)
        parts.append(ss.last_opener)
    parts += [answer, random.choice(CLOSERS)]
    return "\n\n".join(parts)


def pretty(text):
    """تنسيق العرض: كل سطر لوحده، والقوايم نقط تحت بعض، وعناوين الأقسام بخط عريض."""
    out, prev_item = [], False
    for line in text.split("\n"):
        line = re.sub(r"【(.+?)】", r"**\1**", line.rstrip())
        line = re.sub(r"^(\s*)[•▪●]\s*", r"\1- ", line)
        item = bool(re.match(r"^\s*(-|\d+[.)])\s", line))
        if line and out and out[-1] and item != prev_item:
            out.append("")                       # سطر فاضي قبل القايمة وبعدها
        elif line and out and out[-1] and not item:
            out[-1] += "  "                      # سطر جديد من غير ما يلزق في اللي قبله
        out.append(line)
        prev_item = item
    return "\n".join(out)


def is_domain(query):
    n = norm(query.lower())
    return any(w in n for w in DOMAIN)


def fallback_reply(query):
    """المعلومة مش عندي (سؤال عن المعهد) أو سؤال بره التخصص."""
    n = norm(query.lower())
    if not is_domain(query):
        for words, pool in OFFTOPIC:
            if any(w in n for w in words):
                return random.choice(pool)
    return random.choice(NO_INFO)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_knowledge(path=None):
    """يقرأ knowledge.txt: كل بلوك = سطور 'س:' (صيغ السؤال) ثم 'ج:' (الإجابة، ممكن تكون كذا سطر).
    البلوكات بينها سطر فاضي. العناوين (# أو ##) بتتتجاهل، وأي بلوك من غير س: وج: بيتتخطى."""
    path = path or os.path.join(BASE_DIR, "knowledge.txt")
    with open(path, encoding="utf-8-sig") as f:
        text = f.read().replace("\r\n", "\n")
    blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
    answers, questions, q_to_ans = [], [], []
    for b in blocks:
        qs, ans_lines, in_answer = [], [], False
        for line in b.split("\n"):
            if not in_answer and line.lstrip().startswith("#"):
                continue  # عنوان قسم
            if not in_answer and line.startswith("س:"):
                q = line[2:].strip()
                if q:
                    qs.append(q)
            elif not in_answer and line.startswith("ج:"):
                in_answer = True
                ans_lines.append(line[2:].strip())
            elif in_answer:
                ans_lines.append(line)
        ans = "\n".join(ans_lines).strip()
        if qs and ans:
            answers.append(ans)
            for q in qs:
                questions.append(q)
                q_to_ans.append(len(answers) - 1)
    if not questions:
        raise RuntimeError("knowledge.txt فاضي أو الصيغة غلط (لازم س: ثم ج:)")
    return questions, q_to_ans, answers


@st.cache_resource(show_spinner="جارٍ تجهيز المرشد الأكاديمي...")
def load_bot():
    model = SentenceTransformer(MODEL_NAME)
    questions, q_to_ans, answers = parse_knowledge()
    nq = [norm(q) for q in questions]
    emb = model.encode(nq, normalize_embeddings=True)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(np.array(emb, dtype="float32"))
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit(nq)
    lex = tfidf.transform(nq)
    return model, index, tfidf, lex, questions, q_to_ans, answers



WELCOME = (
    "أهلاً بيك في Delta Bot 🎓 أنا المرشد الأكاديمي الذكي لمعهد الدلتا العالي للهندسة والتكنولوجيا.\n\n"
    "اسالني عن اي حاجة تخص المعهد , وانا تحت امرك 😊 "
)
_logo_path = os.path.join(BASE_DIR, "logo.png")

st.markdown(
    """<div class="hero"><h1>🎓 Delta Bot | المرشد الأكاديمي الذكي لمعهد الدلتا العالي</h1><p></p><small>المعلومات مستمدة من الموقع الرسمي للمعهد · آخر تحديث: 10 ديسمبر 2026</small></div>""",
    unsafe_allow_html=True,
)

# الواجهة بتظهر الأول، وبعدين الموديل بيتحمّل (مرة واحدة بس)
model, index, tfidf, lex, questions, q_to_ans, answers = load_bot()

if "msgs" not in st.session_state:
    st.session_state.msgs = [{"role": "assistant", "content": WELCOME}]
if "insults" not in st.session_state:
    st.session_state.insults = 0
if "last" not in st.session_state:
    st.session_state.last = None  # (آخر سؤال، رقم آخر إجابة) لفهم الأسئلة المتتابعة


def all_scores(q):
    nq = norm(q)
    vec = model.encode([nq], normalize_embeddings=True).astype("float32")
    emb_scores, ids = index.search(vec, len(questions))
    emb_all = np.zeros(len(questions))
    emb_all[ids[0]] = emb_scores[0]
    lex_all = (lex @ tfidf.transform([nq]).T).toarray().ravel()
    return W_EMB * emb_all + W_LEX * lex_all


# ---------- فلتر الدقة: الإجابة لازم تكون على نفس السؤال، مش على سؤال شبهه ----------
def _words(text):
    return norm(text).split()


STOP = set(_words(
    "ايه ما ماذا هو هي هل في فيه فيها يا انا عايز عاوز عايزه عاوزه محتاج محتاجه اعرف ممكن لو سمحت عن من على الي الى ده دي دا كده بقي بقى طيب طب و او اللي "
    "الذي التي المعهد معهد معهدكم الدلتا دلتا عندكم عندكو عندنا عندي بتاع بتاعت بتاعه بتوع يعني كمان بالظبط حاليا موجود موجوده الموجود الموجوده "
    "موجودين متاح متاحه المتاح المتاحه المتاحين توجد يوجد قولي قوللي عرفني كل هما هم بس اقدر ينفع لازم عليه فيهم انهي اي هندسه باشا بشمهندس"))
QTYPE = {w: t for t, ws in {
    "who": "مين من_هو", "where": "فين اين منين", "when": "امتى متى", "count": "كام كم", "how": "ازاي كيف ازاى",
}.items() for w in _words(ws)}
SYN = {}
for group in (
    "قسم اقسام تخصص تخصصات شعبه شعب", "مصاريف مصروفات رسوم", "تليفون تلفون هاتف رقم ارقام", "عنوان مكان لوكيشن موقع",
    "ورق اوراق مستندات", "تقديم اقدم التقديم التحاق التحق قبول اتقبل", "ماده مواد مقرر مقررات", "محاضره محاضرات",
    "دكتور دكاتره دكتوره استاذ", "معمل معامل", "مدرج مدرجات", "قاعه قاعات", "ساعه ساعات", "نشاط انشطه الانشطه",
    "شوون شئون شؤون", "سكن اقامه مدينه_جامعيه", "مواصلات اتوبيس باص انتقال", "تدريب اتدرب تدريبات", "تخرج اتخرج متخرج التخرج",
    "تحويل احول محول", "امتحان امتحانات اختبار", "نتيجه نتايج نتائج نتيجتي", "جدول جداول", "مطلوب مطلوبه المطلوبه",
    "اول اولي اولى", "تاني تانيه ثاني ثانيه", "تالت تالته ثالث ثالثه", "رابع رابعه", "عماره معماري معماريه المعماريه",
    "مدني مدنيه المدنيه", "اتصالات الكترونيات", "اعدادي اعداديه", "اثنين الاثنين اتنين", "ثلاثاء تلات", "اربعاء اربع",
):
    ws = _words(group)
    for w in ws:
        SYN[w] = ws[0]


def canon(w):
    if w in SYN:
        return SYN[w]
    for p in ("وال", "بال", "فال", "ال", "لل"):
        if w.startswith(p) and len(w) - len(p) >= 3:
            w = w[len(p):]
            break
    return SYN.get(w, w)


# كلمات بتحدد "أنهي واحد": لو في السؤال المخزن ومش في سؤال الطالب يبقى الإجابة مش مضمونة
CONSTRAINTS = {
    "القسم": {"عماره", "مدني", "اتصالات", "اعدادي"},
    "المستوى": {"اول", "تاني", "تالت", "رابع"},
    "اليوم": {"سبت", "احد", "اثنين", "ثلاثاء", "اربعاء", "خميس"},
}


def analyze(text):
    words = _words(text)
    qtypes = {QTYPE[w] for w in words if w in QTYPE}
    content = {canon(w) for w in words if w not in STOP and w not in QTYPE}
    return content - {canon(w) for w in STOP}, qtypes


def kind_of(w):
    if w.isdigit():
        return "الرقم (المجموعة / السكشن)"
    return next((k for k, v in CONSTRAINTS.items() if w in v), None)


def _same(x, y):
    if x == y:
        return True
    if x.isdigit() or y.isdigit() or min(len(x), len(y)) < 4:
        return False
    return SequenceMatcher(None, x, y).ratio() >= 0.8


def best_match(query):
    """يرجع (رقم السؤال المطابق، None) أو (None، الحاجات الناقصة علشان نسأل عنها) أو (None، None)."""
    nq = norm(query)
    for i, q in enumerate(questions):
        if norm(q) == nq:
            return i, None
    scores = all_scores(query)
    content, qtypes = analyze(query)
    # "جدول عمارة" من غير مستوى: نسأل بدل ما نختار أي إجابة فيها كلمة جدول
    depts = content & CONSTRAINTS["القسم"]
    if "جدول" in content and not qtypes and content <= {"جدول", "قسم"} | CONSTRAINTS["القسم"]:
        return None, (["المستوى"] if depts else ["القسم", "المستوى"])
    good, vague = [], []
    for i in np.argsort(-scores)[:300]:
        cand, ctypes = analyze(questions[i])
        if qtypes and ctypes and not (qtypes & ctypes):
            continue                                   # "فين" مش زي "امتى" ولا "مين"
        missing = [w for w in content if not any(_same(w, c) for c in cand)]
        if missing and not (len(content) >= 4 and len(missing) == 1 and not kind_of(missing[0]) and scores[i] >= 0.65):
            continue
        extra = [c for c in cand if not any(_same(w, c) for w in content)]
        need = {kind_of(c) for c in extra} - {None}
        if need:
            if not missing and content:
                vague.append(need)
            continue
        if not content and (cand or not (qtypes & ctypes)):
            continue
        if len(extra) > 1 and len(extra) >= len(content):
            continue
        if scores[i] >= 0.45 or not extra:
            good.append((scores[i] - 0.08 * len(extra), int(i)))
    if good:
        return max(good)[1], None
    if vague:
        fewest = min(len(v) for v in vague)
        return None, sorted(set().union(*[v for v in vague if len(v) == fewest]))
    return None, None


# ---------- الغلط الإملائي والأسئلة القريبة: نساعد الطالب يوصل بدل ما نقفل عليه ----------
@st.cache_resource(show_spinner=False)
def vocabulary():
    """كل الكلمات اللي البوت يعرفها وعدد مرات ظهورها."""
    count = {}
    for q in questions:
        for w in _words(q):
            count[w] = count.get(w, 0) + 1
    for w in list(SYN) + list(STOP) + list(QTYPE):
        count[w] = count.get(w, 0) + 1
    return count


def _distance(x, y):
    """عدد الحروف الغلط (زيادة، نقص، تبديل، أو حرفين مكان بعض)."""
    prev2, prev = None, list(range(len(y) + 1))
    for i, cx in enumerate(x, 1):
        row = [i]
        for j, cy in enumerate(y, 1):
            d = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (cx != cy))
            if i > 1 and j > 1 and cx == y[j - 2] and x[i - 2] == cy:
                d = min(d, prev2[j - 2] + 1)
            row.append(d)
        prev2, prev = prev, row
    return prev[-1]


def fix_typos(query):
    """يصلح الكلمات اللي مش معروفة لأقرب كلمة معروفة."""
    vocab, out = vocabulary(), []
    for w in _words(query):
        if w in vocab or len(w) < 4 or w.isdigit() or canon(w) in vocab:
            out.append(w)
            continue
        limit = 1 if len(w) <= 5 else 2
        near = []
        for v, n in vocab.items():
            if abs(len(v) - len(w)) <= limit:
                d = _distance(w, v)
                if d <= limit:
                    near.append((d, sorted(v) != sorted(w), abs(len(v) - len(w)), -n, v))
        out.append(min(near)[4] if near else w)
    return " ".join(out)


def _close(x, y):
    """كلمة قريبة فعلاً: نفسها، أو حرف غلط في كلمة طويلة (مش "كسب" و"حسب")."""
    return x == y or (min(len(x), len(y)) >= 6 and _distance(x, y) <= 1)


def suggest(query, limit=3):
    """أقرب أسئلة عندنا (كلمات أو حروف قريبة)، علشان نسأل الطالب يقصد أنهي واحد."""
    scores = all_scores(query)
    content, qtypes = analyze(query)
    ranked = []
    for i in range(len(questions)):
        cand, ctypes = analyze(questions[i])
        shared = sum(any(_close(w, c) for c in cand) for w in content)
        if (not shared or shared / len(content) < 0.5) and scores[i] < 0.6:
            continue
        cover = shared / max(len(content), 1)
        extra = max(len(cand) - shared, 0)
        rank = cover + float(scores[i]) - 0.05 * extra + (0.1 if qtypes & ctypes else 0)
        if rank >= 0.55:
            ranked.append((rank, i))
    out, seen = [], set()
    for _, i in sorted(ranked, reverse=True):
        if q_to_ans[i] not in seen:
            seen.add(q_to_ans[i])
            out.append((questions[i].strip(" ؟?"), answers[q_to_ans[i]]))
        if len(out) == limit:
            break
    return out


def worth_suggesting(query, fixed):
    """نقترح أسئلة بس لو فيه حاجة قريبة فعلاً، مش لسؤال بره المعهد خالص."""
    original = _words(query)
    if not is_domain(query) and any(w in norm(query) for words, _ in OFFTOPIC for w in words):
        return False
    known = any(canon(w) in vocabulary() or w in vocabulary() for w in original if w not in STOP and w not in QTYPE)
    swapped = any(a != b and len(a) == len(b) for a, b in zip(original, fixed.split()))
    return known or swapped


def ask_which(options):
    """يعرض الاختيارات ويستنى رد الطالب (رقم أو أيوه)."""
    st.session_state.options = options
    if len(options) == 1:
        return (f"علشان أتأكد إني فاهمك صح 😊 تقصد:\n\n**{options[0][0]}؟**\n\n"
                "لو أيوه اكتب «اه»، ولو لأ وضحلي سؤالك أكتر وأنا معاك.")
    lines = "\n".join(f"{n}. {q}؟" for n, (q, _) in enumerate(options, 1))
    return (f"عايز أساعدك صح 😊 تقصد أنهي واحد من دول؟\n\n{lines}\n\n"
            "اكتب رقم السؤال، ولو مش ولا واحد فيهم وضحلي قصدك أكتر.")


def pick_option(text):
    """رد الطالب على «تقصد إيه؟». يرجع الإجابة، أو None لو كتب سؤال جديد."""
    options = st.session_state.get("options")
    st.session_state.options = None
    t = norm(text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")))
    if not options:
        if t in {norm(w) for w in ["اه", "ايوه", "ايوا", "نعم", "لا", "لأ"]}:
            return "تحت أمرك 😊 اكتبلي سؤالك وأنا معاك."
        return None
    if t.isdigit() and 1 <= int(t) <= len(options):
        return warm(options[int(t) - 1][1])
    if t in {norm(w) for w in ["اه", "ايوه", "ايوا", "نعم", "اها", "صح", "ايوه صح", "اه صح", "yes"]}:
        if len(options) == 1:
            return warm(options[0][1])
        st.session_state.options = options
        return "تمام 😊 اكتب رقم السؤال اللي تقصده من القايمة."
    if t in {norm(w) for w in ["لا", "لأ", "لاء", "ولا واحد", "مش ده", "لا مش ده", "no"]}:
        return "ولا يهمك 😊 اكتبلي سؤالك بكلام تاني أو بتفاصيل أكتر، وأنا هساعدك توصل للإجابة."
    return None


def get_answer(question):
    picked = pick_option(question)
    if picked:
        return picked
    sm = social_match(question)
    prefix, query, chat_only, insult = sm if sm else ("", question, False, False)
    if insult:  # عدّاد إساءة لكل جلسة
        st.session_state.insults += 1
        n = st.session_state.insults
        if n == 1:
            pool = SOCIAL["INSULT_DIRECT"]["resp"] + SOCIAL["INSULT_REPEAT_1"]["resp"]
        elif n == 2:
            pool = SOCIAL["INSULT_REPEAT_2"]["resp"]
        else:
            pool = SOCIAL["INSULT_REPEAT_3"]["resp"]
        return random.choice(pool)
    if chat_only:
        return prefix

    if prefix:  # التحية معاها سؤال: سطر تحية واحد وبعدين الإجابة
        prefix = prefix.split("\n")[0]

    # دكاترة / مكاتب / أماكن المعهد: من ملف البيانات مباشرة (قبل البحث بالمعنى)
    dir_ans = directory_answer(query)
    if dir_ans:
        return f"{prefix}\n\n{warm(dir_ans, False)}" if prefix else warm(dir_ans)

    # رد المتابعة ("مدني" أو "المستوى التاني"): اربطه بالسؤال اللي قبله
    content, _ = analyze(query)
    last = st.session_state.last
    if last and content and all(kind_of(w) for w in content - {"مستوي", "قسم", "يوم"}):
        kinds = {kind_of(w) for w in content} - {None}
        if kinds:
            kept = [w for w in last.split() if kind_of(canon(norm(w))) not in kinds]
            query = " ".join(kept + [query])

    qid, need = best_match(query)
    fixed = fix_typos(query)
    typo = None
    if qid is None and fixed != norm(query):  # السؤال فيه حروف غلط: ندور بالكلمات المصححة
        typo = directory_answer(fixed)
        if not typo:
            fid, fneed = best_match(fixed)
            typo = answers[q_to_ans[fid]] if fid is not None else None
            need = need or fneed
            query = fixed if fneed else query

    if qid is not None:
        st.session_state.last = query
        answer = warm(answers[q_to_ans[qid]], opener=not prefix)
    elif typo:
        answer = ask_which([(fixed, typo)])
    elif need:
        st.session_state.last = query
        answer = ("علشان أجاوبك صح، محتاج أعرف:\n" + "\n".join(f"- {k}" for k in need)
                  + "\n\nقولي وأنا تحت أمرك 😊")
    else:
        options = suggest(fixed) if worth_suggesting(query, fixed) else []
        answer = ask_which(options) if options else fallback_reply(query)
    return f"{prefix}\n\n{answer}" if prefix else answer


question = st.chat_input("اكتب سؤالك هنا...")
if question:
    st.session_state.msgs.append({"role": "user", "content": question})
    with st.spinner("لحظة وهجاوبك..."):
        reply = get_answer(question)
    st.session_state.msgs.append({"role": "assistant", "content": reply})

_user_path = os.path.join(BASE_DIR, "user.png")
BOT_AVATAR = _logo_path if os.path.exists(_logo_path) else "🎓"
USER_AVATAR = _user_path if os.path.exists(_user_path) else "👷"

for m in st.session_state.msgs:
    avatar = BOT_AVATAR if m["role"] == "assistant" else USER_AVATAR
    with st.chat_message(m["role"], avatar=avatar):
        st.markdown(pretty(m["content"]) if m["role"] == "assistant" else m["content"])
