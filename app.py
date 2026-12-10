import re
import random
import os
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
THRESHOLD = 0.50  # قلّله لو بيقول "مش لاقي" كتير، وزوّده لو بيجاوب غلط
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
    return random.choice(SOCIAL[name]["resp"])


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
NO_INFO = [
    "بص، المعلومة دي مش موجودة عندي حاليًا، ومش حابب أديك معلومة غير مؤكدة 😊 الأفضل تتأكد من إدارة المعهد: 0502529808 - 0502529809",
    "للأسف مش لاقي إجابة مؤكدة للسؤال ده 🙏 جرّب تسأل بصيغة تانية، ولو محتاج تأكيد رسمي ابعت للمعهد على info@dhiet.edu.eg",
    "المعلومة دي مش ضمن البيانات اللي معايا، ومش هقولك حاجة مش متأكد منها 😊 جرّب صياغة تانية للسؤال أو اسأل المعهد مباشرة.",
]
# ترحيب لطيف قبل كل إجابة (سطر واحد قصير، من غير مبالغة)
FIRST_OPENERS = [
    "أهلاً بيك في معهد الدلتا 👋",
    "أهلاً وسهلاً بيك 😊",
    "مرحباً بيك، نورتنا 🌟",
]
OPENERS = [
    "أكيد، ده اللي محتاجه 😊",
    "ولا يهمك، تحت أمرك 🙏",
    "سؤال في محله 👌",
    "حاضر، خليني أوضحلك 😊",
    "بكل سرور 🌟",
    "تمام، دي الإجابة 👇",
]


def warm(answer):
    """يضيف ترحيب قصير قبل الإجابة: ترحيب بالمعهد في أول سؤال، وبعدها جمل متنوعة من غير تكرار ورا بعض."""
    ss = st.session_state
    turns = ss.get("turns", 0)
    ss.turns = turns + 1
    if turns == 0:
        line = random.choice(FIRST_OPENERS)
    else:
        pool = [o for o in OPENERS if o != ss.get("last_opener")]
        line = random.choice(pool)
        ss.last_opener = line
    return f"{line}\n\n{answer}"


def is_domain(query):
    n = norm(query.lower())
    return any(w in n for w in DOMAIN)


def fallback_reply(query):
    """المعلومة مش عندي (سؤال عن المعهد) أو سؤال بره التخصص."""
    if is_domain(query):
        return random.choice(NO_INFO)
    n = norm(query.lower())
    for words, pool in OFFTOPIC:
        if any(w in n for w in words):
            return random.choice(pool)
    if len(query.split()) <= 2:
        return random.choice(CLARIFY)
    return random.choice(GENERIC_REDIRECT)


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


def search(q):
    nq = norm(q)
    vec = model.encode([nq], normalize_embeddings=True).astype("float32")
    emb_scores, ids = index.search(vec, len(questions))
    emb_all = np.zeros(len(questions))
    emb_all[ids[0]] = emb_scores[0]
    lex_all = (lex @ tfidf.transform([nq]).T).toarray().ravel()
    final = W_EMB * emb_all + W_LEX * lex_all
    qid = int(final.argmax())
    return float(final[qid]), qid


def get_answer(question):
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

    # دكاترة / مكاتب / أماكن المعهد: من ملف البيانات مباشرة (قبل البحث بالمعنى)
    dir_ans = directory_answer(query)
    if dir_ans:
        return f"{prefix}\n\n{dir_ans}" if prefix else warm(dir_ans)

    score, qid = search(query)
    # سؤال متابعة قصير ("وقسم الاتصالات؟"): اربطه بآخر موضوع اتكلمنا فيه
    last = st.session_state.last
    if score < THRESHOLD and last and len(query.split()) <= 5:
        s2, q2 = search(f"{last[0]} {query}")
        if s2 >= THRESHOLD and q_to_ans[q2] != last[1]:
            score, qid = s2, q2

    if score >= THRESHOLD:
        ans_id = q_to_ans[qid]
        answer = answers[ans_id]
        st.session_state.last = (query, ans_id)
        if not prefix:
            answer = warm(answer)
    else:
        answer = fallback_reply(query)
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
        st.markdown(m["content"])
