import re
import random
import os
import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(
    page_title="Delta Bot | المرشد الأكاديمي",
    page_icon="🎓",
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
NEAR = 0.35  # لو السكور بين NEAR و THRESHOLD بيسأل المستخدم تقصد كذا؟ بدل ما يجاوب غلط
W_EMB, W_LEX = 0.4, 0.6  # وزن الفهم بالمعنى مقابل التطابق في الحروف


def norm(t):
    """توحيد الإملاء العربي: أ/إ/آ→ا، ة→ه، ى→ي، وحذف التشكيل والرموز."""
    t = re.sub(r"[\u064B-\u0652\u0640]", "", t)
    t = re.sub("[أإآ]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def is_english(t):
    """الرسالة إنجليزي لو أغلب حروفها لاتينية."""
    letters = [c for c in t if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.6


# ---------- الكلام العادي (سلام، ازيك، شكرا...) ----------
FILLERS = r"\b(يا باشا|يا بيه|يا غالي|يا دكتور|يا هندسه|يا صاحبي|يا معلم|يا بوت|بوت|لو سمحت|من فضلك)\b"

# (العبارات، الرد القصير، جملة الدعوة للسؤال)
SMALL_TALK_RAW = [
    (["السلام عليكم", "سلام عليكم", "السلام عليكم ورحمة الله", "السلام عليكم ورحمة الله وبركاته", "سلام", "السلام"],
     "وعليكم السلام ورحمة الله وبركاته 👋", "أهلاً بيك، تحت أمرك في أي حاجة عن المعهد."),
    (["صباح الخير", "صباح الورد", "صباحو"],
     "صباح النور ☀️", "تحت أمرك، اسألني أي حاجة عن المعهد."),
    (["مساء الخير", "مساء النور", "مساك"],
     "مساء النور 🌙", "تحت أمرك، اسألني أي حاجة عن المعهد."),
    (["اهلا", "اهلا بيك", "اهلا بيكم", "اهلا وسهلا", "هاي", "هلو", "هالو", "مرحبا", "يا هلا", "hi", "hello", "hey"],
     "أهلاً بيك! 😊", "تحب تعرف إيه عن المعهد؟"),
    (["ازيك", "عامل ايه", "اخبارك", "اخبارك ايه", "ايه الاخبار", "ايه اخبارك", "ازاي حالك", "كيف حالك", "شلونك", "ازيك عامل ايه"],
     "الحمد لله تمام 😊", "إنت عامل إيه؟ تحب تعرف إيه عن المعهد؟"),
    (["تمام", "كويس", "الحمد لله", "تمام الحمد لله", "كويس الحمد لله", "بخير", "انا تمام", "انا كويس"],
     "الحمد لله، ربنا يديك الصحة 😊", "تحب تسأل عن حاجة في المعهد؟"),
    (["شكرا", "شكرا ليك", "شكرا جزيلا", "شكرا جدا", "متشكر", "تسلم", "تسلم ايدك", "ميرسي", "مرسي", "thanks", "thank you", "جزاك الله خيرا"],
     "العفو، ولا يهمك! 😊", "لو عندك أي سؤال تاني أنا موجود."),
    (["مع السلامة", "باي", "bye", "في امان الله", "الى اللقاء", "تصبح على خير"],
     "مع السلامة! 👋", "نورتنا، ومتى احتجت أي معلومة عن المعهد أنا هنا."),
    (["انت مين", "مين انت", "انت ايه", "اسمك ايه", "انت اسمك ايه", "عرفني بنفسك", "ايه اسمك", "انت بوت", "انت روبوت"],
     "أنا Delta Bot 🎓 المرشد الأكاديمي الذكي لمعهد الدلتا العالي للهندسة والتكنولوجيا.",
     "بجاوبك على أسئلة القبول والأقسام والدراسة والخدمات الطلابية وغيرها."),
    (["انت بشر", "انت انسان", "انت بني ادم", "انت موظف", "انت حد حقيقي", "انت شخص حقيقي"],
     "أنا مرشد أكاديمي ذكي (بوت)، مش موظف بشري في المعهد 😊",
     "بس أقدر أفيدك في أي معلومة عن المعهد."),
    (["بتعمل ايه", "تعمل ايه", "تقدر تساعدني في ايه", "ايه اللي تقدر تعمله", "ساعدني", "محتاج مساعدة", "عايز مساعدة", "ممكن مساعدة", "تقدر تعمل ايه", "اسألك عن ايه"],
     "أنا تحت أمرك في أسئلة المعهد 😊",
     "تقدر تسألني عن الأقسام، القبول والأوراق المطلوبة، نظام الساعات المعتمدة والتخرج، التدريب الميداني، والخدمات الطلابية. اسأل براحتك!"),
    (["حلو", "برافو", "جميل", "ممتاز", "شاطر", "رائع", "كويس كده", "تمام كده", "عاش", "احسنت"],
     "تسلم! 😊", "ولو حابب تسأل عن حاجة تانية أنا موجود."),
]


# نفس الفكرة بس للرسائل الإنجليزي (العبارات، الرد القصير، جملة الدعوة للسؤال)
SMALL_TALK_EN_RAW = [
    (["assalamu alaikum", "assalam alaikum", "salam alaikum", "assalam o alaikum", "peace be upon you", "salam"],
     "Wa Alaikum Assalam! 👋", "Welcome, feel free to ask me anything about the institute."),
    (["good morning", "morning", "gm"],
     "Good morning! ☀️", "How can I help you with DHIET today?"),
    (["good evening", "evening", "good afternoon"],
     "Good evening! 🌙", "How can I help you with DHIET today?"),
    (["hi", "hii", "hello", "helo", "hey", "hi bot", "hello delta", "hey delta", "greetings", "welcome"],
     "Hello! 😊", "What would you like to know about the institute?"),
    (["how are you", "how r u", "how are you doing", "how is it going", "how are things", "whats up", "what s up", "sup"],
     "I'm doing great, thank you! 😊", "What would you like to know about the institute?"),
    (["i am fine", "i m fine", "i am good", "i m good", "doing well", "all good", "fine", "good"],
     "Glad to hear that! 😊", "Would you like to ask anything about the institute?"),
    (["thanks", "thank you", "thank you so much", "thanks a lot", "thx", "tnx", "ty", "appreciate it", "much appreciated"],
     "You're very welcome! 😊", "Let me know if you have any other question."),
    (["bye", "bye bye", "goodbye", "see you", "see ya", "cya", "good night", "take care"],
     "Goodbye! 👋", "Reach out anytime you need info about the institute."),
    (["who are you", "what are you", "what is your name", "whats your name", "introduce yourself"],
     "I'm Delta Bot 🎓 the smart academic assistant of Delta Higher Institute for Engineering & Technology (DHIET).",
     "I can answer questions about admissions, departments, studying, training and student services."),
    (["are you human", "are you a person", "are you real", "are you a robot", "are you a bot", "are you ai"],
     "I'm an AI-powered assistant (bot), not a human employee 😊",
     "But I have the official information you need about the institute."),
    (["help", "help me", "i need help", "can you help me", "what can you do"],
     "Sure, I'm here to help 😊",
     "You can ask me about departments, admissions and required documents, the credit hour system, schedules, field training, and student services."),
    (["good job", "well done", "bravo", "nice job", "you are great", "you are smart", "you are awesome", "great", "awesome", "amazing", "nice"],
     "Thank you, that's very kind! 😊", "Feel free to ask me anything else about the institute."),
]


def norm_st(t):
    t = norm(t.lower())
    t = re.sub(r"(.)\1{2,}", r"\1", t)  # ازييييك → ازيك
    t = re.sub(FILLERS, " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _build(raw):
    out = []
    for _trigs, _short, _invite in raw:
        for _t in _trigs:
            out.append((norm_st(_t), _short, _invite))
    out.sort(key=lambda x: -len(x[0]))  # الأطول الأول
    return out


SMALL_TALK = _build(SMALL_TALK_RAW)
SMALL_TALK_EN = _build(SMALL_TALK_EN_RAW)


def small_talk(text):
    """يرجع (الرد, الباقي من السؤال, هل الرسالة كلام عادي بس؟)."""
    rest = norm_st(text)
    table = SMALL_TALK_EN if is_english(text) else SMALL_TALK
    shorts, last_invite = [], ""
    while rest:
        hit = next(
            (x for x in table if rest == x[0] or rest.startswith(x[0] + " ")),
            None,
        )
        if not hit:
            break
        if hit[1] not in shorts:
            shorts.append(hit[1])
        last_invite = hit[2]
        rest = rest[len(hit[0]):].strip()
    if not shorts:
        return "", text, False
    reply = " ".join(shorts[:2])
    if rest:  # سلام + سؤال: رد بالسلام وبعدين جاوب السؤال
        return reply, rest, False
    return f"{reply} {last_invite}", "", True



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
CLARIFY = [
    "عذرًا، مش متأكد إني فهمت قصدك بالظبط 🙏 ممكن توضحلي سؤالك أكتر شوية؟ وأنا تحت أمرك في الأقسام، القبول، الدراسة، التدريب والخدمات الطلابية 😊",
    "ممكن لو سمحت توضحلي تقصد إيه بالظبط؟ 😊 علشان أقدر أفيدك بأحسن شكل. اسأل عن الأقسام أو القبول أو الدراسة أو الخدمات الطلابية وأنا معاك 🎓",
    "سؤالك وصلني، بس محتاج توضيح بسيط علشان أجاوبك صح 🙏 ممكن تعيد صياغته بشكل أوضح شوية؟",
]
# هل تقصد؟ (السؤال قريب من حاجة عندي بس مش متأكد) - {q} هو أقرب سؤال
DID_YOU_MEAN = [
    "عذرًا، مش متأكد إني فهمت سؤالك بالظبط 🙏 هل تقصد: «{q}»؟\nلو أيوه اكتبهولي كده وهجاوبك فورًا، ولو قصدك حاجة تانية وضحلي أكتر من فضلك 😊",
    "ممكن توضحلي أكتر لو سمحت؟ 😊 أقرب حاجة فهمتها إنك بتسأل عن: «{q}»\nلو ده قصدك اكتبه وأنا أجاوبك، ولو لأ فوضحلي تقصد إيه وأنا تحت أمرك 🙏",
]
NO_INFO = [
    "سؤالك مهم وجميل 😊 لكن للأسف الإجابة مش ضمن المعلومات اللي معايا حاليًا، وبعتذر عن ده 🙏 الأفضل تتواصل مع إدارة المعهد وهيفيدوك بكل التفاصيل:\n📞 0502529808 - 0502529809\n📧 info@dhiet.edu.eg",
    "سؤال في محله 👌 بس معلش، المعلومة دي مش متوفرة عندي، وبعتذر إني مقدرتش أفيدك فيها 🙏 إدارة المعهد هي الأنسب وهتساعدك بكل سرور:\n📞 0502529808 - 0502529809\n📧 info@dhiet.edu.eg",
    "شكرًا على سؤالك 😊 للأسف مش عندي إجابة مؤكدة عليه، ومش حابب أديك معلومة مش دقيقة. يا ريت تتوجه لإدارة المعهد وهما هيوضحولك كل حاجة:\n📞 0502529808 - 0502529809\n📧 info@dhiet.edu.eg",
]
GENERIC_REDIRECT = [
    "سؤال لطيف 😊 بس للأسف الإجابة مش عندي، أنا متخصص في معلومات معهد الدلتا. لو سؤالك عن المعهد وكان مش واضح، وضحهولي أكتر لو سمحت 🙏 وبرضه إدارة المعهد تحت أمرك:\n📞 0502529808 - 0502529809",
    "بعتذر، ده بعيد شوية عن المعلومات اللي معايا 🙏 أنا المرشد الأكاديمي لمعهد الدلتا وبفيدك في الأقسام والقبول والدراسة والخدمات الطلابية. لو محتاج حاجة تانية خاصة بالمعهد، إدارة المعهد هتساعدك:\n📞 0502529808 - 0502529809",
]
OPENERS = [
    "أكيد يا هندسة، بكل سرور 😊",
    "سؤال حلو والله! 👌",
    "ولا يهمك، خليني أوضحلك 😊",
    "اتفضل، دي المعلومة اللي محتاجها 🌟",
    "حاضر، تحت أمرك 😊",
    "يسعدني أساعدك 🌷 اتفضل التفاصيل:",
    "من عيوني 😊 خليني أقولك:",
    "أهلاً بيك، عندي لك الإجابة 🎓",
    "سؤال في محله 👏 اتفضل:",
    "بكل ترحيب 🤗 دي التفاصيل:",
]
CLOSERS = [
    "ولو محتاج أي حاجة تانية أنا في الخدمة 🎓",
    "لو عندك أي سؤال تاني اسألني براحتك 😊",
    "أتمنى أكون أفدتك 🌟 وأنا موجود لأي استفسار تاني",
    "ربنا يوفقك! ولو في حاجة تانية قولي 😊",
    "نورتني بسؤالك 🌷 ولو في أي حاجة تانية أنا هنا",
    "بالتوفيق في دراستك يا هندسة 💪 وأنا دايمًا تحت أمرك",
    "ولو فيه أي حاجة مش واضحة قولي وأنا أوضحها لك 🤗",
    "يا رب أكون وصّلتلك اللي محتاجه 😊 اسأل في أي وقت",
]

# ---------- الردود الإنجليزي ----------
EN_DOMAIN = [
    "institute", "dhiet", "delta", "department", "major", "admission", "admit", "apply", "application",
    "tansik", "fee", "tuition", "cost", "scholarship", "discount", "credit", "gpa", "cgpa", "grade",
    "graduat", "exam", "schedule", "timetable", "result", "dean", "doctor", "professor", "student",
    "training", "internship", "certificate", "transcript", "course", "semester", "level", "bylaw",
    "engineering", "civil", "architect", "communication", "electronic", "contact", "address", "phone",
    "email", "library", "lab", "accredit", "quality", "attendance", "advisor", "housing", "transport",
    "campus", "transfer", "military",
]
EN_OFFTOPIC = [
    (["football", "soccer", "match", "messi", "ronaldo", "player", "premier league", "world cup"],
     ["That's a fun football question 😂 but my specialty here is Delta Institute. I can help with studying, departments, admissions and student services 🎓"]),
    (["python", "java", "javascript", "html", "c++", "coding", "programming", "code"],
     ["Nice choice! 😄 But my job here is helping with everything about Delta Institute. Want to know about the departments or courses?"]),
    (["joke", "funny", "make me laugh"],
     ["😂 Looks like you need a break from studying! I'm here to answer your questions about the institute whenever you're ready."]),
]
NO_INFO_EN = [
    "That's a great question 😊 but unfortunately the answer isn't in the information I have, and I apologize for that 🙏 Please contact the institute administration, they'll be happy to help:\n📞 0502529808 - 0502529809\n📧 info@dhiet.edu.eg",
    "Good question 👌 sorry, I don't have that information, and I apologize I couldn't help with it 🙏 The institute administration is the best place to ask:\n📞 0502529808 - 0502529809\n📧 info@dhiet.edu.eg",
    "Thank you for asking 😊 I don't have a confirmed answer to that and I'd rather not give you inaccurate information. Please reach out to the institute administration:\n📞 0502529808 - 0502529809\n📧 info@dhiet.edu.eg",
]
GENERIC_REDIRECT_EN = [
    "Nice question 😊 but unfortunately I don't have an answer for it, as I specialize in Delta Institute information. If it's about the institute and wasn't clear, could you rephrase it? 🙏 The administration is also happy to help:\n📞 0502529808 - 0502529809",
    "I apologize, that's a bit outside the information I have 🙏 I'm the academic assistant of Delta Institute and can help with departments, admissions, studying and student services. For anything else about the institute, please contact the administration:\n📞 0502529808 - 0502529809",
]
CLARIFY_EN = [
    "Sorry, I'm not sure I understood what you mean 🙏 Could you please clarify your question a bit? I can help with departments, admissions, studying, training and student services 😊",
    "Could you please tell me a bit more about what you mean? 😊 That way I can give you the best answer.",
]
DID_YOU_MEAN_EN = [
    "Sorry, I'm not sure I understood your question 🙏 Do you mean: \"{q}\"?\nIf yes, send it to me like that and I'll answer right away. If not, please clarify a little more 😊",
]
OPENERS_EN = [
    "Sure, happy to help! 😊",
    "Great question! 👌",
    "Of course, let me explain 😊",
    "Here you go, this is what you need 🌟",
    "My pleasure! 🌷 Here are the details:",
    "Glad you asked! 🤗 Here you go:",
    "Absolutely, let me tell you 🎓",
]
CLOSERS_EN = [
    "Let me know if you need anything else, I'm here to help 🎓",
    "Feel free to ask me anything else 😊",
    "I hope that helps! 🌟 I'm here for any other question",
    "Good luck with your studies! 💪 I'm always here for you",
    "If anything isn't clear, just tell me and I'll explain more 🤗",
]


def is_domain(query):
    n = norm(query.lower())
    if is_english(query):
        return re.search(r"\b(" + "|".join(EN_DOMAIN) + ")", n) is not None
    return any(w in n for w in DOMAIN)


def fallback_reply(query, near=None):
    """المعلومة مش عندي، أو السؤال مش واضح، أو بره التخصص. near = أقرب سؤال عندي (لو قريب كفاية)."""
    en = is_english(query)
    n = norm(query.lower())
    if near:
        near = near.strip().rstrip("?؟ ")
    # 1) سؤال عن المعهد
    if is_domain(query):
        if near:  # قريب من حاجة عندي: اسأله "تقصد كذا؟"
            return random.choice(DID_YOU_MEAN_EN if en else DID_YOU_MEAN).format(q=near)
        return random.choice(NO_INFO_EN if en else NO_INFO)  # اعتذار + التوجه للإدارة
    # 2) سؤال بره التخصص (كورة، برمجة، نكت...)
    for words, pool in (EN_OFFTOPIC if en else OFFTOPIC):
        if any(w in n for w in words):
            return random.choice(pool)
    # 3) سؤال قصير أو مش واضح
    if len(query.split()) <= 3:
        if near:
            return random.choice(DID_YOU_MEAN_EN if en else DID_YOU_MEAN).format(q=near)
        return random.choice(CLARIFY_EN if en else CLARIFY)
    # 4) أي حاجة تانية: اعتذار لبق + إدارة المعهد
    return random.choice(GENERIC_REDIRECT_EN if en else GENERIC_REDIRECT)


def parse_knowledge(path="knowledge.txt"):
    """كل بلوك: سطور 'س:' (صيغ السؤال) ثم 'ج:' (الإجابة). البلوكات بينها سطر فاضي."""
    with open(path, encoding="utf-8") as f:
        blocks = [b for b in f.read().strip().split("\n\n") if b.strip()]
    answers, questions, q_to_ans = [], [], []
    for b in blocks:
        qs, ans_lines, in_answer = [], [], False
        for line in b.split("\n"):
            if not in_answer and line.startswith("س:"):
                qs.append(line[2:].strip())
            elif line.startswith("ج:") and not in_answer:
                in_answer = True
                ans_lines.append(line[2:].strip())
            elif in_answer:
                ans_lines.append(line)
        if qs and ans_lines:
            answers.append("\n".join(ans_lines).strip())
            for q in qs:
                questions.append(q)
                q_to_ans.append(len(answers) - 1)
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
    "اسالني عن اي حاجة تخص المعهد , وانا تحت امرك 😊"
)
_logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")

st.markdown(
    """<div class="hero"><h1>🎓 Delta Bot | المرشد الأكاديمي الذكي لمعهد الدلتا العالي</h1><p></p><small>المعلومات مستمدة من الموقع الرسمي للمعهد · آخر تحديث: 21 نوفمبر 2026</small></div>""",
    unsafe_allow_html=True,
)

# الواجهة بتظهر الأول، وبعدين الموديل بيتحمّل (مرة واحدة بس)
model, index, tfidf, lex, questions, q_to_ans, answers = load_bot()

if "msgs" not in st.session_state:
    st.session_state.msgs = [{"role": "assistant", "content": WELCOME}]
if "last" not in st.session_state:
    st.session_state.last = None  # (آخر سؤال، رقم آخر إجابة) لفهم الأسئلة المتتابعة


def format_answer(text):
    """كل سطر لوحده تحت بعض من غير سطر فاضي، والشرطة (-) أو الرقم بيتكتبوا جنب الكلام مباشرة (مش علامة قايمة منفصلة)."""
    out = []
    for l in text.split("\n"):
        l = l.strip()
        if not l:
            continue
        m = re.match(r"^[-•*]\s+(.*)$", l)
        if m:
            l = "\\- " + m.group(1)          # شرطة عادية جنب الكلام
        else:
            m = re.match(r"^(\d+)[.)]\s+(.*)$", l)
            if m:
                l = f"{m.group(1)}\\. {m.group(2)}"  # رقم جنب الكلام
        out.append(l)
    return "  \n".join(out)  # سطر جديد تحت بعض من غير سطر فاضي


EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\u2764]")


def _pick(pool, key):
    """اختار عبارة عشوائية من غير ما تتكرر نفس العبارة ورا بعض."""
    last = st.session_state.get(key)
    choices = [p for p in pool if p != last] or pool
    pick = random.choice(choices)
    st.session_state[key] = pick
    return pick


def wrap_answer(answer, en):
    """يلبّس الإجابة الرسمية افتتاحية لطيفة وخاتمة ودودة. الردود الودودة أصلاً (فيها إيموجي) بتتسيب زي ما هي."""
    if EMOJI.search(answer):
        return answer
    opener = _pick(OPENERS_EN if en else OPENERS, "last_open")
    closer = _pick(CLOSERS_EN if en else CLOSERS, "last_close")
    return f"{opener}\n\n{answer}\n\n{closer}"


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
    prefix, query, chat_only = small_talk(question)
    if chat_only:
        return prefix

    score, qid = search(query)
    # سؤال متابعة قصير ("وقسم الاتصالات؟"): اربطه بآخر موضوع اتكلمنا فيه
    last = st.session_state.last
    if score < THRESHOLD and last and len(query.split()) <= 5:
        s2, q2 = search(f"{last[0]} {query}")
        if s2 >= THRESHOLD and q_to_ans[q2] != last[1]:
            score, qid = s2, q2

    if score >= THRESHOLD:
        ans_id = q_to_ans[qid]
        answer = format_answer(answers[ans_id])
        st.session_state.last = (query, ans_id)
        if not prefix:
            answer = wrap_answer(answer, is_english(query))
    else:
        near = questions[qid] if score >= NEAR else None
        answer = fallback_reply(query, near)
    return f"{prefix}\n\n{answer}" if prefix else answer


question = st.chat_input("اكتب سؤالك هنا...")
if question:
    st.session_state.msgs.append({"role": "user", "content": question})
    with st.spinner("لحظة وهجاوبك..."):
        reply = get_answer(question)
    st.session_state.msgs.append({"role": "assistant", "content": reply})

_user_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "user.png")
BOT_AVATAR = _logo_path if os.path.exists(_logo_path) else "🎓"
USER_AVATAR = _user_path if os.path.exists(_user_path) else "👷"

for m in st.session_state.msgs:
    avatar = BOT_AVATAR if m["role"] == "assistant" else USER_AVATAR
    with st.chat_message(m["role"], avatar=avatar):
        st.markdown(m["content"])
