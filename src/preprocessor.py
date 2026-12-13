import re
import unicodedata

# ---------------- 1) قاموس الفرانكو ----------------
FRANCO_MAP = {
    # فلوس وبنوك
    "flous": "فلوس", "felous": "فلوس", "floos": "فلوس", "7esab": "حساب", "7esabak": "حسابك",
    "tahweel": "تحويل", "ta7weel": "تحويل", "7awel": "حول", "7aweltelak": "حولتلك",
    "raseed": "رصيد", "rasid": "رصيد", "bank": "بنك", "fawry": "فوري", "visa": "فيزا",
    "card": "كارت", "cart": "كارت", "bta2a": "بطاقه", "beta2a": "بطاقه", "bta2tak": "بطاقتك",
    "code": "كود", "kod": "كود", "byanatak": "بياناتك", "bayanatak": "بياناتك",
    # جوايز وإغراء
    "mabrook": "مبروك", "mabrouk": "مبروك", "kasebt": "كسبت", "ksbt": "كسبت",
    "gayza": "جايزه", "gaiza": "جايزه", "prize": "جايزه", "mosab2a": "مسابقه",
    "mosabka": "مسابقه", "maganan": "مجانا", "bebalash": "ببلاش", "2ard": "قرض",
    # أفعال الطلب
    "eb3at": "ابعت", "eb3atly": "ابعتلي", "edkhol": "ادخل", "dakhal": "دخل",
    "dakhhal": "دخل", "akked": "اكد", "aktab": "اكتب", "sagel": "سجل", "edfa3": "ادفع",
    "efta7": "افتح", "edghat": "اضغط",
    # تهديد واستعجال
    "et2afal": "اتقفل", "hayet2afel": "هيتقفل", "hatetwa2af": "هتتوقف",
    "delwa2ty": "دلوقتي", "bsor3a": "بسرعه", "7alan": "حالا",
    # أخرى
    "link": "رابط", "she7na": "شحنه", "masareef": "مصاريف", "rosoom": "رسوم",
    "el": "ال", "mn": "من", "3al": "على", "3ala": "على",
}
FRANCO_RE = re.compile(r"\b(" + "|".join(sorted(FRANCO_MAP, key=len, reverse=True)) + r")\b")

ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ئ": "ي", "ؤ": "و"})

# الروابط: عادية، أو متخفية [.] ، أو مكان محجوز زي [phishing link]
URL_RE = re.compile(
    r"https?://\S+|www\.\S+|\[[^\]]*link[^\]]*\]|\[fake[^\]]*\]"
    r"|\b(?:goo\.gl|t\.co|is\.gd)/\S+"
    r"|\b[a-z0-9\-]+(?:\.|\[\.\])(?:com|net|org|xyz|ly|me|cc|top|info|online|site|example)\b\S*"
)
SHORT_OR_SUSPICIOUS = re.compile(
    r"bit\.ly|tinyurl|cutt\.ly|t\.co/|goo\.gl/|is\.gd/|\.(?:xyz|top|cc|ly)\b|\[\.\]|phishing|suspicious|scam|fake"
)


def _basic_clean(text):
    """تنظيف عام من غير ترجمة الفرانكو"""
    text = unicodedata.normalize("NFKC", str(text)).lower().translate(ARABIC_DIGITS)
    text = re.sub(r"[\u064B-\u065F\u0670\u0640\u200B-\u200F]", "", text)   # تشكيل وتطويل ورموز خفية
    text = text.translate(LETTERS).replace("’", "'")
    # حروف متقطعة للتحايل: L.O.A.N أو e-x-p-i-r-e
    text = re.sub(r"\b(?:[a-z][.\-_*]){2,}[a-z]\b", lambda m: re.sub(r"[.\-_*]", "", m.group()), text)
    text = re.sub(r"([ء-ي])\1{2,}", r"\1", text)      # مبرووووك -> مبروك
    text = re.sub(r"([a-z])\1{2,}", r"\1\1", text)    # freeee -> free (الأرقام متتلمسش)
    return re.sub(r"\s+", " ", text).strip()


def normalize_text(text):
    text = _basic_clean(text)
    parts, last = [], 0
    for m in URL_RE.finditer(text):                    # الروابط تفضل زي ما هي
        parts.append(FRANCO_RE.sub(lambda w: FRANCO_MAP[w.group()], text[last:m.start()]))
        parts.append(m.group())
        last = m.end()
    parts.append(FRANCO_RE.sub(lambda w: FRANCO_MAP[w.group()], text[last:]))
    return "".join(parts)


def _rx(pattern):
    """بنوحد حروف الأنماط بنفس طريقة النص عشان يتطابقوا"""
    return re.compile(pattern.translate(LETTERS))


# ---------------- 2) الأنماط ----------------
# جمل التحذير الأمني: بنشيلها قبل ما ندور على طلب البيانات
WARNING = _rx(
    r"(لا تشارك|لا تفصح|لن نطلب|متديش|متشاركش|never share|do not share|don't share|never ask|"
    r"do not click|don't click)(?:(?!لكن|ابعت|ارسل| but | send | reply )[^.!?\n]){0,70}"
)
ASK = (r"(ابعت|محتاج منك|عايز منك|هات |قولي|قول لي|املي|ارسل|ادخل|ادخال|دخل|اكتب|سجل|اكد|تاكيد|تحديث|حدث|"
       r"\b(?:send|reply|enter|submit|share|confirm|verify|update|provide|complete|scan|text)\b)")
SECRET = (r"(الرقم السري|كود(?! المشروع)|رقم (?:الحساب|حسابك)|ارقام الل|البطاقه|بطاقه|الكارت|كارت|بياناتك|البيانات|بيانات (?:حسابك|الدخول)|فيزا|الفيزه|باسورد|كلمه (?:السر|المرور)|"
          r"\b(?:pin|otp|cvv|password|passport|ssn|code|identity|national id|visa|(?:bank )?account number|"
          r"card (?:details|info)|bank details|(?:payment|billing|account) (?:details|info\w*)|"
          r"your (?:information|details|account))\b)")
ASKS_SECRET = _rx(ASK + r".{0,45}?" + SECRET + r"|passport verification")

PRIZE = _rx(r"كسبت(?!ا)|الفايز|فزت|رقمك كسب|جايزه|مسابقه|مجانا|ببلاش|قرض|منحه|اربح|هتكسب|استثمر|براتب|"
            r"\b(?:won a|you've won|you have won|winner|prize|reward|gift card|free gift|loan|"
            r"selected|awarded|lucky draw|guaranteed|earn|profits?|refund|cash now)\b")
THREAT = _rx(r"ايقاف|موقوف|معلق|تعليق|تجميد|الحظر|انذار|مخالفه|حجز اداري|اتقفل|هيتقفل|هتتوقف|متتوقفش|"
             r"\b(?:suspend\w*|suspension|disabled|locked|disconnect\w*|legal action|final notice|"
             r"unpaid|declined|unauthorized|virus|deleted|expires? (?:today|tonight))\b")
MONEY_ASK = _rx(r"(ابعت|حول|ادفع|سدد).{0,30}?(جنيه|egp|فلوس|رسوم|مصاريف)|مصاريف (?:شحن|اداريه|جمرك)|"
                r"(?:حول|حولي|حولو) \d+|رسوم|ترجعهم|momken terg3hom|اعاده تحويل|"
                r"\bpay (?:here|now)\b|\b(?:pay|send|deposit)\b.{0,40}?(?:\$|egp|\bfee|money|payment|gift card|charge)")
URGENT = _rx(r"بسرعه|فورا|حالا(?!ت)|دلوقتي|خلال (?:ساعه|ساعتين)|النهارده|"
             r"\b(?:urgent|immediately|now|today|tonight|before midnight|within \w+ (?:hours?|minutes?))\b")
OFFICIAL = _rx(r"تم (?:خصم|ايداع|سحب|شحن|تجديد|سداد|استلام|تغيير)|لا تشاركه|لا تفصح|لن نطلب|ولا تشاركه|"
               r"verification code is|never share|will never ask|has been credited|successfully")
PHONE = re.compile(r"(?<![\d])(?:(?:\+?20|0)[\s\-]?1[0125](?:[\s\-]?\d){8}|\+\d{10,13})(?!\d)")
WALLET = _rx(r"فودافون كاش|انستاباي|محفظ|vodafone cash|instapay|wallet")


# ---------------- 3) استخراج الخصائص ----------------
def extract_features(raw_text):
    clean = normalize_text(raw_text)
    base = _basic_clean(raw_text)
    both = base + " \n " + clean                 # النص الأصلي + المترجم

    has_url = bool(URL_RE.search(base))
    has_phone = bool(PHONE.search(base))

    no_warnings = WARNING.sub(" ", base) + " \n " + WARNING.sub(" ", clean)
    asks_secret = bool(ASKS_SECRET.search(no_warnings))

    prize = bool(PRIZE.search(both))
    threat = bool(THREAT.search(both))
    money = bool(MONEY_ASK.search(no_warnings))
    urgent = bool(URGENT.search(both))
    # الاستعجال لوحده مش دليل (الصحاب برضه بيقولوا دلوقتي)
    financial_lure = prize or threat or money or (urgent and (has_url or has_phone or asks_secret))

    is_legit_notice = bool(OFFICIAL.search(both)) and not (
        has_url or has_phone or asks_secret or money or prize
    )

    reasons = []
    if has_url:
        kind = "مختصر أو مشبوه" if SHORT_OR_SUSPICIOUS.search(base) else "خارجي"
        reasons.append(f"🔗 تحتوي على رابط {kind}")
    if asks_secret:
        reasons.append("🔑 تطلب بيانات حساسة (بطاقة / OTP / رقم سري)")
    if prize:
        reasons.append("🎁 إغراء بجائزة أو قرض أو ربح")
    if threat:
        reasons.append("⚠️ تهديد بإيقاف حساب أو غرامة")
    if money:
        reasons.append("💸 تطلب دفع أو تحويل فلوس")
    if urgent and financial_lure:
        reasons.append("⏰ أسلوب استعجال")
    if has_phone:
        wallet = " (مع ذكر محفظة إلكترونية)" if WALLET.search(both) else ""
        reasons.append("📱 تحتوي على رقم موبايل" + wallet)
    if is_legit_notice:
        reasons.append("🏦 صيغة إشعار رسمي بدون رابط أو طلب بيانات")

    return {
        "clean_text": clean,
        "has_url": has_url,
        "asks_secret": asks_secret,
        "financial_lure": financial_lure,
        "has_phone": has_phone,
        "is_legit_notice": is_legit_notice,
        "reasons": reasons,
    }


if __name__ == "__main__":
    tests = [
        ("عربي نصب", "مبرووووك كسبت 5000 جنيه! ابعت صورة البطاقة على ٠١٠١٢٣٤٥٦٧٨"),
        ("فرانكو نصب", "7esabak et2afal, edkhol 3al link w dakhhal el code http://bit.ly/x1"),
        ("إنجليزي نصب", "URGENT: your account is suspended. Verify your account: [phishing link]"),
        ("بنك آمنة", "كود التحقق الخاص بك هو 894120 لا تشاركه مع احد حتى موظفي البنك"),
        ("صحاب آمنة", "ana nazel el gam3a delwa2ty te7eb a3ady 3aleek?"),
    ]
    for name, msg in tests:
        f = extract_features(msg)
        print(f"\n=== {name} ===\nالأصل : {msg}\nالمنظف: {f['clean_text']}")
        for key in ("has_url", "asks_secret", "financial_lure", "has_phone", "is_legit_notice"):
            print(f"  {key:16}: {f[key]}")
        print("  الأسباب:", " | ".join(f["reasons"]) or "لا يوجد")