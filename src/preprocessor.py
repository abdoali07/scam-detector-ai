import re

FRANCO_MAP = {
    "mabrook": "مبروك", "kasebt": "كسبت", "7esabak": "حسابك",
    "et2afal": "اتقفل", "bank": "بنك", "fawry": "فوري",
    "prize": "جائزة", "link": "رابط", "edkhol": "ادخل", "she7na": "شحنة",
    "bta2tak": "بطاقتك", "el": "ال", "mn": "من", "3al": "على", "eb3at": "ابعت"
}

def normalize_text(text):
    text = str(text).lower()
    for franco, arabic in FRANCO_MAP.items():
        text = re.sub(r"\b" + franco + r"\b", arabic, text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"[ـ\-_*]", "", text)
    text = re.sub(r"(.)\1+", r"\1", text)
    return text

def extract_features(raw_text):
    raw_lower = str(raw_text).lower()
    clean = normalize_text(raw_text)

    # 1. كشف الروابط
    has_url = bool(re.search(r"https?://\S+|www\.\S+|\S+\.(?:com|net|xyz|ly|me|cc)\S*|\[suspicious link\]|\[phishing link\]|\[fake", raw_lower))

    # 2. كشف طلب بيانات بنكية أو فيزا أو أكواد (شامل العامية المصرية)
    asks_secret = bool(re.search(
        r"(الرقم السري|كود التحقق|الكود|صوره البطاقه|رقم البطاقه|بيانات البطاقه|بيانات الفيزه|الفيزه|الفيزا|بيانات حسابك|بياناتك|باسورد|كلمه السر|ارقام الكارت|cvv|otp|pin|password|visa|card details|verify your account|confirm your details)",
        clean + " " + raw_lower
    ))

    # 3. كشف الاستعجال أو الإغراء المالي أو التهديد
    financial_lure = bool(re.search(
        r"(بسرعه|فورا|حالا|دلوقتي|مبروك|كسبت|جائزه|مجانا|قرض|منحه|استثمر|اربح|فودافون كاش|انستاباي|مصاريف|رسوم|ايقاف|موقوف|حظر|تجميد|انذار|مخالفه|won|winner|prize|free|urgent|immediately|suspended|unpaid|fee|gift card|claim|congrats)",
        clean + " " + raw_lower
    ))

    # 4. كشف وجود رقم موبايل للتواصل أو التحويل
    has_phone = bool(re.search(r"01[0125][0-9]{8}|\+?\d{10,13}", raw_lower))

    # 5. رسائل تنبيهات رسمية حقيقية (بدون روابط ولا طلب بيانات)
    is_legit_notice = (
        bool(re.search(r"(تم خصم|تم ايداع|تم سحب|تم شحن|تم تجديد باقه|لا تشاركه مع احد|لا تفصح عنه|لن نطلب منك|your verification code is)", clean + " " + raw_lower))
        and not has_url
        and not asks_secret
    )

    reasons = []
    if has_url:
        reasons.append("🔗 تحتوي على رابط خارجي أو مشبوه")
    if asks_secret:
        reasons.append("🔑 تطلب بيانات فيزا/بطاقة أو كود تحقق (OTP) أو رقم سري")
    if financial_lure:
        reasons.append("💰 تحتوي على استعجال أو إغراء مالي أو تهديد بإيقاف الحساب")
    if has_phone:
        reasons.append("📱 تطلب التواصل أو التحويل على رقم هاتف")
    if is_legit_notice:
        reasons.append("🏦 صيغة إشعار بنكي/خدمي رسمي مع تحذير عدم مشاركة الكود")

    return {
        "clean_text": clean,
        "has_url": has_url,
        "asks_secret": asks_secret,
        "financial_lure": financial_lure,
        "has_phone": has_phone,
        "is_legit_notice": is_legit_notice,
        "reasons": reasons
    }