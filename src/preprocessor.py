import re

# قاموس تحويل كلمات النصب الفرانكو لعربي
FRANCO_MAP = {
    "mabrook": "مبروك", "kasebt": "كسبت", "7esabak": "حسابك",
    "et2afal": "اتقفل", "bank": "بنك", "fawry": "فوري",
    "prize": "جائزة", "link": "رابط", "edkhol": "ادخل"
}

# قوايم كلمات الخطر
SCAM_KEYWORDS = [
    "مبروك", "كسبت", "جائزة", "مجانا", "ايقاف", "تحديث", "فورا",
    "حسابك", "البطاقة", "الرقم السري", "حول", "فودافون كاش", "اضغط",
    "موقوف", "تعليق", "مصاريف ادارية", "قرض", "الكود"
]

def normalize_text(text):
    text = str(text).lower()
    for franco, arabic in FRANCO_MAP.items():
        text = text.replace(franco, arabic)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"[ـ\-_*]", "", text)
    text = re.sub(r"(.)\1+", r"\1", text)
    return text

def extract_features(raw_text):
    clean = normalize_text(raw_text)
    
    urls = re.findall(r"https?://\S+|www\.\S+|\S+\.(?:com|net|xyz|ly|me)\S*", raw_text.lower())
    has_url = len(urls) > 0
    is_short_url = any(s in raw_text.lower() for s in ["bit.ly", "tinyurl", "cutt.ly", "t.co"])
    has_phone = bool(re.search(r"01[0125][0-9]{8}", raw_text))
    
    matched_words = [w for w in SCAM_KEYWORDS if w in clean]
    keyword_score = min(len(matched_words) * 15, 50)
    
    is_official_bank = (
        any(w in clean for w in ["تم خصم", "كود التحقق", "تم ايداع", "تجديد باقه", "كود تفعيل"])
        and not has_url
    )

    return {
        "clean_text": clean,
        "has_url": has_url,
        "is_short_url": is_short_url,
        "has_phone": has_phone,
        "matched_words": matched_words,
        "keyword_score": keyword_score,
        "is_official_bank": is_official_bank
    }

# تجربة سريعة للتأكد إن الكود شغال
if __name__ == "__main__":
    test_msg = "مبرووووك حـسـابـك كسب جائزة اضغط هنا http://bit.ly/win او كلم 01012345678"
    print(extract_features(test_msg))