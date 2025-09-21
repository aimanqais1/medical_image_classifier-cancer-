# streamlit_app.py — واجهة عميل لـ FastAPI مع الحفاظ على التنسيقات وبدون st.secrets

import os
import io
import requests
import streamlit as st
from PIL import Image

# ================== تكوين الصفحة ==================
st.set_page_config(
    page_title="Skin Cancer Classification - Eng. Ayman Qais",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================== إعدادات الاتصال بالـ API (بدون secrets) ==================
API_URL_DEFAULT = os.getenv("API_URL", "http://127.0.0.1:8000")
if "API_URL" not in st.session_state:
    st.session_state["API_URL"] = API_URL_DEFAULT

DEFAULT_CLASS_NAMES = ["AKIEC","BCC","BKL","DF","MEL","NV","VASC"]
DEFAULT_CLASS_DESCRIPTIONS = {
    "AKIEC": "التقرن السفعي والسرطان داخل الظهارة",
    "BCC":   "سرطان الخلايا القاعدية",
    "BKL":   "آفات حميدة تشبه التقرن",
    "DF":    "الورم الليفي الجلدي",
    "MEL":   "سرطان الجلد (الميلانوما)",
    "NV":    "وحمة الخلايا الصباغية",
    "VASC":  "آفات الأوعية الدموية"
}

# ================== دوال الواجهة مع الكاش (نمرر العنوان) ==================
@st.cache_data(show_spinner=False, ttl=60)
def api_health(api_base: str):
    try:
        r = requests.get(f"{api_base}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"status": "down", "error": str(e)}

@st.cache_data(show_spinner=False, ttl=300)
def api_classes(api_base: str):
    try:
        r = requests.get(f"{api_base}/classes", timeout=5)
        r.raise_for_status()
        desc = r.json()  # dict {class: {...}}
        keys = list(desc.keys())
        ordered = [c for c in DEFAULT_CLASS_NAMES if c in keys] + [c for c in keys if c not in DEFAULT_CLASS_NAMES]
        return desc, ordered
    except Exception:
        return DEFAULT_CLASS_DESCRIPTIONS, DEFAULT_CLASS_NAMES

def predict_via_api(image_pil: Image.Image, api_base: str, enhance=True, include_probs=True):
    buf = io.BytesIO()
    image_pil.save(buf, format="PNG")
    buf.seek(0)
    files = {"file": ("upload.png", buf, "image/png")}
    params = {
        "enhance_image": str(bool(enhance)).lower(),
        "include_probabilities": str(bool(include_probs)).lower()
    }
    r = requests.post(f"{api_base}/predict", files=files, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    idx = 0  # يمكن استخلاصه من probabilities عند الحاجة
    return data["predicted_class"], float(data["confidence"]), idx, data

# ===================== العنوان =====================
st.title("🔬 نظام تصنيف سرطان الجلد")
st.markdown("### تطوير: المهندس أيمن قيس")
st.markdown("---")

# ===================== الشريط الجانبي =====================
with st.sidebar:
    st.header("📋 معلومات المشروع")
    st.markdown("""
**نظام ذكي لتصنيف سرطان الجلد**  
يعتمد على خادم **FastAPI** للتنبؤ باستخدام نموذج PyTorch/timm، مع واجهة Streamlit لعرض النتائج.

**الفئات المدعومة:**
- AKIEC: التقرن السفعي والسرطان داخل الظهارة
- BCC: سرطان الخلايا القاعدية
- BKL: آفات حميدة تشبه التقرن
- DF: الورم الليفي الجلدي
- MEL: سرطان الجلد (الميلانوما)
- NV: وحمة الخلايا الصباغية
- VASC: آفات الأوعية الدموية
""")

    st.subheader("🌐 إعداد الاتصال")
    api_input = st.text_input("API URL", value=st.session_state["API_URL"], help="مثال: http://127.0.0.1:8000")
    if api_input != st.session_state["API_URL"]:
        st.session_state["API_URL"] = api_input
        # امسح كاش الدوال عند تغيير العنوان
        api_health.clear()
        api_classes.clear()

    API_URL = st.session_state["API_URL"]

    health = api_health(API_URL)
    if health.get("status") == "healthy":
        st.success(f"الخادم متصل ✅ | جهاز: {health.get('device','—')} | موديل: {health.get('model_name','—')}")
        st.caption(f"الزمن التشغيلي: {health.get('uptime','—')}")
    else:
        st.error("تعذر الاتصال بالـ API ❌")
        if "error" in health:
            st.code(str(health["error"]), language="text")

    st.subheader("⚙️ خيارات التنبؤ")
    enhance_image = st.toggle("تحسين الصورة قبل التنبؤ", value=True)
    include_probs = st.toggle("إرجاع احتمالات كل الفئات", value=True)

# جلب وصف الفئات وترتيب العرض
CLASS_DESCRIPTIONS, CLASS_NAMES = api_classes(API_URL)

# ===================== المحتوى الرئيسي (عمودان) =====================
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📤 رفع الصورة")
    uploaded_file = st.file_uploader(
        "اختر صورة للتصنيف",
        type=['png', 'jpg', 'jpeg'],
        help="يرجى رفع صورة بصيغة PNG أو JPG أو JPEG"
    )

    image_pil = None
    if uploaded_file is not None:
        try:
            image_pil = Image.open(uploaded_file)
            st.image(image_pil, caption="الصورة المرفوعة", use_container_width=True)
        except Exception as e:
            st.error(f"تعذر قراءة الصورة: {e}")

    predict_btn = st.button("🔍 تصنيف الصورة", type="primary", disabled=image_pil is None)

with col2:
    st.header("📊 نتائج التصنيف")
    if uploaded_file is None:
        st.info("يرجى رفع صورة أولاً لعرض نتائج التصنيف هنا.")

if predict_btn and image_pil is not None:
    with st.spinner("جاري الاتصال بالخادم والتصنيف..."):
        try:
            pred, conf, idx, resp = predict_via_api(
                image_pil, API_URL, enhance=enhance_image, include_probs=include_probs
            )

            with col2:
                st.header("📊 نتائج التصنيف")
                if resp.get("is_dummy"):
                    st.warning("⚠️ هذا تنبؤ وهمي من الخادم (لم تُحمّل أوزان صالحة).")

                st.success(f"**الفئة المتوقعة:** {pred}")
                full_desc = (CLASS_DESCRIPTIONS.get(pred, {}) or {}).get("description") or DEFAULT_CLASS_DESCRIPTIONS.get(pred, "—")
                st.info(f"**الوصف:** {full_desc}")

                st.metric("مستوى الثقة", f"{conf:.2f}%")
                st.progress(min(max(conf/100.0, 0.0), 1.0))

                if conf > 80:
                    st.success("🎯 مستوى ثقة عالي")
                elif conf > 60:
                    st.warning("⚠️ مستوى ثقة متوسط")
                else:
                    st.error("❌ مستوى ثقة منخفض")

                with st.expander("📝 معلومات إضافية"):
                    probs_txt = "—"
                    probs_dict = resp.get("probabilities")
                    if isinstance(probs_dict, dict) and probs_dict:
                        ordered = [(c, probs_dict.get(c, 0.0)) for c in CLASS_NAMES]
                        probs_lines = [f"- **{c}**: {p:.2f}%" for c, p in ordered]
                        probs_txt = "\n".join(probs_lines)

                    img_info = resp.get("image_info", {})
                    st.markdown(f"""
**تفاصيل التصنيف:**
- الفئة: `{pred}`
- الثقة: {conf:.2f}%
- عدد الفئات: {len(CLASS_NAMES)}
- أسماء الفئات: {', '.join(CLASS_NAMES)}
- معرف العملية: `{resp.get('prediction_id','—')}`
- زمن المعالجة: {resp.get('processing_time','—')} ثانية
- طابع زمني: {resp.get('timestamp','—')}

**احتمالات الفئات:**
{probs_txt}

**معلومات الصورة:**
- الاسم: `{img_info.get('filename','—')}`
- الحجم: {img_info.get('size','—')}
- النمط: {img_info.get('mode','—')}
- الصيغة: {img_info.get('format','—')}
- حجم الملف: {img_info.get('file_size','—')} بايت
""")
        except requests.exceptions.RequestException as e:
            with col2:
                st.header("📊 نتائج التصنيف")
                st.error("تعذر الاتصال بالـ API. تأكد أن الخادم يعمل وعنوانه صحيح.")
                st.code(str(e), language="text")

# ===================== الفوتر =====================
st.markdown("---")
st.markdown("### 📚 حول المشروع")

cc1, cc2, cc3 = st.columns(3)
with cc1:
    st.markdown("""
**🧠 التقنيات المستخدمة:**
- FastAPI (خادم التنبؤ)
- PyTorch + timm (النموذج)
- Streamlit (الواجهة)
- Python
""")
with cc2:
    st.markdown(f"""
**📈 مواصفات الواجهة:**
- اتصال API (حالي): `{st.session_state["API_URL"]}`
- عرض الثقة وBar تقدّم
- Expander للتفاصيل والاحتمالات
""")
with cc3:
    st.markdown("""
**👨‍💻 المطور:**
- المهندس أيمن قيس
- تخصص: الذكاء الاصطناعي
- المشروع: تصنيف سرطان الجلد
""")
