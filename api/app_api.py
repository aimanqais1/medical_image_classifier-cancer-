
# api/app_api.py
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

import io, os, json, uuid, logging
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageEnhance

# ===== PyTorch / timm =====
import torch
from torchvision import transforms
import timm

# ---------------- إعداد التسجيل ----------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("skin-cancer-api")

# ---------------- إعداد التطبيق ----------------
app = FastAPI(
    title="نظام تصنيف سرطان الجلد - API",
    description="خدمة API لتصنيف صور سرطان الجلد (PyTorch/timm) متوافقة مع واجهة Streamlit",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "*",
        "http://localhost", "http://127.0.0.1",
        "http://localhost:8501", "http://127.0.0.1:8501",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- مجلدات العمل ----------------
BASE_DIR   = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR= BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"
for d in (UPLOAD_DIR, RESULTS_DIR, MODELS_DIR): d.mkdir(parents=True, exist_ok=True)

app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")

# ---------------- معلومات الفئات ----------------
DEFAULT_CLASS_NAMES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
CLASS_DESCRIPTIONS = {
    "AKIEC": {"name":"التقرن السفعي والسرطان داخل الظهارة","description":"آفة جلدية محتملة التسرطن تحتاج لمتابعة طبية","severity":"متوسط إلى عالي","recommendations":"مراجعة طبيب الجلدية فوراً","color":"#ff6b6b"},
    "BCC":   {"name":"سرطان الخلايا القاعدية","description":"أكثر أنواع سرطان الجلد شيوعاً وأقلها خطورة","severity":"متوسط","recommendations":"استشارة طبية في أقرب وقت","color":"#4ecdc4"},
    "BKL":   {"name":"آفات حميدة تشبه التقرن","description":"آفات جلدية حميدة لا تحتاج عادة لعلاج","severity":"منخفض","recommendations":"مراقبة دورية","color":"#45b7d1"},
    "DF":    {"name":"الورم الليفي الجلدي","description":"نمو حميد في الجلد يمكن إزالته جراحياً","severity":"منخفض","recommendations":"استشارة طبية عند الحاجة","color":"#96ceb4"},
    "MEL":   {"name":"سرطان الجلد (الميلانوما)","description":"أخطر أنواع سرطان الجلد يحتاج تدخل طبي فوري","severity":"عالي جداً","recommendations":"تدخل طبي عاجل - مراجعة طبيب الأورام","color":"#ff4757"},
    "NV":    {"name":"وحمة الخلايا الصباغية","description":"شامة عادية حميدة تحتاج مراقبة دورية","severity":"منخفض","recommendations":"فحص دوري كل 6 أشهر","color":"#3742fa"},
    "VASC":  {"name":"آفات الأوعية الدموية","description":"تغيرات في الأوعية الدموية الجلدية","severity":"منخفض إلى متوسط","recommendations":"استشارة طبية للتقييم","color":"#f0932b"},
}

# ---------------- نماذج البيانات ----------------
class PredictionRequest(BaseModel):
    image_url: Optional[str] = None
    enhance_image: bool = True
    include_probabilities: bool = True

class PredictionResponse(BaseModel):
    prediction_id: str
    predicted_class: str
    confidence: float
    class_info: Dict[str, Any]
    probabilities: Optional[Dict[str, float]] = None
    image_info: Dict[str, Any]
    processing_time: float
    timestamp: str
    is_dummy: bool = False

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
    uptime: str
    total_predictions: int
    device: str
    model_name: str
    num_classes: int

class StatsResponse(BaseModel):
    total_predictions: int
    predictions_today: int
    predictions_this_week: int
    most_common_class: Optional[str]
    average_confidence: float
    class_distribution: Dict[str, int]

# ---------------- إعدادات النموذج (مطابقة للـ Streamlit) ----------------
MODEL_NAME   = os.getenv("MODEL_NAME", "resnet50")        # timm model (تقدر تغيّره)
WEIGHTS_FILE = os.getenv("WEIGHTS_FILE", "cancer_best_model.pth")  # اسم ملف الأوزان
WEIGHTS_PATH = (MODELS_DIR / WEIGHTS_FILE) if not Path(WEIGHTS_FILE).exists() else Path(WEIGHTS_FILE)
LABELS_PATH  = Path(os.getenv("LABELS_FILE", MODELS_DIR / "labels.json"))
IMG_SIZE     = 224
MEAN         = [0.485, 0.456, 0.406]
STD          = [0.229, 0.224, 0.225]
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- تحميل أسماء الفئات ----------------
def load_labels(path: Path) -> List[str]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return list(data)
            if isinstance(data, dict):
                if "class_names" in data and isinstance(data["class_names"], list):
                    return list(data["class_names"])
                if all(isinstance(k, str) and isinstance(v, int) for k, v in data.items()):
                    return [name for name, _ in sorted(data.items(), key=lambda kv: kv[1])]
                if all(str(k).isdigit() and isinstance(v, str) for k, v in data.items()):
                    items = sorted(((int(k), v) for k, v in data.items()), key=lambda x: x[0])
                    return [v for _, v in items]
        except Exception as e:
            logger.warning(f"labels.json parsing failed: {e}")
    return DEFAULT_CLASS_NAMES

CLASS_NAMES = load_labels(LABELS_PATH)

# ---------------- بناء/تحميل النموذج ----------------
MODEL = None

def build_and_load_model() -> torch.nn.Module:
    if not WEIGHTS_PATH.exists():
        logger.warning(f"⚠️ لم يتم العثور على ملف الأوزان: {WEIGHTS_PATH}. سيعمل النظام بتنبؤ وهمي.")
        return None
    try:
        model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=len(CLASS_NAMES))
        state = torch.load(str(WEIGHTS_PATH), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        state = { (k.replace("module.","",1) if k.startswith("module.") else k): v for k, v in state.items() }
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            logger.info(f"State dict mismatches: missing={len(missing)}, unexpected={len(unexpected)}")
        model.to(DEVICE).eval()
        logger.info(f"✅ Model loaded: {MODEL_NAME} | weights: {WEIGHTS_PATH} | device: {DEVICE}")
        return model
    except Exception as e:
        logger.error(f"❌ خطأ في تحميل النموذج: {e}")
        return None

# ---------------- تحويل/معالجة الصورة ----------------
TFM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

def preprocess_image(img: Image.Image, enhance: bool = True) -> torch.Tensor:
    # نفس روح تحسين الصورة القديمة (اختياري)
    if enhance:
        try:
            img = ImageEnhance.Contrast(img).enhance(1.2)
            img = ImageEnhance.Sharpness(img).enhance(1.1)
        except Exception:
            pass
    return TFM(img.convert("RGB")).unsqueeze(0).to(DEVICE)

# ---------------- ذاكرة التشغيل ----------------
app_start_time = datetime.now()
prediction_history: List[Dict[str, Any]] = []

def save_prediction_history():
    try:
        hist_path = BASE_DIR / "api_prediction_history.json"
        # احتفظ بآخر 1000
        if len(prediction_history) > 1000:
            prediction_history[:] = prediction_history[-1000:]
        hist_path.write_text(json.dumps(prediction_history, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        logger.error(f"خطأ في حفظ تاريخ التنبؤات: {e}")

def load_prediction_history():
    try:
        hist_path = BASE_DIR / "api_prediction_history.json"
        if hist_path.exists():
            data = json.loads(hist_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                prediction_history.extend(data)
        logger.info(f"Loaded history entries: {len(prediction_history)}")
    except Exception as e:
        logger.error(f"خطأ في تحميل تاريخ التنبؤات: {e}")

# ---------------- أحداث التطبيق ----------------
@app.on_event("startup")
async def startup_event():
    global MODEL
    MODEL = build_and_load_model()
    load_prediction_history()
    logger.info("API is ready.")

@app.on_event("shutdown")
async def shutdown_event():
    save_prediction_history()
    logger.info("API stopped.")

# ---------------- المسارات الأساسية ----------------
@app.get("/", response_model=Dict[str, str])
async def root():
    return {
        "message": "مرحباً بك في نظام تصنيف سرطان الجلد (PyTorch/timm)",
        "developer": "المهندس أيمن قيس",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    uptime = datetime.now() - app_start_time
    return HealthResponse(
        status="healthy",
        model_loaded=(MODEL is not None),
        version="2.0.0",
        uptime=str(uptime),
        total_predictions=len(prediction_history),
        device=str(DEVICE),
        model_name=MODEL_NAME,
        num_classes=len(CLASS_NAMES),
    )

@app.get("/classes", response_model=Dict[str, Dict[str, Any]])
async def get_classes():
    return CLASS_DESCRIPTIONS

# ---------------- التنبؤ ----------------
async def predict_image(img: Image.Image, enhance: bool = True):
    if MODEL is None:
        # تنبؤ وهمي (إذا ما في أوزان)
        import random
        probs = [random.random() for _ in CLASS_NAMES]
        s = sum(probs); probs = [p/s for p in probs]
        idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        return idx, probs, True

    x = preprocess_image(img, enhance)
    with torch.no_grad():
        logits = MODEL(x)
        if logits.ndim == 2 and logits.shape[0] == 1:
            logits = logits[0]
        probs = torch.softmax(logits, dim=0)
        idx = int(torch.argmax(probs).item())
        probs = [float(p.item()) for p in probs]
    return idx, probs, False

@app.post("/predict", response_model=PredictionResponse)
async def predict_skin_cancer(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    enhance_image: bool = True,
    include_probabilities: bool = True
):
    start_time = datetime.now()
    prediction_id = str(uuid.uuid4())

    # تحقق نوع الملف
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="يجب أن يكون الملف صورة")

    # قراءة الصورة
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="تعذّر قراءة الصورة")

    # معلومات الصورة
    image_info = {
        "filename": file.filename,
        "size": img.size,
        "format": getattr(img, "format", None),
        "mode": img.mode,
        "file_size": len(contents),
    }

    # حفظ الصورة الواردة (اختياري)
    try:
        (UPLOAD_DIR / f"{prediction_id}_{file.filename}").write_bytes(contents)
    except Exception:
        pass

    # تنبؤ
    idx, probs, is_dummy = await predict_image(img, enhance_image)
    conf = float(probs[idx]) * 100.0
    pred_name = CLASS_NAMES[idx] if 0 <= idx < len(CLASS_NAMES) else f"CLASS_{idx}"

    processing_time = (datetime.now() - start_time).total_seconds()
    class_info = CLASS_DESCRIPTIONS.get(pred_name, {"name": pred_name})
    prob_dict = {name: p*100.0 for name, p in zip(CLASS_NAMES, probs)} if include_probabilities else None

    response = PredictionResponse(
        prediction_id=prediction_id,
        predicted_class=pred_name,
        confidence=conf,
        class_info=class_info,
        probabilities=prob_dict,
        image_info=image_info,
        processing_time=processing_time,
        timestamp=datetime.now().isoformat(),
        is_dummy=is_dummy
    )

    # حفظ في التاريخ
    prediction_history.append({
        "prediction_id": prediction_id,
        "filename": file.filename,
        "predicted_class": pred_name,
        "confidence": conf,
        "processing_time": processing_time,
        "timestamp": response.timestamp,
        "is_dummy": is_dummy
    })
    background_tasks.add_task(save_prediction_history)
    return response

# ---------------- إحصائيات ----------------
@app.get("/stats", response_model=StatsResponse)
async def get_statistics():
    if not prediction_history:
        return StatsResponse(
            total_predictions=0,
            predictions_today=0,
            predictions_this_week=0,
            most_common_class=None,
            average_confidence=0.0,
            class_distribution={}
        )
    now = datetime.now()
    today = now.date()
    week_ago = now - timedelta(days=7)

    preds_today = [p for p in prediction_history if datetime.fromisoformat(p["timestamp"]).date() == today]
    preds_week  = [p for p in prediction_history if datetime.fromisoformat(p["timestamp"]) >= week_ago]

    cls_counts: Dict[str,int] = {}
    confs: List[float] = []
    for p in prediction_history:
        cls = p["predicted_class"]
        cls_counts[cls] = cls_counts.get(cls, 0) + 1
        confs.append(float(p["confidence"]))

    most_common = max(cls_counts.items(), key=lambda kv: kv[1])[0] if cls_counts else None
    avg_conf = (sum(confs) / len(confs)) if confs else 0.0

    return StatsResponse(
        total_predictions=len(prediction_history),
        predictions_today=len(preds_today),
        predictions_this_week=len(preds_week),
        most_common_class=most_common,
        average_confidence=avg_conf,
        class_distribution=cls_counts
    )

# ---------------- إدارة التاريخ ----------------
@app.get("/predictions", response_model=List[Dict[str, Any]])
async def get_predictions(limit: int = 50, offset: int = 0, class_filter: Optional[str] = None):
    data = prediction_history
    if class_filter:
        data = [p for p in data if p["predicted_class"] == class_filter]
    data = sorted(data, key=lambda x: x["timestamp"], reverse=True)
    return data[offset: offset+limit]

@app.get("/predictions/{prediction_id}", response_model=Dict[str, Any])
async def get_prediction(prediction_id: str):
    p = next((x for x in prediction_history if x["prediction_id"] == prediction_id), None)
    if not p:
        raise HTTPException(status_code=404, detail="التنبؤ غير موجود")
    return p

@app.delete("/predictions/{prediction_id}")
async def delete_prediction(prediction_id: str, background_tasks: BackgroundTasks):
    global prediction_history
    p = next((x for x in prediction_history if x["prediction_id"] == prediction_id), None)
    if not p:
        raise HTTPException(status_code=404, detail="التنبؤ غير موجود")

    prediction_history = [x for x in prediction_history if x["prediction_id"] != prediction_id]
    try:
        img_path = UPLOAD_DIR / f"{prediction_id}_{p['filename']}"
        if img_path.exists():
            img_path.unlink()
    except Exception as e:
        logger.warning(f"لم يتم حذف الصورة: {e}")

    background_tasks.add_task(save_prediction_history)
    return {"message": "تم حذف التنبؤ بنجاح"}

# ---------------- تشغيل محلي ----------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app_api:app", host="0.0.0.0", port=8000, reload=True, log_level="info")

