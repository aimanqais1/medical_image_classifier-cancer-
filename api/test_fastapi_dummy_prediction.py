import requests
import os
from PIL import Image
import io
import json

# عنوان API
API_URL = "http://127.0.0.1:8000"

def create_dummy_image(filename="dummy_image.png", size=(224, 224)):
    """إنشاء صورة وهمية للاختبار"""
    img = Image.new("RGB", size, color = 'red')
    img.save(filename)
    print(f"تم إنشاء الصورة الوهمية: {filename}")
    return filename

def test_dummy_prediction():
    """اختبار وظيفة التنبؤ الوهمي في FastAPI"""
    dummy_image_path = create_dummy_image()
    
    try:
        with open(dummy_image_path, "rb") as f:
            files = {"file": (dummy_image_path, f, "image/png")}
            print("إرسال طلب التنبؤ إلى API...")
            response = requests.post(f"{API_URL}/predict", files=files)
        
        print(f"حالة الاستجابة: {response.status_code}")
        response_json = response.json()
        print("استجابة API:")
        print(json.dumps(response_json, indent=2, ensure_ascii=False))
        
        assert response.status_code == 200
        assert response_json["is_dummy"] == True
        assert "predicted_class" in response_json
        assert "confidence" in response_json
        print("✅ تم اختبار التنبؤ الوهمي بنجاح!")
        
    except requests.exceptions.ConnectionError:
        print("❌ فشل الاتصال بـ FastAPI. يرجى التأكد من تشغيل الخادم.")
    except AssertionError as e:
        print(f"❌ فشل الاختبار: {e}")
    except Exception as e:
        print(f"❌ حدث خطأ غير متوقع: {e}")
    finally:
        if os.path.exists(dummy_image_path):
            os.remove(dummy_image_path)
            print(f"تم حذف الصورة الوهمية: {dummy_image_path}")

if __name__ == "__main__":
    print("بدء اختبار وظيفة التنبؤ الوهمي لـ FastAPI...")
    test_dummy_prediction()

