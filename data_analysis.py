import os
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

def analyze_data(data_dir):
    print(f"تحليل البيانات في المسار: {data_dir}")
    subdirs = ["train", "validation", "test"]
    class_counts = {}

    for subdir in subdirs:
        path = os.path.join(data_dir, "Skin Cancer Detection", subdir)
        if not os.path.exists(path):
            print(f"المسار {path} غير موجود. تخطي.")
            continue
        print(f"فحص المجلد: {path}")
        for class_name in os.listdir(path):
            class_path = os.path.join(path, class_name)
            if os.path.isdir(class_path):
                count = len(os.listdir(class_path))
                if class_name not in class_counts:
                    class_counts[class_name] = {"train": 0, "validation": 0, "test": 0}
                class_counts[class_name][subdir] = count
                print(f"  {subdir}/{class_name}: {count} صور")

    print("\nملخص عدد الصور لكل فئة:")
    for class_name, counts in class_counts.items():
        total = sum(counts.values())
        print(f"  {class_name}: التدريب={counts["train"]}, التحقق={counts["validation"]}, الاختبار={counts["test"]}, الإجمالي={total}")

    # رسم بياني لتوزيع الفئات
    class_names = list(class_counts.keys())
    train_counts = [class_counts[c]["train"] for c in class_names]
    val_counts = [class_counts[c]["validation"] for c in class_names]
    test_counts = [class_counts[c]["test"] for c in class_names]

    fig, ax = plt.subplots(figsize=(12, 7))
    bar_width = 0.2
    index = range(len(class_names))

    bar1 = plt.bar([i - bar_width for i in index], train_counts, bar_width, label="تدريب")
    bar2 = plt.bar(index, val_counts, bar_width, label="تحقق")
    bar3 = plt.bar([i + bar_width for i in index], test_counts, bar_width, label="اختبار")

    plt.xlabel("فئة سرطان الجلد", fontsize=12)
    plt.ylabel("عدد الصور", fontsize=12)
    plt.title("توزيع فئات صور سرطان الجلد", fontsize=14)
    plt.xticks(index, class_names, rotation=45, ha="right", fontsize=10)
    plt.yticks(fontsize=10)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig("class_distribution.png")
    print("تم حفظ رسم بياني لتوزيع الفئات: class_distribution.png")

    # عرض بعض الصور العشوائية من كل فئة
    print("\nعرض بعض الصور العشوائية...")
    plt.figure(figsize=(15, 10))
    for i, class_name in enumerate(class_names):
        class_path = os.path.join(data_dir, "Skin Cancer Detection", "train", class_name)
        if os.path.exists(class_path):
            images = os.listdir(class_path)
            if images:
                img_name = images[0] # خذ أول صورة كمثال
                img_path = os.path.join(class_path, img_name)
                try:
                    img = Image.open(img_path)
                    plt.subplot(2, 4, i + 1) # 2 صفوف، 4 أعمدة (لأن هناك 7 فئات)
                    plt.imshow(img)
                    plt.title(class_name, fontsize=10)
                    plt.axis("off")
                except Exception as e:
                    print(f"لم يتمكن من تحميل الصورة {img_path}: {e}")
    plt.tight_layout()
    plt.savefig("sample_images.png")
    print("تم حفظ صور عينة: sample_images.png")

if __name__ == "__main__":
    analyze_data("./data")

