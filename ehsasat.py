import cv2
from deepface import DeepFace
from PIL import Image, ImageDraw, ImageFont
import arabic_reshaper
from bidi.algorithm import get_display
import numpy as np

# مسیر به یک فونت فارسی (تغییر بده به فونت نصب‌شده روی سیستم‌ت)
font_path = "BNazanin.ttf"  # یا مثلاً "Vazir.ttf"

cap = cv2.VideoCapture(0)

print("در حال اجرا... برای خروج 'q' را بزنید.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        # تشخیص احساس و سن
        results = DeepFace.analyze(frame, actions=['emotion', 'age'], enforce_detection=False)

        face = results[0]
        emotion = face['dominant_emotion']
        age = int(face['age'])
        region = face['region']
        x, y, w, h = region['x'], region['y'], region['w'], region['h']

        if x > 0 and y > 0:
            # رسم مستطیل روی فریم اصلی
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

            # متن فارسی: احساس و سن
            emotion_text = f"{emotion}"  # مثلاً happy
            age_text = f"سن: {age}"

            # فارسی‌سازی و اصلاح جهت متن‌ها
            # تعریف دیکشنری احساسات
            emotion_dict = {
                "angry": "عصبانی",
                "disgust": "منزجر",
                "fear": "ترسیده",
                "happy": "شاد",
                "sad": "غمگین",
                "surprise": "متعجب",
                "neutral": "خنثی"
            }

            # داخل حلقه اصلی:
            emotion_eng = face['dominant_emotion']
            emotion_fa = emotion_dict.get(emotion_eng, "نامشخص")

            # reshaping و bidi
            reshaped_emotion = arabic_reshaper.reshape(emotion_fa)
            bidi_emotion = get_display(reshaped_emotion)

            reshaped_age = arabic_reshaper.reshape(age_text)
            bidi_age = get_display(reshaped_age)

            # تبدیل تصویر OpenCV به PIL برای نوشتن فارسی
            frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(frame_pil)
            font = ImageFont.truetype(font_path, 30)

            # موقعیت نوشتن
            draw.text((x, y - 30), bidi_emotion, font=font, fill=(255, 0, 0))
            draw.text((x, y + h + 10), bidi_age, font=font, fill=(255, 255, 255))

            # تبدیل دوباره به OpenCV
            frame = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)

    except Exception as e:
        pass

    cv2.imshow("Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
