import os
import cv2
import numpy as np
import tensorflow as tf
import json
import time
from tkinter import *
from tkinter import ttk
from PIL import Image, ImageTk

# Пути
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "total_new_model_gondoni.h5")
CLASSES_PATH = os.path.join(BASE_DIR, "model", "class_indices.json")

# Загружаем модель и классы
model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    class_indices = json.load(f)
classes = [cls for cls, _ in sorted(class_indices.items(), key=lambda x: x[1])]
IMG_SIZE = (224, 224)

# Параметры камеры
cap = cv2.VideoCapture(0)
PREDICTION_HISTORY = []
MAX_HISTORY = 10
last_update = time.time()
UPDATE_INTERVAL = 2.0
label_text = "Определение..."

# Tkinter окно
root = Tk()
root.title("Eco Trash Scanner")
root.geometry("800x600")

logo_img = Image.open("eco-scam-logo.png")  # твой файл
logo_img = logo_img.resize((100, 100))
logo_photo = ImageTk.PhotoImage(logo_img)
logo_label = Label(root, image=logo_photo, bg="white")
logo_label.pack(pady=5)

title_label = Label(root, text="ECO - Scan", font=("Arial", 18), fg="black")
title_label.pack(pady=10)  # отступ сверху


video_label = Label(root)
video_label.pack()

def update_frame():
    global last_update, label_text

    ret, frame = cap.read()
    if not ret:
        return

    h, w, _ = frame.shape
    box_size = 224
    x1 = w // 2 - box_size // 2
    y1 = h // 2 - box_size // 2
    x2 = x1 + box_size
    y2 = y1 + box_size
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Подготовка ROI
    roi = frame[y1:y2, x1:x2]
    roi_resized = cv2.resize(roi, IMG_SIZE)
    roi_norm = roi_resized / 255.0
    roi_input = np.expand_dims(roi_norm, axis=0)

    # Предсказание
    preds = model.predict(roi_input, verbose=0)
    class_id = np.argmax(preds)
    PREDICTION_HISTORY.append(class_id)
    if len(PREDICTION_HISTORY) > MAX_HISTORY:
        PREDICTION_HISTORY.pop(0)

    # Обновление текста
    current_time = time.time()
    if current_time - last_update > UPDATE_INTERVAL:
        majority_class_id = max(set(PREDICTION_HISTORY), key=PREDICTION_HISTORY.count)
        confidence = preds[0][majority_class_id] if majority_class_id == class_id else None
        label_text = f"{classes[majority_class_id]}"
        if confidence is not None:
            label_text += f": {confidence*100:.1f}%"
        last_update = current_time

    # Вывод надписи
    cv2.putText(frame, label_text, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Конвертация в формат Tkinter
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)

    video_label.after(10, update_frame)

def on_close():
    cap.release()
    root.destroy()

# for_baha = Label(root, text="баха пожалуйста не бей нас и не убивай, если будешь убивать то не сильно пжпж, мы исправимся <3 эко сиськи", font=("Arial", 9), fg="black")
# for_baha.pack(pady=10)  # отступ сверху

root.protocol("WM_DELETE_WINDOW", on_close)

# Запуск
update_frame()
root.mainloop()

