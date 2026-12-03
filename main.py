from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps
import numpy as np
import tensorflow as tf
import io

app = FastAPI(title="Fashion MNIST Classifier")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=False, 
    allow_methods=["*"],     
    allow_headers=["*"],     
)

# Загружаем модель
model = tf.keras.models.load_model("fashion_mnist_model.keras")

CLASS_NAMES = [
    "Футболка/Топ", "Брюки", "Свитер", "Платье", "Пальто",
    "Сандалии", "Рубашка", "Кроссовки", "Сумка", "Ботинки"
]


def preprocess_image(image: Image.Image):
    image = image.convert('L').resize((28, 28), Image.Resampling.LANCZOS)
    image = ImageOps.invert(image)  # Инверсия, если фон темный
    img_array = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=(0, -1))


# 1. Эндпоинт для отдачи HTML страницы (Фронтенд)
@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


# 2. Эндпоинт для распознавания (API)
@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        processed_image = preprocess_image(image)

        predictions = model.predict(processed_image)[0]
        predicted_class_idx = int(np.argmax(predictions))

        return {
            "class_name": CLASS_NAMES[predicted_class_idx],
            "confidence": round(float(predictions[predicted_class_idx]), 4)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
