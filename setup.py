import urllib.request
import os

models = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    # "hand_landmarker.task": "url aqui"
}

for filename, url in models.items():
    if not os.path.exists(filename):
        print(f"Baixando {filename}...")
        urllib.request.urlretrieve(url, filename)
        print(f"{filename} baixado!")
    else:
        print(f"{filename} já existe")