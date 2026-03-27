import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

os.system("cls")

CAMERA_URL = "http://192.168.1.8:4747/video"

# baixa o modelo necessário
# https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
# coloca na pasta do projeto

#Define como o MediaPipe vai rodar.
#VisionTaskRunningMode.IMAGE significa que processa um frame por vez.
#num_faces=1 limita para detectar só um rosto. 
#Os dois False desativam dados extras que não precisamos. '''

options = FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionTaskRunningMode.IMAGE,
    num_faces=1,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False
)

cap = cv2.VideoCapture(CAMERA_URL)

# Carrega o modelo na memória e entra no loop que roda enquanto a câmera estiver aberta.
with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        #Lê um frame da câmera.
        ret, frame = cap.read()
        #Se não conseguir ler, sai do loop.
        if not ret:
            break
        # espelha a imagem para ficar mais natural
        frame = cv2.flip(frame, 1)

        # converte para RGB porque o MediaPipe espera nesse formato
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # cria um objeto de imagem do MediaPipe a partir do array RGB
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Processa a imagem e obtém os resultados
        result = landmarker.detect(mp_image)

        #Passa o frame pelo modelo.
        #Se detectar um rosto, percorre todos os 468 landmarks
        #converte as coordenadas normalizadas (0.0 a 1.0) para pixels reais e 
        #desenha um círculo verde em cada ponto.
        if result.face_landmarks:
            print("Rosto detectado!")
            # desenha os pontos manualmente
            h, w = frame.shape[:2]
            for landmark in result.face_landmarks[0]:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
        else:
            print("Nenhum rosto detectado")
        
        #Exibe o frame com os pontos desenhados.
        cv2.imshow("Teste MediaPipe", frame)
        #Espera 1ms por uma tecla. Se for 'q', sai do loop.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
