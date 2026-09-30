import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import pyautogui
import math
import threading
import time
import keyboard
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode


MONITOR_WIDTH, MONITOR_HEIGHT = pyautogui.size()        # Pega tamanho do monitor
CENTER_X = MONITOR_WIDTH // 2                           # Pega centro do monitor
CENTER_Y = MONITOR_HEIGHT // 2                          # Pega centro do monitor
mouse_control_enabled = False                           # Controle do mouse desativado por padrão
filter_length = 8                                       # Media de 8 frames para suavização do movimento do mouse

options = FaceLandmarkerOptions(                        # Configurações do FaceLandmarker
    base_options=python.BaseOptions(model_asset_path="face_landmarker.task"), # Caminho do modelo
    running_mode=VisionTaskRunningMode.IMAGE,           # Modo de execução: IMAGE (processamento de imagens)
    num_faces=1                                         # Número máximo de faces a serem detectadas
)

FACE_OUTLINE_INDICES = [                                # Índices dos landmarks que formam o contorno do rosto
    10, 338, 297, 332, 284, 251, 389, 356,              
    454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109
]

# Shared mouse target position
mouse_target = [CENTER_X, CENTER_Y]                     # Posição alvo do mouse (inicialmente no centro da tela)
mouse_lock = threading.Lock()                           # Lock para sincronizar o acesso à posição alvo do mouse entre threads

calibration_offset_yaw = 0                              # Offset de calibração para o ângulo de guinada (yaw)
calibration_offset_pitch = 0                            # Offset de calibração para o ângulo de inclinação (pitch)

# Buffers to store recent ray data                      # Buffers para armazenar dados recentes do raio
ray_origins = deque(maxlen=filter_length)               # Buffers para armazenar dados recentes do raio
ray_directions = deque(maxlen=filter_length)            # Buffers para armazenar dados recentes do raio

# Open camera
cap = cv2.VideoCapture("http://192.168.1.9:4747/video")

# Landmark indices for bounding box
LANDMARKS = {
    "left": 234,
    "right": 454,
    "top": 10,
    "bottom": 152,
    "front": 1,
}

def mouse_mover():                                      # Funcao para mover o mouse com base na posição alvo
    while True:                                         
        if mouse_control_enabled:                       # Se o controle do mouse estiver habilitado, move o mouse para a posição alvo
            with mouse_lock:                            # Lock para sincronizar o acesso à posição alvo do mouse
                x, y = mouse_target                     # Pega a posição alvo do mouse
            pyautogui.moveTo(x, y)                      # Move o mouse para a posição alvo
        time.sleep(0.01)                                # Pequena pausa para evitar uso excessivo da CPU

def landmark_to_np(landmark, w, h):                     # Converte um landmark do MediaPipe para coordenadas de pixel
    return np.array([landmark.x * w, landmark.y * h, landmark.z * w])   # Converte um landmark do MediaPipe para coordenadas de pixel

threading.Thread(target=mouse_mover, daemon=True).start()   # Inicia a thread para mover o mouse em segundo plano

# ── programa principal ──────────────────────────────────────────
with FaceLandmarker.create_from_options(options) as landmarker: # Cria o FaceLandmarker com as opções especificadas

    while cap.isOpened():                               # Enquanto a câmera estiver aberta, lê frames e processa-os
        ret, frame = cap.read()                         # Lê um frame da câmera
        if not ret:                                     # Se não conseguiu ler o frame, sai do loop
            break                                      

        h, w, _ = frame.shape                           # Pega altura e largura do frame

        # ← API nova: converte BGR→RGB e cria mp.Image 
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)    # Converte o frame de BGR para RGB
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb) # Cria um objeto mp.Image a partir do frame RGB
        result = landmarker.detect(mp_image)            # Detecta landmarks faciais no frame usando o FaceLandmarker

        # ← API nova: result.face_landmarks em vez de results.multi_face_landmarks
        if result.face_landmarks:                       # Se foram detectados landmarks faciais, processa-os
            face_landmarks = result.face_landmarks[0]   # Pega os landmarks da primeira face detectada
            landmarks_frame = np.zeros_like(frame)      # Cria uma imagem preta para desenhar os landmarks

            # Desenha todos os landmarks
            for i, landmark in enumerate(face_landmarks):   # Para cada landmark detectado, converte para coordenadas de pixel e desenha um círculo na imagem landmarks_frame
                pt = landmark_to_np(landmark, w, h)     # Converte o landmark para coordenadas de pixel
                x, y = int(pt[0]), int(pt[1])           # Converte as coordenadas para inteiros
                if 0 <= x < w and 0 <= y < h:           # Se as coordenadas estiverem dentro da imagem, desenha um círculo na imagem landmarks_frame
                    color = (155, 155, 155) if i in FACE_OUTLINE_INDICES else (255, 25, 10)     # Define a cor do círculo dependendo se o landmark faz parte do contorno do rosto ou não
                    cv2.circle(landmarks_frame, (x, y), 3, color, -1)   # Desenha um círculo na imagem landmarks_frame
                    frame[y, x] = (255, 255, 255)       # Desenha um ponto branco no frame original para cada landmark detectado

            # Pontos-chave do bounding box
            key_points = {}                             # Dicionário para armazenar os pontos-chave do bounding box da face
            for name, idx in LANDMARKS.items():         # Para cada ponto-chave definido em LANDMARKS, converte o landmark correspondente para coordenadas de pixel e desenha um círculo no frame original
                pt = landmark_to_np(face_landmarks[idx], w, h)  # Converte o landmark correspondente para coordenadas de pixel
                key_points[name] = pt                   # Armazena o ponto-chave no dicionário key_points
                x, y = int(pt[0]), int(pt[1])           # Converte as coordenadas para inteiros
                cv2.circle(frame, (x, y), 4, (0, 0, 0), -1) # Desenha um círculo preto no frame original para cada ponto-chave do bounding box

            left   = key_points["left"]                 # Pega o ponto-chave "left" do bounding box da face
            right  = key_points["right"]                # Pega o ponto-chave "right" do bounding box da face
            top    = key_points["top"]                  # Pega o ponto-chave "top" do bounding box da face
            bottom = key_points["bottom"]               # Pega o ponto-chave "bottom" do bounding box da face
            front  = key_points["front"]                # Pega o ponto-chave "front" do bounding box da face

            # Eixos orientados pela geometria da cabeça
            right_axis = (right - left)                 # Calcula o eixo "right" da cabeça como a diferença entre os pontos-chave "right" e "left"
            right_axis /= np.linalg.norm(right_axis)    # Normaliza o eixo "right" da cabeça para ter comprimento 1

            up_axis = (top - bottom)                    # Calcula o eixo "up" da cabeça como a diferença entre os pontos-chave "top" e "bottom"
            up_axis /= np.linalg.norm(up_axis)          # Normaliza o eixo "up" da cabeça para ter comprimento 1

            forward_axis = np.cross(right_axis, up_axis)    # Projeta um raio estilo joystick a partir da geometria da cabeça usando o produto vetorial dos eixos "right" e "up"
            forward_axis /= np.linalg.norm(forward_axis)    # Normaliza o eixo "forward" da cabeça para ter comprimento 1
            forward_axis = -forward_axis  # aponta para fora do rosto   # Inverte o eixo "forward" da cabeça para apontar para fora do rosto

            center = (left + right + top + bottom + front) / 5  # Calcula o centro da cabeça como a média dos pontos-chave "left", "right", "top", "bottom" e "front"

            half_width  = np.linalg.norm(right - left) / 2  # Calcula a metade da largura da cabeça como a metade da distância entre os pontos-chave "right" e "left"
            half_height = np.linalg.norm(top - bottom) / 2  # Calcula a metade da altura da cabeça como a metade da distância entre os pontos-chave "top" e "bottom"
            half_depth  = 80                            # Define a metade da profundidade da cabeça como 80 pixels (valor arbitrário para visualização)

            # Cantos do cubo wireframe
            def corner(x_sign, y_sign, z_sign):
                return (center
                        + x_sign * half_width  * right_axis
                        + y_sign * half_height * up_axis
                        + z_sign * half_depth  * forward_axis)

            cube_corners = [
                corner(-1,  1, -1), corner( 1,  1, -1),
                corner( 1, -1, -1), corner(-1, -1, -1),
                corner(-1,  1,  1), corner( 1,  1,  1),
                corner( 1, -1,  1), corner(-1, -1,  1),
            ]

            def project(pt3d):
                return int(pt3d[0]), int(pt3d[1])

            cube_corners_2d = [project(pt) for pt in cube_corners]
            edges = [
                (0,1),(1,2),(2,3),(3,0),
                (4,5),(5,6),(6,7),(7,4),
                (0,4),(1,5),(2,6),(3,7),
            ]
            for i, j in edges:
                cv2.line(frame, cube_corners_2d[i], cube_corners_2d[j], (255, 125, 35), 2)

            # Suavização por média dos últimos frames
            ray_origins.append(center)
            ray_directions.append(forward_axis)

            avg_origin    = np.mean(ray_origins, axis=0)
            avg_direction = np.mean(ray_directions, axis=0)
            avg_direction /= np.linalg.norm(avg_direction)

            reference_forward = np.array([0, 0, -1])

            xz_proj = np.array([avg_direction[0], 0, avg_direction[2]])
            xz_proj /= np.linalg.norm(xz_proj)
            yaw_rad = math.acos(np.clip(np.dot(reference_forward, xz_proj), -1.0, 1.0))
            if avg_direction[0] < 0:
                yaw_rad = -yaw_rad

            yz_proj = np.array([0, avg_direction[1], avg_direction[2]])
            yz_proj /= np.linalg.norm(yz_proj)
            pitch_rad = math.acos(np.clip(np.dot(reference_forward, yz_proj), -1.0, 1.0))
            if avg_direction[1] > 0:
                pitch_rad = -pitch_rad

            yaw_deg   = np.degrees(yaw_rad)
            pitch_deg = np.degrees(pitch_rad)

            if yaw_deg < 0:
                yaw_deg = abs(yaw_deg)
            elif yaw_deg < 180:
                yaw_deg = 360 - yaw_deg

            if pitch_deg < 0:
                pitch_deg = 360 + pitch_deg

            raw_yaw_deg   = yaw_deg
            raw_pitch_deg = pitch_deg

            yawDegrees   = 20
            pitchDegrees = 10

            yaw_deg   += calibration_offset_yaw
            pitch_deg += calibration_offset_pitch

            screen_x = int(((yaw_deg - (180 - yawDegrees)) / (2 * yawDegrees)) * MONITOR_WIDTH)
            screen_y = int(((180 + pitchDegrees - pitch_deg) / (2 * pitchDegrees)) * MONITOR_HEIGHT)

            screen_x = max(10, min(MONITOR_WIDTH  - 10, screen_x))
            screen_y = max(10, min(MONITOR_HEIGHT - 10, screen_y))

            print(f"Screen position: x={screen_x}, y={screen_y}")

            if mouse_control_enabled:
                with mouse_lock:
                    mouse_target[0] = screen_x
                    mouse_target[1] = screen_y

            ray_length = 2.5 * half_depth
            ray_end    = avg_origin - avg_direction * ray_length

            cv2.line(frame,          project(avg_origin), project(ray_end), (15, 255, 0), 3)
            cv2.line(landmarks_frame, project(avg_origin), project(ray_end), (15, 255, 0), 3)

            cv2.imshow("Facial Landmarks", landmarks_frame)

        cv2.imshow("Head-Aligned Cube", frame)

        if keyboard.is_pressed('f7'):
            mouse_control_enabled = not mouse_control_enabled
            print(f"[Mouse Control] {'Enabled' if mouse_control_enabled else 'Disabled'}")
            time.sleep(0.3)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            calibration_offset_yaw   = 180 - raw_yaw_deg
            calibration_offset_pitch = 180 - raw_pitch_deg
            print(f"[Calibrated] Offset Yaw: {calibration_offset_yaw}, Offset Pitch: {calibration_offset_pitch}")

cap.release()
cv2.destroyAllWindows()