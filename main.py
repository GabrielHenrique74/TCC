import cv2
import mediapipe as mp
import numpy as np
import pyautogui
# from sklearn.linear_model import LinearRegression
import math
import threading
import time
import keyboard
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

# ─── CORREÇÃO CRÍTICA DO PYAUTOGUI ───────────────────────────────────────
pyautogui.PAUSE = 0          # Remove o delay de 0.1s (ESSENCIAL para fluidez)
pyautogui.FAILSAFE = False   # Impede que a thread morra se bater nos cantos da tela


CAMERA_URL   = "http://192.168.0.133:4747/video"
NARIZ        = 1
QUEIXO       = 152
AMPLIFICACAO = 15  # ← ajuste aqui para testar valores diferentes
ALPHA        = 0.10  # ← suavização do movimento (0.1 = mais suave, 0.3 = mais rápido)
PESO_IRIS    = 1.0   # Definição necessária para as funções abaixo

# ─── CONFIGURAÇÕES DO MONITOR E MOUSE ────────────────────────────────────
MONITOR_WIDTH, MONITOR_HEIGHT = pyautogui.size()
CENTER_X = MONITOR_WIDTH // 2
CENTER_Y = MONITOR_HEIGHT // 2
mouse_control_enabled = True


# Threads e compartilhamento de variáveis
mouse_target = [CENTER_X, CENTER_Y]
mouse_lock = threading.Lock()

# Variáveis de calibração e suavização
offset_yaw = 0.0
offset_pitch = 0.0

# EMA (Exponential Moving Average) para suavizar sem gerar delay
suavizacao = 0.4
yaw_suavizado = 0.0
pitch_suavizado = 0.0
primeiro_frame = True

# ─── CONFIGURAÇÕES DO MEDIAPIPE ──────────────────────────────────────────
options = FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionTaskRunningMode.IMAGE,
    num_faces=1
)

# ─── FUNÇÃO 1: CALCULAR ÂNGULOS COM SOLVEPNP ─────────────────────────────
def calcular_angulos_solvepnp(face_landmarks, w, h):
    face_2d = np.array([
        [face_landmarks[1].x * w, face_landmarks[1].y * h],     # Ponta do Nariz
        [face_landmarks[152].x * w, face_landmarks[152].y * h], # Queixo
        [face_landmarks[33].x * w, face_landmarks[33].y * h],   # Canto Externo Olho Esq
        [face_landmarks[263].x * w, face_landmarks[263].y * h], # Canto Externo Olho Dir
        [face_landmarks[61].x * w, face_landmarks[61].y * h],   # Canto Boca Esq
        [face_landmarks[291].x * w, face_landmarks[291].y * h]  # Canto Boca Dir
    ], dtype=np.float64)

    # Modelo Genérico 3D Corrigido (No OpenCV, Y positivo é para BAIXO)
    face_3d = np.array([
        [0.0, 0.0, 0.0],             # Ponta do Nariz
        [0.0, 330.0, -65.0],         # Queixo (Baixo)
        [-225.0, -170.0, -135.0],    # Canto Olho Esq (Cima, Esquerda)
        [225.0, -170.0, -135.0],     # Canto Olho Dir (Cima, Direita)
        [-150.0, 150.0, -125.0],     # Canto Boca Esq
        [150.0, 150.0, -125.0]       # Canto Boca Dir
    ], dtype=np.float64)

    focal_length = 1 * w
    cam_matrix = np.array([
        [focal_length, 0, w / 2],
        [0, focal_length, h / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_matrix = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)

    rmat, _ = cv2.Rodrigues(rvec)
    angulos, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    pitch = angulos[0] 
    yaw   = angulos[1] 
    roll  = angulos[2] 

    return pitch, yaw, roll, rvec, tvec, cam_matrix, dist_matrix

# ─── FUNÇÃO 2: CONTROLADOR DO MOUSE (Corrigido) ──────────────────────────
def mouse_mover():
    global mouse_target
    
    while True:
        if mouse_control_enabled:
            with mouse_lock:
                alvo_x, alvo_y = mouse_target
                
            # A leitura atual deve ficar DENTRO do loop para reconhecer uso manual
            pos_atual_x, pos_atual_y = pyautogui.position()
            
            # Zona Morta: ignora tremores minúsculos
            distancia = math.hypot(alvo_x - pos_atual_x, alvo_y - pos_atual_y)
            if distancia > 2.0: 
                try:
                    pyautogui.moveTo(alvo_x, alvo_y)
                except Exception:
                    pass # Evita que a thread morra se houver algum erro de monitor
                    
        time.sleep(0.01)

threading.Thread(target=mouse_mover, daemon=True).start()

# ─── FUNÇÕES AUXILIARES DE MODELO E QUADRANTE ───────────────────────────
def criar_modelo_calibracao(pontos_nariz, pontos_tela):
    nariz_array = np.array(pontos_nariz)
    tela_array = np.array(pontos_tela)

    medias = nariz_array.mean(axis=0)

    nariz_norm = (nariz_array - medias) * AMPLIFICACAO
    nariz_norm[:, 3] *= PESO_IRIS
    nariz_norm[:, 4] *= PESO_IRIS

    # Termo constante (intercept)
    X = np.hstack([nariz_norm, np.ones((nariz_norm.shape[0], 1))])

    # Mínimos quadrados via NumPy (não precisa de DLLs do SciPy)
    coef_x, _, _, _ = np.linalg.lstsq(X, tela_array[:, 0], rcond=None)
    coef_y, _, _, _ = np.linalg.lstsq(X, tela_array[:, 1], rcond=None)

    return coef_x, coef_y, medias


def prever_posicao_tela(nx, ny, inc, iris_x, iris_y, coef_x, coef_y, medias):
    """Converte [nariz + íris] para posição na tela usando NumPy."""
    entrada = np.array([[nx, ny, inc, iris_x, iris_y]])
    entrada_norm = (entrada - medias) * AMPLIFICACAO

    X_in = np.append(entrada_norm[0], 1.0)

    pred_x = np.dot(X_in, coef_x)
    pred_y = np.dot(X_in, coef_y)

    tela_x = float(np.clip(pred_x, 0.0, 1.0))
    tela_y = float(np.clip(pred_y, 0.0, 1.0))
    return tela_x, tela_y

def get_quadrante(tela_x, tela_y):
    """Retorna o quadrante (0-3) baseado na posição na tela."""
    if tela_x < 0.5 and tela_y < 0.5:
        return 0  # superior esquerdo
    elif tela_x >= 0.5 and tela_y < 0.5:
        return 1  # superior direito
    elif tela_x < 0.5 and tela_y >= 0.5:
        return 2  # inferior esquerdo
    else:
        return 3  # inferior direito

# ─── PROGRAMA PRINCIPAL ──────────────────────────────────────────────────
screen_w, screen_h = pyautogui.size()
pontos_nariz = []
pontos_tela_coletados = []
modelo_x = modelo_y = medias = None

cap = cv2.VideoCapture(CAMERA_URL)

with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        if result.face_landmarks:
            face_landmarks = result.face_landmarks[0]
            
            pitch, yaw, roll, rvec, tvec, cam_matrix, dist_matrix = calcular_angulos_solvepnp(face_landmarks, w, h)

            if primeiro_frame:
                yaw_suavizado = yaw
                pitch_suavizado = pitch
                primeiro_frame = False
            else:
                yaw_suavizado = (yaw * suavizacao) + (yaw_suavizado * (1.0 - suavizacao))
                pitch_suavizado = (pitch * suavizacao) + (pitch_suavizado * (1.0 - suavizacao))

            yaw_calibrado = yaw_suavizado - offset_yaw
            pitch_calibrado = pitch_suavizado - offset_pitch

            # Sensibilidade: Quantos graus de movimento cobrem a tela toda?
            sensibilidade_yaw = 20.0   
            sensibilidade_pitch = 15.0 

            # Para inverter o sentido do mouse, nós invertemos o SEGUNDO colchete (os pixels da tela)
            screen_x = int(np.interp(yaw_calibrado, [-sensibilidade_yaw, sensibilidade_yaw], [0, MONITOR_WIDTH]))
            screen_y = int(np.interp(pitch_calibrado, [-sensibilidade_pitch, sensibilidade_pitch], [MONITOR_HEIGHT, 0]))

            # Trava matemática para o cálculo nunca dar erro enviando coordenadas fantasmas
            screen_x = max(0, min(MONITOR_WIDTH, screen_x))
            screen_y = max(0, min(MONITOR_HEIGHT, screen_y))

            if mouse_control_enabled:
                with mouse_lock:
                    mouse_target[0] = screen_x
                    mouse_target[1] = screen_y

            # Visualização do Eixo 3D
            ponto_nariz_2d = (int(face_landmarks[1].x * w), int(face_landmarks[1].y * h))
            tamanho_eixo = 300.0
            eixos_3d = np.float32([[tamanho_eixo, 0, 0], [0, tamanho_eixo, 0], [0, 0, tamanho_eixo]])
            eixos_2d, _ = cv2.projectPoints(eixos_3d, rvec, tvec, cam_matrix, dist_matrix)
            
            p2_x = tuple(np.round(eixos_2d[0].ravel()).astype(int))
            p2_y = tuple(np.round(eixos_2d[1].ravel()).astype(int))
            p2_z = tuple(np.round(eixos_2d[2].ravel()).astype(int))
            
            cv2.line(frame, ponto_nariz_2d, p2_x, (255, 0, 0), 3) # Eixo X
            cv2.line(frame, ponto_nariz_2d, p2_y, (0, 255, 0), 3) # Eixo Y
            cv2.line(frame, ponto_nariz_2d, p2_z, (0, 0, 255), 3) # Eixo Z (Nariz)
            
            cv2.putText(frame, f"Yaw: {yaw_calibrado:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Pitch: {pitch_calibrado:.1f}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Mouse: ATIVADO" if mouse_control_enabled else "Mouse: PAUSADO", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if not mouse_control_enabled else (0, 255, 0), 2)

        cv2.imshow("TCC Head Tracker (SolvePnP)", frame)

        if keyboard.is_pressed('f7'):
            mouse_control_enabled = not mouse_control_enabled
            time.sleep(0.3)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            offset_yaw = yaw_suavizado
            offset_pitch = pitch_suavizado
            print("Calibrado para o centro!")

cap.release()
cv2.destroyAllWindows()