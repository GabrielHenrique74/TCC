import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import math
import threading
import time
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

# =========================================================================
# ─── HIPERPARÂMETROS E CONFIGURAÇÕES (ÁREA PARA DEBUGGING) ───────────────
# =========================================================================

# 1. Configurações da Câmera
CAMERA_URL = 1  # Usa 0 para webcam nativa

# 2. Sensibilidade do Movimento (Quanto menor o valor, mais rápido o mouse)
SENSIBILIDADE_YAW = 18.0   # Horizontal (Direita-Esquerda)
SENSIBILIDADE_PITCH = 14.0 # Vertical (Cima-Baixo)

# 3. Estabilidade do Mouse
ZONA_MORTA_MOUSE = 0    # Distância mínima (em pixels) para o mouse se mover (evita tremor)
TAXA_ATUALIZACAO_MOUSE = 0.005 # Delay do thread do mouse em segundos (0.005s = 200Hz)

# 4. Filtro Adaptativo (One Euro Filter)
FILTER_MIN_CUTOFF = 0.005   # Controla o tremor quando o mouse está "parado" (menor = mais estável)
FILTER_BETA = 0.005        # Controla o atraso quando a cabeça se move rápido (maior = mais rápido)
FILTER_FREQ = 0.033        # Frequência esperada da webcam (1/30 FPS)

# 5. Keybinds (Teclas de Atalho do OpenCV - Letras minúsculas)
KEY_SAIR = ord('q')        # Encerra o programa
KEY_CALIBRAR = ord('c')    # Define o centro atual da tela
KEY_TOGGLE_MOUSE = ord('m')# Pausa/Despausa o controle do mouse

# 6. Configurações de Clique (EAR - Piscar de Olhos)
EAR_THRESHOLD = 0.18      # Abaixo deste valor o olho é considerado fechado
CONSEC_FRAMES = 3         # Quantidade de frames seguidos piscado para disparar o clique

# =========================================================================


# ─── CORREÇÃO CRÍTICA DO PYAUTOGUI ───────────────────────────────────────
pyautogui.PAUSE = 0          # Remove o delay de 0.1s (ESSENCIAL para fluidez)
pyautogui.FAILSAFE = False   # Impede que a thread morra se bater nos cantos da tela

# ─── CONFIGURAÇÕES DO MONITOR E MOUSE ────────────────────────────────────
MONITOR_WIDTH, MONITOR_HEIGHT = pyautogui.size()
CENTER_X = MONITOR_WIDTH // 2
CENTER_Y = MONITOR_HEIGHT // 2
mouse_control_enabled = True

# Threads e compartilhamento de variáveis
mouse_target = [CENTER_X, CENTER_Y]
mouse_lock = threading.Lock()

# Variáveis de calibração e estado
offset_yaw = 0.0
offset_pitch = 0.0
running = True
blink_counter = 0

# ─── FILTRO ADAPTATIVO (ONE EURO FILTER) ─────────────────────────────────
class OneEuroFilter:
    def __init__(self, te, mincutoff=1.0, beta=0.0, dcutoff=1.0):
        self.x_prev = None
        self.dx_prev = 0.0
        self.te = te
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff

    def alpha(self, cutoff):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / self.te)

    def filter(self, x):
        if self.x_prev is None:
            self.x_prev = x
            return x

        dx = (x - self.x_prev) / self.te
        edx = self.alpha(self.dcutoff) * dx + (1 - self.alpha(self.dcutoff)) * self.dx_prev
        cutoff = self.mincutoff + self.beta * abs(edx)
        a = self.alpha(cutoff)
        x_filtered = a * x + (1 - a) * self.x_prev

        self.x_prev = x_filtered
        self.dx_prev = edx
        return x_filtered

filter_x = OneEuroFilter(te=FILTER_FREQ, mincutoff=FILTER_MIN_CUTOFF, beta=FILTER_BETA)
filter_y = OneEuroFilter(te=FILTER_FREQ, mincutoff=FILTER_MIN_CUTOFF, beta=FILTER_BETA)


# ─── CONFIGURAÇÕES DO MEDIAPIPE ──────────────────────────────────────────
options = FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionTaskRunningMode.IMAGE,
    num_faces=1
)

# ─── FUNÇÃO 0: CALCULAR EAR (PISCAR DE OLHOS) ────────────────────────────
def calcular_ear(face_landmarks, w, h, eye_indices):
    pts = [np.array([face_landmarks[i].x * w, face_landmarks[i].y * h]) for i in eye_indices]
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h_dist = np.linalg.norm(pts[0] - pts[3])
    return (v1 + v2) / (2.0 * h_dist)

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

# ─── FUNÇÃO 2: CONTROLADOR DO MOUSE ──────────────────────────────────────
def mouse_mover():
    global mouse_target, running 
    
    while running:
        if mouse_control_enabled:
            with mouse_lock:
                alvo_x, alvo_y = mouse_target
                
            pos_atual_x, pos_atual_y = pyautogui.position()
            
            distancia = math.hypot(alvo_x - pos_atual_x, alvo_y - pos_atual_y)
            if distancia > ZONA_MORTA_MOUSE:
                try:
                    pyautogui.moveTo(alvo_x, alvo_y)
                except Exception:
                    pass
                    
        time.sleep(TAXA_ATUALIZACAO_MOUSE)

threading.Thread(target=mouse_mover, daemon=True).start()

# ─── PROGRAMA PRINCIPAL ──────────────────────────────────────────────────

# Garante a criação da janela com foco
cv2.namedWindow("TCC Head Tracker (SolvePnP)", cv2.WINDOW_AUTOSIZE)
cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_DSHOW)

with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Aviso: Falha na captura do frame da câmera.")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        if result.face_landmarks:
            face_landmarks = result.face_landmarks[0]
            
            pitch, yaw, roll, rvec, tvec, cam_matrix, dist_matrix = calcular_angulos_solvepnp(face_landmarks, w, h)

           # 1. Aplicação da calibração nos ângulos brutos
            yaw_calibrado = yaw - offset_yaw
            pitch_calibrado = pitch - offset_pitch

            # 2. APLICAÇÃO DO FILTRO DIRETAMENTE NOS ÂNGULOS (Antes de virar pixel)
            yaw_filtrado = filter_x.filter(yaw_calibrado)
            pitch_filtrado = filter_y.filter(pitch_calibrado)

            # 3. Mapeamento para coordenadas de tela usando os ângulos já suavizados
            raw_x = np.interp(yaw_filtrado, [-SENSIBILIDADE_YAW, SENSIBILIDADE_YAW], [0, MONITOR_WIDTH])
            raw_y = np.interp(pitch_filtrado, [-SENSIBILIDADE_PITCH, SENSIBILIDADE_PITCH], [MONITOR_HEIGHT, 0])

            # 4. Trava de limites da tela
            screen_x = max(0, min(MONITOR_WIDTH, int(raw_x)))
            screen_y = max(0, min(MONITOR_HEIGHT, int(raw_y)))

            if mouse_control_enabled:
                with mouse_lock:
                    mouse_target[0] = screen_x
                    mouse_target[1] = screen_y

         # 5. Lógica de detecção de clique por piscar de olhos (Olho Esquerdo)
            LEFT_EYE = [362, 385, 387, 263, 373, 380]
            ear_esquerdo = calcular_ear(face_landmarks, w, h, LEFT_EYE)

            if ear_esquerdo < EAR_THRESHOLD:
                blink_counter += 1
            else:
                if blink_counter >= CONSEC_FRAMES:
                    if mouse_control_enabled:
                        pyautogui.click()
                blink_counter = 0   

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
            cv2.putText(frame, f"EAR: {ear_esquerdo:.2f}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)


        cv2.imshow("TCC Head Tracker (SolvePnP)", frame)

       # Controle de Atalhos (Protegido contra erros de variável)
        key = cv2.waitKey(1) & 0xFF
        if key == KEY_SAIR:
            running = False
            break
        elif key == KEY_CALIBRAR:
            if result.face_landmarks:
                offset_yaw = yaw
                offset_pitch = pitch
                print("Calibrado para o centro!")
            else:
                print("Nenhum rosto detectado para calibrar.")
        elif key == KEY_TOGGLE_MOUSE:
            mouse_control_enabled = not mouse_control_enabled
                
cap.release()
cv2.destroyAllWindows()