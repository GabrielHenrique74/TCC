import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import math
import threading
import time
import os
import csv
from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

# =========================================================================
# ─── HIPERPARÂMETROS E CONFIGURAÇÕES (ÁREA PARA DEBUGGING) ───────────────
# =========================================================================

# 1. Configurações da Câmera
<<<<<<< HEAD
CAMERA_URL = "http://192.168.1.12:4747/video"  # Usa 0 para webcam nativa
=======
CAMERA_URL = 1  # Usa 0 para webcam nativa
>>>>>>> c9268e2abe4889e9f14b9050264407b53ed79f2c

# 2. Sensibilidade do Movimento (Quanto menor o valor, mais rápido o mouse)
SENSIBILIDADE_YAW = 18.0   # Horizontal (Direita-Esquerda)
SENSIBILIDADE_PITCH = 14.0 # Vertical (Cima-Baixo)

# 3. Estabilidade do Mouse
ZONA_MORTA_MOUSE = 3.0     # Distância mínima (em pixels) para o mouse se mover (evita tremor)
TAXA_ATUALIZACAO_MOUSE = 0.005 # Delay do thread do mouse em segundos (0.005s = 200Hz)

# 4. Filtro Adaptativo (One Euro Filter)
FILTER_MIN_CUTOFF = 0.005  # Controla o tremor quando o mouse está "parado" (menor = mais estável)
FILTER_BETA = 0.02         # Controla o atraso quando a cabeça se move rápido (maior = mais rápido)
FILTER_FREQ = 0.033        # Frequência esperada da webcam (1/30 FPS)

# 5. Keybinds (Teclas de Atalho do OpenCV - Letras minúsculas)
KEY_SAIR = ord('q')        # Encerra o programa
KEY_CALIBRAR = ord('c')    # Define o centro atual da tela / Inicia avaliação
KEY_TOGGLE_MOUSE = ord('m')# Pausa/Despausa o controle do mouse

# 6. Configurações de Clique (EAR - Piscar de Olhos)
<<<<<<< HEAD
EAR_THRESHOLD = 0.18       # Abaixo deste valor o olho é considerado fechado
CONSEC_FRAMES = 3          # Quantidade de frames seguidos piscado para disparar o clique
=======
EAR_THRESHOLD = 0.18      # Abaixo deste valor o olho é considerado fechado
CONSEC_FRAMES = 3         # Quantidade de frames seguidos piscado para disparar o clique

# =========================================================================
>>>>>>> c9268e2abe4889e9f14b9050264407b53ed79f2c

# 7. Configurações da Avaliação de Precisão (Grade 3x3)
TEMPO_POR_PONTO = 5.0      # Tempo em segundos olhando para cada ponto antes da foto
MARGEM_GRADE = 0.15        # Margem das bordas da tela para os pontos 3x3 (15%)
PASTA_SAIDA = "dados_precisao_tcc"

# =========================================================================

# ─── CORREÇÃO CRÍTICA DO PYAUTOGUI ───────────────────────────────────────
pyautogui.PAUSE = 0          # Remove o delay de 0.1s (ESSENCIAL para fluidez)
pyautogui.FAILSAFE = False   # Impede que a thread morra se bater nos cantos da tela

# ─── CONFIGURAÇÕES DO MONITOR E MOUSE ────────────────────────────────────
MONITOR_WIDTH, MONITOR_HEIGHT = pyautogui.size()
CENTER_X = MONITOR_WIDTH // 2
CENTER_Y = MONITOR_HEIGHT // 2
mouse_control_enabled = False # Começa pausado durante a calibração/avaliação

# Threads e compartilhamento de variáveis
mouse_target = [CENTER_X, CENTER_Y]
mouse_lock = threading.Lock()

# Variáveis de calibração e estado
offset_yaw = 0.0
offset_pitch = 0.0
running = True
blink_counter = 0
<<<<<<< HEAD

# Estados do Programa
ESTADO_CALIBRACAO_INICIAL = 0
ESTADO_GRADE_3X3 = 1
ESTADO_OPERACAO_NORMAL = 2
estado_atual = ESTADO_CALIBRACAO_INICIAL

# Geração dos 9 pontos (Grade 3x3) na resolução do monitor
xs_grade = [
    int(MONITOR_WIDTH * MARGEM_GRADE),
    int(MONITOR_WIDTH * 0.5),
    int(MONITOR_WIDTH * (1.0 - MARGEM_GRADE))
]
ys_grade = [
    int(MONITOR_HEIGHT * MARGEM_GRADE),
    int(MONITOR_HEIGHT * 0.5),
    int(MONITOR_HEIGHT * (1.0 - MARGEM_GRADE))
]
PONTOS_3X3 = [(x, y) for y in ys_grade for x in xs_grade]
indice_ponto_atual = 0
tempo_inicio_ponto = 0.0

# Preparação de diretório e arquivo CSV para catalogar os pontos
os.makedirs(PASTA_SAIDA, exist_ok=True)
timestamp_sessao = datetime.now().strftime("%Y%m%d_%H%M%S")
caminho_csv = os.path.join(PASTA_SAIDA, f"catalogo_pontos_{timestamp_sessao}.csv")

with open(caminho_csv, mode='w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow([
        "Ponto_ID", "Alvo_X", "Alvo_Y", 
        "Estimado_X", "Estimado_Y", 
        "Erro_X_px", "Erro_Y_px", "Erro_Euclidiano_px",
        "Yaw_Calibrado", "Pitch_Calibrado", "Roll", "Arquivo_Foto"
    ])

=======
>>>>>>> c9268e2abe4889e9f14b9050264407b53ed79f2c

# ─── FILTRO ADAPTATIVO (ONE EURO FILTER) ─────────────────────────────────
class OneEuroFilter:
    def __init__(self, te, mincutoff=1.0, beta=0.0, dcutoff=1.0):
        self.x_prev = None
        self.dx_prev = 0.0
        self.te = te
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0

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

    face_3d = np.array([
        [0.0, 0.0, 0.0],             # Ponta do Nariz
        [0.0, 330.0, -65.0],         # Queixo (Baixo)
        [-225.0, -170.0, -135.0],    # Canto Olho Esq (Cima, Esquerda)
        [225.0, -170.0, -135.0],     # Canto Olho Dir (Cima, Direita)
        [-150.0, 150.0, -125.0],     # Canto Boca Esq
        [150.0, 150.0, -125.0]      # Canto Boca Dir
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

# ─── FUNÇÃO 3: DESENHAR TELAS DE CALIBRAÇÃO E GRADE 3X3 ──────────────────
def renderizar_tela_avaliacao(estado, idx_ponto, tempo_decorrido, pos_estimada, rosto_detectado):
    tela = np.zeros((MONITOR_HEIGHT, MONITOR_WIDTH, 3), dtype=np.uint8)
    
    if estado == ESTADO_CALIBRACAO_INICIAL:
        # Textos de instrução centralizados
        msg1 = "OLHE PARA O PONTO CENTRAL E PRESSIONE 'C' PARA CALIBRAR"
        msg2 = "Mantenha a cabeca confortavel. Pressione 'Q' para sair."
        
        cv2.putText(tela, msg1, (CENTER_X - 480, CENTER_Y - 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(tela, msg2, (CENTER_X - 350, CENTER_Y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)
        
        if not rosto_detectado:
            cv2.putText(tela, "AVISO: Nenhum rosto detectado pela camera!", (CENTER_X - 280, CENTER_Y + 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Ponto central de referência
        cv2.circle(tela, (CENTER_X, CENTER_Y), 14, (0, 0, 255), -1)
        cv2.circle(tela, (CENTER_X, CENTER_Y), 4, (255, 255, 255), -1)

    elif estado == ESTADO_GRADE_3X3:
        alvo_x, alvo_y = PONTOS_3X3[idx_ponto]
        tempo_restante = max(0.0, TEMPO_POR_PONTO - tempo_decorrido)
        
        # Instrução no topo
        info_txt = f"Ponto {idx_ponto + 1}/9 - Olhe fixamente para o ponto ({tempo_restante:.1f}s)"
        cv2.putText(tela, info_txt, (CENTER_X - 320, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        
        # Arco de progresso ao redor do ponto alvo
        progresso_angulo = int((tempo_decorrido / TEMPO_POR_PONTO) * 360)
        cv2.ellipse(tela, (alvo_x, alvo_y), (28, 28), -90, 0, progresso_angulo, (0, 255, 0), 3)
        
        # Ponto alvo (Vermelho com centro branco)
        cv2.circle(tela, (alvo_x, alvo_y), 12, (0, 0, 255), -1)
        cv2.circle(tela, (alvo_x, alvo_y), 3, (255, 255, 255), -1)

    return tela


# ─── PROGRAMA PRINCIPAL ──────────────────────────────────────────────────

<<<<<<< HEAD
# Cria a janela fullscreen de Calibração/Avaliação e a janela da câmera
NOME_JANELA_CALIB = "Tela de Calibracao e Precisao"
cv2.namedWindow(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

cv2.namedWindow("TCC Head Tracker (SolvePnP)", cv2.WINDOW_AUTOSIZE)
# Se for índice numérico (0, 1...), usa DirectShow; se for URL (DroidCam IP), usa o padrão de rede
if isinstance(CAMERA_URL, int):
    cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_DSHOW)
else:
    cap = cv2.VideoCapture(CAMERA_URL)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) # Evita atraso (delay) acumulando frames no Wi-Fi

if not cap.isOpened():
    print(f"\n[ERRO] Não foi possível conectar à câmera em: {CAMERA_URL}")
    print("Verifique se o app DroidCam está aberto no celular e na mesma rede Wi-Fi.")
    exit()

# Inicialização segura de variáveis
pitch = yaw = roll = 0.0
yaw_calibrado = pitch_calibrado = 0.0
screen_x, screen_y = CENTER_X, CENTER_Y
=======
# Garante a criação da janela com foco
cv2.namedWindow("TCC Head Tracker (SolvePnP)", cv2.WINDOW_AUTOSIZE)
cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_DSHOW)
>>>>>>> c9268e2abe4889e9f14b9050264407b53ed79f2c

with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Aviso: Falha na captura do frame da câmera.")
            break

        frame = cv2.flip(frame, 1)
        frame_limpo = frame.copy() # Cópia limpa caso queira salvar sem textos, ou usamos `frame` anotado
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)
        rosto_detectado = bool(result.face_landmarks)

        if rosto_detectado:
            face_landmarks = result.face_landmarks[0]
            
            pitch, yaw, roll, rvec, tvec, cam_matrix, dist_matrix = calcular_angulos_solvepnp(face_landmarks, w, h)

            # 1. Aplicação da calibração nos ângulos brutos
            yaw_calibrado = yaw - offset_yaw
            pitch_calibrado = pitch - offset_pitch

            # 2. Aplicação do filtro diretamente nos ângulos
            yaw_filtrado = filter_x.filter(yaw_calibrado)
            pitch_filtrado = filter_y.filter(pitch_calibrado)

            # 3. Mapeamento para coordenadas de tela
            raw_x = np.interp(yaw_filtrado, [-SENSIBILIDADE_YAW, SENSIBILIDADE_YAW], [0, MONITOR_WIDTH])
            raw_y = np.interp(pitch_filtrado, [-SENSIBILIDADE_PITCH, SENSIBILIDADE_PITCH], [MONITOR_HEIGHT, 0])

            # 4. Trava de limites da tela
            screen_x = max(0, min(MONITOR_WIDTH, int(raw_x)))
            screen_y = max(0, min(MONITOR_HEIGHT, int(raw_y)))

            if mouse_control_enabled:
                with mouse_lock:
                    mouse_target[0] = screen_x
                    mouse_target[1] = screen_y

<<<<<<< HEAD
            # 5. Lógica de detecção de clique por piscar de olhos (Olho Esquerdo)
=======
         # 5. Lógica de detecção de clique por piscar de olhos (Olho Esquerdo)
>>>>>>> c9268e2abe4889e9f14b9050264407b53ed79f2c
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
<<<<<<< HEAD
=======

>>>>>>> c9268e2abe4889e9f14b9050264407b53ed79f2c

        # ─── GERENCIAMENTO DOS ESTADOS DE CALIBRAÇÃO E AVALIAÇÃO 3X3 ─────
        if estado_atual == ESTADO_CALIBRACAO_INICIAL:
            tela_calib = renderizar_tela_avaliacao(estado_atual, 0, 0.0, (screen_x, screen_y), rosto_detectado)
            cv2.imshow(NOME_JANELA_CALIB, tela_calib)

        elif estado_atual == ESTADO_GRADE_3X3:
            tempo_decorrido = time.time() - tempo_inicio_ponto
            tela_calib = renderizar_tela_avaliacao(estado_atual, indice_ponto_atual, tempo_decorrido, (screen_x, screen_y), rosto_detectado)
            cv2.imshow(NOME_JANELA_CALIB, tela_calib)

            # Verifica se completou os 5 segundos olhando para o ponto atual
            if tempo_decorrido >= TEMPO_POR_PONTO:
                alvo_x, alvo_y = PONTOS_3X3[indice_ponto_atual]
                erro_x = abs(alvo_x - screen_x)
                erro_y = abs(alvo_y - screen_y)
                erro_euclidiano = math.hypot(alvo_x - screen_x, alvo_y - screen_y)

                # 1. Salva a foto do rosto do usuário (com os eixos e ângulos desenhados)
                nome_foto = f"ponto_{indice_ponto_atual + 1}_{timestamp_sessao}.jpg"
                caminho_foto = os.path.join(PASTA_SAIDA, nome_foto)
                cv2.imwrite(caminho_foto, frame)

                # 2. Cataloga os dados do ponto no arquivo CSV
                with open(caminho_csv, mode='a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        indice_ponto_atual + 1,
                        alvo_x, alvo_y,
                        screen_x, screen_y,
                        erro_x, erro_y, f"{erro_euclidiano:.2f}",
                        f"{yaw_calibrado:.2f}", f"{pitch_calibrado:.2f}", f"{roll:.2f}",
                        nome_foto
                    ])

                print(f"[Ponto {indice_ponto_atual + 1}/9] Catalogado! Alvo: ({alvo_x}, {alvo_y}) | "
                      f"Estimado: ({screen_x}, {screen_y}) | Erro: {erro_euclidiano:.1f}px | Foto: {nome_foto}")

                # Avança para o próximo ponto
                indice_ponto_atual += 1
                tempo_inicio_ponto = time.time()

                # Se concluiu todos os 9 pontos, encerra a tela de avaliação e libera o uso normal
                if indice_ponto_atual >= len(PONTOS_3X3):
                    print(f"\nAvaliação 3x3 concluída! Dados salvos em: {caminho_csv}")
                    estado_atual = ESTADO_OPERACAO_NORMAL
                    mouse_control_enabled = True
                    cv2.destroyWindow(NOME_JANELA_CALIB)

        # Exibe o feed da câmera
        cv2.imshow("TCC Head Tracker (SolvePnP)", frame)

<<<<<<< HEAD
        # ─── CONTROLE DE ATALHOS ─────────────────────────────────────────
=======
       # Controle de Atalhos (Protegido contra erros de variável)
>>>>>>> c9268e2abe4889e9f14b9050264407b53ed79f2c
        key = cv2.waitKey(1) & 0xFF
        if key == KEY_SAIR:
            running = False
            break
        elif key == KEY_CALIBRAR:
<<<<<<< HEAD
            if rosto_detectado:
                offset_yaw = yaw
                offset_pitch = pitch
                filter_x.reset()
                filter_y.reset()
                print("Calibrado para o centro!")

                # Se estiver na tela inicial, avança para o teste de 9 pontos (3x3)
                if estado_atual == ESTADO_CALIBRACAO_INICIAL:
                    indice_ponto_atual = 0
                    tempo_inicio_ponto = time.time()
                    estado_atual = ESTADO_GRADE_3X3
                    print("Iniciando avaliação de precisão 3x3 (5 segundos por ponto)...")
=======
            if result.face_landmarks:
                offset_yaw = yaw
                offset_pitch = pitch
                print("Calibrado para o centro!")
>>>>>>> c9268e2abe4889e9f14b9050264407b53ed79f2c
            else:
                print("Nenhum rosto detectado para calibrar.")
        elif key == KEY_TOGGLE_MOUSE:
            mouse_control_enabled = not mouse_control_enabled
                
cap.release()
cv2.destroyAllWindows()