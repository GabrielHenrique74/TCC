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
CAMERA_URL = 0  # Usa 0 para webcam nativa
#CAMERA_URL = "http://192.168.1.12:4747/video"

# 2. Sensibilidade do Movimento (Quanto menor o valor, mais rápido o mouse)
SENSIBILIDADE_YAW = 19.0   # Horizontal (Direita-Esquerda)
SENSIBILIDADE_PITCH = 19.0 # Vertical (Cima-Baixo)

# 3. Estabilidade do Mouse
ZONA_MORTA_MOUSE = 10.0     # Distância mínima (em pixels) para o mouse se mover (evita tremor)
TAXA_ATUALIZACAO_MOUSE = 0.005 # Delay do thread do mouse em segundos (0.005s = 200Hz)

# 4. Filtro Adaptativo (One Euro Filter)
FILTER_MIN_CUTOFF = 0.3    # Aumentado para eliminar o atraso/repulsão ao parar (menor = mais estável, maior = mais ágil)
FILTER_BETA = 0.02         # Controla o atraso quando a cabeça se move rápido (maior = mais rápido)
FILTER_FREQ = 0.033        # Frequência inicial estimada da webcam (será ajustada dinamicamente pelo dt)

# 5. Keybinds (Teclas de Atalho do OpenCV - Letras minúsculas)
KEY_SAIR = ord('q')        # Encerra o programa
KEY_CALIBRAR = ord('c')    # Define o centro atual da tela
KEY_TOGGLE_MOUSE = ord('m')# Pausa/Despausa o controle do mouse
KEY_NOVO_TESTE = ord('t')  # Reinicia a tela de avaliação para gravar um novo teste em outra pasta
KEYS_ENTER = (13, 10)      # Tecla ENTER (Inicia o teste 3x3 e dispara a contagem de cada ponto)

# 6. Configurações de Clique (EAR - Piscar de Olhos)
EAR_THRESHOLD = 0.18       # Abaixo deste valor o olho é considerado fechado
CONSEC_FRAMES = 3          # Quantidade de frames seguidos piscado para disparar o clique

# 7. Configurações da Avaliação de Precisão (Grade 3x3)
TEMPO_POR_PONTO = 5.0      # Tempo total em segundos olhando para cada ponto
AMOSTRAS_POR_PONTO = 10    # Quantidade de capturas salvas no CSV por ponto (1 a cada 0.5s)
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
calibracao_realizada = False # Controla se o usuário já apertou 'C' pelo menos uma vez
running = True
blink_counter = 0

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

# Controle de progresso de cada ponto na grade 3x3
indice_ponto_atual = 0
tempo_inicio_ponto = 0.0
contagem_ativa = False       # Aguarda o usuário pressionar ENTER para iniciar os 5s
amostras_coletadas = 0       # Conta quantas amostras (de 1 a 10) já foram salvas no ponto atual
INTERVALO_AMOSTRA = TEMPO_POR_PONTO / AMOSTRAS_POR_PONTO
lado_janela_atual = None     # Controle para mover a janela apenas quando mudar o lado

# Variáveis de diretório do teste atual (criadas ao iniciar o teste com ENTER)
os.makedirs(PASTA_SAIDA, exist_ok=True)
pasta_teste_atual = ""
caminho_csv_atual = ""
timestamp_sessao = ""

def criar_pasta_teste(pasta_base):
    """Cria uma subpasta exclusiva para o teste atual e inicializa seu arquivo CSV."""
    os.makedirs(pasta_base, exist_ok=True)
    
    # Conta quantas pastas de teste já existem para numerar sequencialmente (teste_01, teste_02...)
    pastas_existentes = [
        d for d in os.listdir(pasta_base)
        if os.path.isdir(os.path.join(pasta_base, d)) and d.startswith("teste_")
    ]
    num_teste = len(pastas_existentes) + 1
    
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    nome_subpasta = f"teste_{num_teste:02d}_{ts}"
    caminho_subpasta = os.path.join(pasta_base, nome_subpasta)
    os.makedirs(caminho_subpasta, exist_ok=True)
    
    caminho_csv = os.path.join(caminho_subpasta, f"catalogo_pontos_{ts}.csv")
    with open(caminho_csv, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Ponto_ID", "Amostra_ID", "Tempo_Decorrido_s",
            "Alvo_X", "Alvo_Y", 
            "Estimado_X", "Estimado_Y", 
            "Erro_X_px", "Erro_Y_px", "Erro_Euclidiano_px",
            "Yaw_Calibrado", "Pitch_Calibrado", "Roll", "Arquivo_Foto"
        ])
        
    return caminho_subpasta, caminho_csv, ts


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
        [face_landmarks[1].x * w, face_landmarks[1].y * h],    # Ponta do Nariz
        [face_landmarks[152].x * w, face_landmarks[152].y * h], # Queixo
        [face_landmarks[33].x * w, face_landmarks[33].y * h],   # Canto Externo Olho Esq
        [face_landmarks[263].x * w, face_landmarks[263].y * h], # Canto Externo Olho Dir
        [face_landmarks[61].x * w, face_landmarks[61].y * h],   # Canto Boca Esq
        [face_landmarks[291].x * w, face_landmarks[291].y * h]  # Canto Boca Dir
    ], dtype=np.float64)

    face_3d = np.array([
        [0.0, 0.0, 0.0],            # Ponta do Nariz
        [0.0, 330.0, -65.0],        # Queixo (Baixo)
        [-225.0, -170.0, -135.0],    # Canto Olho Esq (Cima, Esquerda)
        [225.0, -170.0, -135.0],     # Canto Olho Dir (Cima, Direita)
        [-150.0, 150.0, -125.0],    # Canto Boca Esq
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
def renderizar_tela_avaliacao(estado, idx_ponto, tempo_decorrido, pos_estimada, rosto_detectado, em_contagem, qtd_amostras, ja_calibrado):
    tela = np.zeros((MONITOR_HEIGHT, MONITOR_WIDTH, 3), dtype=np.uint8)
    est_x, est_y = pos_estimada

    if estado == ESTADO_CALIBRACAO_INICIAL:
        msg1 = "OLHE PARA O PONTO CENTRAL E PRESSIONE 'C' PARA CALIBRAR"
        cv2.putText(tela, msg1, (CENTER_X - 480, CENTER_Y - 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        if ja_calibrado:
            msg_status = "CALIBRADO! Pressione 'ENTER' para iniciar o teste (ou 'C' para recalibrar)"
            cor_status = (0, 255, 0)
            offset_x = 520
        else:
            msg_status = "Status: Aguardando calibracao com a tecla 'C'..."
            cor_status = (0, 255, 255)
            offset_x = 340

        cv2.putText(tela, msg_status, (CENTER_X - offset_x, CENTER_Y + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.85, cor_status, 2)
        cv2.putText(tela, "Pressione 'Q' para sair.", (CENTER_X - 140, CENTER_Y + 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)
        
        if not rosto_detectado:
            cv2.putText(tela, "AVISO: Nenhum rosto detectado pela camera!", (CENTER_X - 280, CENTER_Y + 155),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Ponto central de referência
        cv2.circle(tela, (CENTER_X, CENTER_Y), 14, (0, 0, 255), -1)
        cv2.circle(tela, (CENTER_X, CENTER_Y), 4, (255, 255, 255), -1)

    elif estado == ESTADO_GRADE_3X3:
        alvo_x, alvo_y = PONTOS_3X3[idx_ponto]
        
        if not em_contagem:
            # Aguardando o usuário olhar para o ponto e apertar ENTER
            info_txt = f"Ponto {idx_ponto + 1}/9 - Olhe para o ponto e pressione ENTER para iniciar"
            cv2.putText(tela, info_txt, (CENTER_X - 420, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            # Anel amarelo indicando espera
            cv2.circle(tela, (alvo_x, alvo_y), 28, (0, 255, 255), 2)
        else:
            # Contagem ativa e capturando amostras
            tempo_restante = max(0.0, TEMPO_POR_PONTO - tempo_decorrido)
            info_txt = (f"Ponto {idx_ponto + 1}/9 - Capturando ({qtd_amostras}/{AMOSTRAS_POR_PONTO}) | "
                        f"Tempo restante: {tempo_restante:.1f}s")
            cv2.putText(tela, info_txt, (CENTER_X - 380, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Arco verde de progresso ao redor do ponto alvo
            progresso_angulo = int(min(1.0, tempo_decorrido / TEMPO_POR_PONTO) * 360)
            cv2.ellipse(tela, (alvo_x, alvo_y), (28, 28), -90, 0, progresso_angulo, (0, 255, 0), 3)
        
        # Ponto alvo (Vermelho com centro branco)
        cv2.circle(tela, (alvo_x, alvo_y), 12, (0, 0, 255), -1)
        cv2.circle(tela, (alvo_x, alvo_y), 3, (255, 255, 255), -1)

        # Linha sutil ligando o ponto alvo ao ponto estimado (facilita visualizar o erro)
        if rosto_detectado:
            cv2.line(tela, (alvo_x, alvo_y), (est_x, est_y), (80, 80, 80), 1)

    # ─── DESENHO DO PONTO ESTIMADO NA TELA (CURSOR CIANO) ────────────────
    if rosto_detectado:
        cv2.circle(tela, (est_x, est_y), 8, (255, 255, 0), -1)        # Ponto ciano preenchido
        cv2.circle(tela, (est_x, est_y), 14, (255, 255, 0), 2)        # Anel externo ciano
        cv2.putText(tela, f"({est_x}, {est_y})", (est_x + 18, est_y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    return tela


# ─── PROGRAMA PRINCIPAL ──────────────────────────────────────────────────

NOME_JANELA_CALIB = "Tela de Calibracao e Precisao"
NOME_JANELA_CAM = "TCC Head Tracker (SolvePnP)"

# 1. Tela cheia para o fundo da calibração
cv2.namedWindow(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# 2. Janela da Câmera móvel
cv2.namedWindow(NOME_JANELA_CAM, cv2.WINDOW_NORMAL)
cv2.resizeWindow(NOME_JANELA_CAM, 480, 360)

if isinstance(CAMERA_URL, int):
    cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_DSHOW)
else:
    cap = cv2.VideoCapture(CAMERA_URL)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print(f"\n[ERRO] Não foi possível conectar à câmera em: {CAMERA_URL}")
    exit()

pitch = yaw = roll = 0.0
yaw_calibrado = pitch_calibrado = 0.0
screen_x, screen_y = CENTER_X, CENTER_Y

# Variável para rastrear o tempo do frame anterior (para delta tempo dinâmico)
tempo_anterior = time.time()

with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        # Cálculo dinâmico do dt (Delta Tempo) para o One Euro Filter
        tempo_atual = time.time()
        dt = tempo_atual - tempo_anterior
        tempo_anterior = tempo_atual
        
        if dt <= 0 or dt > 0.1:
            dt = 0.033

        # Atualiza a frequência (te) do filtro dinamicamente
        filter_x.te = dt
        filter_y.te = dt

        ret, frame = cap.read()
        if not ret:
            print("Aviso: Falha na captura do frame da câmera.")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)
        rosto_detectado = bool(result.face_landmarks)

        if rosto_detectado:
            face_landmarks = result.face_landmarks[0]
            pitch, yaw, roll, rvec, tvec, cam_matrix, dist_matrix = calcular_angulos_solvepnp(face_landmarks, w, h)

            yaw_calibrado = yaw - offset_yaw
            pitch_calibrado = pitch - offset_pitch

            yaw_filtrado = filter_x.filter(yaw_calibrado)
            pitch_filtrado = filter_y.filter(pitch_calibrado)

            raw_x = np.interp(yaw_filtrado, [-SENSIBILIDADE_YAW, SENSIBILIDADE_YAW], [0, MONITOR_WIDTH])
            raw_y = np.interp(pitch_filtrado, [-SENSIBILIDADE_PITCH, SENSIBILIDADE_PITCH], [MONITOR_HEIGHT, 0])

            screen_x = max(0, min(MONITOR_WIDTH, int(raw_x)))
            screen_y = max(0, min(MONITOR_HEIGHT, int(raw_y)))

            if mouse_control_enabled:
                with mouse_lock:
                    mouse_target[0] = screen_x
                    mouse_target[1] = screen_y

            LEFT_EYE = [362, 385, 387, 263, 373, 380]
            ear_esquerdo = calcular_ear(face_landmarks, w, h, LEFT_EYE)

            if ear_esquerdo < EAR_THRESHOLD:
                blink_counter += 1
            else:
                if blink_counter >= CONSEC_FRAMES:
                    if mouse_control_enabled:
                        pyautogui.click()
                blink_counter = 0   

            ponto_nariz_2d = (int(face_landmarks[1].x * w), int(face_landmarks[1].y * h))
            tamanho_eixo = 300.0
            eixos_3d = np.float32([[tamanho_eixo, 0, 0], [0, tamanho_eixo, 0], [0, 0, tamanho_eixo]])
            eixos_2d, _ = cv2.projectPoints(eixos_3d, rvec, tvec, cam_matrix, dist_matrix)
            
            p2_x = tuple(np.round(eixos_2d[0].ravel()).astype(int))
            p2_y = tuple(np.round(eixos_2d[1].ravel()).astype(int))
            p2_z = tuple(np.round(eixos_2d[2].ravel()).astype(int))
            
            cv2.line(frame, ponto_nariz_2d, p2_x, (255, 0, 0), 3) 
            cv2.line(frame, ponto_nariz_2d, p2_y, (0, 255, 0), 3) 
            cv2.line(frame, ponto_nariz_2d, p2_z, (0, 0, 255), 3) 
            
            cv2.putText(frame, f"Yaw: {yaw_calibrado:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Pitch: {pitch_calibrado:.1f}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Mouse: ATIVADO" if mouse_control_enabled else "Mouse: PAUSADO", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if not mouse_control_enabled else (0, 255, 0), 2)
            cv2.putText(frame, f"EAR: {ear_esquerdo:.2f}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # ─── GERENCIAMENTO DOS ESTADOS DE CALIBRAÇÃO E AVALIAÇÃO 3X3 ─────
        if estado_atual == ESTADO_CALIBRACAO_INICIAL:
            tela_calib = renderizar_tela_avaliacao(
                estado_atual, 0, 0.0, (screen_x, screen_y), rosto_detectado, False, 0, calibracao_realizada
            )
            cv2.imshow(NOME_JANELA_CALIB, tela_calib)

        elif estado_atual == ESTADO_GRADE_3X3:
            tempo_decorrido = (time.time() - tempo_inicio_ponto) if contagem_ativa else 0.0

            # Se a contagem foi iniciada com ENTER, coleta as 10 amostras ao longo dos 5s
            if contagem_ativa:
                alvo_x, alvo_y = PONTOS_3X3[indice_ponto_atual]
                nome_foto = f"ponto_{indice_ponto_atual + 1}_{timestamp_sessao}.jpg"

                # Dispara a gravação de amostra a cada 0.5s (TEMPO_POR_PONTO / 10)
                while amostras_coletadas < AMOSTRAS_POR_PONTO and tempo_decorrido >= (amostras_coletadas + 1) * INTERVALO_AMOSTRA:
                    amostras_coletadas += 1
                    erro_x = abs(alvo_x - screen_x)
                    erro_y = abs(alvo_y - screen_y)
                    erro_euclidiano = math.hypot(alvo_x - screen_x, alvo_y - screen_y)

                    with open(caminho_csv_atual, mode='a', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            indice_ponto_atual + 1,
                            amostras_coletadas,
                            f"{tempo_decorrido:.2f}",
                            alvo_x, alvo_y,
                            screen_x, screen_y,
                            erro_x, erro_y, f"{erro_euclidiano:.2f}",
                            f"{yaw_calibrado:.2f}", f"{pitch_calibrado:.2f}", f"{roll:.2f}",
                            nome_foto
                        ])

                    print(f"[Ponto {indice_ponto_atual + 1}/9 - Amostra {amostras_coletadas}/{AMOSTRAS_POR_PONTO}] "
                          f"Estimado: ({screen_x}, {screen_y}) | Erro: {erro_euclidiano:.1f}px")

                # Ao completar os 5 segundos e as 10 amostras, salva a foto na pasta do teste atual
                if tempo_decorrido >= TEMPO_POR_PONTO and amostras_coletadas >= AMOSTRAS_POR_PONTO:
                    caminho_foto = os.path.join(pasta_teste_atual, nome_foto)
                    cv2.imwrite(caminho_foto, frame)
                    print(f"--> Foto salva em: {caminho_foto}\n")

                    indice_ponto_atual += 1
                    contagem_ativa = False
                    amostras_coletadas = 0

                    if indice_ponto_atual >= len(PONTOS_3X3):
                        print(f"\nAvaliação 3x3 concluída! Dados e fotos salvos na pasta: {pasta_teste_atual}")
                        print("Dica: Pressione 'T' caso queira realizar um novo teste em outra pasta.")
                        estado_atual = ESTADO_OPERACAO_NORMAL
                        mouse_control_enabled = True
                        cv2.destroyWindow(NOME_JANELA_CALIB)

            # Renderiza a tela caso ainda esteja no modo de avaliação
            if estado_atual == ESTADO_GRADE_3X3:
                tela_calib = renderizar_tela_avaliacao(
                    estado_atual, indice_ponto_atual, tempo_decorrido,
                    (screen_x, screen_y), rosto_detectado, contagem_ativa, amostras_coletadas, calibracao_realizada
                )
                cv2.imshow(NOME_JANELA_CALIB, tela_calib)

        # ─── MOVIMENTAÇÃO DINÂMICA DA JANELA DA CÂMERA ────────────────────
        if estado_atual == ESTADO_GRADE_3X3 and indice_ponto_atual < len(PONTOS_3X3):
            alvo_x, _ = PONTOS_3X3[indice_ponto_atual]
            novo_lado = "DIREITA" if alvo_x < MONITOR_WIDTH // 2 else "ESQUERDA"
            
            if novo_lado != lado_janela_atual:
                if novo_lado == "DIREITA":
                    cv2.moveWindow(NOME_JANELA_CAM, MONITOR_WIDTH - 500, 50)
                else:
                    cv2.moveWindow(NOME_JANELA_CAM, 50, 50)
                lado_janela_atual = novo_lado

        # Exibe a janela da câmera
        cv2.imshow(NOME_JANELA_CAM, frame)

        # ─── CONTROLE DE ATALHOS ─────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == KEY_SAIR:
            running = False
            break
        elif key == KEY_CALIBRAR:
            if rosto_detectado:
                offset_yaw = yaw
                offset_pitch = pitch
                filter_x.reset()
                filter_y.reset()
                calibracao_realizada = True
                print("Calibrado para o centro! Pressione ENTER quando quiser iniciar o teste 3x3.")
            else:
                print("Nenhum rosto detectado para calibrar.")
        elif key in KEYS_ENTER:
            # 1. Se estiver na tela inicial, o ENTER cria a pasta do teste e avança para a grade 3x3
            if estado_atual == ESTADO_CALIBRACAO_INICIAL:
                if calibracao_realizada:
                    pasta_teste_atual, caminho_csv_atual, timestamp_sessao = criar_pasta_teste(PASTA_SAIDA)
                    indice_ponto_atual = 0
                    contagem_ativa = False
                    amostras_coletadas = 0
                    estado_atual = ESTADO_GRADE_3X3
                    lado_janela_atual = None
                    print(f"\n[NOVO TESTE] Pasta criada: {pasta_teste_atual}")
                    print("Grade 3x3 aberta. Olhe para o Ponto 1 e pressione ENTER para iniciar a captura.")
                else:
                    print("Aviso: Pressione 'C' para calibrar o centro antes de iniciar o teste com ENTER!")
            # 2. Se já estiver na grade 3x3, o ENTER inicia a contagem de 5s do ponto atual
            elif estado_atual == ESTADO_GRADE_3X3 and not contagem_ativa:
                if rosto_detectado:
                    contagem_ativa = True
                    amostras_coletadas = 0
                    tempo_inicio_ponto = time.time()
                    print(f"\nIniciando captura do Ponto {indice_ponto_atual + 1}/9...")
                else:
                    print("Aviso: Rosto não detectado! Posicione-se antes de pressionar ENTER.")
        elif key == KEY_NOVO_TESTE:
            # Permite abrir uma nova bateria de avaliação sem precisar fechar o programa
            if estado_atual == ESTADO_OPERACAO_NORMAL:
                mouse_control_enabled = False
                estado_atual = ESTADO_CALIBRACAO_INICIAL
                cv2.namedWindow(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN)
                cv2.setWindowProperty(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                print("\nRetornando para a tela de calibração para iniciar um novo teste...")
        elif key == KEY_TOGGLE_MOUSE:
            mouse_control_enabled = not mouse_control_enabled

cap.release()
cv2.destroyAllWindows()