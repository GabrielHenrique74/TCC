import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import math
import threading
import time
import os
import csv
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

from calibrador_gaze import CalibradorOlhar, AmostraOlhar, amostra_de_pose

# =========================================================================
# ─── HIPERPARÂMETROS E CONFIGURAÇÕES INICIAIS (PADRÕES CORRIGIDOS) ──────
# =========================================================================

# 1. Configurações da Câmera
CAMERA_URL = 0  # Usa 0 para webcam nativa
# CAMERA_URL = "http://192.168.1.8:4747/video"

# 2. Modo de Rastreamento e Sensibilidade Global (Quanto menor a sensibilidade, mais rápido o mouse)
# Opções de modo: "HIBRIDO" (Cabeça + Íris), "OLHOS" (Apenas Íris), "CABECA" (Apenas SolvePnP)
MODO_RASTREAMENTO = "HIBRIDO"

SENSIBILIDADE_YAW = 20.0    # Graus necessários para ir do centro às bordas laterais
SENSIBILIDADE_PITCH = 18.0  # Graus necessários para ir do centro ao topo/base

# 2.0 Equilíbrio da Fusão Híbrida (Soma Cinemática em vez de Média 50%/50%)
# Fisicamente, o olhar no espaço é a soma do ângulo da cabeça + ângulo do olho na órbita
PESO_HIBRIDO_CABECA = 1.00  # Multiplicador de influência da cabeça no modo HIBRIDO (0.0 a 2.0)
PESO_HIBRIDO_OLHOS = 0.85   # Multiplicador de influência dos olhos no modo HIBRIDO (0.0 a 2.0)
TRAVAR_MIX_100 = False      # Se True, ao mover um slider no painel o outro ajusta para somar 1.0 (100%)

# 2.1 Ganho Angular e Estabilização da Íris (Escala Anatômica Real)
GANHO_IRIS_YAW = 38.0       # Escala base horizontal dos olhos (graus equivalentes)
GANHO_IRIS_PITCH = 42.0     # Escala base vertical dos olhos (graus equivalentes)
PESO_PALPEBRA_Y = 0.35      # Auxílio vertical das pálpebras (0.0 = só íris, 1.0 = só pálpebras)
IRIS_MIN_CUTOFF = 0.080     # Estabilidade dos olhos parado (em Hz)
IRIS_BETA = 0.090           # Velocidade de resposta nas sacadas oculares
INVERTER_IRIS_X = False     # Inverte o eixo horizontal dos olhos
INVERTER_IRIS_Y = False     # Inverte o eixo vertical dos olhos

# 2.2 Correção de Não-Linearidade das Bordas (Sem encolhimento de valores intermediários)
EXPOENTE_CURVA_OLHO = 1.25   # 1.0 = Linear | >1.0 expande o alcance nas bordas sem encolher o meio
GANHO_EXTRA_BAIXO = 1.35     # Compensa a pálpebra superior cobrindo a íris quando olhamos para baixo
GANHO_EXTRA_CIMA = 1.15      # Ajuste fino para o topo da tela
COMPENSACAO_PARALAXE = 0.001 # Reduzido para não anular o movimento quando a cabeça gira

# 3. Estabilidade do Mouse
ZONA_MORTA_MOUSE = 8.0          # Distância mínima (em pixels) para o mouse se mover (evita tremor)
TAXA_ATUALIZACAO_MOUSE = 0.005  # Delay do thread do mouse em segundos (0.005s = 200Hz)

# 4. Filtro Adaptativo da Cabeça (One Euro Filter - SolvePnP)
FILTER_MIN_CUTOFF = 0.005  # Controla o tremor da cabeça quando parada
FILTER_BETA = 0.030        # Controla a resposta da cabeça em movimentos rápidos
FILTER_FREQ = 0.033        # Frequência inicial esperada da webcam (1/30 FPS)

# 5. Keybinds (Teclas de Atalho - Funcionam tanto no OpenCV quanto no Painel Tkinter)
KEY_SAIR = ord('q')          # Encerra o programa
KEY_CALIBRAR = ord('c')      # Define o centro atual da tela (1 ponto rápido)
KEY_PRE_CALIB_9P = ord('p')  # Inicia a Pré-Calibração Polinomial de 9 Pontos
KEY_TOGGLE_MOUSE = ord('m')  # Pausa/Despausa o controle do mouse
KEY_NOVO_TESTE = ord('t')    # Reinicia a tela de avaliação para gravar um novo teste em outra pasta
KEY_TROCAR_MODO = ord('g')   # Alterna em tempo real entre HIBRIDO -> CABECA -> OLHOS
KEY_PAINEL_DEBUG = ord('d')  # Mostra/Oculta a janela de configurações (sliders)
KEYS_ENTER = (13, 10)        # Tecla ENTER (Inicia o teste 3x3 e dispara a captura de cada ponto)

# 6. Configurações de Clique (EAR - Piscar de Olhos)
EAR_THRESHOLD = 0.18       # Abaixo deste valor o olho é considerado fechado
EAR_FREEZE_MARGIN = 0.03   # Margem acima do threshold para congelar o cursor durante a piscada
CONSEC_FRAMES = 3          # Quantidade de frames seguidos piscado para disparar o clique

# 7. Configurações da Pré-Calibração de 9 Pontos e Avaliação de Precisão (Grade 3x3)
TEMPO_PRE_CALIB_PONTO = 1.5    # Tempo de coleta por ponto na pré-calibração de 9 pontos (em segundos)
TEMPO_DESCARTAR_SACADA = 0.25  # Descarta os primeiros 0.25s após apertar ENTER (estabilização do olhar)
RIDGE_LAMBDA_CALIB = 0.03      # Regularização L2 do polinômio de 9 pontos (evita overfitting)

TEMPO_POR_PONTO = 5.0          # Tempo total em segundos olhando para cada ponto na validação final
AMOSTRAS_POR_PONTO = 10        # Quantidade de capturas salvas no CSV por ponto (1 a cada 0.5s)
MARGEM_GRADE = 0.15            # Margem das bordas da tela para os pontos 3x3 (15%)
PASTA_SAIDA = "dados_precisao_tcc"

# 8. Calibração com prior físico (calibrador_gaze.py)
USAR_CALIBRADOR_NOVO = True    # False volta a mover o cursor pelo polinômio antigo (os dois continuam no CSV)
LARGURA_TELA_MM = 345.0        # Área visível da tela: meça com uma régua
ALTURA_TELA_MM = 194.0         # Área visível da tela: meça com uma régua
CAMERA_ACIMA_MM = 8.0          # Distância da câmera até o topo da área visível
ESCALA_FILTRO_IRIS_X = 38.0    # Mantém a íris crua na escala esperada por IRIS_MIN_CUTOFF e IRIS_BETA
ESCALA_FILTRO_IRIS_Y = 42.0    # Mantém a íris crua na escala esperada por IRIS_MIN_CUTOFF e IRIS_BETA
POS_MIN_CUTOFF = 0.5           # Filtro da posição e da distância da cabeça (Hz)

# =========================================================================

# ─── CORREÇÃO CRÍTICA DO PYAUTOGUI ───────────────────────────────────────
pyautogui.PAUSE = 0          # Remove o delay de 0.1s (ESSENCIAL para fluidez)
pyautogui.FAILSAFE = False   # Impede que a thread morra se bater nos cantos da tela

# ─── CONFIGURAÇÕES DO MONITOR E MOUSE ────────────────────────────────────
MONITOR_WIDTH, MONITOR_HEIGHT = pyautogui.size()
CENTER_X = MONITOR_WIDTH // 2
CENTER_Y = MONITOR_HEIGHT // 2
mouse_control_enabled = False

# Threads e compartilhamento de variáveis
mouse_target = [CENTER_X, CENTER_Y]
mouse_lock = threading.Lock()

# Variáveis de calibração e estado
offset_yaw = 0.0
offset_pitch = 0.0
offset_iris_x = 0.0
offset_iris_y = 0.0
calibracao_realizada = False
usar_calibracao_9p = False
running = True
blink_counter = 0

MODOS_DISPONIVEIS = ["HIBRIDO", "CABECA", "OLHOS"]

# Estados do Programa
ESTADO_CALIBRACAO_INICIAL = 0
ESTADO_PRE_CALIBRACAO_9P = 1
ESTADO_GRADE_3X3 = 2
ESTADO_OPERACAO_NORMAL = 3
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

# 8 pontos extras. A postura é pedida antes do ponto aparecer e foi balanceada com a posição
# do alvo, para a cabeça não "contar" ao modelo onde o alvo está.
POSTURAS_EXTRAS = [
    ((0.30, 0.70), "Incline o corpo para a ESQUERDA e vire o rosto para esse lado"),
    ((0.30, 0.30), "Incline o corpo para a DIREITA e vire o rosto para esse lado"),
    ((0.50, 0.30), "Levante o queixo (rosto para CIMA)"),
    ((0.50, 0.70), "Abaixe o queixo (rosto para BAIXO)"),
    ((0.92, 0.90), "Aproxime-se da tela cerca de 8 cm"),
    ((0.92, 0.50), "Afaste-se da tela cerca de 8 cm"),
    ((0.70, 0.70), "Afaste-se um pouco, va para a DIREITA e levante o queixo"),
    ((0.70, 0.30), "Aproxime-se um pouco, va para a ESQUERDA e abaixe o queixo"),
]
PONTOS_CALIB = PONTOS_3X3 + [
    (int(MONITOR_WIDTH * fx), int(MONITOR_HEIGHT * fy)) for (fx, fy), _ in POSTURAS_EXTRAS
]
INSTRUCOES_CALIB = ["Cabeca natural e confortavel"] * len(PONTOS_3X3) + [t for _, t in POSTURAS_EXTRAS]

# Validação em pontos que não entram na calibração: 1ª rodada natural, 2ª com mudança de postura.
PONTOS_VALIDACAO = [
    (int(MONITOR_WIDTH * fx), int(MONITOR_HEIGHT * fy))
    for fy in (0.22, 0.50, 0.78) for fx in (0.10, 0.37, 0.63, 0.90)
]
POSTURAS_VALIDACAO = [
    "Aproxime-se cerca de 8 cm",
    "Incline o corpo para a ESQUERDA",
    "Afaste-se cerca de 8 cm",
    "Incline o corpo para a DIREITA",
]
PONTOS_TESTE = PONTOS_VALIDACAO + PONTOS_VALIDACAO
RODADAS_TESTE = ["natural"] * len(PONTOS_VALIDACAO) + ["postura"] * len(PONTOS_VALIDACAO)
INSTRUCOES_TESTE = ["Cabeca natural e confortavel"] * len(PONTOS_VALIDACAO) + [
    POSTURAS_VALIDACAO[i % len(POSTURAS_VALIDACAO)] for i in range(len(PONTOS_VALIDACAO))
]

# Controle de progresso de cada ponto na grade 3x3 e na pré-calibração
indice_ponto_atual = 0
tempo_inicio_ponto = 0.0
contagem_ativa = False
amostras_coletadas = 0
INTERVALO_AMOSTRA = TEMPO_POR_PONTO / AMOSTRAS_POR_PONTO
lado_janela_atual = None

# Buffers da Pré-Calibração de 9 Pontos
buffer_frame_pre_calib = []
dados_brutos_9p = []

os.makedirs(PASTA_SAIDA, exist_ok=True)
pasta_teste_atual = ""
caminho_csv_atual = ""
timestamp_sessao = ""


def criar_pasta_teste(pasta_base, modo_atual):
    """Cria uma subpasta exclusiva para o teste atual e inicializa seu arquivo CSV."""
    os.makedirs(pasta_base, exist_ok=True)

    pastas_existentes = [
        d for d in os.listdir(pasta_base)
        if os.path.isdir(os.path.join(pasta_base, d)) and d.startswith("teste_")
    ]
    num_teste = len(pastas_existentes) + 1

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    sufixo_cal = "17p" if usar_calibracao_9p else "1p"
    nome_subpasta = f"teste_{num_teste:02d}_{modo_atual.lower()}_{sufixo_cal}_{ts}"
    caminho_subpasta = os.path.join(pasta_base, nome_subpasta)
    os.makedirs(caminho_subpasta, exist_ok=True)

    caminho_csv = os.path.join(caminho_subpasta, f"catalogo_pontos_{ts}.csv")
    with open(caminho_csv, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Ponto_ID", "Amostra_ID", "Tempo_Decorrido_s", "Modo_Rastreamento",
            "Peso_Cabeca", "Peso_Olhos",
            "Alvo_X", "Alvo_Y",
            "Estimado_X", "Estimado_Y",
            "Erro_X_px", "Erro_Y_px", "Erro_Euclidiano_px",
            "Yaw_Final", "Pitch_Final",
            "Head_Yaw", "Head_Pitch", "Eye_Yaw", "Eye_Pitch",
            "Roll", "Arquivo_Foto",
            "Rodada", "Poly_X", "Poly_Y", "Novo_X", "Novo_Y",
            "Sinal_Yaw", "Sinal_Pitch", "Sinal_Iris_X", "Sinal_Iris_Y",
            "Sinal_NX", "Sinal_NY", "Sinal_Z_mm"
        ])

    return caminho_subpasta, caminho_csv, ts


def resumir_validacao(caminho_csv):
    """Imprime o erro médio dos dois modelos em cada rodada da validação."""
    with open(caminho_csv, newline='', encoding='utf-8') as f:
        linhas = list(csv.DictReader(f))

    for rodada in dict.fromkeys(linha["Rodada"] for linha in linhas):
        for nome, col_x, col_y in (("Polinomio antigo", "Poly_X", "Poly_Y"), ("Prior fisico", "Novo_X", "Novo_Y")):
            erros = [
                math.hypot(float(l[col_x]) - float(l["Alvo_X"]), float(l[col_y]) - float(l["Alvo_Y"]))
                for l in linhas if l["Rodada"] == rodada and l[col_x] != ""
            ]
            if erros:
                print(f"[Resumo | {rodada}] {nome}: {np.mean(erros):.1f}px em {len(erros)} amostras")


# ─── CALIBRADOR POLINOMIAL DE 9 PONTOS (RIDGE REGRESSION COM PRIOR) ──────
class CalibradorPolinomial9Pontos:
    """
    Mapeia os ângulos normalizados (cabeça, olhos e soma cinemática) para (Screen_X, Screen_Y)
    usando Regressão Polinomial de 2ª Ordem com Regularização Ridge centrada no modelo geométrico.
    """
    def __init__(self, ridge_lambda=RIDGE_LAMBDA_CALIB):
        self.ridge_lambda = ridge_lambda
        self.pesos_x = None
        self.pesos_y = None
        self.calibrado = False

    def _montar_features(self, h_yaw, h_pitch, e_yaw, e_pitch, yaw_fin, pitch_fin):
        sy = max(1.0, SENSIBILIDADE_YAW)
        sp = max(1.0, SENSIBILIDADE_PITCH)

        u = yaw_fin / sy
        v = pitch_fin / sp
        hx = h_yaw / sy
        ex = e_yaw / sy
        hy = h_pitch / sp
        ey = e_pitch / sp

        return np.array([
            1.0,          # 0: Bias (Centro X / Centro Y)
            u,            # 1: Ganho linear principal Horizontal
            v,            # 2: Ganho linear principal Vertical
            hx - ex,      # 3: Correção diferencial de peso Cabeça vs Olho (Horizontal)
            hy - ey,      # 4: Correção diferencial de peso Cabeça vs Olho (Vertical)
            u * v,        # 5: Correção de inclinação/rotação nos 4 cantos (Cross-talk)
            u ** 2,       # 6: Correção de assimetria Esquerda vs Direita
            v ** 2        # 7: Correção de assimetria Topo vs Base
        ], dtype=np.float64)

    def ajustar(self, lista_angulos, alvos_xy):
        """
        lista_angulos: lista de 9 tuplas (h_ef_yaw, h_ef_pitch, e_ef_yaw, e_ef_pitch, yaw_fin, pitch_fin)
        alvos_xy: lista de 9 tuplas (alvo_x, alvo_y)
        """
        Phi = np.array([self._montar_features(*ang) for ang in lista_angulos], dtype=np.float64)
        Y = np.array(alvos_xy, dtype=np.float64)

        # Prior geométrico analítico: garante extrapolação segura fora dos 9 pontos
        W0_x = np.array([CENTER_X, CENTER_X, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        W0_y = np.array([CENTER_Y, 0.0, -CENTER_Y, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        lam = max(1e-5, self.ridge_lambda)
        R = np.diag([
            0.0,         # Bias livre
            lam * 0.5,   # Termo linear u
            lam * 0.5,   # Termo linear v
            lam * 2.5,   # Diferencial hx - ex
            lam * 2.5,   # Diferencial hy - ey
            lam * 1.5,   # Termo cruzado u*v
            lam * 1.5,   # Termo quadrático u^2
            lam * 1.5    # Termo quadrático v^2
        ])

        A = Phi.T @ Phi + R
        Bx = Phi.T @ Y[:, 0] + R @ W0_x
        By = Phi.T @ Y[:, 1] + R @ W0_y

        self.pesos_x = np.linalg.solve(A, Bx)
        self.pesos_y = np.linalg.solve(A, By)
        self.calibrado = True

    def prever(self, h_yaw, h_pitch, e_yaw, e_pitch, yaw_fin, pitch_fin, width, height):
        feat = self._montar_features(h_yaw, h_pitch, e_yaw, e_pitch, yaw_fin, pitch_fin)
        est_x = int(round(float(np.dot(feat, self.pesos_x))))
        est_y = int(round(float(np.dot(feat, self.pesos_y))))
        return max(0, min(width, est_x)), max(0, min(height, est_y))


calibrador_9p = CalibradorPolinomial9Pontos()
calibrador_novo = CalibradorOlhar(
    MONITOR_WIDTH, MONITOR_HEIGHT, LARGURA_TELA_MM, ALTURA_TELA_MM, camera_acima_mm=CAMERA_ACIMA_MM
)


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
        tau = 1.0 / (2 * math.pi * max(1e-6, cutoff))
        return 1.0 / (1.0 + tau / max(1e-6, self.te))

    def filter(self, x):
        if self.x_prev is None:
            self.x_prev = x
            return x

        dx = (x - self.x_prev) / max(1e-6, self.te)
        a_d = self.alpha(self.dcutoff)
        edx = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.mincutoff + self.beta * abs(edx)
        a = self.alpha(cutoff)
        x_filtered = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_filtered
        self.dx_prev = edx
        return x_filtered


# Filtros separados em paralelo (evita o atraso de dupla filtragem em cascata)
filter_head_x = OneEuroFilter(te=FILTER_FREQ, mincutoff=FILTER_MIN_CUTOFF, beta=FILTER_BETA)
filter_head_y = OneEuroFilter(te=FILTER_FREQ, mincutoff=FILTER_MIN_CUTOFF, beta=FILTER_BETA)

# Filtros dos olhos (operam sobre graus equivalentes para resposta imediata nas sacadas)
filter_iris_x = OneEuroFilter(te=FILTER_FREQ, mincutoff=IRIS_MIN_CUTOFF, beta=IRIS_BETA)
filter_iris_y = OneEuroFilter(te=FILTER_FREQ, mincutoff=IRIS_MIN_CUTOFF, beta=IRIS_BETA)

# Filtros dos sinais crus usados pelo calibrador com prior físico
filtro_iris_cru_x = OneEuroFilter(te=FILTER_FREQ, mincutoff=IRIS_MIN_CUTOFF, beta=IRIS_BETA)
filtro_iris_cru_y = OneEuroFilter(te=FILTER_FREQ, mincutoff=IRIS_MIN_CUTOFF, beta=IRIS_BETA)
filtro_pos_x = OneEuroFilter(te=FILTER_FREQ, mincutoff=POS_MIN_CUTOFF, beta=0.0)
filtro_pos_y = OneEuroFilter(te=FILTER_FREQ, mincutoff=POS_MIN_CUTOFF, beta=0.0)
filtro_dist = OneEuroFilter(te=FILTER_FREQ, mincutoff=POS_MIN_CUTOFF, beta=0.0)

FILTROS_TODOS = [
    filter_head_x, filter_head_y, filter_iris_x, filter_iris_y,
    filtro_iris_cru_x, filtro_iris_cru_y, filtro_pos_x, filtro_pos_y, filtro_dist
]


def resetar_filtros():
    for filtro in FILTROS_TODOS:
        filtro.reset()


# ─── PAINEL DE CONFIGURAÇÕES EM TEMPO REAL (ESTILO MENU DE JOGO) ─────────
class PainelConfiguracoesDebug:
    """Janela estilo menu de jogos com Sliders + Caixas Numéricas e controle de Mixagem Híbrida."""
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Configurações e Debug em Tempo Real (TCC)")
        self.root.geometry("600x920+25+80")
        self.root.configure(bg="#18181B")
        self.root.attributes("-topmost", True)
        self.visivel = True
        self.fila_teclas = []
        self._atualizando_mix = False

        self.root.protocol("WM_DELETE_WINDOW", self.alternar_visibilidade)

        # Captura global de teclas quando a janela do Tkinter estiver em foco
        self.root.bind_all("<KeyPress>", self._ao_pressionar_tecla_tk)
        self.root.bind_all("<Button-1>", self._verificar_foco_clique)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#18181B")
        style.configure("TLabel", background="#18181B", foreground="#E4E4E7", font=("Segoe UI", 9))
        style.configure("Header.TLabel", background="#18181B", foreground="#38BDF8", font=("Segoe UI", 9, "bold"))
        style.configure("Telemetria.TLabel", background="#27272A", foreground="#4ADE80", font=("Consolas", 9, "bold"))
        style.configure("TScale", background="#18181B", troughcolor="#3F3F46")

        self.sliders = {}
        self.defaults = {
            "PESO_HIBRIDO_CABECA": PESO_HIBRIDO_CABECA,
            "PESO_HIBRIDO_OLHOS": PESO_HIBRIDO_OLHOS,
            "SENSIBILIDADE_YAW": SENSIBILIDADE_YAW,
            "SENSIBILIDADE_PITCH": SENSIBILIDADE_PITCH,
            "GANHO_IRIS_YAW": GANHO_IRIS_YAW,
            "GANHO_IRIS_PITCH": GANHO_IRIS_PITCH,
            "PESO_PALPEBRA_Y": PESO_PALPEBRA_Y,
            "EXPOENTE_CURVA_OLHO": EXPOENTE_CURVA_OLHO,
            "GANHO_EXTRA_BAIXO": GANHO_EXTRA_BAIXO,
            "GANHO_EXTRA_CIMA": GANHO_EXTRA_CIMA,
            "COMPENSACAO_PARALAXE": COMPENSACAO_PARALAXE,
            "IRIS_MIN_CUTOFF": IRIS_MIN_CUTOFF,
            "IRIS_BETA": IRIS_BETA,
            "ZONA_MORTA_MOUSE": ZONA_MORTA_MOUSE,
            "FILTER_MIN_CUTOFF": FILTER_MIN_CUTOFF,
            "FILTER_BETA": FILTER_BETA,
            "EAR_THRESHOLD": EAR_THRESHOLD,
            "EAR_FREEZE_MARGIN": EAR_FREEZE_MARGIN,
            "CONSEC_FRAMES": CONSEC_FRAMES,
        }

        # 1. Painel de Telemetria ao Vivo (Topo)
        frame_tele = tk.Frame(self.root, bg="#27272A", bd=1, relief="solid", padx=10, pady=5)
        frame_tele.pack(fill="x", padx=12, pady=(6, 3))

        self.lbl_tele_head = ttk.Label(frame_tele, text="Cabeça (Y/P):   0.0° /  0.0°  (Efetivo:  0.0° /  0.0°)", style="Telemetria.TLabel")
        self.lbl_tele_head.pack(anchor="w")
        self.lbl_tele_eye = ttk.Label(frame_tele, text="Olhos  (Y/P):   0.0° /  0.0°  (Efetivo:  0.0° /  0.0°)", style="Telemetria.TLabel")
        self.lbl_tele_eye.pack(anchor="w")
        self.lbl_tele_total = ttk.Label(frame_tele, text="Final  (Y/P):   0.0° /  0.0°  | EAR: 0.00", style="Telemetria.TLabel")
        self.lbl_tele_total.pack(anchor="w")

        # 2. Seletor de Modo e Checkboxes
        frame_top_ctrl = ttk.Frame(self.root)
        frame_top_ctrl.pack(fill="x", padx=12, pady=2)

        ttk.Label(frame_top_ctrl, text="Modo Ativo (G):", style="Header.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.var_modo = tk.StringVar(value=MODO_RASTREAMENTO)
        for i, m in enumerate(MODOS_DISPONIVEIS):
            rb = tk.Radiobutton(
                frame_top_ctrl, text=m, variable=self.var_modo, value=m,
                bg="#18181B", fg="#F4F4F5", selectcolor="#0284C7",
                activebackground="#18181B", activeforeground="#38BDF8",
                font=("Segoe UI", 9, "bold"), indicatoron=0, width=10, pady=2,
                command=self._ao_mudar_modo_gui
            )
            rb.grid(row=0, column=i+1, padx=3)

        frame_checks = ttk.Frame(self.root)
        frame_checks.pack(fill="x", padx=12, pady=2)

        self.var_inv_x = tk.BooleanVar(value=INVERTER_IRIS_X)
        self.var_inv_y = tk.BooleanVar(value=INVERTER_IRIS_Y)
        self.var_mouse = tk.BooleanVar(value=mouse_control_enabled)
        self.var_travar_mix = tk.BooleanVar(value=TRAVAR_MIX_100)
        self.var_calib_9p = tk.BooleanVar(value=usar_calibracao_9p)

        tk.Checkbutton(
            frame_checks, text="Inv. X", variable=self.var_inv_x,
            bg="#18181B", fg="#E4E4E7", selectcolor="#27272A", activebackground="#18181B"
        ).pack(side="left", padx=(0, 4))

        tk.Checkbutton(
            frame_checks, text="Inv. Y", variable=self.var_inv_y,
            bg="#18181B", fg="#E4E4E7", selectcolor="#27272A", activebackground="#18181B"
        ).pack(side="left", padx=(0, 4))

        tk.Checkbutton(
            frame_checks, text="Travar 100%", variable=self.var_travar_mix,
            bg="#18181B", fg="#FBBF24", selectcolor="#27272A", activebackground="#18181B",
            command=self._ao_ativar_trava_mix
        ).pack(side="left", padx=(0, 4))

        tk.Checkbutton(
            frame_checks, text="Calibração Ativa", variable=self.var_calib_9p,
            bg="#18181B", fg="#38BDF8", selectcolor="#27272A", activebackground="#18181B",
            command=self._ao_alternar_calib_9p_gui
        ).pack(side="left", padx=(0, 4))

        tk.Checkbutton(
            frame_checks, text="Mouse (M)", variable=self.var_mouse,
            bg="#18181B", fg="#4ADE80", selectcolor="#27272A", activebackground="#18181B",
            command=self._ao_alternar_mouse_gui
        ).pack(side="left")

        # 3. Container de Sliders + Inputs Numéricos
        frame_sliders = ttk.Frame(self.root)
        frame_sliders.pack(fill="both", expand=True, padx=12, pady=1)

        self._adicionar_secao(frame_sliders, "EQUILÍBRIO DO MODO HÍBRIDO (SOMA CINEMÁTICA CABEÇA + OLHOS)")
        self._criar_slider_jogo(
            frame_sliders, "PESO_HIBRIDO_CABECA", "Influência da Cabeça (0.0 a 2.0)",
            0.00, 2.00, 0.05, "{:.2f}", callback_extra=self._ao_ajustar_peso_cabeca
        )
        self._criar_slider_jogo(
            frame_sliders, "PESO_HIBRIDO_OLHOS", "Influência dos Olhos (0.0 a 2.0)",
            0.00, 2.00, 0.05, "{:.2f}", callback_extra=self._ao_ajustar_peso_olhos
        )

        self._adicionar_secao(frame_sliders, "ALCANCE GLOBAL DA TELA (MENOR = MAIS RÁPIDO)")
        self._criar_slider_jogo(frame_sliders, "SENSIBILIDADE_YAW", "Ângulo Máx Horizontal (Yaw)", 5.0, 40.0, 0.5, "{:.1f}")
        self._criar_slider_jogo(frame_sliders, "SENSIBILIDADE_PITCH", "Ângulo Máx Vertical (Pitch)", 5.0, 35.0, 0.5, "{:.1f}")

        self._adicionar_secao(frame_sliders, "CALIBRAÇÃO INTERNA DOS OLHOS E CORREÇÃO DE BORDAS")
        self._criar_slider_jogo(frame_sliders, "GANHO_IRIS_YAW", "Escala Base Olhos Horizontal", 0.0, 120.0, 1.0, "{:.1f}")
        self._criar_slider_jogo(frame_sliders, "GANHO_IRIS_PITCH", "Escala Base Olhos Vertical", 0.0, 120.0, 1.0, "{:.1f}")
        self._criar_slider_jogo(frame_sliders, "PESO_PALPEBRA_Y", "Auxílio Vertical da Pálpebra", 0.0, 0.85, 0.05, "{:.2f}")
        self._criar_slider_jogo(frame_sliders, "EXPOENTE_CURVA_OLHO", "Ganho Progressivo Bordas (>=1)", 0.80, 2.20, 0.05, "{:.2f}")
        self._criar_slider_jogo(frame_sliders, "GANHO_EXTRA_BAIXO", "Multiplicador Olhar p/ Baixo", 0.70, 2.60, 0.05, "{:.2f}")
        self._criar_slider_jogo(frame_sliders, "GANHO_EXTRA_CIMA", "Multiplicador Olhar p/ Cima", 0.70, 2.00, 0.05, "{:.2f}")
        self._criar_slider_jogo(frame_sliders, "COMPENSACAO_PARALAXE", "Compensação Paralaxe Cabeça", 0.000, 0.015, 0.001, "{:.3f}")
        self._criar_slider_jogo(frame_sliders, "IRIS_MIN_CUTOFF", "Estabilidade Olhos (MinCutoff)", 0.005, 0.800, 0.005, "{:.3f}")
        self._criar_slider_jogo(frame_sliders, "IRIS_BETA", "Velocidade Sacada Olhos (Beta)", 0.005, 0.500, 0.005, "{:.3f}")

        self._adicionar_secao(frame_sliders, "ESTABILIDADE DA CABEÇA (SOLVEPNP)")
        self._criar_slider_jogo(frame_sliders, "ZONA_MORTA_MOUSE", "Zona Morta do Cursor (px)", 0.0, 20.0, 0.5, "{:.1f}")
        self._criar_slider_jogo(frame_sliders, "FILTER_MIN_CUTOFF", "Filtro Cabeça MinCutoff", 0.0005, 0.2500, 0.0005, "{:.4f}")
        self._criar_slider_jogo(frame_sliders, "FILTER_BETA", "Filtro Cabeça Beta", 0.001, 0.300, 0.001, "{:.3f}")

        self._adicionar_secao(frame_sliders, "CLIQUE POR PISCADA (EAR)")
        self._criar_slider_jogo(frame_sliders, "EAR_THRESHOLD", "Limiar de Olho Fechado (EAR)", 0.08, 0.35, 0.01, "{:.2f}")
        self._criar_slider_jogo(frame_sliders, "EAR_FREEZE_MARGIN", "Margem Congelar Mira no Clique", 0.00, 0.12, 0.005, "{:.3f}")
        self._criar_slider_jogo(frame_sliders, "CONSEC_FRAMES", "Frames Seguidos p/ Clicar", 1, 12, 1, "{:.0f}", is_int=True)

        # 4. Botões de Ação Rápida no Rodapé
        frame_botoes = tk.Frame(self.root, bg="#18181B")
        frame_botoes.pack(fill="x", padx=12, pady=(4, 8))

        btn_calibrar = tk.Button(
            frame_botoes, text="Centro 1Pt (C)", bg="#0284C7", fg="white",
            font=("Segoe UI", 9, "bold"), relief="flat", padx=6, pady=4,
            command=lambda: self.fila_teclas.append(KEY_CALIBRAR)
        )
        btn_calibrar.pack(side="left", expand=True, fill="x", padx=(0, 3))

        btn_pre_9p = tk.Button(
            frame_botoes, text="Calibrar 17 Pts (P)", bg="#7C3AED", fg="white",
            font=("Segoe UI", 9, "bold"), relief="flat", padx=6, pady=4,
            command=lambda: self.fila_teclas.append(KEY_PRE_CALIB_9P)
        )
        btn_pre_9p.pack(side="left", expand=True, fill="x", padx=3)

        btn_enter = tk.Button(
            frame_botoes, text="Iniciar / Capturar (ENTER)", bg="#16A34A", fg="white",
            font=("Segoe UI", 9, "bold"), relief="flat", padx=6, pady=4,
            command=lambda: self.fila_teclas.append(13)
        )
        btn_enter.pack(side="left", expand=True, fill="x", padx=3)

        btn_reset = tk.Button(
            frame_botoes, text="Padrões", bg="#3F3F46", fg="white",
            font=("Segoe UI", 9), relief="flat", padx=6, pady=4,
            command=self.restaurar_padroes
        )
        btn_reset.pack(side="left", expand=True, fill="x", padx=(3, 0))

    def _definir_valor_slider(self, chave, novo_valor):
        var_scale, var_entry, fmt, is_int, scale, _, _ = self.sliders[chave]
        if is_int:
            novo_valor = int(round(novo_valor))
        var_scale.set(novo_valor)
        var_entry.set(fmt.format(novo_valor))

    def _ao_ativar_trava_mix(self):
        if self.var_travar_mix.get():
            p_cab = float(self.sliders["PESO_HIBRIDO_CABECA"][0].get())
            p_cab_clamp = max(0.0, min(1.0, p_cab))
            self._definir_valor_slider("PESO_HIBRIDO_CABECA", p_cab_clamp)
            self._definir_valor_slider("PESO_HIBRIDO_OLHOS", round(1.0 - p_cab_clamp, 2))
        self.root.focus_set()

    def _ao_ajustar_peso_cabeca(self, v):
        if self.var_travar_mix.get() and not self._atualizando_mix:
            self._atualizando_mix = True
            v_clamp = max(0.0, min(1.0, v))
            if v != v_clamp:
                self._definir_valor_slider("PESO_HIBRIDO_CABECA", v_clamp)
            complemento = round(1.0 - v_clamp, 2)
            self._definir_valor_slider("PESO_HIBRIDO_OLHOS", complemento)
            self._atualizando_mix = False

    def _ao_ajustar_peso_olhos(self, v):
        if self.var_travar_mix.get() and not self._atualizando_mix:
            self._atualizando_mix = True
            v_clamp = max(0.0, min(1.0, v))
            if v != v_clamp:
                self._definir_valor_slider("PESO_HIBRIDO_OLHOS", v_clamp)
            complemento = round(1.0 - v_clamp, 2)
            self._definir_valor_slider("PESO_HIBRIDO_CABECA", complemento)
            self._atualizando_mix = False

    def _verificar_foco_clique(self, event):
        if not isinstance(event.widget, tk.Entry):
            self.root.focus_set()

    def _ao_pressionar_tecla_tk(self, event):
        if isinstance(event.widget, tk.Entry):
            if event.keysym == "Escape":
                self.root.focus_set()
            return

        if event.keysym in ("Return", "KP_Enter"):
            self.fila_teclas.append(13)
        elif event.char and len(event.char) == 1:
            codigo = ord(event.char.lower())
            if codigo in (KEY_SAIR, KEY_CALIBRAR, KEY_PRE_CALIB_9P, KEY_TOGGLE_MOUSE, KEY_NOVO_TESTE, KEY_TROCAR_MODO, KEY_PAINEL_DEBUG):
                self.fila_teclas.append(codigo)

    def obter_tecla_pendente(self):
        if self.fila_teclas:
            return self.fila_teclas.pop(0)
        return -1

    def _adicionar_secao(self, parent, titulo):
        lbl = ttk.Label(parent, text=titulo, style="Header.TLabel")
        lbl.pack(anchor="w", pady=(4, 1))

    def _criar_slider_jogo(self, parent, chave, rotulo, val_min, val_max, passo, fmt, is_int=False, callback_extra=None):
        row = tk.Frame(parent, bg="#18181B")
        row.pack(fill="x", pady=1)

        lbl = tk.Label(row, text=rotulo, bg="#18181B", fg="#E4E4E7", font=("Segoe UI", 9), width=28, anchor="w")
        lbl.pack(side="left")

        val_inicial = self.defaults[chave]
        var_scale = tk.DoubleVar(value=val_inicial)
        var_entry = tk.StringVar(value=fmt.format(val_inicial))

        entry = tk.Entry(
            row, textvariable=var_entry, width=8, bg="#27272A", fg="#38BDF8",
            insertbackground="white", justify="right", font=("Consolas", 9, "bold"),
            relief="flat", highlightthickness=1, highlightbackground="#3F3F46", highlightcolor="#38BDF8"
        )
        entry.pack(side="right", padx=(8, 0))

        def ao_mover_slider(val_str):
            v = float(val_str)
            if is_int:
                v = int(round(v))
            else:
                v = round(round(v / passo) * passo, 6)
            var_scale.set(v)
            var_entry.set(fmt.format(v))
            if callback_extra:
                callback_extra(v)

        scale = ttk.Scale(row, from_=val_min, to=val_max, orient="horizontal", variable=var_scale, command=ao_mover_slider)
        scale.pack(side="left", fill="x", expand=True, padx=4)

        def ao_digitar_entry(event=None):
            try:
                texto = var_entry.get().replace(",", ".")
                v = float(texto)
                if is_int:
                    v = int(round(v))
                if v < float(scale.cget("from")):
                    scale.configure(from_=v)
                elif v > float(scale.cget("to")):
                    scale.configure(to=v)
                var_scale.set(v)
                var_entry.set(fmt.format(v))
                if callback_extra:
                    callback_extra(v)
            except ValueError:
                var_entry.set(fmt.format(var_scale.get()))
            if event is not None and getattr(event, "keysym", "") in ("Return", "KP_Enter"):
                self.root.focus_set()

        entry.bind("<Return>", ao_digitar_entry)
        entry.bind("<KP_Enter>", ao_digitar_entry)
        entry.bind("<FocusOut>", ao_digitar_entry)

        self.sliders[chave] = (var_scale, var_entry, fmt, is_int, scale, val_min, val_max)

    def _ao_mudar_modo_gui(self):
        global MODO_RASTREAMENTO
        MODO_RASTREAMENTO = self.var_modo.get()
        resetar_filtros()
        self.root.focus_set()

    def _ao_alternar_mouse_gui(self):
        global mouse_control_enabled
        mouse_control_enabled = self.var_mouse.get()
        self.root.focus_set()

    def _ao_alternar_calib_9p_gui(self):
        global usar_calibracao_9p
        if self.var_calib_9p.get() and not calibrador_9p.calibrado:
            messagebox.showwarning(
                "Calibração Pendente",
                "Ainda não realizou a calibração de 17 pontos!\nPressione 'P' para calibrar primeiro.",
                parent=self.root
            )
            self.var_calib_9p.set(False)
            usar_calibracao_9p = False
        else:
            usar_calibracao_9p = self.var_calib_9p.get()
        self.root.focus_set()

    def restaurar_padroes(self):
        self.var_travar_mix.set(False)
        for chave, (var_scale, var_entry, fmt, is_int, scale, vmin, vmax) in self.sliders.items():
            val_padrao = self.defaults[chave]
            scale.configure(from_=vmin, to=vmax)
            var_scale.set(val_padrao)
            var_entry.set(fmt.format(val_padrao))
        self.var_inv_x.set(False)
        self.var_inv_y.set(False)
        resetar_filtros()
        self.root.focus_set()

    def alternar_visibilidade(self):
        if self.visivel:
            self.root.withdraw()
            self.visivel = False
        else:
            self.root.deiconify()
            self.visivel = True

    def sincronizar_e_atualizar(self, head_y, head_p, eye_y, eye_p, head_ef_y, head_ef_p, eye_ef_y, eye_ef_p, total_y, total_p, ear_val):
        global PESO_HIBRIDO_CABECA, PESO_HIBRIDO_OLHOS, TRAVAR_MIX_100
        global SENSIBILIDADE_YAW, SENSIBILIDADE_PITCH
        global GANHO_IRIS_YAW, GANHO_IRIS_PITCH, PESO_PALPEBRA_Y
        global EXPOENTE_CURVA_OLHO, GANHO_EXTRA_BAIXO, GANHO_EXTRA_CIMA, COMPENSACAO_PARALAXE
        global IRIS_MIN_CUTOFF, IRIS_BETA
        global INVERTER_IRIS_X, INVERTER_IRIS_Y, ZONA_MORTA_MOUSE
        global FILTER_MIN_CUTOFF, FILTER_BETA
        global EAR_THRESHOLD, EAR_FREEZE_MARGIN, CONSEC_FRAMES
        global MODO_RASTREAMENTO, mouse_control_enabled, usar_calibracao_9p

        if self.var_modo.get() != MODO_RASTREAMENTO:
            self.var_modo.set(MODO_RASTREAMENTO)
        if self.var_mouse.get() != mouse_control_enabled:
            self.var_mouse.set(mouse_control_enabled)
        if self.var_calib_9p.get() != usar_calibracao_9p:
            self.var_calib_9p.set(usar_calibracao_9p)

        PESO_HIBRIDO_CABECA = float(self.sliders["PESO_HIBRIDO_CABECA"][0].get())
        PESO_HIBRIDO_OLHOS = float(self.sliders["PESO_HIBRIDO_OLHOS"][0].get())
        TRAVAR_MIX_100 = bool(self.var_travar_mix.get())

        SENSIBILIDADE_YAW = float(self.sliders["SENSIBILIDADE_YAW"][0].get())
        SENSIBILIDADE_PITCH = float(self.sliders["SENSIBILIDADE_PITCH"][0].get())
        GANHO_IRIS_YAW = float(self.sliders["GANHO_IRIS_YAW"][0].get())
        GANHO_IRIS_PITCH = float(self.sliders["GANHO_IRIS_PITCH"][0].get())
        PESO_PALPEBRA_Y = float(self.sliders["PESO_PALPEBRA_Y"][0].get())
        EXPOENTE_CURVA_OLHO = float(self.sliders["EXPOENTE_CURVA_OLHO"][0].get())
        GANHO_EXTRA_BAIXO = float(self.sliders["GANHO_EXTRA_BAIXO"][0].get())
        GANHO_EXTRA_CIMA = float(self.sliders["GANHO_EXTRA_CIMA"][0].get())
        COMPENSACAO_PARALAXE = float(self.sliders["COMPENSACAO_PARALAXE"][0].get())
        ZONA_MORTA_MOUSE = float(self.sliders["ZONA_MORTA_MOUSE"][0].get())

        IRIS_MIN_CUTOFF = float(self.sliders["IRIS_MIN_CUTOFF"][0].get())
        IRIS_BETA = float(self.sliders["IRIS_BETA"][0].get())
        filter_iris_x.mincutoff = IRIS_MIN_CUTOFF
        filter_iris_y.mincutoff = IRIS_MIN_CUTOFF
        filter_iris_x.beta = IRIS_BETA
        filter_iris_y.beta = IRIS_BETA
        filtro_iris_cru_x.mincutoff = IRIS_MIN_CUTOFF
        filtro_iris_cru_y.mincutoff = IRIS_MIN_CUTOFF
        filtro_iris_cru_x.beta = IRIS_BETA
        filtro_iris_cru_y.beta = IRIS_BETA

        FILTER_MIN_CUTOFF = float(self.sliders["FILTER_MIN_CUTOFF"][0].get())
        FILTER_BETA = float(self.sliders["FILTER_BETA"][0].get())
        filter_head_x.mincutoff = FILTER_MIN_CUTOFF
        filter_head_y.mincutoff = FILTER_MIN_CUTOFF
        filter_head_x.beta = FILTER_BETA
        filter_head_y.beta = FILTER_BETA

        EAR_THRESHOLD = float(self.sliders["EAR_THRESHOLD"][0].get())
        EAR_FREEZE_MARGIN = float(self.sliders["EAR_FREEZE_MARGIN"][0].get())
        CONSEC_FRAMES = int(round(self.sliders["CONSEC_FRAMES"][0].get()))

        INVERTER_IRIS_X = bool(self.var_inv_x.get())
        INVERTER_IRIS_Y = bool(self.var_inv_y.get())

        if self.visivel:
            tag_cal = "Calibrado" if usar_calibracao_9p else "1P-Analítico"
            self.lbl_tele_head.configure(
                text=f"Cabeça ({PESO_HIBRIDO_CABECA*100:3.0f}%): {head_ef_y:+5.1f}° / {head_ef_p:+5.1f}°  (Puro: {head_y:+5.1f}°/{head_p:+5.1f}°)"
            )
            self.lbl_tele_eye.configure(
                text=f"Olhos  ({PESO_HIBRIDO_OLHOS*100:3.0f}%): {eye_ef_y:+5.1f}° / {eye_ef_p:+5.1f}°  (Puro: {eye_y:+5.1f}°/{eye_p:+5.1f}°)"
            )
            self.lbl_tele_total.configure(
                text=f"Final  ({MODO_RASTREAMENTO[:3]}|{tag_cal}): {total_y:+5.1f}° / {total_p:+5.1f}° | EAR: {ear_val:.2f}"
            )

        self.root.update_idletasks()
        self.root.update()


# ─── CONFIGURAÇÕES DO MEDIAPIPE (MODO VIDEO PARA ESTABILIZAÇÃO TEMPORAL) ─
options = FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionTaskRunningMode.VIDEO,
    num_faces=1
)


# ─── FUNÇÃO 0: CALCULAR EAR (PISCAR DE OLHOS) ────────────────────────────
def calcular_ear(face_landmarks, w, h, eye_indices):
    pts = [np.array([face_landmarks[i].x * w, face_landmarks[i].y * h]) for i in eye_indices]
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h_dist = np.linalg.norm(pts[0] - pts[3])
    return (v1 + v2) / (2.0 * max(1e-6, h_dist))


# ─── FUNÇÃO 1: CALCULAR ÂNGULOS DA CABEÇA COM SOLVEPNP ───────────────────
def calcular_angulos_solvepnp(face_landmarks, w, h):
    face_2d = np.array([
        [face_landmarks[1].x * w, face_landmarks[1].y * h],      # Ponta do Nariz
        [face_landmarks[152].x * w, face_landmarks[152].y * h],  # Queixo
        [face_landmarks[33].x * w, face_landmarks[33].y * h],    # Canto Externo Olho Esq
        [face_landmarks[263].x * w, face_landmarks[263].y * h],  # Canto Externo Olho Dir
        [face_landmarks[61].x * w, face_landmarks[61].y * h],    # Canto Boca Esq
        [face_landmarks[291].x * w, face_landmarks[291].y * h]   # Canto Boca Dir
    ], dtype=np.float64)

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


# ─── FUNÇÃO 1.1: RASTREAMENTO OCULAR COM ÂNCORA ÓSSEA E ESCALA REAL ──────
def calcular_deslocamento_iris(face_landmarks, w, h):
    """
    Ancora o sistema de coordenadas exclusivamente em pontos ósseos/tendíneos da órbita
    (que NÃO se movem quando a íris gira) e aplica o fator anatômico de excursão ocular.
    """
    FATOR_ANATOMICO_X = 10.0
    FATOR_ANATOMICO_Y = 18.0

    olhos_config = [
        # Olho 1 (Esquerdo na malha do MediaPipe)
        {
            "canto_a": [33, 130, 226, 247, 30],
            "canto_b": [133, 243, 190, 112, 56],
            "iris":    [468, 469, 470, 471, 472],
            "palp_sup": [158, 159, 160],
            "palp_inf": [144, 145, 153]
        },
        # Olho 2 (Direito na malha do MediaPipe)
        {
            "canto_a": [362, 463, 414, 341, 286],
            "canto_b": [263, 359, 446, 467, 260],
            "iris":    [473, 474, 475, 476, 477],
            "palp_sup": [385, 386, 387],
            "palp_inf": [373, 374, 380]
        }
    ]

    dxs = []
    dys = []
    pontos_iris_2d = []
    cantos_2d = []
    todos_pts_debug = []

    def media_cluster(indices):
        pts = np.array([[face_landmarks[i].x * w, face_landmarks[i].y * h] for i in indices], dtype=np.float64)
        for p in pts:
            todos_pts_debug.append((int(p[0]), int(p[1])))
        return np.mean(pts, axis=0)

    for cfg in olhos_config:
        p_esq = media_cluster(cfg["canto_a"])
        p_dir = media_cluster(cfg["canto_b"])

        if p_dir[0] < p_esq[0]:
            p_esq, p_dir = p_dir, p_esq

        pts_i = np.array([[face_landmarks[i].x * w, face_landmarks[i].y * h] for i in cfg["iris"]], dtype=np.float64)
        for p in pts_i:
            todos_pts_debug.append((int(p[0]), int(p[1])))
        p_iris = 0.4 * pts_i[0] + 0.6 * np.mean(pts_i[1:], axis=0)

        p_sup = media_cluster(cfg["palp_sup"])
        p_inf = media_cluster(cfg["palp_inf"])
        centro_palpebras = (p_sup + p_inf) * 0.5

        pontos_iris_2d.append((int(p_iris[0]), int(p_iris[1])))
        cantos_2d.append(((int(p_esq[0]), int(p_esq[1])), (int(p_dir[0]), int(p_dir[1]))))

        vetor_olho = p_dir - p_esq
        largura_olho = np.linalg.norm(vetor_olho)
        if largura_olho < 1e-6:
            continue

        u_x = vetor_olho / largura_olho
        u_y = np.array([u_x[1], -u_x[0]], dtype=np.float64)

        centro_ancora = (p_esq + p_dir) * 0.5

        # 1. Deslocamento Horizontal escalonado para amplitude anatômica real
        vetor_iris = p_iris - centro_ancora
        dx = (np.dot(vetor_iris, u_x) / largura_olho) * FATOR_ANATOMICO_X

        # 2. Deslocamento Vertical escalonado para amplitude anatômica real
        dy_iris = (np.dot(vetor_iris, u_y) / largura_olho) * FATOR_ANATOMICO_Y
        vetor_palpebra = centro_palpebras - centro_ancora
        dy_palpebra = (np.dot(vetor_palpebra, u_y) / largura_olho) * FATOR_ANATOMICO_Y

        dy = (1.0 - PESO_PALPEBRA_Y) * dy_iris + (PESO_PALPEBRA_Y * dy_palpebra)

        dxs.append(dx)
        dys.append(dy)

    if not dxs:
        return 0.0, 0.0, [], [], []

    media_dx = float(np.mean(dxs))
    media_dy = float(np.mean(dys))

    if INVERTER_IRIS_X:
        media_dx = -media_dx
    if INVERTER_IRIS_Y:
        media_dy = -media_dy

    return media_dx, media_dy, pontos_iris_2d, cantos_2d, todos_pts_debug


# ─── FUNÇÃO 1.2: CORREÇÃO ESFÉRICA E ASSIMÉTRICA DAS BORDAS (CORRIGIDA) ──
def corrigir_nao_linearidade_olhar(dx_centrado, dy_centrado, head_yaw_cal, head_pitch_cal):
    """
    Corrige a compressão nas bordas SEM encolher os valores intermediários (< REF_BORDA):
    - Quando EXPOENTE_CURVA_OLHO >= 1.0, aplica ganho progressivo que começa em 1.0x no centro
      e cresce suavemente até EXPOENTE_CURVA_OLHO nas extremidades.
    """
    dx_sem_paralaxe = dx_centrado - (head_yaw_cal * COMPENSACAO_PARALAXE)
    dy_sem_paralaxe = dy_centrado - (head_pitch_cal * COMPENSACAO_PARALAXE)

    REF_BORDA = 0.25
    nx = dx_sem_paralaxe / REF_BORDA
    ny = dy_sem_paralaxe / REF_BORDA

    if EXPOENTE_CURVA_OLHO >= 1.0:
        fator_extra = EXPOENTE_CURVA_OLHO - 1.0
        nx_curvo = nx * (1.0 + fator_extra * min(1.5, abs(nx)))
        ny_curvo = ny * (1.0 + fator_extra * min(1.5, abs(ny)))
    else:
        nx_curvo = math.copysign(abs(nx) ** EXPOENTE_CURVA_OLHO, nx)
        ny_curvo = math.copysign(abs(ny) ** EXPOENTE_CURVA_OLHO, ny)

    if ny_curvo < 0:  # Olhando para baixo (Pitch negativo)
        ny_curvo *= GANHO_EXTRA_BAIXO
    else:             # Olhando para cima (Pitch positivo)
        ny_curvo *= GANHO_EXTRA_CIMA

    dx_corrigido = nx_curvo * REF_BORDA
    dy_corrigido = ny_curvo * REF_BORDA

    return dx_corrigido, dy_corrigido


def calcular_angulos_efetivos_instantaneos(yaw_raw, pitch_raw, ix_raw, iy_raw):
    """Calcula os ângulos efetivos a partir dos valores brutos e offsets atuais (usado na calibração 9P)."""
    hy_b = yaw_raw - offset_yaw
    hp_b = pitch_raw - offset_pitch
    dx_c, dy_c = corrigir_nao_linearidade_olhar(
        ix_raw - offset_iris_x,
        iy_raw - offset_iris_y,
        hy_b,
        hp_b
    )
    ey_b = dx_c * GANHO_IRIS_YAW
    ep_b = dy_c * GANHO_IRIS_PITCH

    if MODO_RASTREAMENTO == "HIBRIDO":
        h_ef_y = hy_b * PESO_HIBRIDO_CABECA
        h_ef_p = hp_b * PESO_HIBRIDO_CABECA
        e_ef_y = ey_b * PESO_HIBRIDO_OLHOS
        e_ef_p = ep_b * PESO_HIBRIDO_OLHOS
        y_fin = h_ef_y + e_ef_y
        p_fin = h_ef_p + e_ef_p
    elif MODO_RASTREAMENTO == "OLHOS":
        h_ef_y, h_ef_p = 0.0, 0.0
        e_ef_y, e_ef_p = ey_b, ep_b
        y_fin, p_fin = e_ef_y, e_ef_p
    else:  # "CABECA"
        h_ef_y, h_ef_p = hy_b, hp_b
        e_ef_y, e_ef_p = 0.0, 0.0
        y_fin, p_fin = h_ef_y, h_ef_p

    return h_ef_y, h_ef_p, e_ef_y, e_ef_p, y_fin, p_fin


def atualizar_pesos_polinomio_9p():
    """Recalcula os pesos do polinômio de 9 pontos caso os dados brutos já tenham sido coletados."""
    if len(dados_brutos_9p) == len(PONTOS_3X3):
        lista_angulos_9p = [
            calcular_angulos_efetivos_instantaneos(y_r, p_r, ix_r, iy_r)
            for y_r, p_r, ix_r, iy_r in dados_brutos_9p
        ]
        calibrador_9p.ajustar(lista_angulos_9p, PONTOS_3X3)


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


# ─── FUNÇÃO 3: DESENHAR TELAS DE CALIBRAÇÃO, PRÉ-CALIB 9P E GRADE 3X3 ────
def renderizar_tela_avaliacao(estado, idx_ponto, tempo_decorrido, pos_estimada, rosto_detectado, em_contagem, qtd_amostras, ja_calibrado, modo_atual):
    tela = np.zeros((MONITOR_HEIGHT, MONITOR_WIDTH, 3), dtype=np.uint8)
    est_x, est_y = pos_estimada

    if modo_atual == "HIBRIDO":
        info_mix = f"HIBRIDO ({PESO_HIBRIDO_CABECA*100:.0f}% Cabeca + {PESO_HIBRIDO_OLHOS*100:.0f}% Olhos)"
    else:
        info_mix = modo_atual

    if estado == ESTADO_CALIBRACAO_INICIAL:
        msg1 = "PASSO 1: OLHE PARA O CENTRO E PRESSIONE 'C' (OU 'P' PARA CALIBRAR 17 PONTOS)"
        cv2.putText(tela, msg1, (CENTER_X - 580, CENTER_Y - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

        tag_cal = "17 PONTOS (ATIVA)" if usar_calibracao_9p else ("1 PONTO (CENTRAL)" if ja_calibrado else "NENHUMA")
        msg_modo = f"Modo: {info_mix} | Calibracao: {tag_cal}"
        cv2.putText(tela, msg_modo, (CENTER_X - 470, CENTER_Y - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

        if usar_calibracao_9p:
            msg_status = "CALIBRACAO DE 17 PONTOS PRONTA! Pressione 'ENTER' para iniciar a Validacao"
            cor_status = (0, 255, 128)
            offset_x = 570
        elif ja_calibrado:
            msg_status = "Centro Calibrado! Pressione 'P' (Calibrar 17 Pontos - Recomendado) ou 'ENTER' (Validacao)"
            cor_status = (0, 255, 0)
            offset_x = 610
        else:
            msg_status = "Aguardando: Pressione 'C' para calibrar centro ou 'P' para Calibracao de 17 Pontos..."
            cor_status = (0, 255, 255)
            offset_x = 590

        cv2.putText(tela, msg_status, (CENTER_X - offset_x, CENTER_Y + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.80, cor_status, 2)
        cv2.putText(tela, "Atalhos: 'G' Modo | 'D' Painel Sliders | 'P' Calibrar 17 Pontos | 'Q' Sair",
                    (CENTER_X - 390, CENTER_Y + 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1)

        if not rosto_detectado:
            cv2.putText(tela, "AVISO: Nenhum rosto detectado pela camera!", (CENTER_X - 280, CENTER_Y + 155),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.circle(tela, (CENTER_X, CENTER_Y), 14, (0, 0, 255), -1)
        cv2.circle(tela, (CENTER_X, CENTER_Y), 4, (255, 255, 255), -1)

    elif estado == ESTADO_PRE_CALIBRACAO_9P:
        alvo_x, alvo_y = PONTOS_CALIB[idx_ponto]
        cv2.putText(tela, INSTRUCOES_CALIB[idx_ponto], (CENTER_X - 480, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        if not em_contagem:
            info_txt = f"[CALIBRACAO] Ponto {idx_ponto + 1}/{len(PONTOS_CALIB)} - Fixe o olhar no alvo e pressione ENTER"
            cv2.putText(tela, info_txt, (CENTER_X - 520, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 120, 255), 2)
            cv2.circle(tela, (alvo_x, alvo_y), 28, (255, 0, 255), 2)
        else:
            tempo_restante = max(0.0, TEMPO_PRE_CALIB_PONTO - tempo_decorrido)
            info_txt = f"[CALIBRACAO] Ponto {idx_ponto + 1}/{len(PONTOS_CALIB)} - Mantenha o olhar fixo... ({tempo_restante:.1f}s)"
            cv2.putText(tela, info_txt, (CENTER_X - 490, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

            progresso_angulo = int(min(1.0, tempo_decorrido / TEMPO_PRE_CALIB_PONTO) * 360)
            cv2.ellipse(tela, (alvo_x, alvo_y), (28, 28), -90, 0, progresso_angulo, (0, 255, 255), 3)

        cv2.circle(tela, (alvo_x, alvo_y), 12, (255, 0, 255), -1)
        cv2.circle(tela, (alvo_x, alvo_y), 3, (255, 255, 255), -1)

    elif estado == ESTADO_GRADE_3X3:
        alvo_x, alvo_y = PONTOS_TESTE[idx_ponto]
        cv2.putText(tela, INSTRUCOES_TESTE[idx_ponto], (CENTER_X - 480, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        if not em_contagem:
            info_txt = f"[{info_mix}] Ponto {idx_ponto + 1}/{len(PONTOS_TESTE)} - Olhe para o ponto e pressione ENTER"
            cv2.putText(tela, info_txt, (CENTER_X - 480, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
            cv2.circle(tela, (alvo_x, alvo_y), 28, (0, 255, 255), 2)
        else:
            tempo_restante = max(0.0, TEMPO_POR_PONTO - tempo_decorrido)
            info_txt = (f"[{info_mix}] Ponto {idx_ponto + 1}/{len(PONTOS_TESTE)} - Capturando ({qtd_amostras}/{AMOSTRAS_POR_PONTO}) | "
                        f"Restante: {tempo_restante:.1f}s")
            cv2.putText(tela, info_txt, (CENTER_X - 460, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

            progresso_angulo = int(min(1.0, tempo_decorrido / TEMPO_POR_PONTO) * 360)
            cv2.ellipse(tela, (alvo_x, alvo_y), (28, 28), -90, 0, progresso_angulo, (0, 255, 0), 3)

        cv2.circle(tela, (alvo_x, alvo_y), 12, (0, 0, 255), -1)
        cv2.circle(tela, (alvo_x, alvo_y), 3, (255, 255, 255), -1)

        if rosto_detectado:
            cv2.line(tela, (alvo_x, alvo_y), (est_x, est_y), (80, 80, 80), 1)

    # ─── DESENHO DO PONTO ESTIMADO NA TELA (CURSOR CIANO) ────────────────
    if rosto_detectado:
        cv2.circle(tela, (est_x, est_y), 8, (255, 255, 0), -1)
        cv2.circle(tela, (est_x, est_y), 14, (255, 255, 0), 2)
        cv2.putText(tela, f"({est_x}, {est_y})", (est_x + 18, est_y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    return tela


# ─── PROGRAMA PRINCIPAL ──────────────────────────────────────────────────

NOME_JANELA_CALIB = "Tela de Calibracao e Precisao"
NOME_JANELA_CAM = "TCC Hybrid Gaze Tracker (Mix Cabeca + Olhos)"

cv2.namedWindow(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

cv2.namedWindow(NOME_JANELA_CAM, cv2.WINDOW_NORMAL)
cv2.resizeWindow(NOME_JANELA_CAM, 480, 360)
cv2.moveWindow(NOME_JANELA_CAM, 30, 30)

painel_debug = PainelConfiguracoesDebug()

if isinstance(CAMERA_URL, int):
    cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_DSHOW)
else:
    cap = cv2.VideoCapture(CAMERA_URL)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print(f"\n[ERRO] Não foi possível conectar à câmera em: {CAMERA_URL}")
    exit()

pitch = yaw = roll = 0.0
iris_x_raw = iris_y_raw = 0.0
dx_corr = dy_corr = 0.0
head_yaw_filt = head_pitch_filt = 0.0
eye_yaw_filt = eye_pitch_filt = 0.0
head_efetivo_yaw = head_efetivo_pitch = 0.0
eye_efetivo_yaw = eye_efetivo_pitch = 0.0
yaw_final = pitch_final = 0.0
ear_esquerdo = 0.30
screen_x, screen_y = CENTER_X, CENTER_Y
estim_poly = estim_novo = None
amostra_filtrada = None
ultimo_timestamp_ms = 0
tempo_anterior = time.perf_counter()

with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        # 1. Cálculo dinâmico do dt e atualização de TODOS os 4 filtros
        tempo_atual = time.perf_counter()
        dt = tempo_atual - tempo_anterior
        tempo_anterior = tempo_atual

        if dt <= 0.0 or dt > 0.15:
            dt = 0.033

        for filtro in FILTROS_TODOS:
            filtro.te = dt

        ret, frame = cap.read()
        if not ret:
            print("Aviso: Falha na captura do frame da câmera.")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int(tempo_atual * 1000)
        if timestamp_ms <= ultimo_timestamp_ms:
            timestamp_ms = ultimo_timestamp_ms + 1
        ultimo_timestamp_ms = timestamp_ms

        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        rosto_detectado = bool(result.face_landmarks)

        if rosto_detectado:
            face_landmarks = result.face_landmarks[0]

            # 2. Cálculo de Pose da Cabeça (SolvePnP) e Deslocamento Ocular (Escala Real)
            pitch, yaw, roll, rvec, tvec, cam_matrix, dist_matrix = calcular_angulos_solvepnp(face_landmarks, w, h)
            iris_x_raw, iris_y_raw, pts_iris, cantos_olhos, pts_cluster_debug = calcular_deslocamento_iris(face_landmarks, w, h)

            # 3. Cálculo do EAR (Piscar do olho esquerdo para clique)
            LEFT_EYE = [362, 385, 387, 263, 373, 380]
            ear_esquerdo = calcular_ear(face_landmarks, w, h, LEFT_EYE)
            piscando_agora = ear_esquerdo < (EAR_THRESHOLD + EAR_FREEZE_MARGIN)

            # 4. Conversão em graus com Correção Esférica e Assimétrica nas Bordas
            head_yaw_bruto = yaw - offset_yaw
            head_pitch_bruto = pitch - offset_pitch

            dx_corr, dy_corr = corrigir_nao_linearidade_olhar(
                iris_x_raw - offset_iris_x,
                iris_y_raw - offset_iris_y,
                head_yaw_bruto,
                head_pitch_bruto
            )

            eye_yaw_bruto = dx_corr * GANHO_IRIS_YAW
            eye_pitch_bruto = dy_corr * GANHO_IRIS_PITCH

            # 5. Filtragem em paralelo e Fusão Ponderada (Equilíbrio Cabeça vs. Olhos)
            if not piscando_agora:
                head_yaw_filt = filter_head_x.filter(head_yaw_bruto)
                head_pitch_filt = filter_head_y.filter(head_pitch_bruto)

                eye_yaw_filt = filter_iris_x.filter(eye_yaw_bruto)
                eye_pitch_filt = filter_iris_y.filter(eye_pitch_bruto)

                # 6. Aplicação dos pesos de influência conforme o modo selecionado
                if MODO_RASTREAMENTO == "HIBRIDO":
                    head_efetivo_yaw = head_yaw_filt * PESO_HIBRIDO_CABECA
                    head_efetivo_pitch = head_pitch_filt * PESO_HIBRIDO_CABECA
                    eye_efetivo_yaw = eye_yaw_filt * PESO_HIBRIDO_OLHOS
                    eye_efetivo_pitch = eye_pitch_filt * PESO_HIBRIDO_OLHOS

                    yaw_final = head_efetivo_yaw + eye_efetivo_yaw
                    pitch_final = head_efetivo_pitch + eye_efetivo_pitch
                elif MODO_RASTREAMENTO == "OLHOS":
                    head_efetivo_yaw = 0.0
                    head_efetivo_pitch = 0.0
                    eye_efetivo_yaw = eye_yaw_filt
                    eye_efetivo_pitch = eye_pitch_filt

                    yaw_final = eye_efetivo_yaw
                    pitch_final = eye_efetivo_pitch
                else:  # "CABECA"
                    head_efetivo_yaw = head_yaw_filt
                    head_efetivo_pitch = head_pitch_filt
                    eye_efetivo_yaw = 0.0
                    eye_efetivo_pitch = 0.0

                    yaw_final = head_efetivo_yaw
                    pitch_final = head_efetivo_pitch

                # Sinais crus filtrados: alimentam o calibrador novo e o CSV
                sinais_crus = amostra_de_pose(pitch, yaw, iris_x_raw, iris_y_raw, tvec)
                amostra_filtrada = AmostraOlhar(
                    head_yaw_filt + offset_yaw,
                    head_pitch_filt + offset_pitch,
                    filtro_iris_cru_x.filter(sinais_crus.iris_x * ESCALA_FILTRO_IRIS_X) / ESCALA_FILTRO_IRIS_X,
                    filtro_iris_cru_y.filter(sinais_crus.iris_y * ESCALA_FILTRO_IRIS_Y) / ESCALA_FILTRO_IRIS_Y,
                    filtro_pos_x.filter(sinais_crus.nx),
                    filtro_pos_y.filter(sinais_crus.ny),
                    filtro_dist.filter(sinais_crus.z_mm)
                )

                # Mapeamento para Pixels: os dois modelos rodam juntos para a comparação no CSV
                estim_poly = estim_novo = None
                if usar_calibracao_9p and calibrador_9p.calibrado:
                    estim_poly = calibrador_9p.prever(
                        head_efetivo_yaw, head_efetivo_pitch,
                        eye_efetivo_yaw, eye_efetivo_pitch,
                        yaw_final, pitch_final,
                        MONITOR_WIDTH, MONITOR_HEIGHT
                    )
                if usar_calibracao_9p and calibrador_novo.calibrado:
                    estim_novo = calibrador_novo.prever(amostra_filtrada)

                if USAR_CALIBRADOR_NOVO and estim_novo is not None and MODO_RASTREAMENTO == "HIBRIDO":
                    screen_x, screen_y = estim_novo
                elif estim_poly is not None:
                    screen_x, screen_y = estim_poly
                else:
                    raw_x = np.interp(yaw_final, [-SENSIBILIDADE_YAW, SENSIBILIDADE_YAW], [0, MONITOR_WIDTH])
                    raw_y = np.interp(pitch_final, [-SENSIBILIDADE_PITCH, SENSIBILIDADE_PITCH], [MONITOR_HEIGHT, 0])

                    screen_x = max(0, min(MONITOR_WIDTH, int(raw_x)))
                    screen_y = max(0, min(MONITOR_HEIGHT, int(raw_y)))

                if mouse_control_enabled:
                    with mouse_lock:
                        mouse_target[0] = screen_x
                        mouse_target[1] = screen_y

            # 7. Disparo de clique por piscada
            if ear_esquerdo < EAR_THRESHOLD:
                blink_counter += 1
            else:
                if blink_counter >= CONSEC_FRAMES:
                    if mouse_control_enabled:
                        pyautogui.click()
                blink_counter = 0

            # 8. Desenho de Debug na Janela da Câmera
            ponto_nariz_2d = (int(face_landmarks[1].x * w), int(face_landmarks[1].y * h))
            tamanho_eixo = 300.0
            eixos_3d = np.float32([[tamanho_eixo, 0, 0], [0, tamanho_eixo, 0], [0, 0, tamanho_eixo]])
            eixos_2d, _ = cv2.projectPoints(eixos_3d, rvec, tvec, cam_matrix, dist_matrix)

            p2_x = tuple(np.round(eixos_2d[0].ravel()).astype(int))
            p2_y = tuple(np.round(eixos_2d[1].ravel()).astype(int))
            p2_z = tuple(np.round(eixos_2d[2].ravel()).astype(int))

            cv2.line(frame, ponto_nariz_2d, p2_x, (255, 0, 0), 2)
            cv2.line(frame, ponto_nariz_2d, p2_y, (0, 255, 0), 2)
            cv2.line(frame, ponto_nariz_2d, p2_z, (0, 0, 255), 2)

            for pt_aux in pts_cluster_debug:
                cv2.circle(frame, pt_aux, 1, (100, 255, 100), -1)

            for c_esq, c_dir in cantos_olhos:
                cv2.line(frame, c_esq, c_dir, (180, 180, 180), 1)
                cv2.circle(frame, c_esq, 2, (255, 0, 255), -1)
                cv2.circle(frame, c_dir, 2, (255, 0, 255), -1)
            for pt_i in pts_iris:
                cv2.circle(frame, pt_i, 3, (0, 255, 255), -1)

            cv2.putText(frame, f"Modo: {MODO_RASTREAMENTO} ({PESO_HIBRIDO_CABECA*100:.0f}%C / {PESO_HIBRIDO_OLHOS*100:.0f}%O)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 200, 0), 2)
            cv2.putText(frame, f"Final Y/P:  {yaw_final:.1f} / {pitch_final:.1f}", (15, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.putText(frame, f"Cabeca Ef.: {head_efetivo_yaw:.1f} / {head_efetivo_pitch:.1f}", (15, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 100), 2)
            cv2.putText(frame, f"Olhos  Ef.: {eye_efetivo_yaw:.1f} / {eye_efetivo_pitch:.1f}", (15, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.putText(frame, "Mouse: ATIVADO" if mouse_control_enabled else "Mouse: PAUSADO", (15, 134),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0) if mouse_control_enabled else (0, 0, 255), 2)
            cv2.putText(frame, f"EAR: {ear_esquerdo:.2f} | Cal9P: {'ON' if usar_calibracao_9p else 'OFF'}", (15, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 0), 2)

        # ─── SINCRONIZAÇÃO COM O PAINEL DE SLIDERS EM TEMPO REAL ─────────
        painel_debug.sincronizar_e_atualizar(
            head_yaw_filt, head_pitch_filt,
            eye_yaw_filt, eye_pitch_filt,
            head_efetivo_yaw, head_efetivo_pitch,
            eye_efetivo_yaw, eye_efetivo_pitch,
            yaw_final, pitch_final, ear_esquerdo
        )

        # Se a calibração de 9 pontos estiver ativa, mantém o polinômio sincronizado com os sliders
        if usar_calibracao_9p and len(dados_brutos_9p) == len(PONTOS_3X3):
            atualizar_pesos_polinomio_9p()

        # ─── GERENCIAMENTO DOS ESTADOS DE CALIBRAÇÃO, PRÉ-CALIB 9P E 3X3 ─
        if estado_atual == ESTADO_CALIBRACAO_INICIAL:
            tela_calib = renderizar_tela_avaliacao(
                estado_atual, 0, 0.0, (screen_x, screen_y), rosto_detectado,
                False, 0, calibracao_realizada, MODO_RASTREAMENTO
            )
            cv2.imshow(NOME_JANELA_CALIB, tela_calib)

        elif estado_atual == ESTADO_PRE_CALIBRACAO_9P:
            tempo_decorrido = (time.time() - tempo_inicio_ponto) if contagem_ativa else 0.0

            if contagem_ativa:
                # Coleta amostras descartando o início da sacada e possíveis piscadas
                if tempo_decorrido >= TEMPO_DESCARTAR_SACADA and rosto_detectado and not piscando_agora:
                    buffer_frame_pre_calib.append((yaw, pitch, iris_x_raw, iris_y_raw, *tvec.ravel()))

                if tempo_decorrido >= TEMPO_PRE_CALIB_PONTO and len(buffer_frame_pre_calib) == 0 and rosto_detectado:
                    buffer_frame_pre_calib.append((yaw, pitch, iris_x_raw, iris_y_raw, *tvec.ravel()))

                if tempo_decorrido >= TEMPO_PRE_CALIB_PONTO and len(buffer_frame_pre_calib) == 0:
                    contagem_ativa = False
                    print(f"Aviso: nenhuma amostra válida no Ponto {indice_ponto_atual + 1}. Pressione ENTER para repetir.")
                elif tempo_decorrido >= TEMPO_PRE_CALIB_PONTO:
                    arr_ponto = np.array(buffer_frame_pre_calib, dtype=np.float64)
                    mediana_ponto = np.median(arr_ponto, axis=0)

                    # O polinômio antigo continua usando só a grade de 9 pontos
                    if indice_ponto_atual < len(PONTOS_3X3):
                        dados_brutos_9p.append(mediana_ponto[:4])

                    calibrador_novo.adicionar(
                        amostra_de_pose(mediana_ponto[1], mediana_ponto[0], mediana_ponto[2],
                                        mediana_ponto[3], mediana_ponto[4:7]),
                        PONTOS_CALIB[indice_ponto_atual],
                        grupo=indice_ponto_atual
                    )

                    print(f"[Calibração | Ponto {indice_ponto_atual + 1}/{len(PONTOS_CALIB)} concluído] "
                          f"Amostras válidas: {len(buffer_frame_pre_calib)}")

                    indice_ponto_atual += 1
                    contagem_ativa = False
                    buffer_frame_pre_calib = []

                    if indice_ponto_atual >= len(PONTOS_CALIB):
                        # 1. Atualiza o offset central combinando o Ponto 5 (centro) e a média dos 9 pontos
                        # Elimina o conflito postural Cabeça vs Olhos na linha central!
                        matriz_9p = np.array(dados_brutos_9p, dtype=np.float64)
                        ponto_central_5 = matriz_9p[4]
                        media_global_9p = np.mean(matriz_9p, axis=0)
                        centro_postural = 0.5 * ponto_central_5 + 0.5 * media_global_9p

                        offset_yaw = float(centro_postural[0])
                        offset_pitch = float(centro_postural[1])
                        offset_iris_x = float(centro_postural[2])
                        offset_iris_y = float(centro_postural[3])

                        # 2. Ajusta o Polinômio de 2ª Ordem com Regularização Ridge
                        atualizar_pesos_polinomio_9p()
                        relatorio_calib = calibrador_novo.ajustar()
                        caminho_calib = os.path.join(PASTA_SAIDA, f"calibracao_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
                        calibrador_novo.salvar_dados(caminho_calib)
                        print(f"Calibrador novo: {relatorio_calib}\nDados crus salvos em: {caminho_calib}")
                        usar_calibracao_9p = True
                        calibracao_realizada = True

                        resetar_filtros()

                        estado_atual = ESTADO_CALIBRACAO_INICIAL
                        print("\n[SUCESSO] Calibração de 17 pontos concluída e ativada!")
                        print("Pressione ENTER para iniciar a validação em pontos novos.")

            if estado_atual == ESTADO_PRE_CALIBRACAO_9P:
                tela_calib = renderizar_tela_avaliacao(
                    estado_atual, indice_ponto_atual, tempo_decorrido,
                    (screen_x, screen_y), rosto_detectado, contagem_ativa,
                    len(buffer_frame_pre_calib), calibracao_realizada, MODO_RASTREAMENTO
                )
                cv2.imshow(NOME_JANELA_CALIB, tela_calib)

        elif estado_atual == ESTADO_GRADE_3X3:
            tempo_decorrido = (time.time() - tempo_inicio_ponto) if contagem_ativa else 0.0

            if contagem_ativa:
                alvo_x, alvo_y = PONTOS_TESTE[indice_ponto_atual]
                nome_foto = f"ponto_{indice_ponto_atual + 1}_{timestamp_sessao}.jpg"

                while amostras_coletadas < AMOSTRAS_POR_PONTO and tempo_decorrido >= (amostras_coletadas + 1) * INTERVALO_AMOSTRA:
                    amostras_coletadas += 1
                    erro_x = abs(alvo_x - screen_x)
                    erro_y = abs(alvo_y - screen_y)
                    erro_euclidiano = math.hypot(alvo_x - screen_x, alvo_y - screen_y)

                    peso_c_csv = PESO_HIBRIDO_CABECA if MODO_RASTREAMENTO == "HIBRIDO" else (1.0 if MODO_RASTREAMENTO == "CABECA" else 0.0)
                    peso_o_csv = PESO_HIBRIDO_OLHOS if MODO_RASTREAMENTO == "HIBRIDO" else (1.0 if MODO_RASTREAMENTO == "OLHOS" else 0.0)

                    with open(caminho_csv_atual, mode='a', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            indice_ponto_atual + 1,
                            amostras_coletadas,
                            f"{tempo_decorrido:.2f}",
                            MODO_RASTREAMENTO,
                            f"{peso_c_csv:.2f}", f"{peso_o_csv:.2f}",
                            alvo_x, alvo_y,
                            screen_x, screen_y,
                            erro_x, erro_y, f"{erro_euclidiano:.2f}",
                            f"{yaw_final:.2f}", f"{pitch_final:.2f}",
                            f"{head_efetivo_yaw:.2f}", f"{head_efetivo_pitch:.2f}",
                            f"{eye_efetivo_yaw:.2f}", f"{eye_efetivo_pitch:.2f}",
                            f"{roll:.2f}",
                            nome_foto,
                            RODADAS_TESTE[indice_ponto_atual],
                            *(estim_poly if estim_poly is not None else ("", "")),
                            *(estim_novo if estim_novo is not None else ("", "")),
                            *([f"{v:.5f}" for v in (amostra_filtrada.yaw, amostra_filtrada.pitch,
                                                    amostra_filtrada.iris_x, amostra_filtrada.iris_y,
                                                    amostra_filtrada.nx, amostra_filtrada.ny,
                                                    amostra_filtrada.z_mm)]
                              if amostra_filtrada is not None else [""] * 7)
                        ])

                    print(f"[{MODO_RASTREAMENTO} | Ponto {indice_ponto_atual + 1}/{len(PONTOS_TESTE)} - Amostra {amostras_coletadas}/{AMOSTRAS_POR_PONTO}] "
                          f"Estimado: ({screen_x}, {screen_y}) | Erro: {erro_euclidiano:.1f}px")

                if tempo_decorrido >= TEMPO_POR_PONTO and amostras_coletadas >= AMOSTRAS_POR_PONTO:
                    caminho_foto = os.path.join(pasta_teste_atual, nome_foto)
                    cv2.imwrite(caminho_foto, frame)
                    print(f"--> Foto salva em: {caminho_foto}\n")

                    indice_ponto_atual += 1
                    contagem_ativa = False
                    amostras_coletadas = 0

                    if indice_ponto_atual >= len(PONTOS_TESTE):
                        print(f"\nValidação concluída! Dados e fotos salvos na pasta: {pasta_teste_atual}")
                        resumir_validacao(caminho_csv_atual)
                        cv2.destroyWindow(NOME_JANELA_CALIB)

                        continuar = messagebox.askyesno(
                            "Teste Concluído",
                            "A validação foi concluída com sucesso!\n\nDeseja continuar a utilizar o cursor ou encerrar o programa?\n\n(Clique em 'Sim' para continuar a usar o cursor ou 'Não' para encerrar)",
                            parent=painel_debug.root
                        )

                        if continuar:
                            estado_atual = ESTADO_OPERACAO_NORMAL
                            mouse_control_enabled = True
                            print("Modo de operação normal ativado. O controlo do cursor está ativo.")
                        else:
                            print("A encerrar o programa a pedido do utilizador...")
                            running = False
                            break

            if estado_atual == ESTADO_GRADE_3X3:
                tela_calib = renderizar_tela_avaliacao(
                    estado_atual, indice_ponto_atual, tempo_decorrido,
                    (screen_x, screen_y), rosto_detectado, contagem_ativa,
                    amostras_coletadas, calibracao_realizada, MODO_RASTREAMENTO
                )
                cv2.imshow(NOME_JANELA_CALIB, tela_calib)

        # ─── MOVIMENTAÇÃO DINÂMICA DA JANELA DA CÂMERA ────────────────────
        pontos_estado = PONTOS_CALIB if estado_atual == ESTADO_PRE_CALIBRACAO_9P else PONTOS_TESTE
        if estado_atual in (ESTADO_PRE_CALIBRACAO_9P, ESTADO_GRADE_3X3) and indice_ponto_atual < len(pontos_estado):
            alvo_x, _ = pontos_estado[indice_ponto_atual]
            novo_lado = "DIREITA" if alvo_x < MONITOR_WIDTH // 2 else "ESQUERDA"

            if novo_lado != lado_janela_atual:
                if novo_lado == "DIREITA":
                    cv2.moveWindow(NOME_JANELA_CAM, MONITOR_WIDTH - 500, 50)
                else:
                    cv2.moveWindow(NOME_JANELA_CAM, 50, 50)
                lado_janela_atual = novo_lado

        cv2.imshow(NOME_JANELA_CAM, frame)

        # ─── CAPTURA UNIFICADA DE ATALHOS (OPENCV + TKINTER + CASE-INSENSITIVE) ─
        key_cv = cv2.waitKey(1) & 0xFF
        if key_cv != 255:
            if 65 <= key_cv <= 90:
                key_cv += 32
            key = key_cv
        else:
            key = painel_debug.obter_tecla_pendente()

        if key == KEY_SAIR:
            running = False
            break
        elif key == KEY_CALIBRAR:
            if rosto_detectado and not contagem_ativa:
                offset_yaw = yaw
                offset_pitch = pitch
                offset_iris_x = iris_x_raw
                offset_iris_y = iris_y_raw
                usar_calibracao_9p = False
                resetar_filtros()
                calibracao_realizada = True
                print(f"Calibrado para o centro (1 Ponto - Modo: {MODO_RASTREAMENTO})! Pressione 'P' para Calibrar 17 Pontos ou 'ENTER' para iniciar a validação.")
            elif not rosto_detectado:
                print("Nenhum rosto detectado para calibrar.")
        elif key == KEY_PRE_CALIB_9P:
            if not contagem_ativa:
                if rosto_detectado:
                    if not calibracao_realizada:
                        offset_yaw = yaw
                        offset_pitch = pitch
                        offset_iris_x = iris_x_raw
                        offset_iris_y = iris_y_raw
                        calibracao_realizada = True
                    indice_ponto_atual = 0
                    contagem_ativa = False
                    buffer_frame_pre_calib = []
                    dados_brutos_9p = []
                    calibrador_novo.limpar()
                    lado_janela_atual = None
                    estado_atual = ESTADO_PRE_CALIBRACAO_9P
                    cv2.namedWindow(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN)
                    cv2.setWindowProperty(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    print(f"\n[CALIBRAÇÃO DE 17 PONTOS INICIADA - {MODO_RASTREAMENTO}]")
                    print("Assuma a postura pedida, olhe para o ponto magenta e pressione ENTER (1.5s por ponto).")
                else:
                    print("Aviso: Rosto não detectado para iniciar a calibração de 17 pontos.")
        elif key == KEY_TROCAR_MODO:
            if not contagem_ativa:
                idx_modo = (MODOS_DISPONIVEIS.index(MODO_RASTREAMENTO) + 1) % len(MODOS_DISPONIVEIS)
                MODO_RASTREAMENTO = MODOS_DISPONIVEIS[idx_modo]
                usar_calibracao_9p = False
                resetar_filtros()
                print(f"Modo de rastreamento alterado para: {MODO_RASTREAMENTO} (Recalibre com 'C' ou 'P')")
        elif key == KEY_PAINEL_DEBUG:
            painel_debug.alternar_visibilidade()
        elif key in KEYS_ENTER:
            if estado_atual == ESTADO_CALIBRACAO_INICIAL:
                if calibracao_realizada:
                    pasta_teste_atual, caminho_csv_atual, timestamp_sessao = criar_pasta_teste(PASTA_SAIDA, MODO_RASTREAMENTO)
                    indice_ponto_atual = 0
                    contagem_ativa = False
                    amostras_coletadas = 0
                    estado_atual = ESTADO_GRADE_3X3
                    lado_janela_atual = None
                    print(f"\n[NOVO TESTE - {MODO_RASTREAMENTO} | Calib9P: {usar_calibracao_9p}] Pasta criada: {pasta_teste_atual}")
                    print("Validação aberta. Olhe para o Ponto 1 e pressione ENTER para iniciar a captura.")
                else:
                    print("Aviso: Pressione 'C' (1 ponto) ou 'P' (17 pontos) antes de iniciar o teste com ENTER!")
            elif estado_atual == ESTADO_PRE_CALIBRACAO_9P and not contagem_ativa:
                if rosto_detectado:
                    contagem_ativa = True
                    buffer_frame_pre_calib = []
                    tempo_inicio_ponto = time.time()
                    print(f"Coletando Calibração do Ponto {indice_ponto_atual + 1}/{len(PONTOS_CALIB)}...")
                else:
                    print("Aviso: Rosto não detectado! Posicione-se antes de pressionar ENTER.")
            elif estado_atual == ESTADO_GRADE_3X3 and not contagem_ativa:
                if rosto_detectado:
                    contagem_ativa = True
                    amostras_coletadas = 0
                    tempo_inicio_ponto = time.time()
                    print(f"\nIniciando captura do Ponto {indice_ponto_atual + 1}/{len(PONTOS_TESTE)}...")
                else:
                    print("Aviso: Rosto não detectado! Posicione-se antes de pressionar ENTER.")
        elif key == KEY_NOVO_TESTE:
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
try:
    painel_debug.root.destroy()
except Exception:
    pass