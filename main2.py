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
from tkinter import ttk
from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

# =========================================================================
# ─── HIPERPARÂMETROS E CONFIGURAÇÕES INICIAIS (PADRÕES) ─────────────────
# =========================================================================

# 1. Configurações da Câmera
CAMERA_URL = 0  # Usa 0 para webcam nativa
#CAMERA_URL = "http://192.168.1.12:4747/video"

# 2. Modo de Rastreamento e Sensibilidade (Quanto menor a sensibilidade, mais rápido o mouse)
# Opções de modo: "HIBRIDO" (Cabeça + Íris), "OLHOS" (Apenas Íris), "CABECA" (Apenas SolvePnP)
MODO_RASTREAMENTO = "HIBRIDO"

SENSIBILIDADE_YAW = 18.0    # Horizontal (Direita-Esquerda)
SENSIBILIDADE_PITCH = 14.0  # Vertical (Cima-Baixo)

# 2.1 Ganho Angular e Estabilização da Íris (54 pontos oculares)
GANHO_IRIS_YAW = 45.0       # Peso horizontal dos olhos
GANHO_IRIS_PITCH = 95.0     # Peso vertical dos olhos
PESO_PALPEBRA_Y = 0.40      # Auxílio vertical das pálpebras (média de 10 pontos por olho)
IRIS_MIN_CUTOFF = 0.004     # Pré-filtro exclusivo dos olhos (MENOR = olhos muito mais estáveis/sem tremer)
IRIS_BETA = 0.015           # Resposta rápida dos olhos em movimentos longos
INVERTER_IRIS_X = False     # Inverte o eixo horizontal dos olhos
INVERTER_IRIS_Y = False     # Inverte o eixo vertical dos olhos

# 3. Estabilidade do Mouse
ZONA_MORTA_MOUSE = 3.0          # Distância mínima (em pixels) para o mouse se mover (evita tremor)
TAXA_ATUALIZACAO_MOUSE = 0.005  # Delay do thread do mouse em segundos (0.005s = 200Hz)

# 4. Filtro Adaptativo Global (One Euro Filter - Cursor Final)
FILTER_MIN_CUTOFF = 0.005  # Controla o tremor quando o mouse está "parado" (menor = mais estável)
FILTER_BETA = 0.03         # Controla a resposta em movimentos rápidos (maior = mais rápido)
FILTER_FREQ = 0.033        # Frequência esperada da webcam (1/30 FPS)

# 5. Keybinds (Teclas de Atalho do OpenCV - Letras minúsculas)
KEY_SAIR = ord('q')          # Encerra o programa
KEY_CALIBRAR = ord('c')      # Define o centro atual da tela (cabeça + íris)
KEY_TOGGLE_MOUSE = ord('m')  # Pausa/Despausa o controle do mouse
KEY_NOVO_TESTE = ord('t')    # Reinicia a tela de avaliação para gravar um novo teste em outra pasta
KEY_TROCAR_MODO = ord('g')   # Alterna em tempo real entre HIBRIDO -> CABECA -> OLHOS
KEY_PAINEL_DEBUG = ord('d')  # Mostra/Oculta a janela de configurações (sliders)
KEYS_ENTER = (13, 10)        # Tecla ENTER (Inicia o teste 3x3 e dispara a contagem de cada ponto)

# 6. Configurações de Clique (EAR - Piscar de Olhos)
EAR_THRESHOLD = 0.18       # Abaixo deste valor o olho é considerado fechado
EAR_FREEZE_MARGIN = 0.03   # Margem acima do threshold para congelar o cursor durante a piscada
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
solicitar_calibracao_gui = False
running = True
blink_counter = 0

MODOS_DISPONIVEIS = ["HIBRIDO", "CABECA", "OLHOS"]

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
contagem_ativa = False
amostras_coletadas = 0
INTERVALO_AMOSTRA = TEMPO_POR_PONTO / AMOSTRAS_POR_PONTO
lado_janela_atual = None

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
    nome_subpasta = f"teste_{num_teste:02d}_{modo_atual.lower()}_{ts}"
    caminho_subpasta = os.path.join(pasta_base, nome_subpasta)
    os.makedirs(caminho_subpasta, exist_ok=True)

    caminho_csv = os.path.join(caminho_subpasta, f"catalogo_pontos_{ts}.csv")
    with open(caminho_csv, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Ponto_ID", "Amostra_ID", "Tempo_Decorrido_s", "Modo_Rastreamento",
            "Alvo_X", "Alvo_Y",
            "Estimado_X", "Estimado_Y",
            "Erro_X_px", "Erro_Y_px", "Erro_Euclidiano_px",
            "Yaw_Calibrado", "Pitch_Calibrado",
            "Head_Yaw", "Head_Pitch", "Eye_Yaw", "Eye_Pitch",
            "Roll", "Arquivo_Foto"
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
        tau = 1.0 / (2 * math.pi * max(1e-6, cutoff))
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


# Filtros globais (Cursor Final)
filter_x = OneEuroFilter(te=FILTER_FREQ, mincutoff=FILTER_MIN_CUTOFF, beta=FILTER_BETA)
filter_y = OneEuroFilter(te=FILTER_FREQ, mincutoff=FILTER_MIN_CUTOFF, beta=FILTER_BETA)

# Pré-Filtros dedicados exclusivamente para estabilizar a Íris antes do ganho
filter_iris_x = OneEuroFilter(te=FILTER_FREQ, mincutoff=IRIS_MIN_CUTOFF, beta=IRIS_BETA)
filter_iris_y = OneEuroFilter(te=FILTER_FREQ, mincutoff=IRIS_MIN_CUTOFF, beta=IRIS_BETA)


# ─── PAINEL DE CONFIGURAÇÕES EM TEMPO REAL (ESTILO MENU DE JOGO) ─────────
class PainelConfiguracoesDebug:
    """Janela estilo menu de jogos com Sliders + Caixas Numéricas sincronizadas."""
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Configurações e Debug em Tempo Real (TCC)")
        self.root.geometry("550x740+30+410")
        self.root.configure(bg="#18181B")
        self.root.attributes("-topmost", True)
        self.visivel = True

        self.root.protocol("WM_DELETE_WINDOW", self.alternar_visibilidade)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#18181B")
        style.configure("TLabel", background="#18181B", foreground="#E4E4E7", font=("Segoe UI", 9))
        style.configure("Header.TLabel", background="#18181B", foreground="#38BDF8", font=("Segoe UI", 9, "bold"))
        style.configure("Telemetria.TLabel", background="#27272A", foreground="#4ADE80", font=("Consolas", 9, "bold"))
        style.configure("TScale", background="#18181B", troughcolor="#3F3F46")

        self.sliders = {}
        self.defaults = {
            "SENSIBILIDADE_YAW": SENSIBILIDADE_YAW,
            "SENSIBILIDADE_PITCH": SENSIBILIDADE_PITCH,
            "GANHO_IRIS_YAW": GANHO_IRIS_YAW,
            "GANHO_IRIS_PITCH": GANHO_IRIS_PITCH,
            "PESO_PALPEBRA_Y": PESO_PALPEBRA_Y,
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
        frame_tele = tk.Frame(self.root, bg="#27272A", bd=1, relief="solid", padx=10, pady=6)
        frame_tele.pack(fill="x", padx=12, pady=(8, 4))

        self.lbl_tele_head = ttk.Label(frame_tele, text="Cabeça (Y/P):   0.0° /  0.0°", style="Telemetria.TLabel")
        self.lbl_tele_head.pack(anchor="w")
        self.lbl_tele_eye = ttk.Label(frame_tele, text="Olhos  (Y/P):   0.0° /  0.0°  (Filtrado: 0.000, 0.000)", style="Telemetria.TLabel")
        self.lbl_tele_eye.pack(anchor="w")
        self.lbl_tele_total = ttk.Label(frame_tele, text="Final  (Y/P):   0.0° /  0.0°  | EAR: 0.00 | 54 pts Oculares", style="Telemetria.TLabel")
        self.lbl_tele_total.pack(anchor="w")

        # 2. Seletor de Modo e Checkboxes
        frame_top_ctrl = ttk.Frame(self.root)
        frame_top_ctrl.pack(fill="x", padx=12, pady=3)

        ttk.Label(frame_top_ctrl, text="Modo Ativo:", style="Header.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 8))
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

        tk.Checkbutton(
            frame_checks, text="Inverter Olho X", variable=self.var_inv_x,
            bg="#18181B", fg="#E4E4E7", selectcolor="#27272A", activebackground="#18181B"
        ).pack(side="left", padx=(0, 10))

        tk.Checkbutton(
            frame_checks, text="Inverter Olho Y", variable=self.var_inv_y,
            bg="#18181B", fg="#E4E4E7", selectcolor="#27272A", activebackground="#18181B"
        ).pack(side="left", padx=(0, 10))

        tk.Checkbutton(
            frame_checks, text="Controle do Mouse Ativo (M)", variable=self.var_mouse,
            bg="#18181B", fg="#4ADE80", selectcolor="#27272A", activebackground="#18181B",
            command=self._ao_alternar_mouse_gui
        ).pack(side="left")

        # 3. Container de Sliders + Inputs Numéricos
        frame_sliders = ttk.Frame(self.root)
        frame_sliders.pack(fill="both", expand=True, padx=12, pady=2)

        self._adicionar_secao(frame_sliders, "SENSIBILIDADE GLOBAL (MENOR = MAIS RÁPIDO)")
        self._criar_slider_jogo(frame_sliders, "SENSIBILIDADE_YAW", "Sensibilidade Horizontal (Yaw)", 3.0, 45.0, 0.5, "{:.1f}")
        self._criar_slider_jogo(frame_sliders, "SENSIBILIDADE_PITCH", "Sensibilidade Vertical (Pitch)", 3.0, 45.0, 0.5, "{:.1f}")

        self._adicionar_secao(frame_sliders, "RASTREAMENTO OCULAR (54 PONTOS + PRÉ-FILTRO)")
        self._criar_slider_jogo(frame_sliders, "GANHO_IRIS_YAW", "Ganho Olhos Horizontal (Yaw)", 0.0, 220.0, 1.0, "{:.1f}")
        self._criar_slider_jogo(frame_sliders, "GANHO_IRIS_PITCH", "Ganho Olhos Vertical (Pitch)", 0.0, 260.0, 1.0, "{:.1f}")
        self._criar_slider_jogo(frame_sliders, "PESO_PALPEBRA_Y", "Auxílio Vertical da Pálpebra", 0.0, 1.0, 0.05, "{:.2f}")
        self._criar_slider_jogo(frame_sliders, "IRIS_MIN_CUTOFF", "Estabilidade Olhos (MinCutoff)", 0.0005, 0.1000, 0.0005, "{:.4f}")
        self._criar_slider_jogo(frame_sliders, "IRIS_BETA", "Resposta Rápida Olhos (Beta)", 0.001, 0.150, 0.001, "{:.3f}")

        self._adicionar_secao(frame_sliders, "ESTABILIDADE DO CURSOR FINAL (ONE EURO GLOBAL)")
        self._criar_slider_jogo(frame_sliders, "ZONA_MORTA_MOUSE", "Zona Morta do Cursor (px)", 0.0, 20.0, 0.5, "{:.1f}")
        self._criar_slider_jogo(frame_sliders, "FILTER_MIN_CUTOFF", "Filtro Global MinCutoff", 0.0005, 0.2500, 0.0005, "{:.4f}")
        self._criar_slider_jogo(frame_sliders, "FILTER_BETA", "Filtro Global Beta", 0.001, 0.300, 0.001, "{:.3f}")

        self._adicionar_secao(frame_sliders, "CLIQUE POR PISCADA (EAR)")
        self._criar_slider_jogo(frame_sliders, "EAR_THRESHOLD", "Limiar de Olho Fechado (EAR)", 0.08, 0.35, 0.01, "{:.2f}")
        self._criar_slider_jogo(frame_sliders, "EAR_FREEZE_MARGIN", "Margem Congelar Mira no Clique", 0.00, 0.12, 0.005, "{:.3f}")
        self._criar_slider_jogo(frame_sliders, "CONSEC_FRAMES", "Frames Seguidos p/ Clicar", 1, 12, 1, "{:.0f}", is_int=True)

        # 4. Botões de Ação Rápida no Rodapé
        frame_botoes = tk.Frame(self.root, bg="#18181B")
        frame_botoes.pack(fill="x", padx=12, pady=(4, 8))

        btn_calibrar = tk.Button(
            frame_botoes, text="Calibrar Centro Agora (C)", bg="#0284C7", fg="white",
            font=("Segoe UI", 9, "bold"), relief="flat", padx=12, pady=4,
            command=self._solicitar_calibracao
        )
        btn_calibrar.pack(side="left", expand=True, fill="x", padx=(0, 6))

        btn_reset = tk.Button(
            frame_botoes, text="Restaurar Padrões", bg="#3F3F46", fg="white",
            font=("Segoe UI", 9), relief="flat", padx=12, pady=4,
            command=self.restaurar_padroes
        )
        btn_reset.pack(side="left", expand=True, fill="x", padx=(6, 0))

    def _adicionar_secao(self, parent, titulo):
        lbl = ttk.Label(parent, text=titulo, style="Header.TLabel")
        lbl.pack(anchor="w", pady=(6, 1))

    def _criar_slider_jogo(self, parent, chave, rotulo, val_min, val_max, passo, fmt, is_int=False):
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
            except ValueError:
                var_entry.set(fmt.format(var_scale.get()))

        entry.bind("<Return>", ao_digitar_entry)
        entry.bind("<FocusOut>", ao_digitar_entry)

        self.sliders[chave] = (var_scale, var_entry, fmt, is_int, scale, val_min, val_max)

    def _ao_mudar_modo_gui(self):
        global MODO_RASTREAMENTO
        MODO_RASTREAMENTO = self.var_modo.get()
        filter_x.reset()
        filter_y.reset()

    def _ao_alternar_mouse_gui(self):
        global mouse_control_enabled
        mouse_control_enabled = self.var_mouse.get()

    def _solicitar_calibracao(self):
        global solicitar_calibracao_gui
        solicitar_calibracao_gui = True

    def restaurar_padroes(self):
        for chave, (var_scale, var_entry, fmt, is_int, scale, vmin, vmax) in self.sliders.items():
            val_padrao = self.defaults[chave]
            scale.configure(from_=vmin, to=vmax)
            var_scale.set(val_padrao)
            var_entry.set(fmt.format(val_padrao))
        self.var_inv_x.set(False)
        self.var_inv_y.set(False)
        filter_x.reset()
        filter_y.reset()
        filter_iris_x.reset()
        filter_iris_y.reset()

    def alternar_visibilidade(self):
        if self.visivel:
            self.root.withdraw()
            self.visivel = False
        else:
            self.root.deiconify()
            self.visivel = True

    def sincronizar_e_atualizar(self, head_y, head_p, eye_y, eye_p, filt_ix, filt_iy, total_y, total_p, ear_val):
        global SENSIBILIDADE_YAW, SENSIBILIDADE_PITCH
        global GANHO_IRIS_YAW, GANHO_IRIS_PITCH, PESO_PALPEBRA_Y
        global IRIS_MIN_CUTOFF, IRIS_BETA
        global INVERTER_IRIS_X, INVERTER_IRIS_Y, ZONA_MORTA_MOUSE
        global FILTER_MIN_CUTOFF, FILTER_BETA
        global EAR_THRESHOLD, EAR_FREEZE_MARGIN, CONSEC_FRAMES
        global MODO_RASTREAMENTO, mouse_control_enabled

        if self.var_modo.get() != MODO_RASTREAMENTO:
            self.var_modo.set(MODO_RASTREAMENTO)
        if self.var_mouse.get() != mouse_control_enabled:
            self.var_mouse.set(mouse_control_enabled)

        SENSIBILIDADE_YAW = float(self.sliders["SENSIBILIDADE_YAW"][0].get())
        SENSIBILIDADE_PITCH = float(self.sliders["SENSIBILIDADE_PITCH"][0].get())
        GANHO_IRIS_YAW = float(self.sliders["GANHO_IRIS_YAW"][0].get())
        GANHO_IRIS_PITCH = float(self.sliders["GANHO_IRIS_PITCH"][0].get())
        PESO_PALPEBRA_Y = float(self.sliders["PESO_PALPEBRA_Y"][0].get())
        ZONA_MORTA_MOUSE = float(self.sliders["ZONA_MORTA_MOUSE"][0].get())

        # Atualiza pré-filtro exclusivo da íris
        IRIS_MIN_CUTOFF = float(self.sliders["IRIS_MIN_CUTOFF"][0].get())
        IRIS_BETA = float(self.sliders["IRIS_BETA"][0].get())
        filter_iris_x.mincutoff = IRIS_MIN_CUTOFF
        filter_iris_y.mincutoff = IRIS_MIN_CUTOFF
        filter_iris_x.beta = IRIS_BETA
        filter_iris_y.beta = IRIS_BETA

        # Atualiza filtro global
        FILTER_MIN_CUTOFF = float(self.sliders["FILTER_MIN_CUTOFF"][0].get())
        FILTER_BETA = float(self.sliders["FILTER_BETA"][0].get())
        filter_x.mincutoff = FILTER_MIN_CUTOFF
        filter_y.mincutoff = FILTER_MIN_CUTOFF
        filter_x.beta = FILTER_BETA
        filter_y.beta = FILTER_BETA

        EAR_THRESHOLD = float(self.sliders["EAR_THRESHOLD"][0].get())
        EAR_FREEZE_MARGIN = float(self.sliders["EAR_FREEZE_MARGIN"][0].get())
        CONSEC_FRAMES = int(round(self.sliders["CONSEC_FRAMES"][0].get()))

        INVERTER_IRIS_X = bool(self.var_inv_x.get())
        INVERTER_IRIS_Y = bool(self.var_inv_y.get())

        if self.visivel:
            self.lbl_tele_head.configure(text=f"Cabeça (Y/P): {head_y:+6.1f}° / {head_p:+6.1f}°")
            self.lbl_tele_eye.configure(
                text=f"Olhos  (Y/P): {eye_y:+6.1f}° / {eye_p:+6.1f}°  (Sinal: X:{filt_ix:+.3f} Y:{filt_iy:+.3f})"
            )
            self.lbl_tele_total.configure(
                text=f"Final  (Y/P): {total_y:+6.1f}° / {total_p:+6.1f}°  | EAR: {ear_val:.2f} | 54 pts Oculares"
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


# ─── FUNÇÃO 1.1: RASTREAMENTO OCULAR MULTI-PONTO (54 PONTOS TOTAIS) ──────
def calcular_deslocamento_iris(face_landmarks, w, h):
    """
    Usa 27 pontos por olho (54 no total) para eliminar o jitter espacial:
    - 5 pontos por Íris (centro + 4 pontos cardeais do limbo corneano).
    - 12 pontos de Âncora Rígida por olho (6 no canto lateral + 6 no canto medial/orbital).
    - 10 pontos de Pálpebra por olho (5 no arco superior + 5 no arco inferior).
    """
    olhos_config = [
        # Olho 1 (Esquerdo na malha do MediaPipe)
        {
            "canto_a": [33, 130, 246, 7, 163, 247],        # 6 pts canto externo
            "canto_b": [133, 173, 155, 154, 243, 112],     # 6 pts canto interno
            "iris":    [468, 469, 470, 471, 472],          # 5 pts íris
            "palp_sup": [157, 158, 159, 160, 161],         # 5 pts arco superior
            "palp_inf": [163, 144, 145, 153, 154]          # 5 pts arco inferior
        },
        # Olho 2 (Direito na malha do MediaPipe)
        {
            "canto_a": [362, 398, 384, 381, 463, 341],     # 6 pts canto interno
            "canto_b": [263, 359, 466, 249, 390, 467],     # 6 pts canto externo
            "iris":    [473, 474, 475, 476, 477],          # 5 pts íris
            "palp_sup": [384, 385, 386, 387, 388],         # 5 pts arco superior
            "palp_inf": [390, 373, 374, 380, 381]          # 5 pts arco inferior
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
        # Centroides super-estabilizados de cada região anatômica
        p_esq = media_cluster(cfg["canto_a"])
        p_dir = media_cluster(cfg["canto_b"])

        # Garante que p_esq esteja sempre à esquerda na imagem espelhada
        if p_dir[0] < p_esq[0]:
            p_esq, p_dir = p_dir, p_esq

        p_iris = media_cluster(cfg["iris"])
        p_sup = media_cluster(cfg["palp_sup"])
        p_inf = media_cluster(cfg["palp_inf"])
        centro_palpebras = (p_sup + p_inf) * 0.5

        pontos_iris_2d.append((int(p_iris[0]), int(p_iris[1])))
        cantos_2d.append(((int(p_esq[0]), int(p_esq[1])), (int(p_dir[0]), int(p_dir[1]))))

        # Vetor de base horizontal ancorado nos 12 pontos dos cantos
        vetor_olho = p_dir - p_esq
        largura_olho = np.linalg.norm(vetor_olho)
        if largura_olho < 1e-6:
            continue

        # Eixos unitários ortonormais locais do olho
        u_x = vetor_olho / largura_olho
        u_y = np.array([u_x[1], -u_x[0]], dtype=np.float64)

        centro_ancora = (p_esq + p_dir) * 0.5

        # 1. Deslocamento Horizontal (normalizado pela distância inter-cantal)
        vetor_iris = p_iris - centro_ancora
        dx = np.dot(vetor_iris, u_x) / largura_olho

        # 2. Deslocamento Vertical (normalizado pela escala vertical + arco de 10 pontos das pálpebras)
        escala_vertical = largura_olho * 0.25
        dy_iris = np.dot(vetor_iris, u_y) / escala_vertical

        vetor_palpebra = centro_palpebras - centro_ancora
        dy_palpebra = np.dot(vetor_palpebra, u_y) / escala_vertical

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
def renderizar_tela_avaliacao(estado, idx_ponto, tempo_decorrido, pos_estimada, rosto_detectado, em_contagem, qtd_amostras, ja_calibrado, modo_atual):
    tela = np.zeros((MONITOR_HEIGHT, MONITOR_WIDTH, 3), dtype=np.uint8)
    est_x, est_y = pos_estimada

    if estado == ESTADO_CALIBRACAO_INICIAL:
        msg1 = "OLHE PARA O PONTO CENTRAL E PRESSIONE 'C' PARA CALIBRAR"
        cv2.putText(tela, msg1, (CENTER_X - 480, CENTER_Y - 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        msg_modo = f"Modo: {modo_atual} ('G' alterna modo | 'D' abre/fecha Menu de Sliders)"
        cv2.putText(tela, msg_modo, (CENTER_X - 440, CENTER_Y - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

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

        cv2.circle(tela, (CENTER_X, CENTER_Y), 14, (0, 0, 255), -1)
        cv2.circle(tela, (CENTER_X, CENTER_Y), 4, (255, 255, 255), -1)

    elif estado == ESTADO_GRADE_3X3:
        alvo_x, alvo_y = PONTOS_3X3[idx_ponto]

        if not em_contagem:
            info_txt = f"[{modo_atual}] Ponto {idx_ponto + 1}/9 - Olhe para o ponto e pressione ENTER para iniciar"
            cv2.putText(tela, info_txt, (CENTER_X - 460, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.circle(tela, (alvo_x, alvo_y), 28, (0, 255, 255), 2)
        else:
            tempo_restante = max(0.0, TEMPO_POR_PONTO - tempo_decorrido)
            info_txt = (f"[{modo_atual}] Ponto {idx_ponto + 1}/9 - Capturando ({qtd_amostras}/{AMOSTRAS_POR_PONTO}) | "
                        f"Tempo restante: {tempo_restante:.1f}s")
            cv2.putText(tela, info_txt, (CENTER_X - 430, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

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
NOME_JANELA_CAM = "TCC Hybrid Gaze Tracker (54 Eye Landmarks + SolvePnP)"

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
iris_x_suave = iris_y_suave = 0.0
head_yaw_cal = head_pitch_cal = 0.0
eye_yaw_cal = eye_pitch_cal = 0.0
yaw_calibrado = pitch_calibrado = 0.0
ear_esquerdo = 0.30
screen_x, screen_y = CENTER_X, CENTER_Y
ultimo_timestamp_ms = 0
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

        # Timestamp monotônico obrigatório para o modo VIDEO (ativa estabilização temporal do MediaPipe)
        timestamp_ms = int(time.perf_counter() * 1000)
        if timestamp_ms <= ultimo_timestamp_ms:
            timestamp_ms = ultimo_timestamp_ms + 1
        ultimo_timestamp_ms = timestamp_ms

        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        rosto_detectado = bool(result.face_landmarks)

        if rosto_detectado:
            face_landmarks = result.face_landmarks[0]

            # 1. Cálculo de Pose da Cabeça (SolvePnP) e Deslocamento Ocular (54 pontos)
            pitch, yaw, roll, rvec, tvec, cam_matrix, dist_matrix = calcular_angulos_solvepnp(face_landmarks, w, h)
            iris_x_raw, iris_y_raw, pts_iris, cantos_olhos, pts_cluster_54 = calcular_deslocamento_iris(face_landmarks, w, h)

            # 2. Cálculo do EAR (Piscar do olho esquerdo para clique)
            LEFT_EYE = [362, 385, 387, 263, 373, 380]
            ear_esquerdo = calcular_ear(face_landmarks, w, h, LEFT_EYE)
            piscando_agora = ear_esquerdo < (EAR_THRESHOLD + EAR_FREEZE_MARGIN)

            # 3. Pré-filtragem dedicada da Íris (congela durante piscada para não puxar o filtro)
            if not piscando_agora:
                iris_x_suave = filter_iris_x.filter(iris_x_raw)
                iris_y_suave = filter_iris_y.filter(iris_y_raw)

            # 4. Aplicação dos Offsets de Calibração
            head_yaw_cal = yaw - offset_yaw
            head_pitch_cal = pitch - offset_pitch

            eye_yaw_cal = (iris_x_suave - offset_iris_x) * GANHO_IRIS_YAW
            eye_pitch_cal = (iris_y_suave - offset_iris_y) * GANHO_IRIS_PITCH

            # 5. Fusão de acordo com o Modo de Rastreamento
            if MODO_RASTREAMENTO == "HIBRIDO":
                yaw_calibrado = head_yaw_cal + eye_yaw_cal
                pitch_calibrado = head_pitch_cal + eye_pitch_cal
            elif MODO_RASTREAMENTO == "OLHOS":
                yaw_calibrado = eye_yaw_cal
                pitch_calibrado = eye_pitch_cal
            else:  # "CABECA"
                yaw_calibrado = head_yaw_cal
                pitch_calibrado = head_pitch_cal

            # 6. Atualiza a posição do cursor
            if not piscando_agora:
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

            # 7. Disparo de clique por piscada
            if ear_esquerdo < EAR_THRESHOLD:
                blink_counter += 1
            else:
                if blink_counter >= CONSEC_FRAMES:
                    if mouse_control_enabled:
                        pyautogui.click()
                blink_counter = 0

            # 8. Desenho de Debug na Janela da Câmera (Mostra os 54 pontos + Centroides)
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

            # Desenha discretamente os 54 pontos usados na estabilização ocular (verde claro)
            for pt_aux in pts_cluster_54:
                cv2.circle(frame, pt_aux, 1, (100, 255, 100), -1)

            # Desenha o eixo estabilizado dos cantos e o centroide da íris
            for c_esq, c_dir in cantos_olhos:
                cv2.line(frame, c_esq, c_dir, (180, 180, 180), 1)
                cv2.circle(frame, c_esq, 2, (255, 0, 255), -1)
                cv2.circle(frame, c_dir, 2, (255, 0, 255), -1)
            for pt_i in pts_iris:
                cv2.circle(frame, pt_i, 3, (0, 255, 255), -1)

            cv2.putText(frame, f"Modo: {MODO_RASTREAMENTO} ('G') | Debug ('D')", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2)
            cv2.putText(frame, f"Total Y/P: {yaw_calibrado:.1f} / {pitch_calibrado:.1f}", (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.putText(frame, f"Olho  Y/P: {eye_yaw_cal:.1f} / {eye_pitch_cal:.1f} (54 pts)", (15, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.putText(frame, "Mouse: ATIVADO" if mouse_control_enabled else "Mouse: PAUSADO", (15, 114),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0) if mouse_control_enabled else (0, 0, 255), 2)
            cv2.putText(frame, f"EAR: {ear_esquerdo:.2f}", (15, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        # ─── SINCRONIZAÇÃO COM O PAINEL DE SLIDERS EM TEMPO REAL ─────────
        painel_debug.sincronizar_e_atualizar(
            head_yaw_cal, head_pitch_cal,
            eye_yaw_cal, eye_pitch_cal,
            iris_x_suave - offset_iris_x, iris_y_suave - offset_iris_y,
            yaw_calibrado, pitch_calibrado, ear_esquerdo
        )

        # ─── GERENCIAMENTO DOS ESTADOS DE CALIBRAÇÃO E AVALIAÇÃO 3X3 ─────
        if estado_atual == ESTADO_CALIBRACAO_INICIAL:
            tela_calib = renderizar_tela_avaliacao(
                estado_atual, 0, 0.0, (screen_x, screen_y), rosto_detectado,
                False, 0, calibracao_realizada, MODO_RASTREAMENTO
            )
            cv2.imshow(NOME_JANELA_CALIB, tela_calib)

        elif estado_atual == ESTADO_GRADE_3X3:
            tempo_decorrido = (time.time() - tempo_inicio_ponto) if contagem_ativa else 0.0

            if contagem_ativa:
                alvo_x, alvo_y = PONTOS_3X3[indice_ponto_atual]
                nome_foto = f"ponto_{indice_ponto_atual + 1}_{timestamp_sessao}.jpg"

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
                            MODO_RASTREAMENTO,
                            alvo_x, alvo_y,
                            screen_x, screen_y,
                            erro_x, erro_y, f"{erro_euclidiano:.2f}",
                            f"{yaw_calibrado:.2f}", f"{pitch_calibrado:.2f}",
                            f"{head_yaw_cal:.2f}", f"{head_pitch_cal:.2f}",
                            f"{eye_yaw_cal:.2f}", f"{eye_pitch_cal:.2f}",
                            f"{roll:.2f}",
                            nome_foto
                        ])

                    print(f"[{MODO_RASTREAMENTO} | Ponto {indice_ponto_atual + 1}/9 - Amostra {amostras_coletadas}/{AMOSTRAS_POR_PONTO}] "
                          f"Estimado: ({screen_x}, {screen_y}) | Erro: {erro_euclidiano:.1f}px")

                if tempo_decorrido >= TEMPO_POR_PONTO and amostras_coletadas >= AMOSTRAS_POR_PONTO:
                    caminho_foto = os.path.join(pasta_teste_atual, nome_foto)
                    cv2.imwrite(caminho_foto, frame)
                    print(f"--> Foto salva em: {caminho_foto}\n")

                    indice_ponto_atual += 1
                    contagem_ativa = False
                    amostras_coletadas = 0

                    if indice_ponto_atual >= len(PONTOS_3X3):
                        print(f"\nAvaliação 3x3 concluída! Dados e fotos salvos na pasta: {pasta_teste_atual}")
                        print("Dica: Pressione 'T' para novo teste, 'G' para trocar modo ou 'D' para o painel de sliders.")
                        estado_atual = ESTADO_OPERACAO_NORMAL
                        mouse_control_enabled = True
                        cv2.destroyWindow(NOME_JANELA_CALIB)

            if estado_atual == ESTADO_GRADE_3X3:
                tela_calib = renderizar_tela_avaliacao(
                    estado_atual, indice_ponto_atual, tempo_decorrido,
                    (screen_x, screen_y), rosto_detectado, contagem_ativa,
                    amostras_coletadas, calibracao_realizada, MODO_RASTREAMENTO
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

        cv2.imshow(NOME_JANELA_CAM, frame)

        # ─── CONTROLE DE ATALHOS E EVENTOS DA GUI ────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == KEY_SAIR:
            running = False
            break
        elif key == KEY_CALIBRAR or solicitar_calibracao_gui:
            solicitar_calibracao_gui = False
            if rosto_detectado:
                offset_yaw = yaw
                offset_pitch = pitch
                filter_iris_x.reset()
                filter_iris_y.reset()
                iris_x_suave = filter_iris_x.filter(iris_x_raw)
                iris_y_suave = filter_iris_y.filter(iris_y_raw)
                offset_iris_x = iris_x_suave
                offset_iris_y = iris_y_suave
                filter_x.reset()
                filter_y.reset()
                calibracao_realizada = True
                print(f"Calibrado para o centro (Modo: {MODO_RASTREAMENTO})! Pressione ENTER para iniciar o teste 3x3.")
            else:
                print("Nenhum rosto detectado para calibrar.")
        elif key == KEY_TROCAR_MODO:
            if not contagem_ativa:
                idx_modo = (MODOS_DISPONIVEIS.index(MODO_RASTREAMENTO) + 1) % len(MODOS_DISPONIVEIS)
                MODO_RASTREAMENTO = MODOS_DISPONIVEIS[idx_modo]
                filter_x.reset()
                filter_y.reset()
                print(f"Modo de rastreamento alterado para: {MODO_RASTREAMENTO}")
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
                    print(f"\n[NOVO TESTE - {MODO_RASTREAMENTO}] Pasta criada: {pasta_teste_atual}")
                    print("Grade 3x3 aberta. Olhe para o Ponto 1 e pressione ENTER para iniciar a captura.")
                else:
                    print("Aviso: Pressione 'C' para calibrar o centro antes de iniciar o teste com ENTER!")
            elif estado_atual == ESTADO_GRADE_3X3 and not contagem_ativa:
                if rosto_detectado:
                    contagem_ativa = True
                    amostras_coletadas = 0
                    tempo_inicio_ponto = time.time()
                    print(f"\nIniciando captura do Ponto {indice_ponto_atual + 1}/9...")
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