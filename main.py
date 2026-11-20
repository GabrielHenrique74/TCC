# DPI-aware ANTES de qualquer outra coisa (pyautogui, OpenCV e Tk passam a usar pixels físicos)
import hardware_auto
MODO_DPI = hardware_auto.ativar_dpi_awareness()

import json
import unicodedata
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import math
import threading
import time
import os
import csv
import ctypes
from ctypes import wintypes
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

from calibrador_gaze import (
    CalibradorOlhar, AmostraOlhar, amostra_de_pose, EstimadorEscalaIris, MM_POR_UNIDADE_PADRAO,
    OLHOS_ATRAS_DO_NARIZ_MM
)

# =========================================================================
# ─── HIPERPARÂMETROS E CONFIGURAÇÕES INICIAIS ────────────────────────────
# =========================================================================

CAMERA_URL = 0

# ─── CÂMERA (negociação automática) ──────────────────────────────────────
# Usa a MAIOR resolução da lista que a câmera aceita E entrega com FPS medido >= mínimo.
# Para forçar uma resolução, deixe só ela na lista. Mantenha igual ao calibrar_camera.py.
CAMERA_RESOLUCOES = [(1920, 1080), (1280, 720), (640, 480)]
CAMERA_FPS_DESEJADO = 30
CAMERA_FPS_MINIMO = 24
CAMERA_TRAVAR_EXPOSICAO = True        # trava exposição/foco após estabilizar (desfaz se o brilho mudar)
ARQUIVO_INTRINSECOS = "camera_intrinsecos.json"   # gerado por calibrar_camera.py (opcional)

# ─── TELA ────────────────────────────────────────────────────────────────
# None = lê o tamanho físico do EDID do monitor principal. Preencha só se o EDID falhar
# (projetor, TV, adaptador) — o tamanho detectado aparece na tela inicial e no console.
TELA_LARGURA_MM_MANUAL = None
TELA_ALTURA_MM_MANUAL = None
TELA_DIAGONAL_POL_FALLBACK = 34.0     # usada só se o EDID falhar e não houver valor manual
CAMERA_ACIMA_MM = 30.0                # distância da lente até a borda superior da área visível (medir!)

# ─── GUIA DE POSICIONAMENTO NA WEBCAM (oval verde) ──────────────────────
# Largura do rosto em fração da largura do quadro (4:3 equivalente), como no script original.
GUIA_ROSTO_LARGURA_MIN = 0.28   # menor que isso = "APROXIME-SE MAIS"
GUIA_ROSTO_LARGURA_MAX = 0.45   # maior que isso = "AFASTE-SE UM POUCO"

# ─── PISCADAS ────────────────────────────────────────────────────────────
# EAR (abertura do olho) relativo à linha de base da própria pessoa, medida continuamente.
PISCADA_FATOR_FECHAR = 0.55           # fechado se EAR < 55% da linha de base
PISCADA_FATOR_ABRIR = 0.72            # reaberto quando EAR > 72% da linha de base
PISCADA_ESPERA_S = 0.10               # segura a íris mais um pouco após reabrir (landmarks estabilizam)
PISCADA_MAX_S = 0.50                  # "fechado" por mais que isso não é piscada (ex.: olhar p/ baixo)

MODO_RASTREAMENTO = "HIBRIDO"
SENSIBILIDADE_YAW = 20.0
SENSIBILIDADE_PITCH = 18.0

PESO_HIBRIDO_CABECA = 1.00
PESO_HIBRIDO_OLHOS = 0.85
TRAVAR_MIX_100 = False

GANHO_IRIS_YAW = 38.0
GANHO_IRIS_PITCH = 42.0
PESO_PALPEBRA_Y = 0.35
IRIS_MIN_CUTOFF = 0.080
IRIS_BETA = 0.090
INVERTER_IRIS_X = False
INVERTER_IRIS_Y = False

EXPOENTE_CURVA_OLHO = 1.25
GANHO_EXTRA_BAIXO = 1.35
GANHO_EXTRA_CIMA = 1.15
COMPENSACAO_PARALAXE = 0.001

ZONA_MORTA_MOUSE = 8.0
TAXA_ATUALIZACAO_MOUSE = 0.005
SUAVIZACAO_MOUSE = 0.35          # 0..1 por tick da thread do mouse (1 = sem suavização)

# ─── CLIQUE POR PERMANÊNCIA (DWELL TIME) ─────────────────────────────────
DWELL_ATIVO_INICIAL = True       # dwell já vem ligado ao entrar no modo mouse
DWELL_TEMPO_S = 1.2              # tempo parado (s) dentro do raio para disparar o clique
DWELL_RAIO_PX = 45               # raio de tolerância (px) em torno do ponto de ancoragem
DWELL_FLASH_S = 0.30             # duração do anel "cheio" mostrado após o clique

FILTER_MIN_CUTOFF = 0.005
FILTER_BETA = 0.030
FILTER_FREQ = 0.033

KEY_SAIR = ord('q')
KEY_CALIBRAR = ord('c')
KEY_PRE_CALIB_9P = ord('p')
KEY_TOGGLE_MOUSE = ord('m')
KEY_NOVO_TESTE = ord('t')
KEY_TROCAR_MODO = ord('g')
KEY_PAINEL_DEBUG = ord('d')
KEY_REINICIAR = ord('r')
KEY_TOGGLE_DWELL = ord('k')
KEYS_ENTER = (13, 10)

TECLAS_ATALHO = (
    KEY_SAIR, KEY_CALIBRAR, KEY_PRE_CALIB_9P, KEY_TOGGLE_MOUSE, KEY_NOVO_TESTE,
    KEY_TROCAR_MODO, KEY_PAINEL_DEBUG, KEY_REINICIAR, KEY_TOGGLE_DWELL
)

# Teclas globais (funcionam com QUALQUER programa em foco — essenciais no modo mouse,
# pois o clique por dwell tira o foco desta aplicação). São registradas com RegisterHotKey,
# então o outro programa NÃO recebe a tecla (sem conflito com F10 = menu do Windows, etc.)
VK_F8 = 0x77   # liga/desliga controle do mouse
VK_F9 = 0x78   # liga/desliga clique por dwell
VK_F10 = 0x79  # troca o modo: HIBRIDO -> CABECA -> OLHOS

# Modificadores do RegisterHotKey
MOD_ALT, MOD_CONTROL, MOD_SHIFT = 0x0001, 0x0002, 0x0004
# Fechar: Ctrl+Shift+Q. Não é só "Q" porque um atalho global captura a tecla em TODOS os
# programas (não daria para digitar "q"); e não é Ctrl+Alt+Q porque no ABNT2 AltGr = Ctrl+Alt
# e AltGr+Q digita "/".
ATALHO_GLOBAL_SAIR = (MOD_CONTROL | MOD_SHIFT, ord('Q'))

USAR_VALIDACAO_9_PONTOS = True
TEMPO_PRE_CALIB_PONTO = 1.5
TEMPO_DESCARTAR_SACADA = 0.25
RIDGE_LAMBDA_CALIB = 0.03

TEMPO_POR_PONTO = 5.0
AMOSTRAS_POR_PONTO = 10
MARGEM_GRADE = 0.15
PASTA_SAIDA = "dados_precisao_tcc"

USAR_CALIBRADOR_NOVO = True

ESCALA_FILTRO_IRIS_X = 38.0
ESCALA_FILTRO_IRIS_Y = 42.0
POS_MIN_CUTOFF = 0.5

LARGURA_COLUNA_LATERAL = 520
ALTURA_JANELA_CAM = 270
TOPO_JANELA_CAM = 10

# =========================================================================

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

MONITOR_WIDTH, MONITOR_HEIGHT = pyautogui.size()
CENTER_X = MONITOR_WIDTH // 2
CENTER_Y = MONITOR_HEIGHT // 2

# Tamanho físico da tela detectado automaticamente (EDID) — antes era fixo em 34" 21:9
INFO_TELA = hardware_auto.detectar_tela(
    MONITOR_WIDTH, MONITOR_HEIGHT,
    TELA_LARGURA_MM_MANUAL, TELA_ALTURA_MM_MANUAL, TELA_DIAGONAL_POL_FALLBACK
)
LARGURA_TELA_MM = INFO_TELA.largura_mm
ALTURA_TELA_MM = INFO_TELA.altura_mm
PX_POR_MM_TELA = INFO_TELA.px_por_mm
print(f"[Tela] {INFO_TELA.resumo()} | DPI: {MODO_DPI} (escala Windows {hardware_auto.escala_dpi_windows():.0%})")
mouse_control_enabled = False
dwell_click_enabled = DWELL_ATIVO_INICIAL

mouse_target = [CENTER_X, CENTER_Y]
mouse_lock = threading.Lock()

offset_yaw = 0.0
offset_pitch = 0.0
offset_iris_x = 0.0
offset_iris_y = 0.0
calibracao_realizada = False
usar_calibracao_9p = False
running = True

MODOS_DISPONIVEIS = ["HIBRIDO", "CABECA", "OLHOS"]

ESTADO_CALIBRACAO_INICIAL = 0
ESTADO_PRE_CALIBRACAO_9P = 1
ESTADO_GRADE_3X3 = 2
ESTADO_OPERACAO_NORMAL = 3
estado_atual = ESTADO_CALIBRACAO_INICIAL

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

POSE_NATURAL = (0, 0, 0, "POSE NORMAL", "Cabeca reta normal (olhe para a bolinha)")

POSTURAS_EXTRAS = [
    ((0.30, 0.70), (-1,  0,  0, "NARIZ ESQ",      "Aponte o NARIZ p/ ESQUERDA, mas olhe p/ a bolinha")),
    ((0.30, 0.30), ( 1,  0,  0, "NARIZ DIR",      "Aponte o NARIZ p/ DIREITA, mas olhe p/ a bolinha")),
    ((0.50, 0.30), ( 0, -1,  0, "QUEIXO CIMA",    "Levante o QUEIXO p/ CIMA, mas olhe p/ a bolinha")),
    ((0.50, 0.70), ( 0,  1,  0, "QUEIXO BAIXO",   "Abaixe o QUEIXO p/ BAIXO, mas olhe p/ a bolinha")),
    ((0.92, 0.90), ( 0,  0,  1, "MAIS PERTO +",   "Chegue o corpo MAIS PERTO da tela (+8 cm)")),
    ((0.92, 0.50), ( 0,  0, -1, "MAIS LONGE -",   "Afaste o corpo p/ TRAS da tela (-8 cm)")),
    ((0.70, 0.70), ( 1, -1, -1, "LONGE+DIR+CIMA", "Afaste um pouco + Nariz p/ DIREITA e CIMA")),
    ((0.70, 0.30), (-1,  1,  1, "PERTO+ESQ+BAIXO","Chegue perto + Nariz p/ ESQUERDA e BAIXO")),
]
PONTOS_CALIB = PONTOS_3X3 + [
    (int(MONITOR_WIDTH * fx), int(MONITOR_HEIGHT * fy)) for (fx, fy), _ in POSTURAS_EXTRAS
]
POSES_CALIB = [POSE_NATURAL] * len(PONTOS_3X3) + [pose for _, pose in POSTURAS_EXTRAS]
INSTRUCOES_CALIB = [p[4] for p in POSES_CALIB]

if USAR_VALIDACAO_9_PONTOS:
    PONTOS_TESTE = list(PONTOS_3X3)
    RODADAS_TESTE = ["natural_3x3"] * len(PONTOS_3X3)
    POSES_TESTE = [POSE_NATURAL] * len(PONTOS_3X3)
else:
    PONTOS_VALIDACAO = [
        (int(MONITOR_WIDTH * fx), int(MONITOR_HEIGHT * fy))
        for fy in (0.22, 0.50, 0.78) for fx in (0.10, 0.37, 0.63, 0.90)
    ]
    POSES_VALIDACAO_CICLO = [
        ( 0, 0,  1, "MAIS PERTO +", "Chegue o corpo MAIS PERTO da tela (+8 cm)"),
        (-1, 0,  0, "NARIZ ESQ",    "Aponte o NARIZ p/ ESQUERDA, mas olhe p/ a bolinha"),
        ( 0, 0, -1, "MAIS LONGE -", "Afaste o corpo p/ TRAS da tela (-8 cm)"),
        ( 1, 0,  0, "NARIZ DIR",    "Aponte o NARIZ p/ DIREITA, mas olhe p/ a bolinha"),
    ]
    PONTOS_TESTE = PONTOS_VALIDACAO + PONTOS_VALIDACAO
    RODADAS_TESTE = ["natural"] * len(PONTOS_VALIDACAO) + ["postura"] * len(PONTOS_VALIDACAO)
    POSES_TESTE = [POSE_NATURAL] * len(PONTOS_VALIDACAO) + [
        POSES_VALIDACAO_CICLO[i % len(POSES_VALIDACAO_CICLO)] for i in range(len(PONTOS_VALIDACAO))
    ]

INSTRUCOES_TESTE = [p[4] for p in POSES_TESTE]

indice_ponto_atual = 0
tempo_inicio_ponto = 0.0
contagem_ativa = False
amostras_coletadas = 0
INTERVALO_AMOSTRA = TEMPO_POR_PONTO / AMOSTRAS_POR_PONTO
lado_janela_atual = None

buffer_frame_pre_calib = []
dados_brutos_9p = []

fotos_validacao_buffer = []
fotos_validacao_limpa_buffer = []
erros_ponto_atual_buffer = []

fotos_calibracao_buffer = []
fotos_calibracao_limpa_buffer = []

os.makedirs(PASTA_SAIDA, exist_ok=True)
pasta_teste_atual = ""
caminho_csv_atual = ""
timestamp_sessao = ""


# ─── UTILITÁRIOS WIN32 PARA DETECÇÃO DE TECLAS E EMPILHAMENTO DE JANELAS ─
try:
    _user32 = ctypes.windll.user32
except Exception:
    _user32 = None

_MAPA_VK_ATALHOS = {
    0x0D: 13,
    ord('Q'): KEY_SAIR,
    ord('C'): KEY_CALIBRAR,
    ord('P'): KEY_PRE_CALIB_9P,
    ord('M'): KEY_TOGGLE_MOUSE,
    ord('T'): KEY_NOVO_TESTE,
    ord('G'): KEY_TROCAR_MODO,
    ord('D'): KEY_PAINEL_DEBUG,
    ord('R'): KEY_REINICIAR,
    ord('K'): KEY_TOGGLE_DWELL,
}
_estado_vk_anterior = {vk: False for vk in _MAPA_VK_ATALHOS}

# (modificadores, tecla virtual) -> ação
_MAPA_VK_GLOBAIS = {
    (0, VK_F8): KEY_TOGGLE_MOUSE,
    (0, VK_F9): KEY_TOGGLE_DWELL,
    (0, VK_F10): KEY_TROCAR_MODO,
    ATALHO_GLOBAL_SAIR: KEY_SAIR,
}
_estado_vk_global_anterior = {combo: False for combo in _MAPA_VK_GLOBAIS}
_VK_DOS_MODIFICADORES = {MOD_CONTROL: 0x11, MOD_SHIFT: 0x10, MOD_ALT: 0x12}


def nome_atalho(combo):
    mods, vk = combo
    partes = [nome for bit, nome in ((MOD_CONTROL, "Ctrl"), (MOD_ALT, "Alt"), (MOD_SHIFT, "Shift")) if mods & bit]
    partes.append(f"F{vk - 0x6F}" if 0x70 <= vk <= 0x87 else chr(vk))
    return "+".join(partes)
# Teclas globais que caem no modo "polling" (GetAsyncKeyState) se o RegisterHotKey falhar
_vk_globais_polling = list(_MAPA_VK_GLOBAIS)
atalhos_globais = None   # criado no programa principal
_ultimo_disparo_tecla = {}
COOLDOWN_TECLA_S = 0.22


def _processo_atual_em_foco():
    if _user32 is None:
        return True
    try:
        hwnd = _user32.GetForegroundWindow()
        if not hwnd:
            return False
        pid = ctypes.c_ulong()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value == os.getpid()
    except Exception:
        return True


def obter_base_janela_cam(nome_cam):
    fallback_y = TOPO_JANELA_CAM + ALTURA_JANELA_CAM + 38
    if _user32 is None:
        return fallback_y
    try:
        hwnd_cam = _user32.FindWindowW(None, nome_cam)
        if hwnd_cam:
            rect = wintypes.RECT()
            if _user32.GetWindowRect(hwnd_cam, ctypes.byref(rect)):
                if rect.bottom > TOPO_JANELA_CAM + 100:
                    return rect.bottom + 6
    except Exception:
        pass
    return fallback_y


class AtalhosGlobais:
    """Registra teclas globais com RegisterHotKey numa thread própria (a mensagem WM_HOTKEY
    vai para a fila dessa thread, longe do laço de mensagens do Tk/OpenCV).
    Teclas que outro programa já registrou ficam de fora e voltam para o modo polling."""

    WM_HOTKEY = 0x0312
    WM_QUIT = 0x0012
    MOD_NOREPEAT = 0x4000

    def __init__(self, mapa_combos):
        self.fila = deque()
        self.ids = {}
        self.falharam = []
        self._tid = None
        if _user32 is None:
            self.falharam = list(mapa_combos)
            return
        pronto = threading.Event()
        threading.Thread(target=self._laco, args=(dict(mapa_combos), pronto), name="AtalhosGlobais", daemon=True).start()
        pronto.wait(2.0)

    def _laco(self, mapa_combos, pronto):
        try:
            self._tid = ctypes.windll.kernel32.GetCurrentThreadId()
            for i, ((mods, vk), codigo) in enumerate(mapa_combos.items(), start=1):
                if _user32.RegisterHotKey(None, i, self.MOD_NOREPEAT | mods, vk):
                    self.ids[i] = codigo
                else:
                    self.falharam.append((mods, vk))
        finally:
            pronto.set()
        msg = wintypes.MSG()
        while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == self.WM_HOTKEY and msg.wParam in self.ids:
                self.fila.append(self.ids[msg.wParam])
        for i in self.ids:
            _user32.UnregisterHotKey(None, i)

    def obter(self):
        return self.fila.popleft() if self.fila else -1

    def limpar(self):
        self.fila.clear()

    def parar(self):
        if self._tid is not None:
            try:
                _user32.PostThreadMessageW(self._tid, self.WM_QUIT, 0, 0)
            except Exception:
                pass


def ler_tecla_unificada(painel_debug):
    agora = time.perf_counter()

    tecla_gui = painel_debug.obter_tecla_pendente()
    if tecla_gui != -1:
        _ultimo_disparo_tecla[tecla_gui] = agora
        return tecla_gui

    # Teclas globais (F8/F9/F10, Ctrl+Shift+Q): lidas SEM exigir foco nesta aplicação
    if atalhos_globais is not None:
        codigo = atalhos_globais.obter()
        if codigo != -1:
            _ultimo_disparo_tecla[codigo] = agora
            return codigo
    if _user32 is not None:
        for combo in _vk_globais_polling:
            mods, vk = combo
            codigo = _MAPA_VK_GLOBAIS[combo]
            pressionada_agora = bool(_user32.GetAsyncKeyState(vk) & 0x8000) and all(
                _user32.GetAsyncKeyState(vk_mod) & 0x8000
                for bit, vk_mod in _VK_DOS_MODIFICADORES.items() if mods & bit
            )
            estava_pressionada = _estado_vk_global_anterior[combo]
            _estado_vk_global_anterior[combo] = pressionada_agora
            if pressionada_agora and not estava_pressionada:
                if agora - _ultimo_disparo_tecla.get(codigo, 0.0) >= COOLDOWN_TECLA_S:
                    _ultimo_disparo_tecla[codigo] = agora
                    return codigo

    digitando_entry = painel_debug.esta_digitando_entry()

    if _user32 is not None and not digitando_entry and _processo_atual_em_foco():
        for vk, codigo in _MAPA_VK_ATALHOS.items():
            estado = _user32.GetAsyncKeyState(vk)
            pressionada_agora = bool(estado & 0x8000)
            pressionada_desde_ultima = bool(estado & 0x0001)
            estava_pressionada = _estado_vk_anterior[vk]
            _estado_vk_anterior[vk] = pressionada_agora

            if (pressionada_agora and not estava_pressionada) or (pressionada_desde_ultima and not estava_pressionada):
                if agora - _ultimo_disparo_tecla.get(codigo, 0.0) >= COOLDOWN_TECLA_S:
                    _ultimo_disparo_tecla[codigo] = agora
                    cv2.waitKey(1)
                    return codigo
    elif _user32 is not None:
        for vk in _MAPA_VK_ATALHOS:
            _user32.GetAsyncKeyState(vk)
            _estado_vk_anterior[vk] = False

    raw_cv = cv2.waitKey(1)
    if raw_cv != -1:
        key_cv = raw_cv & 0xFF
        if 65 <= key_cv <= 90:
            key_cv += 32
        if key_cv in (13, 10):
            key_cv = 13
        if key_cv == 13 or key_cv in TECLAS_ATALHO:
            if agora - _ultimo_disparo_tecla.get(key_cv, 0.0) >= COOLDOWN_TECLA_S:
                _ultimo_disparo_tecla[key_cv] = agora
                return key_cv

    return -1


def manter_janelas_sobre_calibracao(nome_calib, nome_cam, painel_debug):
    if _user32 is None:
        return
    try:
        SWP_NOSIZE = 0x0001
        SWP_NOMOVE = 0x0002
        SWP_NOACTIVATE = 0x0010
        FLAGS = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE
        HWND_TOPMOST = -1
        HWND_NOTOPMOST = -2

        hwnd_calib = _user32.FindWindowW(None, nome_calib)
        if hwnd_calib:
            _user32.SetWindowPos(hwnd_calib, HWND_NOTOPMOST, 0, 0, 0, 0, FLAGS)

        hwnd_cam = _user32.FindWindowW(None, nome_cam)
        if hwnd_cam:
            _user32.SetWindowPos(hwnd_cam, HWND_TOPMOST, 0, 0, 0, 0, FLAGS)

        if painel_debug.visivel:
            painel_debug.root.attributes("-topmost", True)
    except Exception:
        pass


def posicionar_janelas_flutuantes(lado, nome_cam, painel_debug):
    if lado == "DIREITA":
        x_col = max(10, MONITOR_WIDTH - LARGURA_COLUNA_LATERAL - 20)
    else:
        x_col = 20

    cv2.moveWindow(nome_cam, x_col, TOPO_JANELA_CAM)
    y_abaixo_cam = obter_base_janela_cam(nome_cam)
    painel_debug.mover_para_lado(lado, x_col, y_abaixo_cam)


def criar_pasta_teste(pasta_base, modo_atual):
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
            "Sinal_NX", "Sinal_NY", "Sinal_Z_mm",
            "Distancia_mm", "Erro_Graus", "Piscando"
        ])

    # Tudo o que influencia o resultado (tela, câmera, intrínsecos, escala...) junto dos dados
    try:
        with open(os.path.join(caminho_subpasta, f"config_sessao_{ts}.json"), "w", encoding="utf-8") as f:
            json.dump(obter_metadados_sessao(), f, indent=2, ensure_ascii=False, default=str)
    except Exception as e:
        print(f"Aviso: não foi possível salvar config_sessao.json ({e})")

    return caminho_subpasta, caminho_csv, ts


def preparar_miniatura_colagem(frame_bgr, idx_ponto, total_pontos, alvo_xy, erro_medio_ponto, eh_calibracao=False, pose_str=""):
    thumb_w = 480
    thumb_h = int(round(thumb_w * frame_bgr.shape[0] / frame_bgr.shape[1]))   # mantém a proporção da câmera
    img = cv2.resize(frame_bgr, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)

    cv2.rectangle(img, (0, thumb_h - 42), (thumb_w, thumb_h), (18, 18, 22), -1)
    
    if eh_calibracao:
        cv2.line(img, (0, thumb_h - 42), (thumb_w, thumb_h - 42), (255, 100, 255), 2)
        texto_rodape = f"CALIB P{idx_ponto + 1}/{total_pontos} | Alvo:({alvo_xy[0]},{alvo_xy[1]}) | {pose_str}"
        cv2.putText(img, texto_rodape, (10, thumb_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 100, 255), 1, cv2.LINE_AA)
    else:
        cv2.line(img, (0, thumb_h - 42), (thumb_w, thumb_h - 42), (0, 215, 255), 2)
        cor_erro = (0, 255, 128) if erro_medio_ponto < 80 else ((0, 220, 255) if erro_medio_ponto < 150 else (80, 100, 255))
        texto_rodape = f"P{idx_ponto + 1}/{total_pontos} | Alvo:({alvo_xy[0]},{alvo_xy[1]}) | Erro Med: {erro_medio_ponto:.1f}px"
        cv2.putText(img, texto_rodape, (10, thumb_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.54, cor_erro, 2, cv2.LINE_AA)

    cv2.rectangle(img, (0, 0), (thumb_w - 1, thumb_h - 1), (80, 80, 90), 2)
    return img


def salvar_colagem(lista_imagens, caminho_destino, modo_atual, ts_sessao, eh_calibracao=False, lista_erros_medios=None,
                   lista_erros_graus=None):
    if not lista_imagens:
        return

    n = len(lista_imagens)
    
    cols = 3 if not eh_calibracao else 4 
    rows = math.ceil(n / cols)
    thumb_h, thumb_w = lista_imagens[0].shape[:2]

    header_h = 65
    canvas_w = cols * thumb_w
    canvas_h = header_h + rows * thumb_h

    colagem = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

    if eh_calibracao:
        titulo = f"CALIBRACAO TCC ({n} PONTOS) | Modo: {modo_atual} | {ts_sessao}"
        cor_linha = (255, 100, 255)
    else:
        erro_global = float(np.mean(lista_erros_medios)) if lista_erros_medios else 0.0
        tag_cal = "17 Pontos" if usar_calibracao_9p else "1 Ponto Central"
        graus_validos = [g for g in (lista_erros_graus or []) if np.isfinite(g)]
        txt_graus = f" ({np.mean(graus_validos):.2f} graus)" if graus_validos else ""
        titulo = f"VALIDACAO TCC ({n} PONTOS) | Modo: {modo_atual} ({tag_cal}) | Erro Medio Global: {erro_global:.1f} px{txt_graus} | {ts_sessao}"
        cor_linha = (56, 189, 248)

    cv2.putText(colagem, titulo, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(colagem, (0, header_h - 2), (canvas_w, header_h - 2), cor_linha, 2)

    for idx, img in enumerate(lista_imagens):
        r = idx // cols
        c = idx % cols
        y0 = header_h + r * thumb_h
        x0 = c * thumb_w
        colagem[y0:y0 + thumb_h, x0:x0 + thumb_w] = img

    cv2.imwrite(caminho_destino, colagem)


def px_para_graus(erro_px, distancia_mm):
    """Erro na tela (px) -> ângulo visual (graus) = atan(erro_mm / distância olho-tela).
    Aproximação padrão na literatura de eye tracking (exata no centro da tela)."""
    try:
        d = float(distancia_mm)
        if not np.isfinite(d) or d <= 0:
            return float("nan")
        return math.degrees(math.atan((float(erro_px) / PX_POR_MM_TELA) / d))
    except (TypeError, ValueError):
        return float("nan")


def resumir_validacao(caminho_csv):
    """Resumo por rodada e por estimador: ACURÁCIA (erro médio até o alvo) e PRECISÃO
    (dispersão RMS das amostras em torno da própria média, por ponto), em px e em graus.
    Imprime e salva em resumo_validacao_*.txt na pasta do teste."""
    with open(caminho_csv, newline='', encoding='utf-8') as f:
        linhas = list(csv.DictReader(f))
    if not linhas:
        return []

    def _f(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    saida = [
        f"Tela: {INFO_TELA.resumo()}",
        f"Câmera: {INFO_CAMERA.resumo() if INFO_CAMERA else 'n/d'}",
        f"Intrínsecos: {INTRINSECOS.resumo(INFO_CAMERA.largura) if INFO_CAMERA else 'n/d'}",
        f"Escala mm/unidade: {escala_mm_em_uso:.4f} ({'íris' if escala_confiavel else 'padrão'})",
        "",
    ]
    estimadores = (("Final (usado)", "Estimado_X", "Estimado_Y"),
                   ("Polinomio antigo", "Poly_X", "Poly_Y"),
                   ("Prior fisico", "Novo_X", "Novo_Y"))

    for rodada in dict.fromkeys(l["Rodada"] for l in linhas):
        da_rodada = [l for l in linhas if l["Rodada"] == rodada]
        n_pisc = sum(1 for l in da_rodada if l.get("Piscando") == "1")
        dists = [_f(l.get("Distancia_mm")) for l in da_rodada]
        dists = [d for d in dists if np.isfinite(d)]
        saida.append(f"[{rodada}] {len(da_rodada)} amostras | distância média "
                     f"{(np.mean(dists) if dists else float('nan')):.0f} mm | amostras durante piscada: {n_pisc}")

        for nome, cx, cy in estimadores:
            validas = [l for l in da_rodada if l.get(cx, "") != "" and l.get(cy, "") != ""]
            if not validas:
                continue
            erros_px, erros_g = [], []
            for l in validas:
                e = math.hypot(_f(l[cx]) - _f(l["Alvo_X"]), _f(l[cy]) - _f(l["Alvo_Y"]))
                erros_px.append(e)
                erros_g.append(px_para_graus(e, l.get("Distancia_mm")))

            prec_px, prec_g = [], []
            for pid in dict.fromkeys(l["Ponto_ID"] for l in validas):
                pts = np.array([[_f(l[cx]), _f(l[cy])] for l in validas if l["Ponto_ID"] == pid])
                if len(pts) < 2:
                    continue
                rms = float(np.sqrt(np.mean(np.sum((pts - pts.mean(axis=0)) ** 2, axis=1))))
                prec_px.append(rms)
                d_pt = [_f(l.get("Distancia_mm")) for l in validas if l["Ponto_ID"] == pid]
                prec_g.append(px_para_graus(rms, np.nanmean(d_pt) if d_pt else float("nan")))

            g_ok = [g for g in erros_g if np.isfinite(g)]
            pg_ok = [g for g in prec_g if np.isfinite(g)]
            saida.append(
                f"   {nome:17s} acurácia: {np.mean(erros_px):6.1f} px"
                + (f" = {np.mean(g_ok):.2f}°" if g_ok else "")
                + (f" | precisão RMS: {np.mean(prec_px):5.1f} px" if prec_px else "")
                + (f" = {np.mean(pg_ok):.2f}°" if pg_ok else "")
                + f"  ({len(validas)} amostras)"
            )

    print("\n".join(saida))
    try:
        pasta = os.path.dirname(caminho_csv)
        sufixo = os.path.basename(caminho_csv).replace("catalogo_pontos_", "").replace(".csv", "")
        with open(os.path.join(pasta, f"resumo_validacao_{sufixo}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(saida) + "\n")
    except Exception as e:
        print(f"Aviso: não foi possível salvar o resumo ({e})")
    return saida


class CalibradorPolinomial9Pontos:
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
            1.0,          
            u,            
            v,            
            hx - ex,      
            hy - ey,      
            u * v,        
            u ** 2,       
            v ** 2        
        ], dtype=np.float64)

    def ajustar(self, lista_angulos, alvos_xy):
        Phi = np.array([self._montar_features(*ang) for ang in lista_angulos], dtype=np.float64)
        Y = np.array(alvos_xy, dtype=np.float64)

        W0_x = np.array([CENTER_X, CENTER_X, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        W0_y = np.array([CENTER_Y, 0.0, -CENTER_Y, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        lam = max(1e-5, self.ridge_lambda)
        R = np.diag([
            0.0,         
            lam * 0.5,   
            lam * 0.5,   
            lam * 2.5,   
            lam * 2.5,   
            lam * 1.5,   
            lam * 1.5,   
            lam * 1.5    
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


filter_head_x = OneEuroFilter(te=FILTER_FREQ, mincutoff=FILTER_MIN_CUTOFF, beta=FILTER_BETA)
filter_head_y = OneEuroFilter(te=FILTER_FREQ, mincutoff=FILTER_MIN_CUTOFF, beta=FILTER_BETA)

filter_iris_x = OneEuroFilter(te=FILTER_FREQ, mincutoff=IRIS_MIN_CUTOFF, beta=IRIS_BETA)
filter_iris_y = OneEuroFilter(te=FILTER_FREQ, mincutoff=IRIS_MIN_CUTOFF, beta=IRIS_BETA)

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


class PainelConfiguracoesDebug:
    LARGURA_PAINEL = LARGURA_COLUNA_LATERAL

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Sliders e Telemetria em Tempo Real (TCC)")
        y_ini = TOPO_JANELA_CAM + ALTURA_JANELA_CAM + 38
        altura_disp = max(360, MONITOR_HEIGHT - y_ini - 48)
        self.root.geometry(f"{self.LARGURA_PAINEL}x{altura_disp}+20+{y_ini}")
        self.root.configure(bg="#18181B")
        self.root.attributes("-topmost", True)
        self.visivel = True
        self.fila_teclas = []
        self._atualizando_mix = False

        self.root.protocol("WM_DELETE_WINDOW", self.alternar_visibilidade)

        self.root.bind_all("<KeyPress>", self._ao_pressionar_tecla_tk)
        self.root.bind_all("<Button-1>", self._verificar_foco_clique, add="+")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#18181B")
        style.configure("TLabel", background="#18181B", foreground="#E4E4E7", font=("Segoe UI", 8))
        style.configure("Header.TLabel", background="#18181B", foreground="#38BDF8", font=("Segoe UI", 8, "bold"))
        style.configure("Telemetria.TLabel", background="#27272A", foreground="#4ADE80", font=("Consolas", 8, "bold"))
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
            "DWELL_TEMPO_S": DWELL_TEMPO_S,
            "DWELL_RAIO_PX": DWELL_RAIO_PX
        }

        frame_tele = tk.Frame(self.root, bg="#27272A", bd=1, relief="solid", padx=8, pady=4)
        frame_tele.pack(fill="x", padx=10, pady=(4, 2))

        self.lbl_tele_head = ttk.Label(frame_tele, text="Cabeça (Y/P):   0.0° /  0.0°", style="Telemetria.TLabel")
        self.lbl_tele_head.pack(anchor="w")
        self.lbl_tele_eye = ttk.Label(frame_tele, text="Olhos  (Y/P):   0.0° /  0.0°", style="Telemetria.TLabel")
        self.lbl_tele_eye.pack(anchor="w")
        self.lbl_tele_total = ttk.Label(frame_tele, text="Final  (Y/P):   0.0° /  0.0°", style="Telemetria.TLabel")
        self.lbl_tele_total.pack(anchor="w")

        frame_top_ctrl = ttk.Frame(self.root)
        frame_top_ctrl.pack(fill="x", padx=10, pady=1)

        ttk.Label(frame_top_ctrl, text="Modo (G/F10):", style="Header.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.var_modo = tk.StringVar(value=MODO_RASTREAMENTO)
        for i, m in enumerate(MODOS_DISPONIVEIS):
            rb = tk.Radiobutton(
                frame_top_ctrl, text=m, variable=self.var_modo, value=m,
                bg="#18181B", fg="#F4F4F5", selectcolor="#0284C7",
                activebackground="#18181B", activeforeground="#38BDF8",
                font=("Segoe UI", 8, "bold"), indicatoron=0, width=9, pady=1,
                takefocus=0, command=self._ao_mudar_modo_gui
            )
            rb.grid(row=0, column=i+1, padx=2)

        frame_checks = ttk.Frame(self.root)
        frame_checks.pack(fill="x", padx=10, pady=1)

        self.var_inv_x = tk.BooleanVar(value=INVERTER_IRIS_X)
        self.var_inv_y = tk.BooleanVar(value=INVERTER_IRIS_Y)
        self.var_mouse = tk.BooleanVar(value=mouse_control_enabled)
        self.var_travar_mix = tk.BooleanVar(value=TRAVAR_MIX_100)
        self.var_calib_9p = tk.BooleanVar(value=usar_calibracao_9p)

        tk.Checkbutton(
            frame_checks, text="Inv.X", variable=self.var_inv_x, takefocus=0, font=("Segoe UI", 8),
            bg="#18181B", fg="#E4E4E7", selectcolor="#27272A", activebackground="#18181B"
        ).pack(side="left", padx=(0, 2))

        tk.Checkbutton(
            frame_checks, text="Inv.Y", variable=self.var_inv_y, takefocus=0, font=("Segoe UI", 8),
            bg="#18181B", fg="#E4E4E7", selectcolor="#27272A", activebackground="#18181B"
        ).pack(side="left", padx=(0, 2))

        tk.Checkbutton(
            frame_checks, text="100%", variable=self.var_travar_mix, takefocus=0, font=("Segoe UI", 8),
            bg="#18181B", fg="#FBBF24", selectcolor="#27272A", activebackground="#18181B",
            command=self._ao_ativar_trava_mix
        ).pack(side="left", padx=(0, 2))

        tk.Checkbutton(
            frame_checks, text="Calib 17P", variable=self.var_calib_9p, takefocus=0, font=("Segoe UI", 8),
            bg="#18181B", fg="#38BDF8", selectcolor="#27272A", activebackground="#18181B",
            command=self._ao_alternar_calib_9p_gui
        ).pack(side="left", padx=(0, 2))

        tk.Checkbutton(
            frame_checks, text="Mouse(M/F8)", variable=self.var_mouse, takefocus=0, font=("Segoe UI", 8),
            bg="#18181B", fg="#4ADE80", selectcolor="#27272A", activebackground="#18181B",
            command=self._ao_alternar_mouse_gui
        ).pack(side="left", padx=(0, 2))

        self.var_dwell = tk.BooleanVar(value=dwell_click_enabled)
        tk.Checkbutton(
            frame_checks, text="Dwell(K/F9)", variable=self.var_dwell, takefocus=0, font=("Segoe UI", 8),
            bg="#18181B", fg="#F59E0B", selectcolor="#27272A", activebackground="#18181B",
            command=self._ao_alternar_dwell_gui
        ).pack(side="left")

        frame_botoes = tk.Frame(self.root, bg="#18181B")
        frame_botoes.pack(side="bottom", fill="x", padx=10, pady=(3, 6))

        btn_calibrar = tk.Button(
            frame_botoes, text="Centro (C)", bg="#0284C7", fg="white",
            activebackground="#0369A1", activeforeground="white", takefocus=0,
            font=("Segoe UI", 8, "bold"), relief="flat", padx=3, pady=3,
            command=lambda: self.enfileirar_tecla(KEY_CALIBRAR)
        )
        btn_calibrar.pack(side="left", expand=True, fill="x", padx=(0, 2))

        btn_pre_9p = tk.Button(
            frame_botoes, text="Calib 17P (P)", bg="#7C3AED", fg="white",
            activebackground="#6D28D9", activeforeground="white", takefocus=0,
            font=("Segoe UI", 8, "bold"), relief="flat", padx=3, pady=3,
            command=lambda: self.enfileirar_tecla(KEY_PRE_CALIB_9P)
        )
        btn_pre_9p.pack(side="left", expand=True, fill="x", padx=2)

        btn_enter = tk.Button(
            frame_botoes, text="Capturar (ENTER)", bg="#16A34A", fg="white",
            activebackground="#15803D", activeforeground="white", takefocus=0,
            font=("Segoe UI", 8, "bold"), relief="flat", padx=3, pady=3,
            command=lambda: self.enfileirar_tecla(13)
        )
        btn_enter.pack(side="left", expand=True, fill="x", padx=2)

        btn_reiniciar = tk.Button(
            frame_botoes, text="Reiniciar (R)", bg="#DC2626", fg="white",
            activebackground="#B91C1C", activeforeground="white", takefocus=0,
            font=("Segoe UI", 8, "bold"), relief="flat", padx=3, pady=3,
            command=lambda: self.enfileirar_tecla(KEY_REINICIAR)
        )
        btn_reiniciar.pack(side="left", expand=True, fill="x", padx=2)

        btn_reset = tk.Button(
            frame_botoes, text="Padrões", bg="#3F3F46", fg="white",
            activebackground="#52525B", activeforeground="white", takefocus=0,
            font=("Segoe UI", 8), relief="flat", padx=3, pady=3,
            command=self.restaurar_padroes
        )
        btn_reset.pack(side="left", expand=True, fill="x", padx=(2, 0))

        container_scroll = tk.Frame(self.root, bg="#18181B")
        container_scroll.pack(side="top", fill="both", expand=True, padx=(10, 2), pady=1)

        self.canvas_sliders = tk.Canvas(container_scroll, bg="#18181B", highlightthickness=0)
        scrollbar = ttk.Scrollbar(container_scroll, orient="vertical", command=self.canvas_sliders.yview)
        self.frame_sliders = ttk.Frame(self.canvas_sliders)

        self.frame_sliders.bind(
            "<Configure>",
            lambda e: self.canvas_sliders.configure(scrollregion=self.canvas_sliders.bbox("all"))
        )
        self._canvas_win_id = self.canvas_sliders.create_window((0, 0), window=self.frame_sliders, anchor="nw")
        self.canvas_sliders.bind(
            "<Configure>",
            lambda e: self.canvas_sliders.itemconfigure(self._canvas_win_id, width=e.width)
        )
        self.canvas_sliders.configure(yscrollcommand=scrollbar.set)

        self.canvas_sliders.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.root.bind_all("<MouseWheel>", self._ao_rolar_mouse)

        frame_sliders = self.frame_sliders

        self._adicionar_secao(frame_sliders, "EQUILÍBRIO DO MODO HÍBRIDO (CABEÇA + OLHOS)")
        self._criar_slider_jogo(
            frame_sliders, "PESO_HIBRIDO_CABECA", "Influência Cabeça (0 a 2)",
            0.00, 2.00, 0.05, "{:.2f}", callback_extra=self._ao_ajustar_peso_cabeca
        )
        self._criar_slider_jogo(
            frame_sliders, "PESO_HIBRIDO_OLHOS", "Influência Olhos (0 a 2)",
            0.00, 2.00, 0.05, "{:.2f}", callback_extra=self._ao_ajustar_peso_olhos
        )

        self._adicionar_secao(frame_sliders, "ALCANCE GLOBAL DA TELA (MENOR = MAIS RÁPIDO)")
        self._criar_slider_jogo(frame_sliders, "SENSIBILIDADE_YAW", "Ângulo Máx Horiz. (Yaw)", 5.0, 40.0, 0.5, "{:.1f}")
        self._criar_slider_jogo(frame_sliders, "SENSIBILIDADE_PITCH", "Ângulo Máx Vert. (Pitch)", 5.0, 35.0, 0.5, "{:.1f}")

        self._adicionar_secao(frame_sliders, "CALIBRAÇÃO INTERNA DOS OLHOS E BORDAS")
        self._criar_slider_jogo(frame_sliders, "GANHO_IRIS_YAW", "Escala Olhos Horizontal", 0.0, 120.0, 1.0, "{:.1f}")
        self._criar_slider_jogo(frame_sliders, "GANHO_IRIS_PITCH", "Escala Olhos Vertical", 0.0, 120.0, 1.0, "{:.1f}")
        self._criar_slider_jogo(frame_sliders, "PESO_PALPEBRA_Y", "Auxílio Vert. Pálpebra", 0.0, 0.85, 0.05, "{:.2f}")
        self._criar_slider_jogo(frame_sliders, "EXPOENTE_CURVA_OLHO", "Ganho Bordas (>=1)", 0.80, 2.20, 0.05, "{:.2f}")
        self._criar_slider_jogo(frame_sliders, "GANHO_EXTRA_BAIXO", "Multipl. Olhar p/ Baixo", 0.70, 2.60, 0.05, "{:.2f}")
        self._criar_slider_jogo(frame_sliders, "GANHO_EXTRA_CIMA", "Multipl. Olhar p/ Cima", 0.70, 2.00, 0.05, "{:.2f}")
        self._criar_slider_jogo(frame_sliders, "COMPENSACAO_PARALAXE", "Compensação Paralaxe", 0.000, 0.015, 0.001, "{:.3f}")
        self._criar_slider_jogo(frame_sliders, "IRIS_MIN_CUTOFF", "Estabilidade Olhos (Cutoff)", 0.005, 0.800, 0.005, "{:.3f}")
        self._criar_slider_jogo(frame_sliders, "IRIS_BETA", "Resp. Sacada Olhos (Beta)", 0.005, 0.500, 0.005, "{:.3f}")

        self._adicionar_secao(frame_sliders, "ESTABILIDADE DA CABEÇA (SOLVEPNP)")
        self._criar_slider_jogo(frame_sliders, "ZONA_MORTA_MOUSE", "Zona Morta Cursor (px)", 0.0, 20.0, 0.5, "{:.1f}")
        self._criar_slider_jogo(frame_sliders, "FILTER_MIN_CUTOFF", "Filtro Cabeça MinCutoff", 0.0005, 0.2500, 0.0005, "{:.4f}")
        self._criar_slider_jogo(frame_sliders, "FILTER_BETA", "Filtro Cabeça Beta", 0.001, 0.300, 0.001, "{:.3f}")

        self._adicionar_secao(frame_sliders, "CLIQUE POR PERMANÊNCIA (DWELL)")
        self._criar_slider_jogo(frame_sliders, "DWELL_TEMPO_S", "Tempo p/ Clicar (s)", 0.4, 3.0, 0.1, "{:.1f}")
        self._criar_slider_jogo(frame_sliders, "DWELL_RAIO_PX", "Raio de Tolerância (px)", 15, 120, 5, "{:.0f}", is_int=True)

    def _ao_rolar_mouse(self, event):
        try:
            self.canvas_sliders.yview_scroll(int(-1 * (event.delta / 120)), "units")
        except Exception:
            pass

    def enfileirar_tecla(self, codigo):
        if codigo not in self.fila_teclas:
            self.fila_teclas.append(codigo)
        self.root.focus_set()

    def esta_digitando_entry(self):
        try:
            foco = self.root.focus_get()
            return isinstance(foco, tk.Entry)
        except Exception:
            return False

    def mover_para_lado(self, lado, x_pos, y_abaixo_cam):
        try:
            largura = self.LARGURA_PAINEL
            altura_disponivel = max(320, MONITOR_HEIGHT - y_abaixo_cam - 48)
            self.root.geometry(f"{largura}x{altura_disponivel}+{x_pos}+{y_abaixo_cam}")
        except Exception:
            pass

    def processar_eventos_gui(self):
        try:
            self.root.update_idletasks()
            self.root.update()
        except Exception:
            pass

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
        if isinstance(event.widget, (tk.Frame, ttk.Frame, tk.Label, ttk.Label)):
            self.root.focus_set()

    def _ao_pressionar_tecla_tk(self, event):
        if isinstance(event.widget, tk.Entry):
            if event.keysym == "Escape":
                self.root.focus_set()
            return

        if event.keysym in ("Return", "KP_Enter"):
            self.enfileirar_tecla(13)
        elif event.char and len(event.char) == 1:
            codigo = ord(event.char.lower())
            if codigo in TECLAS_ATALHO:
                self.enfileirar_tecla(codigo)

    def obter_tecla_pendente(self):
        if self.fila_teclas:
            return self.fila_teclas.pop(0)
        return -1

    def _adicionar_secao(self, parent, titulo):
        lbl = ttk.Label(parent, text=titulo, style="Header.TLabel")
        lbl.pack(anchor="w", pady=(3, 0))

    def _criar_slider_jogo(self, parent, chave, rotulo, val_min, val_max, passo, fmt, is_int=False, callback_extra=None):
        row = tk.Frame(parent, bg="#18181B")
        row.pack(fill="x", pady=0)

        lbl = tk.Label(row, text=rotulo, bg="#18181B", fg="#E4E4E7", font=("Segoe UI", 8), width=25, anchor="w")
        lbl.pack(side="left")

        val_inicial = self.defaults[chave]
        var_scale = tk.DoubleVar(value=val_inicial)
        var_entry = tk.StringVar(value=fmt.format(val_inicial))

        entry = tk.Entry(
            row, textvariable=var_entry, width=7, bg="#27272A", fg="#38BDF8",
            insertbackground="white", justify="right", font=("Consolas", 8, "bold"),
            relief="flat", highlightthickness=1, highlightbackground="#3F3F46", highlightcolor="#38BDF8"
        )
        entry.pack(side="right", padx=(4, 2))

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

        scale = ttk.Scale(row, from_=val_min, to=val_max, orient="horizontal", variable=var_scale, command=ao_mover_slider, takefocus=0)
        scale.pack(side="left", fill="x", expand=True, padx=2)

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
        definir_modo(self.var_modo.get())   # o checkbox/rádio é ressincronizado a cada quadro
        self.root.focus_set()

    def _ao_alternar_mouse_gui(self):
        alternar_controle_mouse()
        self.root.focus_set()

    def _ao_alternar_dwell_gui(self):
        alternar_dwell()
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
            self.root.attributes("-topmost", True)
            self.visivel = True

    def sincronizar_e_atualizar(self, head_y, head_p, eye_y, eye_p, head_ef_y, head_ef_p, eye_ef_y, eye_ef_p, total_y, total_p):
        global PESO_HIBRIDO_CABECA, PESO_HIBRIDO_OLHOS, TRAVAR_MIX_100
        global SENSIBILIDADE_YAW, SENSIBILIDADE_PITCH
        global GANHO_IRIS_YAW, GANHO_IRIS_PITCH, PESO_PALPEBRA_Y
        global EXPOENTE_CURVA_OLHO, GANHO_EXTRA_BAIXO, GANHO_EXTRA_CIMA, COMPENSACAO_PARALAXE
        global IRIS_MIN_CUTOFF, IRIS_BETA
        global INVERTER_IRIS_X, INVERTER_IRIS_Y, ZONA_MORTA_MOUSE
        global FILTER_MIN_CUTOFF, FILTER_BETA
        global MODO_RASTREAMENTO, mouse_control_enabled, usar_calibracao_9p
        global DWELL_TEMPO_S, DWELL_RAIO_PX

        if self.var_modo.get() != MODO_RASTREAMENTO:
            self.var_modo.set(MODO_RASTREAMENTO)
        if self.var_mouse.get() != mouse_control_enabled:
            self.var_mouse.set(mouse_control_enabled)
        if self.var_dwell.get() != dwell_click_enabled:
            self.var_dwell.set(dwell_click_enabled)

        DWELL_TEMPO_S = float(self.sliders["DWELL_TEMPO_S"][0].get())
        DWELL_RAIO_PX = float(self.sliders["DWELL_RAIO_PX"][0].get())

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

        INVERTER_IRIS_X = bool(self.var_inv_x.get())
        INVERTER_IRIS_Y = bool(self.var_inv_y.get())

        if self.visivel:
            tag_cal = ("Calibrado" if usar_calibracao_9p and MODO_RASTREAMENTO != "CABECA"
                       else "1P-Analítico")
            self.lbl_tele_head.configure(
                text=f"Cabeça ({PESO_HIBRIDO_CABECA*100:3.0f}%): {head_ef_y:+5.1f}° / {head_ef_p:+5.1f}°  (Puro: {head_y:+5.1f}°/{head_p:+5.1f}°)"
            )
            self.lbl_tele_eye.configure(
                text=f"Olhos  ({PESO_HIBRIDO_OLHOS*100:3.0f}%): {eye_ef_y:+5.1f}° / {eye_ef_p:+5.1f}°  (Puro: {eye_y:+5.1f}°/{eye_p:+5.1f}°)"
            )
            self.lbl_tele_total.configure(
                text=f"Final  ({MODO_RASTREAMENTO[:3]}|{tag_cal}): {total_y:+5.1f}° / {total_p:+5.1f}°"
            )

        self.processar_eventos_gui()


# ─── CONFIGURAÇÕES DO MEDIAPIPE ──────────────────────────────────────────
options = FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionTaskRunningMode.VIDEO,
    num_faces=1
)

_pnp_anterior = None


def resetar_pnp():
    global _pnp_anterior
    _pnp_anterior = None


def matrizes_camera(w, h):
    """K e distorção: da calibração (calibrar_camera.py) quando existir para esta resolução;
    senão, o chute original f = largura e sem distorção."""
    if INTRINSECOS is not None and INFO_CAMERA is not None and (INFO_CAMERA.largura, INFO_CAMERA.altura) == (w, h):
        return INTRINSECOS.K, INTRINSECOS.dist
    K = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    return K, np.zeros((4, 1), dtype=np.float64)


def calcular_angulos_solvepnp(face_landmarks, w, h):
    face_2d = np.array([
        [face_landmarks[1].x * w, face_landmarks[1].y * h],      
        [face_landmarks[152].x * w, face_landmarks[152].y * h],  
        [face_landmarks[33].x * w, face_landmarks[33].y * h],    
        [face_landmarks[263].x * w, face_landmarks[263].y * h],  
        [face_landmarks[61].x * w, face_landmarks[61].y * h],    
        [face_landmarks[291].x * w, face_landmarks[291].y * h]   
    ], dtype=np.float64)

    face_3d = np.array([
        [0.0, 0.0, 0.0],             
        [0.0, 330.0, -65.0],         
        [-225.0, -170.0, -135.0],    
        [225.0, -170.0, -135.0],     
        [-150.0, 150.0, -125.0],     
        [150.0, 150.0, -125.0]       
    ], dtype=np.float64)

    global _pnp_anterior
    cam_matrix, dist_matrix = matrizes_camera(w, h)

    # Parte da pose do quadro anterior: menos "pulos" entre soluções ambíguas do PnP.
    # Se a solução trocar de ramo (sinal de tz), descarta e resolve do zero.
    rvec = tvec = None
    if _pnp_anterior is not None:
        ok, rvec, tvec = cv2.solvePnP(
            face_3d, face_2d, cam_matrix, dist_matrix,
            _pnp_anterior[0].copy(), _pnp_anterior[1].copy(),
            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok or np.sign(tvec[2, 0]) != np.sign(_pnp_anterior[1][2, 0]):
            rvec = tvec = None
    if rvec is None:
        ok, rvec, tvec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)
    _pnp_anterior = (rvec.copy(), tvec.copy())

    rmat, _ = cv2.Rodrigues(rvec)
    angulos, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    pitch = angulos[0]
    yaw   = angulos[1]
    roll  = angulos[2]

    return pitch, yaw, roll, rvec, tvec, cam_matrix, dist_matrix


def calcular_deslocamento_iris(face_landmarks, w, h):
    FATOR_ANATOMICO_X = 10.0
    FATOR_ANATOMICO_Y = 18.0

    olhos_config = [
        {
            "canto_a": [33, 130, 226, 247, 30],
            "canto_b": [133, 243, 190, 112, 56],
            "iris":    [468, 469, 470, 471, 472],
            "palp_sup": [158, 159, 160],
            "palp_inf": [144, 145, 153]
        },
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

        vetor_iris = p_iris - centro_ancora
        dx = (np.dot(vetor_iris, u_x) / largura_olho) * FATOR_ANATOMICO_X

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


# Landmarks do MediaPipe para EAR (p1..p6) e para o diâmetro horizontal da íris
_EAR_OLHOS = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))
_IRIS_DIAMETRO_H = ((469, 471), (474, 476))


def medir_olhos(face_landmarks, w, h):
    """Devolve (EAR médio, diâmetro horizontal médio da íris em px).
    EAR = (|p2-p6| + |p3-p5|) / (2|p1-p4|): ~0,25-0,35 aberto, cai bem perto de 0 numa piscada."""
    def pt(i):
        return np.array([face_landmarks[i].x * w, face_landmarks[i].y * h])

    ears = []
    for p1, p2, p3, p4, p5, p6 in _EAR_OLHOS:
        larg = np.linalg.norm(pt(p1) - pt(p4))
        if larg > 1e-6:
            ears.append((np.linalg.norm(pt(p2) - pt(p6)) + np.linalg.norm(pt(p3) - pt(p5))) / (2.0 * larg))
    diams = [np.linalg.norm(pt(a) - pt(b)) for a, b in _IRIS_DIAMETRO_H]
    return (float(np.mean(ears)) if ears else 0.0), float(np.mean(diams))


class DetectorPiscada:
    """Piscada por EAR relativo à linha de base da própria pessoa (aprendida sozinha).

    - Linha de base: percentil 75 do EAR nos últimos segundos com olho aberto.
    - Histerese: fecha abaixo de FATOR_FECHAR, reabre acima de FATOR_ABRIR.
    - Após reabrir, continua "piscando" por PISCADA_ESPERA_S (íris ainda instável).
    - Se ficar "fechado" mais que PISCADA_MAX_S, não é piscada (ex.: olhar para baixo
      estreita o olho): libera, para não congelar a íris na linha de baixo da calibração.
    """

    def __init__(self):
        self.historico = deque(maxlen=150)
        self.resetar()

    def resetar(self):
        self.fechado = False
        self.t_fechou = 0.0
        self.t_reabriu = -1e9
        self.ignorar_ate_abrir = False

    def linha_base(self):
        if len(self.historico) < 15:
            return None
        return float(np.percentile(self.historico, 75))

    def atualizar(self, ear, agora):
        """Devolve True enquanto a íris NÃO deve ser usada."""
        base = self.linha_base()
        if base is None:
            self.historico.append(ear)
            return False

        lim_fechar = PISCADA_FATOR_FECHAR * base
        lim_abrir = PISCADA_FATOR_ABRIR * base

        if self.ignorar_ate_abrir:
            # Olho semicerrado prolongado: trata como aberto até reabrir de verdade
            if ear > lim_abrir:
                self.ignorar_ate_abrir = False
            return False

        if not self.fechado and ear < lim_fechar:
            self.fechado = True
            self.t_fechou = agora
        elif self.fechado and ear > lim_abrir:
            self.fechado = False
            self.t_reabriu = agora
        elif self.fechado and agora - self.t_fechou > PISCADA_MAX_S:
            self.fechado = False
            self.ignorar_ate_abrir = True
            return False

        if not self.fechado and ear > lim_fechar:
            self.historico.append(ear)

        return self.fechado or (agora - self.t_reabriu) < PISCADA_ESPERA_S


detector_piscada = DetectorPiscada()


def corrigir_nao_linearidade_olhar(dx_centrado, dy_centrado, head_yaw_cal, head_pitch_cal):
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

    if ny_curvo < 0:
        ny_curvo *= GANHO_EXTRA_BAIXO
    else:
        ny_curvo *= GANHO_EXTRA_CIMA

    dx_corrigido = nx_curvo * REF_BORDA
    dy_corrigido = ny_curvo * REF_BORDA

    return dx_corrigido, dy_corrigido


def calcular_angulos_efetivos_instantaneos(yaw_raw, pitch_raw, ix_raw, iy_raw):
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
    else:
        h_ef_y, h_ef_p = hy_b, hp_b
        e_ef_y, e_ef_p = 0.0, 0.0
        y_fin, p_fin = h_ef_y, h_ef_p

    return h_ef_y, h_ef_p, e_ef_y, e_ef_p, y_fin, p_fin


def atualizar_pesos_polinomio_9p():
    if len(dados_brutos_9p) == len(PONTOS_3X3):
        lista_angulos_9p = [
            calcular_angulos_efetivos_instantaneos(y_r, p_r, ix_r, iy_r)
            for y_r, p_r, ix_r, iy_r in dados_brutos_9p
        ]
        calibrador_9p.ajustar(lista_angulos_9p, PONTOS_3X3)


def desenhar_guia_visual_pose(tela, pose_tuple, alvo_x, alvo_y, em_contagem):
    dx_cab, dy_cab, zoom, rotulo_curto, desc_longa = pose_tuple
    eh_natural = (dx_cab == 0 and dy_cab == 0 and zoom == 0)

    if not em_contagem and not eh_natural:
        if dx_cab < 0:
            cor_x = (0, 100, 230) 
            p_ini = (alvo_x - 42, alvo_y)
            p_fim = (max(25, alvo_x - 145), alvo_y)
            cv2.arrowedLine(tela, p_ini, p_fim, cor_x, 12, cv2.LINE_AA, tipLength=0.42)
        elif dx_cab > 0:
            cor_x = (200, 100, 0) 
            p_ini = (alvo_x + 42, alvo_y)
            p_fim = (min(MONITOR_WIDTH - 25, alvo_x + 145), alvo_y)
            cv2.arrowedLine(tela, p_ini, p_fim, cor_x, 12, cv2.LINE_AA, tipLength=0.42)

        if dy_cab < 0:
            cor_y = (0, 140, 220) 
            p_ini = (alvo_x, alvo_y - 42)
            p_fim = (alvo_x, max(25, alvo_y - 145))
            cv2.arrowedLine(tela, p_ini, p_fim, cor_y, 12, cv2.LINE_AA, tipLength=0.42)
        elif dy_cab > 0:
            cor_y = (180, 0, 180) 
            p_ini = (alvo_x, alvo_y + 42)
            p_fim = (alvo_x, min(MONITOR_HEIGHT - 25, alvo_y + 145))
            cv2.arrowedLine(tela, p_ini, p_fim, cor_y, 12, cv2.LINE_AA, tipLength=0.42)

        if zoom > 0:
            cor_z = (0, 160, 0) 
            cv2.circle(tela, (alvo_x, alvo_y), 72, cor_z, 5, cv2.LINE_AA)
            cv2.circle(tela, (alvo_x, alvo_y), 95, cor_z, 2, cv2.LINE_AA)
            zx = alvo_x + (115 if alvo_x < CENTER_X else -115)
            zy = max(80, min(MONITOR_HEIGHT - 80, alvo_y - 75))
            cv2.line(tela, (zx - 32, zy), (zx + 32, zy), cor_z, 12, cv2.LINE_AA)
            cv2.line(tela, (zx, zy - 32), (zx, zy + 32), cor_z, 12, cv2.LINE_AA)
        elif zoom < 0:
            cor_z = (200, 100, 0) 
            cv2.circle(tela, (alvo_x, alvo_y), 52, cor_z, 4, cv2.LINE_AA)
            zx = alvo_x + (115 if alvo_x < CENTER_X else -115)
            zy = max(80, min(MONITOR_HEIGHT - 80, alvo_y - 75))
            cv2.line(tela, (zx - 35, zy), (zx + 35, zy), cor_z, 12, cv2.LINE_AA)

    card_w, card_h = 460, 250
    card_x = CENTER_X - card_w // 2
    if abs(alvo_y - CENTER_Y) < 220 and abs(alvo_x - CENTER_X) < 320:
        card_y = MONITOR_HEIGHT - card_h - 45 if alvo_y < CENTER_Y else 125
    else:
        card_y = CENTER_Y - card_h // 2

    cor_borda = (100, 255, 100) if eh_natural else (0, 215, 255)
    cv2.rectangle(tela, (card_x, card_y), (card_x + card_w, card_y + card_h), (24, 24, 28), -1)
    cv2.rectangle(tela, (card_x, card_y), (card_x + card_w, card_y + card_h), cor_borda, 4)

    av_cx = card_x + 125
    av_cy = card_y + 135

    cv2.circle(tela, (av_cx, av_cy), 48, (70, 70, 75), 2, cv2.LINE_AA)

    head_cx = av_cx + dx_cab * 38
    head_cy = av_cy + dy_cab * 28
    raio_cabeca = 48 + (16 if zoom > 0 else (-14 if zoom < 0 else 0))

    cv2.ellipse(tela, (av_cx + dx_cab * 22, av_cy + 78), (72, 34), 0, 180, 360, (110, 110, 120), -1, cv2.LINE_AA)

    cor_cabeca = (90, 220, 90) if eh_natural else (0, 200, 255)
    cv2.circle(tela, (head_cx, head_cy), raio_cabeca, (45, 45, 55), -1, cv2.LINE_AA)
    cv2.circle(tela, (head_cx, head_cy), raio_cabeca, cor_cabeca, 5, cv2.LINE_AA)

    dir_olho_x = int(np.clip((alvo_x - head_cx) / 300.0, -1.0, 1.0) * 10)
    dir_olho_y = int(np.clip((alvo_y - head_cy) / 300.0, -1.0, 1.0) * 8)
    for ox_off in (-18, 18):
        cv2.circle(tela, (head_cx + ox_off, head_cy - 8), 8, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(tela, (head_cx + ox_off + dir_olho_x, head_cy - 8 + dir_olho_y), 4, (255, 255, 0), -1, cv2.LINE_AA)

    if dx_cab != 0 or dy_cab != 0:
        nariz_fim = (head_cx + dx_cab * 75, head_cy + dy_cab * 65)
        cv2.arrowedLine(tela, (head_cx, head_cy), nariz_fim, (0, 140, 255), 8, cv2.LINE_AA, tipLength=0.4)
    else:
        cv2.circle(tela, (head_cx, head_cy + 6), 6, cor_cabeca, -1, cv2.LINE_AA)

    txt_x = card_x + 235
    cv2.putText(tela, rotulo_curto, (txt_x, card_y + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 3, cv2.LINE_AA)

    if eh_natural:
        cv2.putText(tela, "CABECA RETA", (txt_x, card_y + 115), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (100, 255, 100), 2, cv2.LINE_AA)
        cv2.putText(tela, "NORMAL", (txt_x, card_y + 155), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (100, 255, 100), 2, cv2.LINE_AA)
    else:
        if dx_cab < 0:
            cv2.putText(tela, "<<< ESQUERDA", (txt_x, card_y + 112), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 165, 255), 3, cv2.LINE_AA)
        elif dx_cab > 0:
            cv2.putText(tela, "DIREITA >>>", (txt_x, card_y + 112), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 220, 0), 3, cv2.LINE_AA)

        if dy_cab < 0:
            cv2.putText(tela, "^^^ CIMA", (txt_x, card_y + 152), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 3, cv2.LINE_AA)
        elif dy_cab > 0:
            cv2.putText(tela, "vvv BAIXO", (txt_x, card_y + 152), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 100, 255), 3, cv2.LINE_AA)

        if zoom > 0:
            cv2.putText(tela, "+ PERTO DA TELA", (txt_x, card_y + 195), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (80, 255, 80), 2, cv2.LINE_AA)
        elif zoom < 0:
            cv2.putText(tela, "- LONGE DA TELA", (txt_x, card_y + 195), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 170, 50), 2, cv2.LINE_AA)

    cv2.putText(tela, "OLHOS SEMPRE NA BOLINHA!", (card_x + 55, card_y + card_h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)


def renderizar_tela_avaliacao(estado, idx_ponto, tempo_decorrido, pos_estimada, rosto_detectado, em_contagem, qtd_amostras, ja_calibrado, modo_atual):
    tela = np.full((MONITOR_HEIGHT, MONITOR_WIDTH, 3), 255, dtype=np.uint8)
    est_x, est_y = pos_estimada

    if modo_atual == "HIBRIDO":
        info_mix = f"HIBRIDO ({PESO_HIBRIDO_CABECA*100:.0f}% Cabeca + {PESO_HIBRIDO_OLHOS*100:.0f}% Olhos)"
    else:
        info_mix = modo_atual

    if estado == ESTADO_CALIBRACAO_INICIAL:
        msg1 = "OLHE PARA A BOLINHA VERMELHA NO CENTRO E APERTE 'C' (OU 'P' P/ 17 PONTOS)"
        cv2.putText(tela, msg1, (CENTER_X - 610, CENTER_Y - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.90, (0, 0, 0), 2)

        tag_cal = "17 PONTOS (ATIVA)" if usar_calibracao_9p else ("1 PONTO (CENTRAL)" if ja_calibrado else "NENHUMA")
        msg_modo = f"Modo: {info_mix} | Calibracao: {tag_cal}"
        cv2.putText(tela, msg_modo, (CENTER_X - 470, CENTER_Y - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (150, 50, 0), 2)

        if usar_calibracao_9p:
            msg_status = f"CALIBRACAO PRONTA! Aperte 'ENTER' p/ Validar ({len(PONTOS_TESTE)} Pontos)"
            cor_status = (0, 150, 0)
            offset_x = 500
        elif ja_calibrado:
            msg_status = f"Centro OK! Aperte 'P' (Calibrar 17 Pts) ou 'ENTER' (Validar {len(PONTOS_TESTE)} Pts)"
            cor_status = (0, 150, 0)
            offset_x = 540
        else:
            msg_status = "Aguardando: Aperte 'C' (Centro) ou 'P' (17 Pontos)..."
            cor_status = (0, 100, 200)
            offset_x = 440

        cv2.putText(tela, msg_status, (CENTER_X - offset_x, CENTER_Y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.85, cor_status, 2)
        txt_atalhos = "Atalhos: 'G'/F10 Modo | 'M'/F8 Mouse | 'K'/F9 Dwell | 'D' Sliders | 'P' 17 Pts | 'R' Reiniciar | 'Q' ou Ctrl+Shift+Q Sair"
        (larg_atalhos, _), _ = cv2.getTextSize(txt_atalhos, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
        cv2.putText(tela, txt_atalhos, (CENTER_X - larg_atalhos // 2, CENTER_Y + 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.68, (80, 80, 80), 2)

        if not rosto_detectado:
            cv2.putText(tela, "AVISO: Nenhum rosto detectado pela camera!", (CENTER_X - 310, CENTER_Y + 165),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 200), 2)

        # Dados detectados automaticamente — conferir antes de calibrar (ex.: em outro PC/projetor)
        for i, linha in enumerate(linhas_info_hardware()):
            cor = (0, 0, 190) if linha.startswith("!") else (110, 110, 110)
            (lw, _), _ = cv2.getTextSize(linha, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.putText(tela, linha, (CENTER_X - lw // 2, CENTER_Y + 230 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, cor, 1, cv2.LINE_AA)

        cv2.circle(tela, (CENTER_X, CENTER_Y), 22, (0, 0, 255), -1)
        cv2.circle(tela, (CENTER_X, CENTER_Y), 6, (255, 255, 255), -1)

    elif estado == ESTADO_PRE_CALIBRACAO_9P:
        alvo_x, alvo_y = PONTOS_CALIB[idx_ponto]
        pose_atual = POSES_CALIB[idx_ponto]

        desenhar_guia_visual_pose(tela, pose_atual, alvo_x, alvo_y, em_contagem)

        cv2.putText(tela, INSTRUCOES_CALIB[idx_ponto], (CENTER_X - 520, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 2)

        if not em_contagem:
            info_txt = f"[CALIBRACAO {idx_ponto + 1}/{len(PONTOS_CALIB)}] Faca a pose do desenho, olhe p/ a bolinha e aperte ENTER"
            cv2.putText(tela, info_txt, (CENTER_X - 580, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (150, 0, 150), 2)
            cv2.circle(tela, (alvo_x, alvo_y), 34, (255, 0, 255), 3)
        else:
            tempo_restante = max(0.0, TEMPO_PRE_CALIB_PONTO - tempo_decorrido)
            info_txt = f"[CALIBRACAO {idx_ponto + 1}/{len(PONTOS_CALIB)}] SEGURE O OLHAR... ({tempo_restante:.1f}s)"
            cv2.putText(tela, info_txt, (CENTER_X - 420, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.90, (0, 120, 200), 2)

            progresso_angulo = int(min(1.0, tempo_decorrido / TEMPO_PRE_CALIB_PONTO) * 360)
            cv2.ellipse(tela, (alvo_x, alvo_y), (36, 36), -90, 0, progresso_angulo, (0, 150, 255), 5)

        cv2.circle(tela, (alvo_x, alvo_y), 16, (200, 0, 200), -1)
        cv2.circle(tela, (alvo_x, alvo_y), 5, (255, 255, 255), -1)

    elif estado == ESTADO_GRADE_3X3:
        alvo_x, alvo_y = PONTOS_TESTE[idx_ponto]
        pose_atual = POSES_TESTE[idx_ponto]

        desenhar_guia_visual_pose(tela, pose_atual, alvo_x, alvo_y, em_contagem)

        cv2.putText(tela, INSTRUCOES_TESTE[idx_ponto], (CENTER_X - 520, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 2)

        if not em_contagem:
            info_txt = f"[TESTE {idx_ponto + 1}/{len(PONTOS_TESTE)}] Olhe p/ a bolinha e aperte ENTER"
            cv2.putText(tela, info_txt, (CENTER_X - 420, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 120, 200), 2)
            cv2.circle(tela, (alvo_x, alvo_y), 34, (0, 150, 255), 3)
        else:
            tempo_restante = max(0.0, TEMPO_POR_PONTO - tempo_decorrido)
            info_txt = (f"[TESTE {idx_ponto + 1}/{len(PONTOS_TESTE)}] CAPTURANDO ({qtd_amostras}/{AMOSTRAS_POR_PONTO}) | "
                        f"Restante: {tempo_restante:.1f}s")
            cv2.putText(tela, info_txt, (CENTER_X - 460, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 150, 0), 2)

            progresso_angulo = int(min(1.0, tempo_decorrido / TEMPO_POR_PONTO) * 360)
            cv2.ellipse(tela, (alvo_x, alvo_y), (36, 36), -90, 0, progresso_angulo, (0, 200, 0), 5)

        cv2.circle(tela, (alvo_x, alvo_y), 16, (0, 0, 220), -1)
        cv2.circle(tela, (alvo_x, alvo_y), 5, (255, 255, 255), -1)

        if rosto_detectado:
            cv2.line(tela, (alvo_x, alvo_y), (est_x, est_y), (150, 150, 150), 2)

    # Ponto azul (posição estimada do olhar): oculto ANTES da calibração (nenhuma calibração
    # feita ainda) e DURANTE a calibração de 17 pontos, para não induzir o usuário a "perseguir"
    # o cursor em vez de olhar para o alvo. Volta a aparecer depois de calibrado (menu/validação).
    mostrar_ponto_estimado = (
        rosto_detectado
        and ja_calibrado
        and estado != ESTADO_PRE_CALIBRACAO_9P
    )
    if mostrar_ponto_estimado:
        cv2.circle(tela, (est_x, est_y), 8, (255, 0, 0), -1)
        cv2.circle(tela, (est_x, est_y), 14, (255, 0, 0), 2)
        cv2.putText(tela, f"({est_x}, {est_y})", (est_x + 18, est_y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 0, 0), 2)

    return tela


# ─── PROGRAMA PRINCIPAL ──────────────────────────────────────────────────

# Câmera aberta ANTES das janelas: a negociação leva alguns segundos e travaria a GUI
cap, INFO_CAMERA = hardware_auto.abrir_camera(
    CAMERA_URL, CAMERA_RESOLUCOES, CAMERA_FPS_DESEJADO, CAMERA_FPS_MINIMO,
    travar_exposicao=CAMERA_TRAVAR_EXPOSICAO
)
if cap is None:
    print(f"\n[ERRO] Não foi possível conectar à câmera em: {CAMERA_URL}")
    raise SystemExit(1)

INTRINSECOS = hardware_auto.carregar_intrinsecos(ARQUIVO_INTRINSECOS, INFO_CAMERA.largura, INFO_CAMERA.altura)
print(f"[Câmera] {INFO_CAMERA.resumo()}")
print(f"[Intrínsecos] {INTRINSECOS.resumo(INFO_CAMERA.largura)}")
if CAMERA_ACIMA_MM == 30.0:
    print("[Lembrete] CAMERA_ACIMA_MM está no valor padrão (30 mm). Meça no seu setup — "
          "não dá para detectar automaticamente.")

# Escala mm/unidade do modelo 3D estimada pela íris da própria pessoa.
# O valor EM USO só muda fora da calibração e fica congelado ao calibrar ('C' ou 'P'):
# o calibrador aprende em mm, então a escala precisa ser a mesma na calibração e no uso.
estimador_escala = EstimadorEscalaIris(janela=900)   # ~30 s de amostras a 30 fps
escala_mm_em_uso = MM_POR_UNIDADE_PADRAO
escala_confiavel = False
escala_congelada = False


def congelar_escala():
    global escala_mm_em_uso, escala_confiavel, escala_congelada
    escala_mm_em_uso, escala_confiavel = estimador_escala.valor()
    escala_congelada = True
    origem = "íris" if escala_confiavel else "padrão (poucas amostras da íris ainda)"
    print(f"[Escala] {escala_mm_em_uso:.4f} mm/unidade congelada ({origem}).")


def linhas_info_hardware():
    linhas = [
        f"Tela: {INFO_TELA.resumo()}",
        f"Camera: {INFO_CAMERA.resumo()}",
        f"Intrinsecos: {INTRINSECOS.resumo(INFO_CAMERA.largura)}",
        f"Escala: {escala_mm_em_uso:.3f} mm/un ({'iris' if escala_confiavel else 'padrao'}"
        f"{', congelada' if escala_congelada else ''}) | Distancia: "
        + (f"{distancia_mm / 10:.0f} cm" if np.isfinite(distancia_mm) else "--")
        + f" | Camera acima da tela: {CAMERA_ACIMA_MM:.0f} mm (manual)",
    ]
    if not INFO_TELA.fonte.startswith(("EDID", "manual")):
        linhas.append("! Tamanho da tela NAO veio do EDID: preencha TELA_LARGURA_MM_MANUAL / TELA_ALTURA_MM_MANUAL")
    if INTRINSECOS.fonte.startswith("estimado"):
        linhas.append("! Camera sem calibracao de intrinsecos: rode calibrar_camera.py para distancia/angulos reais")
    # cv2.putText só desenha ASCII: remove acentos e símbolos
    return [unicodedata.normalize("NFKD", l.replace("°", " graus")).encode("ascii", "ignore").decode()
            for l in linhas]


def obter_metadados_sessao():
    return hardware_auto.metadados_dict(
        INFO_TELA, INFO_CAMERA, INTRINSECOS,
        camera_acima_mm=CAMERA_ACIMA_MM,
        escala_mm_por_unidade=escala_mm_em_uso,
        escala_fonte="iris" if escala_confiavel else "padrao",
        modo_rastreamento=MODO_RASTREAMENTO,
        calibracao_17p=usar_calibracao_9p,
        modo_dpi=MODO_DPI,
        data=datetime.now().isoformat(timespec="seconds"),
    )


NOME_JANELA_CALIB = "Tela de Calibracao e Precisao"
NOME_JANELA_CAM = "TCC Hybrid Gaze Tracker (Mix Cabeca + Olhos)"

cv2.namedWindow(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

cv2.namedWindow(NOME_JANELA_CAM, cv2.WINDOW_NORMAL)
cv2.resizeWindow(NOME_JANELA_CAM, LARGURA_COLUNA_LATERAL, ALTURA_JANELA_CAM)
cv2.moveWindow(NOME_JANELA_CAM, 20, TOPO_JANELA_CAM)
cv2.setWindowProperty(NOME_JANELA_CAM, cv2.WND_PROP_TOPMOST, 1)

painel_debug = PainelConfiguracoesDebug()
lado_janela_atual = "ESQUERDA"
posicionar_janelas_flutuantes("ESQUERDA", NOME_JANELA_CAM, painel_debug)


def reiniciar_sistema_completo():
    global offset_yaw, offset_pitch, offset_iris_x, offset_iris_y
    global calibracao_realizada, usar_calibracao_9p, mouse_control_enabled
    global estado_atual, indice_ponto_atual, contagem_ativa, amostras_coletadas
    global buffer_frame_pre_calib, dados_brutos_9p, lado_janela_atual
    global screen_x, screen_y, estim_poly, estim_novo
    global fotos_validacao_buffer, erros_ponto_atual_buffer, fotos_calibracao_buffer
    global fotos_validacao_limpa_buffer, fotos_calibracao_limpa_buffer
    global pasta_teste_atual, caminho_csv_atual, timestamp_sessao
    global escala_congelada

    mouse_control_enabled = False
    contagem_ativa = False
    indice_ponto_atual = 0
    amostras_coletadas = 0
    buffer_frame_pre_calib = []
    dados_brutos_9p = []
    
    fotos_validacao_buffer = []
    fotos_validacao_limpa_buffer = []
    erros_ponto_atual_buffer = []
    
    fotos_calibracao_buffer = []
    fotos_calibracao_limpa_buffer = []
    
    pasta_teste_atual = ""
    caminho_csv_atual = ""
    timestamp_sessao = ""

    offset_yaw = 0.0
    offset_pitch = 0.0
    offset_iris_x = 0.0
    offset_iris_y = 0.0
    calibracao_realizada = False
    usar_calibracao_9p = False
    calibrador_9p.calibrado = False
    calibrador_novo.limpar()
    estim_poly = None
    estim_novo = None
    screen_x, screen_y = CENTER_X, CENTER_Y

    resetar_filtros()
    dwell.resetar()
    resetar_pnp()
    detector_piscada.resetar()
    escala_congelada = False
    estado_atual = ESTADO_CALIBRACAO_INICIAL

    abrir_janela_calibracao()
    posicionar_janelas_flutuantes("ESQUERDA", NOME_JANELA_CAM, painel_debug)
    lado_janela_atual = "ESQUERDA"
    manter_janelas_sobre_calibracao(NOME_JANELA_CALIB, NOME_JANELA_CAM, painel_debug)
    print("\n[REINICIADO (R)] Sistema zerado e retornado para a tela inicial de calibração!")


# ─── JANELAS, DIÁLOGOS E TRANSIÇÕES DE ESTADO ────────────────────────────

def abrir_janela_calibracao():
    """(Re)cria a janela de calibração em tela cheia. Necessário após cv2.destroyWindow,
    pois um cv2.imshow numa janela destruída recria a janela SEM tela cheia."""
    cv2.namedWindow(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(NOME_JANELA_CALIB, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def fechar_janela_calibracao():
    try:
        cv2.destroyWindow(NOME_JANELA_CALIB)
    except Exception:
        pass


def descartar_teclas_pendentes():
    """Evita que teclas apertadas enquanto um diálogo modal estava aberto
    sejam processadas como atalhos assim que ele fecha."""
    painel_debug.fila_teclas.clear()
    if atalhos_globais is not None:
        atalhos_globais.limpar()
    if _user32 is not None:
        for vk in list(_MAPA_VK_ATALHOS) + [vk_g for _, vk_g in _MAPA_VK_GLOBAIS]:
            _user32.GetAsyncKeyState(vk)
        for vk in _estado_vk_anterior:
            _estado_vk_anterior[vk] = False
    cv2.waitKey(1)


def perguntar_opcoes(titulo, mensagem, opcoes, padrao):
    """Diálogo modal com N botões. opcoes = [(chave, rotulo, cor_hex), ...].
    Retorna a chave escolhida (ou 'padrao' se a janela for fechada no X)."""
    resultado = {"escolha": padrao}

    dlg = tk.Toplevel(painel_debug.root)
    dlg.title(titulo)
    dlg.configure(bg="#18181B")
    dlg.resizable(False, False)
    dlg.attributes("-topmost", True)

    tk.Label(
        dlg, text=mensagem, bg="#18181B", fg="#E4E4E7", font=("Segoe UI", 10),
        justify="left", wraplength=480
    ).pack(padx=20, pady=(18, 12), anchor="w")

    frame_btn = tk.Frame(dlg, bg="#18181B")
    frame_btn.pack(fill="x", padx=16, pady=(0, 16))

    def escolher(chave):
        resultado["escolha"] = chave
        dlg.destroy()

    for chave, rotulo, cor in opcoes:
        tk.Button(
            frame_btn, text=rotulo, bg=cor, fg="white", activebackground=cor, activeforeground="white",
            relief="flat", font=("Segoe UI", 9, "bold"), padx=10, pady=7, takefocus=0,
            command=lambda c=chave: escolher(c)
        ).pack(side="left", expand=True, fill="x", padx=4)

    dlg.protocol("WM_DELETE_WINDOW", lambda: escolher(padrao))
    dlg.update_idletasks()
    larg, alt = dlg.winfo_reqwidth(), dlg.winfo_reqheight()
    dlg.geometry(f"+{(MONITOR_WIDTH - larg) // 2}+{(MONITOR_HEIGHT - alt) // 2}")
    dlg.lift()
    dlg.focus_force()
    try:
        dlg.grab_set()
    except tk.TclError:
        pass

    painel_debug.root.wait_window(dlg)
    descartar_teclas_pendentes()
    return resultado["escolha"]


def iniciar_validacao():
    global pasta_teste_atual, caminho_csv_atual, timestamp_sessao
    global indice_ponto_atual, contagem_ativa, amostras_coletadas
    global fotos_validacao_buffer, fotos_validacao_limpa_buffer
    global erros_ponto_atual_buffer, erros_medios_sessao
    global erros_graus_sessao, erros_graus_ponto_buffer
    global estado_atual, lado_janela_atual, mouse_control_enabled

    if not pasta_teste_atual:
        pasta_teste_atual, caminho_csv_atual, timestamp_sessao = criar_pasta_teste(PASTA_SAIDA, MODO_RASTREAMENTO)

    mouse_control_enabled = False
    indice_ponto_atual = 0
    contagem_ativa = False
    amostras_coletadas = 0
    fotos_validacao_buffer = []
    fotos_validacao_limpa_buffer = []
    erros_ponto_atual_buffer = []
    erros_medios_sessao = []
    erros_graus_sessao = []
    erros_graus_ponto_buffer = []
    estado_atual = ESTADO_GRADE_3X3
    lado_janela_atual = None
    print(f"\n[NOVO TESTE ({len(PONTOS_TESTE)} PONTOS) - {MODO_RASTREAMENTO} | Calib17P: {usar_calibracao_9p}] Pasta: {pasta_teste_atual}")
    print("Validação aberta. Olhe para o Ponto 1 e pressione ENTER para iniciar a captura.")


def entrar_modo_operacao_mouse():
    """Fecha a tela de calibração e entrega o cursor ao rastreador (com dwell)."""
    global estado_atual, mouse_control_enabled, contagem_ativa, lado_janela_atual

    contagem_ativa = False
    estado_atual = ESTADO_OPERACAO_NORMAL
    mouse_control_enabled = True
    dwell.resetar()
    fechar_janela_calibracao()
    posicionar_janelas_flutuantes("ESQUERDA", NOME_JANELA_CAM, painel_debug)
    lado_janela_atual = "ESQUERDA"

    status_dwell = (f"LIGADO ({DWELL_TEMPO_S:.1f}s parado = clique)" if dwell_click_enabled else "DESLIGADO")
    print("\n[MODO MOUSE] Controle do cursor pelo olhar ATIVO.")
    print(f"  Clique por dwell: {status_dwell}")
    print("  F8 = liga/desliga mouse | F9 = liga/desliga dwell | F10 = modo | Ctrl+Shift+Q = fechar")
    print("  (atalhos globais: funcionam com qualquer janela em foco)")
    print("  T = voltar à tela de calibração/teste")


# ─── CLIQUE POR PERMANÊNCIA (DWELL) ──────────────────────────────────────

class CliqueDwell:
    """Dispara um clique quando o cursor permanece DWELL_TEMPO_S segundos dentro de
    um raio DWELL_RAIO_PX em torno do ponto onde parou. Após clicar, só rearma quando
    o cursor sair do raio (evita cliques repetidos olhando para o mesmo lugar)."""

    def __init__(self):
        self.resetar()

    def resetar(self):
        self.ancora = None
        self.t_inicio = 0.0
        self.armado = True
        self.progresso = 0.0

    def atualizar(self, x, y, agora):
        if self.ancora is None or math.hypot(x - self.ancora[0], y - self.ancora[1]) > DWELL_RAIO_PX:
            self.ancora = (x, y)
            self.t_inicio = agora
            self.armado = True
            self.progresso = 0.0
            return False

        if not self.armado:
            self.progresso = 0.0
            return False

        self.progresso = min(1.0, (agora - self.t_inicio) / max(0.05, DWELL_TEMPO_S))
        if self.progresso >= 1.0:
            self.armado = False
            self.progresso = 0.0
            return True
        return False


def _tornar_click_through(janela_tk):
    """Win32: janela transparente a cliques, sem foco e fora da barra de tarefas."""
    if _user32 is None:
        return False
    try:
        janela_tk.update_idletasks()
        hwnd = _user32.GetParent(janela_tk.winfo_id()) or janela_tk.winfo_id()
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_NOACTIVATE = 0x08000000
        estilo = _user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        _user32.SetWindowLongW(
            hwnd, GWL_EXSTYLE,
            estilo | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        )
        return True
    except Exception:
        return False


class IndicadorDwell:
    """Anel de progresso que acompanha o cursor (janela transparente e 'click-through').
    A janela fica sempre mapeada; para 'esconder' apenas os desenhos são ocultados,
    evitando que um deiconify roube o foco do programa que o usuário está usando."""

    TAM = 72
    COR_CHAVE = "#FE00FE"   # cor tratada como transparente pelo Windows

    def __init__(self, master):
        self.disponivel = False
        self.desenho_visivel = False
        self.t_flash = 0.0
        try:
            self.win = tk.Toplevel(master)
            self.win.overrideredirect(True)
            self.win.attributes("-topmost", True)
            self.win.configure(bg=self.COR_CHAVE)
            self.win.attributes("-transparentcolor", self.COR_CHAVE)

            self.canvas = tk.Canvas(
                self.win, width=self.TAM, height=self.TAM,
                bg=self.COR_CHAVE, highlightthickness=0, bd=0
            )
            self.canvas.pack()
            m = 6
            self.trilha = self.canvas.create_oval(
                m, m, self.TAM - m, self.TAM - m, outline="#52525B", width=3, state="hidden"
            )
            self.arco = self.canvas.create_arc(
                m, m, self.TAM - m, self.TAM - m, start=90, extent=0,
                style="arc", outline="#22C55E", width=6, state="hidden"
            )
            self.win.geometry(f"{self.TAM}x{self.TAM}+-200+-200")
            _tornar_click_through(self.win)
            self.disponivel = True
        except tk.TclError as e:
            print(f"Aviso: indicador visual do dwell indisponível ({e}). O clique por dwell continua funcionando.")

    def registrar_clique(self):
        self.t_flash = time.perf_counter()

    def _mostrar_desenho(self, mostrar):
        if mostrar != self.desenho_visivel:
            estado = "normal" if mostrar else "hidden"
            self.canvas.itemconfigure(self.trilha, state=estado)
            self.canvas.itemconfigure(self.arco, state=estado)
            self.desenho_visivel = mostrar

    def atualizar(self, ativo, x, y, progresso):
        if not self.disponivel:
            return
        em_flash = (time.perf_counter() - self.t_flash) < DWELL_FLASH_S

        if not ativo or (progresso < 0.08 and not em_flash):
            self._mostrar_desenho(False)
            return

        meio = self.TAM // 2
        self.win.geometry(f"+{int(x) - meio}+{int(y) - meio}")
        if em_flash:
            self.canvas.itemconfigure(self.arco, extent=-359.9, outline="#F59E0B")
        else:
            self.canvas.itemconfigure(self.arco, extent=-359.9 * progresso, outline="#22C55E")
        self._mostrar_desenho(True)
        self.win.lift()


dwell = CliqueDwell()
indicador_dwell = IndicadorDwell(painel_debug.root)


class AvisoFlutuante:
    """Faixa no topo da tela confirmando a ação (mouse, modo, dwell). Necessária no modo mouse,
    quando a tela de calibração está fechada e o foco está em outro programa.
    Fica sempre mapeada, transparente aos cliques; 'esconder' = opacidade 0 (sem roubar foco)."""

    def __init__(self, master):
        self.disponivel = False
        self.t_fim = 0.0
        self.visivel = False
        try:
            self.win = tk.Toplevel(master)
            self.win.overrideredirect(True)
            self.win.attributes("-alpha", 0.0)
            self.win.attributes("-topmost", True)
            self.lbl = tk.Label(self.win, text="", font=("Segoe UI", 18, "bold"),
                                fg="#FFFFFF", bg="#18181B", padx=26, pady=12)
            self.lbl.pack()
            self.win.geometry(f"+{MONITOR_WIDTH // 2}+40")
            _tornar_click_through(self.win)
            self.disponivel = True
        except tk.TclError as e:
            print(f"Aviso: faixa de avisos na tela indisponível ({e}).")

    def mostrar(self, texto, cor="#22C55E", duracao_s=1.8):
        if not self.disponivel:
            return
        try:
            self.lbl.configure(text=texto, fg=cor)
            self.win.update_idletasks()
            larg = self.win.winfo_reqwidth()
            self.win.geometry(f"+{(MONITOR_WIDTH - larg) // 2}+40")
            self.win.attributes("-alpha", 0.92)
            self.win.lift()
            self.t_fim = time.perf_counter() + duracao_s
            self.visivel = True
        except tk.TclError:
            pass

    def atualizar(self):
        if self.visivel and time.perf_counter() > self.t_fim:
            try:
                self.win.attributes("-alpha", 0.0)
            except tk.TclError:
                pass
            self.visivel = False


aviso_tela = AvisoFlutuante(painel_debug.root)

COR_OK = "#22C55E"
COR_INFO = "#38BDF8"
COR_ALERTA = "#F59E0B"
COR_DESLIGADO = "#A1A1AA"


def avisar(texto, cor=COR_INFO):
    print(f"[AVISO] {texto}")
    aviso_tela.mostrar(texto, cor)


def definir_modo(novo_modo):
    """Troca o modo de rastreamento SEM descartar a calibração.

    - HIBRIDO: cursor pelo calibrador com prior físico (17 pontos).
    - OLHOS: polinômio dos 17 pontos, reajustado a cada quadro a partir dos dados crus
      (os olhos de fato percorreram a tela durante a calibração).
    - CABECA: mapeamento direto pelo ângulo da cabeça (sliders de sensibilidade) a partir do
      centro calibrado. A calibração de 17 pontos não descreve a cabeça (ela fica quase parada).
    - Calibração de 1 ponto: os offsets são os mesmos para os três modos.
    """
    global MODO_RASTREAMENTO
    if novo_modo not in MODOS_DISPONIVEIS:
        return
    if contagem_ativa:
        avisar("Modo bloqueado durante a captura de um ponto", COR_ALERTA)
        return
    if novo_modo == MODO_RASTREAMENTO:
        return
    MODO_RASTREAMENTO = novo_modo
    resetar_filtros()
    dwell.resetar()
    if usar_calibracao_9p and MODO_RASTREAMENTO == "CABECA":
        detalhe = " (direto pelo ângulo da cabeça, centro calibrado)"
    elif usar_calibracao_9p:
        detalhe = " (calibração 17P mantida)"
    elif calibracao_realizada:
        detalhe = " (calibração de centro mantida)"
    else:
        detalhe = ""
    avisar(f"MODO: {MODO_RASTREAMENTO}{detalhe}", COR_INFO)


def alternar_modo():
    idx = (MODOS_DISPONIVEIS.index(MODO_RASTREAMENTO) + 1) % len(MODOS_DISPONIVEIS)
    definir_modo(MODOS_DISPONIVEIS[idx])


def alternar_controle_mouse():
    """M / F8 / checkbox. No modo mouse: pausa e retoma o cursor.
    No menu (já calibrado): entra direto no modo mouse (fecha a tela cheia)."""
    global mouse_control_enabled
    if estado_atual == ESTADO_PRE_CALIBRACAO_9P or contagem_ativa:
        avisar("Mouse bloqueado durante a calibração/captura", COR_ALERTA)
        return

    if estado_atual == ESTADO_OPERACAO_NORMAL:
        mouse_control_enabled = not mouse_control_enabled
        dwell.resetar()
        if mouse_control_enabled:
            avisar("MOUSE LIGADO" + (" | dwell ativo" if dwell_click_enabled else ""), COR_OK)
        else:
            avisar("MOUSE PAUSADO  (F8 para retomar)", COR_DESLIGADO)
        return

    if estado_atual == ESTADO_GRADE_3X3:
        avisar("Termine a validação antes (ou R para reiniciar)", COR_ALERTA)
        return

    if not calibracao_realizada:
        avisar("Calibre antes: C (centro) ou P (17 pontos)", COR_ALERTA)
        return

    entrar_modo_operacao_mouse()
    avisar(f"MOUSE LIGADO | modo {MODO_RASTREAMENTO}" + (" | dwell ativo" if dwell_click_enabled else ""), COR_OK)


def alternar_dwell():
    global dwell_click_enabled
    dwell_click_enabled = not dwell_click_enabled
    dwell.resetar()
    if dwell_click_enabled:
        avisar(f"CLIQUE POR DWELL LIGADO ({DWELL_TEMPO_S:.1f}s)", COR_OK)
    else:
        avisar("CLIQUE POR DWELL DESLIGADO", COR_DESLIGADO)


# ─── THREAD DE MOVIMENTO DO CURSOR ───────────────────────────────────────

def thread_movimento_mouse():
    """Move o cursor em direção a mouse_target com zona morta e suavização.
    Roda em ~200 Hz para o cursor deslizar entre os frames da câmera (~30 Hz)."""
    pos_atual = None
    alvo_ativo = None
    ultimo_enviado = None

    while running:
        if not mouse_control_enabled:
            pos_atual = alvo_ativo = ultimo_enviado = None
            time.sleep(0.02)
            continue

        with mouse_lock:
            alvo = (float(mouse_target[0]), float(mouse_target[1]))

        if pos_atual is None:
            px, py = pyautogui.position()
            pos_atual = [float(px), float(py)]
            alvo_ativo = alvo

        if math.hypot(alvo[0] - alvo_ativo[0], alvo[1] - alvo_ativo[1]) > ZONA_MORTA_MOUSE:
            alvo_ativo = alvo

        k = max(0.01, min(1.0, SUAVIZACAO_MOUSE))
        pos_atual[0] += (alvo_ativo[0] - pos_atual[0]) * k
        pos_atual[1] += (alvo_ativo[1] - pos_atual[1]) * k

        destino = (
            max(0, min(MONITOR_WIDTH - 1, int(round(pos_atual[0])))),
            max(0, min(MONITOR_HEIGHT - 1, int(round(pos_atual[1]))))
        )
        if destino != ultimo_enviado:
            try:
                pyautogui.moveTo(destino[0], destino[1])
            except Exception:
                pass
            ultimo_enviado = destino

        time.sleep(TAXA_ATUALIZACAO_MOUSE)


pitch = yaw = roll = 0.0
iris_x_raw = iris_y_raw = 0.0
dx_corr = dy_corr = 0.0
head_yaw_filt = head_pitch_filt = 0.0
eye_yaw_filt = eye_pitch_filt = 0.0
head_efetivo_yaw = head_efetivo_pitch = 0.0
eye_efetivo_yaw = eye_efetivo_pitch = 0.0
yaw_final = pitch_final = 0.0
screen_x, screen_y = CENTER_X, CENTER_Y
estim_poly = estim_novo = None
amostra_filtrada = None
ultimo_timestamp_ms = 0
tempo_anterior = time.perf_counter()
erros_medios_sessao = []
erros_graus_sessao = []
erros_graus_ponto_buffer = []
pendentes_calib_novo = []
alinhamento_inicial_feito = False
olhos_fechados = False
ear_atual = 0.0
diametro_iris_px = 0.0
distancia_mm = float("nan")
iris_valida_x = iris_valida_y = None
fps_loop = 0.0

threading.Thread(target=thread_movimento_mouse, name="MovimentoMouse", daemon=True).start()

atalhos_globais = AtalhosGlobais(_MAPA_VK_GLOBAIS)
_vk_globais_polling = list(atalhos_globais.falharam)
if _user32 is not None:
    if atalhos_globais.falharam:
        nomes = ", ".join(nome_atalho(c) for c in atalhos_globais.falharam)
        print(f"[Atalhos] {nomes} já usada(s) por outro programa: funcionará por leitura direta "
              "(a tecla também chega ao programa em foco).")
    else:
        print("[Atalhos globais] F8 = mouse | F9 = dwell | F10 = modo | Ctrl+Shift+Q = fechar "
              "(funcionam com qualquer janela em foco)")

with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        tempo_atual = time.perf_counter()
        dt = tempo_atual - tempo_anterior
        tempo_anterior = tempo_atual

        if dt <= 0.0 or dt > 0.15:
            dt = 0.033

        for filtro in FILTROS_TODOS:
            filtro.te = dt

        painel_debug.processar_eventos_gui()

        ret, frame = cap.read()
        if not ret:
            print("Aviso: Falha na captura do frame da câmera.")
            break

        frame = cv2.flip(frame, 1)

        frame_limpo = frame.copy() 
        
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int(tempo_atual * 1000)
        if timestamp_ms <= ultimo_timestamp_ms:
            timestamp_ms = ultimo_timestamp_ms + 1
        ultimo_timestamp_ms = timestamp_ms

        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        rosto_detectado = bool(result.face_landmarks)
        if not rosto_detectado:
            resetar_pnp()
            olhos_fechados = False

        fps_loop = (0.9 * fps_loop + 0.1 / dt) if fps_loop > 0 else 1.0 / dt
        
        # Variáveis para a Guia de Banco
        face_w_norm = 0
        face_cx_norm = 0
        face_cy_norm = 0

        if rosto_detectado:
            face_landmarks = result.face_landmarks[0]
            
            # Cálculo para o Guia de Posicionamento (Estilo Banco)
            min_x = min([lm.x for lm in face_landmarks])
            max_x = max([lm.x for lm in face_landmarks])
            min_y = min([lm.y for lm in face_landmarks])
            max_y = max([lm.y for lm in face_landmarks])
            face_w_norm = max_x - min_x
            face_cx_norm = min_x + face_w_norm / 2.0
            face_cy_norm = min_y + (max_y - min_y) / 2.0

            pitch, yaw, roll, rvec, tvec, cam_matrix, dist_matrix = calcular_angulos_solvepnp(face_landmarks, w, h)
            iris_x_raw, iris_y_raw, pts_iris, cantos_olhos, pts_cluster_debug = calcular_deslocamento_iris(face_landmarks, w, h)

            # ─── Piscada: durante o fechamento a íris "cai"; segura o último valor válido ───
            ear_atual, diametro_iris_px = medir_olhos(face_landmarks, w, h)
            olhos_fechados = detector_piscada.atualizar(ear_atual, tempo_atual)
            if olhos_fechados and iris_valida_x is not None:
                iris_x_raw, iris_y_raw = iris_valida_x, iris_valida_y
            else:
                iris_valida_x, iris_valida_y = iris_x_raw, iris_y_raw
                # Escala métrica pela íris (só com olho aberto)
                estimador_escala.adicionar(diametro_iris_px, matrizes_camera(w, h)[0][0, 0], float(tvec[2, 0]))
            if not escala_congelada:
                escala_mm_em_uso, escala_confiavel = estimador_escala.valor()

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

            head_yaw_filt = filter_head_x.filter(head_yaw_bruto)
            head_pitch_filt = filter_head_y.filter(head_pitch_bruto)

            eye_yaw_filt = filter_iris_x.filter(eye_yaw_bruto)
            eye_pitch_filt = filter_iris_y.filter(eye_pitch_bruto)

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
            else:  
                head_efetivo_yaw = head_yaw_filt
                head_efetivo_pitch = head_pitch_filt
                eye_efetivo_yaw = 0.0
                eye_efetivo_pitch = 0.0

                yaw_final = head_efetivo_yaw
                pitch_final = head_efetivo_pitch

            sinais_crus = amostra_de_pose(pitch, yaw, iris_x_raw, iris_y_raw, tvec, escala_mm_em_uso)
            amostra_filtrada = AmostraOlhar(
                head_yaw_filt + offset_yaw,
                head_pitch_filt + offset_pitch,
                filtro_iris_cru_x.filter(sinais_crus.iris_x * ESCALA_FILTRO_IRIS_X) / ESCALA_FILTRO_IRIS_X,
                filtro_iris_cru_y.filter(sinais_crus.iris_y * ESCALA_FILTRO_IRIS_Y) / ESCALA_FILTRO_IRIS_Y,
                filtro_pos_x.filter(sinais_crus.nx),
                filtro_pos_y.filter(sinais_crus.ny),
                filtro_dist.filter(sinais_crus.z_mm)
            )
            distancia_mm = amostra_filtrada.z_mm + OLHOS_ATRAS_DO_NARIZ_MM   # olhos -> plano da tela

            estim_poly = estim_novo = None
            # Modo CABECA NÃO usa o polinômio dos 17 pontos: a calibração pede "cabeça reta, olhe
            # para a bolinha", então a cabeça varia só ~±2° nela. O polinômio aprende a levar esses
            # ±2° à tela inteira e, com a cabeça girando ±20°, extrapola (cursor saturado e puxado
            # na diagonal). Para a cabeça vale o mapeamento direto pelos sliders de sensibilidade,
            # usando o centro calibrado (offsets).
            if usar_calibracao_9p and calibrador_9p.calibrado and MODO_RASTREAMENTO != "CABECA":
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

            hud_linhas = [
                (f"Modo: {MODO_RASTREAMENTO} ({PESO_HIBRIDO_CABECA*100:.0f}%C / {PESO_HIBRIDO_OLHOS*100:.0f}%O)", (255, 200, 0)),
                (f"Final Y/P:  {yaw_final:.1f} / {pitch_final:.1f}", (0, 255, 0)),
                (f"Cabeca Ef.: {head_efetivo_yaw:.1f} / {head_efetivo_pitch:.1f}", (255, 180, 100)),
                (f"Olhos  Ef.: {eye_efetivo_yaw:.1f} / {eye_efetivo_pitch:.1f}", (0, 255, 255)),
                ("Mouse: ATIVADO" if mouse_control_enabled else "Mouse: PAUSADO",
                 (0, 255, 0) if mouse_control_enabled else (0, 0, 255)),
                (f"Cal17P: {'ON' if usar_calibracao_9p else 'OFF'}", (255, 255, 0)),
            ]
        else:
            hud_linhas = []

        # ─── GUIA DE ALINHAMENTO DO ROSTO (ESTILO BANCO) NA WEBCAM ───────
        # Critério ORIGINAL: largura do rosto na imagem (não depende do solvePnP nem da focal).
        # As medidas são normalizadas por uma largura "4:3 equivalente" (altura x 4/3): numa
        # câmera 640x480 isso é exatamente a largura do quadro, como no script original, e em
        # 16:9 os limites continuam os mesmos em relação ao rosto.
        largura_ref = h * 4.0 / 3.0
        centro_frame = (w // 2, h // 2)
        eixo_x_oval = int(largura_ref * 0.28)
        eixo_y_oval = int(h * 0.42)

        if rosto_detectado:
            face_w_ref = face_w_norm * w / largura_ref
            is_centered_x = abs(face_cx_norm - 0.5) * w / largura_ref < 0.08
            is_centered_y = abs(face_cy_norm - 0.5) < 0.12
            is_right_dist = GUIA_ROSTO_LARGURA_MIN < face_w_ref < GUIA_ROSTO_LARGURA_MAX

            if is_centered_x and is_centered_y and is_right_dist:
                cor_guia = (0, 255, 0)
                txt_guia = "POSICAO PERFEITA"
            elif not is_right_dist:
                cor_guia = (0, 165, 255)
                txt_guia = "APROXIME-SE MAIS" if face_w_ref <= GUIA_ROSTO_LARGURA_MIN else "AFASTE-SE UM POUCO"
            else:
                cor_guia = (0, 255, 255)
                txt_guia = "CENTRALIZE O ROSTO"
        else:
            cor_guia = (0, 0, 255)
            txt_guia = "ROSTO NAO DETECTADO"

        cv2.ellipse(frame, centro_frame, (eixo_x_oval, eixo_y_oval), 0, 0, 360, cor_guia, 2, cv2.LINE_AA)
        esc_txt = max(1.0, w / 640.0)   # textos legíveis em qualquer resolução da câmera
        (tw, th), _ = cv2.getTextSize(txt_guia, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * esc_txt, max(2, int(2 * esc_txt)))
        tx = (w - tw) // 2
        ty = h - int(20 * esc_txt)
        cv2.rectangle(frame, (tx - 5, ty - th - 5), (tx + tw + 5, ty + 5), (0, 0, 0), -1)
        cv2.putText(frame, txt_guia, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * esc_txt, cor_guia,
                    max(2, int(2 * esc_txt)), cv2.LINE_AA)
        # ──────────────────────────────────────────────────────────────────

        painel_debug.sincronizar_e_atualizar(
            head_yaw_filt, head_pitch_filt,
            eye_yaw_filt, eye_pitch_filt,
            head_efetivo_yaw, head_efetivo_pitch,
            eye_efetivo_yaw, eye_efetivo_pitch,
            yaw_final, pitch_final
        )

        if usar_calibracao_9p and len(dados_brutos_9p) == len(PONTOS_3X3):
            atualizar_pesos_polinomio_9p()

        # ─── CLIQUE POR DWELL (somente no modo de operação com mouse) ─────
        # Sem rosto detectado o dwell é zerado: screen_x/screen_y ficam "congelados"
        # no último valor e, sem esse reset, gerariam um clique fantasma.
        dwell_em_uso = (
            estado_atual == ESTADO_OPERACAO_NORMAL
            and mouse_control_enabled
            and dwell_click_enabled
            and rosto_detectado
        )
        if dwell_em_uso:
            cursor_x, cursor_y = pyautogui.position()
            if dwell.atualizar(cursor_x, cursor_y, time.perf_counter()):
                try:
                    pyautogui.click()
                    indicador_dwell.registrar_clique()
                    print(f"[DWELL] Clique em ({cursor_x}, {cursor_y})")
                except Exception as e:
                    print(f"[DWELL] Falha ao clicar: {e}")
            indicador_dwell.atualizar(True, cursor_x, cursor_y, dwell.progresso)
        else:
            dwell.resetar()
            indicador_dwell.atualizar(False, 0, 0, 0.0)
        aviso_tela.atualizar()

        if rosto_detectado:
            hud_linhas.append((f"Dwell: {'ON' if dwell_click_enabled else 'OFF'} ({DWELL_TEMPO_S:.1f}s)",
                               (0, 200, 255) if dwell_click_enabled else (120, 120, 120)))
            hud_linhas.append((f"Dist: {distancia_mm / 10:.0f} cm | EAR {ear_atual:.2f}"
                               + (" | PISCANDO" if olhos_fechados else ""),
                               (0, 0, 255) if olhos_fechados else (220, 220, 220)))
        hud_linhas.append((f"{w}x{h} | {fps_loop:.0f} FPS (cam {INFO_CAMERA.fps_medido:.0f})",
                           (0, 0, 255) if fps_loop < 20 else (200, 200, 200)))
        for i_hud, (txt_hud, cor_hud) in enumerate(hud_linhas):
            cv2.putText(frame, txt_hud, (int(15 * esc_txt), int((28 + 24 * i_hud) * esc_txt)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52 * esc_txt, cor_hud, max(2, int(2 * esc_txt)))

        if estado_atual == ESTADO_CALIBRACAO_INICIAL:
            tela_calib = renderizar_tela_avaliacao(
                estado_atual, 0, 0.0, (screen_x, screen_y), rosto_detectado,
                False, 0, calibracao_realizada, MODO_RASTREAMENTO
            )
            cv2.imshow(NOME_JANELA_CALIB, tela_calib)

        elif estado_atual == ESTADO_PRE_CALIBRACAO_9P:
            tempo_decorrido = (time.time() - tempo_inicio_ponto) if contagem_ativa else 0.0

            if contagem_ativa:
                if tempo_decorrido >= TEMPO_DESCARTAR_SACADA and rosto_detectado and not olhos_fechados:
                    buffer_frame_pre_calib.append((yaw, pitch, iris_x_raw, iris_y_raw, *tvec.ravel()))

                if tempo_decorrido >= TEMPO_PRE_CALIB_PONTO and len(buffer_frame_pre_calib) == 0 and rosto_detectado:
                    buffer_frame_pre_calib.append((yaw, pitch, iris_x_raw, iris_y_raw, *tvec.ravel()))

                if tempo_decorrido >= TEMPO_PRE_CALIB_PONTO and len(buffer_frame_pre_calib) == 0:
                    contagem_ativa = False
                    print(f"Aviso: nenhuma amostra válida no Ponto {indice_ponto_atual + 1}. Pressione ENTER para repetir.")
                elif tempo_decorrido >= TEMPO_PRE_CALIB_PONTO:
                    arr_ponto = np.array(buffer_frame_pre_calib, dtype=np.float64)
                    mediana_ponto = np.median(arr_ponto, axis=0)

                    alvo_atual = PONTOS_CALIB[indice_ponto_atual]
                    pose_str = POSES_CALIB[indice_ponto_atual][3]
                    
                    miniatura_calib_overlay = preparar_miniatura_colagem(frame, indice_ponto_atual, len(PONTOS_CALIB), alvo_atual, 0.0, eh_calibracao=True, pose_str=pose_str)
                    fotos_calibracao_buffer.append(miniatura_calib_overlay)
                    
                    miniatura_calib_limpa = preparar_miniatura_colagem(frame_limpo, indice_ponto_atual, len(PONTOS_CALIB), alvo_atual, 0.0, eh_calibracao=True, pose_str=pose_str)
                    fotos_calibracao_limpa_buffer.append(miniatura_calib_limpa)

                    if indice_ponto_atual < len(PONTOS_3X3):
                        dados_brutos_9p.append(mediana_ponto[:4])

                    # Guarda a mediana CRUA (tvec em unidades do modelo). A conversão para mm
                    # acontece no fim, com a escala da íris estimada durante toda a calibração.
                    pendentes_calib_novo.append((mediana_ponto.copy(), alvo_atual, indice_ponto_atual))

                    print(f"[Calibração | Ponto {indice_ponto_atual + 1}/{len(PONTOS_CALIB)} concluído] "
                          f"Amostras válidas: {len(buffer_frame_pre_calib)}")

                    indice_ponto_atual += 1
                    contagem_ativa = False
                    buffer_frame_pre_calib = []

                    if indice_ponto_atual >= len(PONTOS_CALIB):
                        matriz_9p = np.array(dados_brutos_9p, dtype=np.float64)
                        ponto_central_5 = matriz_9p[4]
                        media_global_9p = np.mean(matriz_9p, axis=0)
                        centro_postural = 0.5 * ponto_central_5 + 0.5 * media_global_9p

                        offset_yaw = float(centro_postural[0])
                        offset_pitch = float(centro_postural[1])
                        offset_iris_x = float(centro_postural[2])
                        offset_iris_y = float(centro_postural[3])

                        atualizar_pesos_polinomio_9p()

                        congelar_escala()   # escala da íris com ~17 pontos de amostras
                        calibrador_novo.limpar()
                        for med, alvo_p, grupo_p in pendentes_calib_novo:
                            calibrador_novo.adicionar(
                                amostra_de_pose(med[1], med[0], med[2], med[3], med[4:7], escala_mm_em_uso),
                                alvo_p, grupo=grupo_p
                            )
                        pendentes_calib_novo = []
                        relatorio_calib = calibrador_novo.ajustar()
                        usar_calibracao_9p = True   # antes de criar a pasta (sufixo "17p" correto)

                        if not pasta_teste_atual:
                            pasta_teste_atual, caminho_csv_atual, timestamp_sessao = criar_pasta_teste(PASTA_SAIDA, MODO_RASTREAMENTO)
                            
                        caminho_calib = os.path.join(pasta_teste_atual, f"calibracao_dados_{timestamp_sessao}.json")
                        caminho_colagem_calib = os.path.join(pasta_teste_atual, f"colagem_calibracao_17p_{timestamp_sessao}.jpg")
                        caminho_colagem_calib_limpa = os.path.join(pasta_teste_atual, f"colagem_calibracao_17p_limpa_{timestamp_sessao}.jpg")
                        
                        calibrador_novo.salvar_dados(caminho_calib, metadados=obter_metadados_sessao())
                        salvar_colagem(fotos_calibracao_buffer, caminho_colagem_calib, MODO_RASTREAMENTO, timestamp_sessao, eh_calibracao=True)
                        salvar_colagem(fotos_calibracao_limpa_buffer, caminho_colagem_calib_limpa, MODO_RASTREAMENTO, timestamp_sessao, eh_calibracao=True)
                        
                        print(f"Calibrador novo: {relatorio_calib}\nDados crus salvos em: {caminho_calib}")
                        print(f"Colagens de calibração salvas na mesma pasta: {caminho_colagem_calib}")
                        usar_calibracao_9p = True
                        calibracao_realizada = True

                        resetar_filtros()

                        estado_atual = ESTADO_CALIBRACAO_INICIAL
                        posicionar_janelas_flutuantes("ESQUERDA", NOME_JANELA_CAM, painel_debug)
                        lado_janela_atual = "ESQUERDA"
                        print("\n[SUCESSO] Calibração de 17 pontos concluída e ativada!")

                        # ─── O QUE FAZER APÓS A CALIBRAÇÃO ───
                        escolha_pos_calib = perguntar_opcoes(
                            "Calibração Concluída",
                            f"Calibração de {len(PONTOS_CALIB)} pontos concluída e salva!\n"
                            f"Erro estimado (validação cruzada): {relatorio_calib.get('erro_cv_px', float('nan')):.0f} px "
                            f"≈ {relatorio_calib.get('erro_cv_graus', float('nan')):.2f}° a "
                            f"{relatorio_calib.get('distancia_mediana_mm', float('nan')) / 10:.0f} cm\n\n"
                            f"• Controlar o mouse: o cursor passa a seguir o olhar. "
                            f"Clique por dwell {'LIGADO' if dwell_click_enabled else 'DESLIGADO'} "
                            f"({DWELL_TEMPO_S:.1f}s parado = clique).\n"
                            f"  F8 mouse, F9 dwell, F10 modo e Ctrl+Shift+Q fecha, a qualquer momento.\n"
                            f"• Validar agora: inicia o teste de {len(PONTOS_TESTE)} pontos.\n"
                            f"• Voltar ao menu: tela inicial (ENTER valida depois).",
                            [
                                ("mouse", "Controlar o Mouse", "#16A34A"),
                                ("validar", f"Validar Agora ({len(PONTOS_TESTE)} Pts)", "#0284C7"),
                                ("menu", "Voltar ao Menu", "#3F3F46"),
                            ],
                            padrao="menu"
                        )

                        if escolha_pos_calib == "mouse":
                            entrar_modo_operacao_mouse()
                        elif escolha_pos_calib == "validar":
                            iniciar_validacao()
                        else:
                            print(f"Pressione ENTER para iniciar a validação de {len(PONTOS_TESTE)} pontos.")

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
                nome_arquivo_colagem = f"colagem_validacao_{timestamp_sessao}.jpg"
                nome_arquivo_colagem_limpa = f"colagem_validacao_limpa_{timestamp_sessao}.jpg"

                while amostras_coletadas < AMOSTRAS_POR_PONTO and tempo_decorrido >= (amostras_coletadas + 1) * INTERVALO_AMOSTRA:
                    amostras_coletadas += 1
                    erro_x = abs(alvo_x - screen_x)
                    erro_y = abs(alvo_y - screen_y)
                    erro_euclidiano = math.hypot(alvo_x - screen_x, alvo_y - screen_y)
                    erros_ponto_atual_buffer.append(erro_euclidiano)
                    erro_graus = px_para_graus(erro_euclidiano, distancia_mm)
                    erros_graus_ponto_buffer.append(erro_graus)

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
                            nome_arquivo_colagem,
                            RODADAS_TESTE[indice_ponto_atual],
                            *(estim_poly if estim_poly is not None else ("", "")),
                            *(estim_novo if estim_novo is not None else ("", "")),
                            *([f"{v:.5f}" for v in (amostra_filtrada.yaw, amostra_filtrada.pitch,
                                                    amostra_filtrada.iris_x, amostra_filtrada.iris_y,
                                                    amostra_filtrada.nx, amostra_filtrada.ny,
                                                    amostra_filtrada.z_mm)]
                              if amostra_filtrada is not None else [""] * 7),
                            f"{distancia_mm:.1f}" if np.isfinite(distancia_mm) else "",
                            f"{erro_graus:.3f}" if np.isfinite(erro_graus) else "",
                            int(olhos_fechados)
                        ])

                    print(f"[{MODO_RASTREAMENTO} | Ponto {indice_ponto_atual + 1}/{len(PONTOS_TESTE)} - Amostra {amostras_coletadas}/{AMOSTRAS_POR_PONTO}] "
                          f"Estimado: ({screen_x}, {screen_y}) | Erro: {erro_euclidiano:.1f}px ({erro_graus:.2f}°)")

                if tempo_decorrido >= TEMPO_POR_PONTO and amostras_coletadas >= AMOSTRAS_POR_PONTO:
                    erro_medio_pt = float(np.mean(erros_ponto_atual_buffer)) if erros_ponto_atual_buffer else 0.0
                    erros_medios_sessao.append(erro_medio_pt)
                    graus_pt = [g for g in erros_graus_ponto_buffer if np.isfinite(g)]
                    erros_graus_sessao.append(float(np.mean(graus_pt)) if graus_pt else float("nan"))
                    
                    miniatura_overlay = preparar_miniatura_colagem(frame, indice_ponto_atual, len(PONTOS_TESTE), (alvo_x, alvo_y), erro_medio_pt, eh_calibracao=False)
                    fotos_validacao_buffer.append(miniatura_overlay)
                    
                    miniatura_limpa = preparar_miniatura_colagem(frame_limpo, indice_ponto_atual, len(PONTOS_TESTE), (alvo_x, alvo_y), erro_medio_pt, eh_calibracao=False)
                    fotos_validacao_limpa_buffer.append(miniatura_limpa)
                    
                    print(f"--> Ponto {indice_ponto_atual + 1}/{len(PONTOS_TESTE)} capturado para a colagem (Erro médio: {erro_medio_pt:.1f}px)\n")

                    indice_ponto_atual += 1
                    contagem_ativa = False
                    amostras_coletadas = 0
                    erros_ponto_atual_buffer = []
                    erros_graus_ponto_buffer = []

                    if indice_ponto_atual >= len(PONTOS_TESTE):
                        caminho_colagem = os.path.join(pasta_teste_atual, nome_arquivo_colagem)
                        caminho_colagem_limpa = os.path.join(pasta_teste_atual, nome_arquivo_colagem_limpa)
                        
                        salvar_colagem(fotos_validacao_buffer, caminho_colagem, MODO_RASTREAMENTO, timestamp_sessao, eh_calibracao=False,
                                       lista_erros_medios=erros_medios_sessao, lista_erros_graus=erros_graus_sessao)
                        salvar_colagem(fotos_validacao_limpa_buffer, caminho_colagem_limpa, MODO_RASTREAMENTO, timestamp_sessao, eh_calibracao=False,
                                       lista_erros_medios=erros_medios_sessao, lista_erros_graus=erros_graus_sessao)
                        
                        print(f"\nValidação concluída! Colagens salvas em: {pasta_teste_atual}")
                        resumir_validacao(caminho_csv_atual)
                        
                        pasta_teste_atual = ""
                        caminho_csv_atual = ""
                        
                        fechar_janela_calibracao()
                        posicionar_janelas_flutuantes("ESQUERDA", NOME_JANELA_CAM, painel_debug)
                        lado_janela_atual = "ESQUERDA"

                        escolha_pos_teste = perguntar_opcoes(
                            "Teste Concluído",
                            f"Validação de {len(PONTOS_TESTE)} pontos concluída! Colagens salvas.\n\n"
                            f"• Controlar o mouse: cursor pelo olhar + clique por dwell "
                            f"({DWELL_TEMPO_S:.1f}s parado = clique). F8/F9 liga/desliga, Ctrl+Shift+Q fecha.\n"
                            f"• Novo teste: volta ao menu mantendo a calibração.",
                            [
                                ("mouse", "Controlar o Mouse", "#16A34A"),
                                ("novo", "Novo Teste", "#0284C7"),
                            ],
                            padrao="novo"
                        )

                        if escolha_pos_teste == "mouse":
                            entrar_modo_operacao_mouse()
                        else:
                            estado_atual = ESTADO_CALIBRACAO_INICIAL
                            abrir_janela_calibracao()
                            manter_janelas_sobre_calibracao(NOME_JANELA_CALIB, NOME_JANELA_CAM, painel_debug)
                            print("Retornando ao menu inicial mantendo a calibração intacta. Pressione ENTER para testar de novo.")

            if estado_atual == ESTADO_GRADE_3X3:
                tela_calib = renderizar_tela_avaliacao(
                    estado_atual, indice_ponto_atual, tempo_decorrido,
                    (screen_x, screen_y), rosto_detectado, contagem_ativa,
                    amostras_coletadas, calibracao_realizada, MODO_RASTREAMENTO
                )
                cv2.imshow(NOME_JANELA_CALIB, tela_calib)

        pontos_estado = PONTOS_CALIB if estado_atual == ESTADO_PRE_CALIBRACAO_9P else PONTOS_TESTE
        if estado_atual in (ESTADO_PRE_CALIBRACAO_9P, ESTADO_GRADE_3X3) and indice_ponto_atual < len(pontos_estado):
            alvo_x, _ = pontos_estado[indice_ponto_atual]
            novo_lado = "DIREITA" if alvo_x < MONITOR_WIDTH // 2 else "ESQUERDA"

            if novo_lado != lado_janela_atual:
                posicionar_janelas_flutuantes(novo_lado, NOME_JANELA_CAM, painel_debug)
                lado_janela_atual = novo_lado

        cv2.imshow(NOME_JANELA_CAM, frame)

        if not alinhamento_inicial_feito:
            posicionar_janelas_flutuantes(lado_janela_atual, NOME_JANELA_CAM, painel_debug)
            alinhamento_inicial_feito = True

        if estado_atual != ESTADO_OPERACAO_NORMAL:
            manter_janelas_sobre_calibracao(NOME_JANELA_CALIB, NOME_JANELA_CAM, painel_debug)

        painel_debug.processar_eventos_gui()
        key = ler_tecla_unificada(painel_debug)

        if key == KEY_SAIR:
            running = False
            if atalhos_globais is not None:
                atalhos_globais.parar()
            break
        elif key == KEY_REINICIAR:
            reiniciar_sistema_completo()
        elif key == KEY_CALIBRAR:
            if rosto_detectado and not contagem_ativa:
                offset_yaw = yaw
                offset_pitch = pitch
                offset_iris_x = iris_x_raw
                offset_iris_y = iris_y_raw
                usar_calibracao_9p = False
                resetar_filtros()
                calibracao_realizada = True
                pasta_teste_atual = ""
                print(f"Calibrado para o centro (1 Ponto - Modo: {MODO_RASTREAMENTO})! Pressione 'P' para Calibrar 17 Pontos ou 'ENTER' para validar ({len(PONTOS_TESTE)} pontos).")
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
                    fotos_calibracao_buffer = []
                    fotos_calibracao_limpa_buffer = []
                    pasta_teste_atual = "" 
                    calibrador_novo.limpar()
                    lado_janela_atual = None
                    mouse_control_enabled = False   # cursor parado durante a calibração
                    dwell.resetar()
                    pendentes_calib_novo = []
                    escala_congelada = False        # volta a acompanhar a íris; congela no fim da calibração
                    estado_atual = ESTADO_PRE_CALIBRACAO_9P
                    abrir_janela_calibracao()
                    manter_janelas_sobre_calibracao(NOME_JANELA_CALIB, NOME_JANELA_CAM, painel_debug)
                    print(f"\n[CALIBRAÇÃO DE 17 PONTOS INICIADA - {MODO_RASTREAMENTO}]")
                    print("Siga as setas gigantes ao redor do ponto e o boneco na tela, olhe para a bolinha e aperte ENTER.")
                else:
                    print("Aviso: Rosto não detectado para iniciar a calibração de 17 pontos.")
        elif key == KEY_TROCAR_MODO:
            alternar_modo()
        elif key == KEY_PAINEL_DEBUG:
            painel_debug.alternar_visibilidade()
        elif key in KEYS_ENTER:
            if estado_atual == ESTADO_CALIBRACAO_INICIAL:
                if calibracao_realizada:
                    iniciar_validacao()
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
                    erros_ponto_atual_buffer = []
                    erros_graus_ponto_buffer = []
                    tempo_inicio_ponto = time.time()
                    print(f"\nIniciando captura do Ponto {indice_ponto_atual + 1}/{len(PONTOS_TESTE)}...")
                else:
                    print("Aviso: Rosto não detectado! Posicione-se antes de pressionar ENTER.")
        elif key == KEY_NOVO_TESTE:
            if estado_atual == ESTADO_OPERACAO_NORMAL:
                mouse_control_enabled = False
                estado_atual = ESTADO_CALIBRACAO_INICIAL
                pasta_teste_atual = ""
                dwell.resetar()
                abrir_janela_calibracao()
                posicionar_janelas_flutuantes("ESQUERDA", NOME_JANELA_CAM, painel_debug)
                lado_janela_atual = "ESQUERDA"
                manter_janelas_sobre_calibracao(NOME_JANELA_CALIB, NOME_JANELA_CAM, painel_debug)
                print("\nRetornando para a tela de calibração para iniciar um novo teste...")
        elif key == KEY_TOGGLE_MOUSE:
            alternar_controle_mouse()
        elif key == KEY_TOGGLE_DWELL:
            alternar_dwell()

cap.release()
cv2.destroyAllWindows()
try:
    painel_debug.root.destroy()
except Exception:
    pass