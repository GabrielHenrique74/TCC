"""
Detecção automática do hardware usado pelo gaze tracker.

  • DPI do Windows: coloca o processo em modo "DPI-aware" para que pyautogui, OpenCV e Tk
    trabalhem em pixels físicos da tela (sem isso, com escala 125%/150% os alvos da
    calibração e o cursor podem ficar em sistemas de coordenadas diferentes).
  • Tela: tamanho físico (mm) lido do EDID do monitor principal, com verificação de sanidade.
  • Câmera: negocia MJPG + a maior resolução que entrega o FPS mínimo, mede o FPS real,
    e opcionalmente trava exposição/foco (desfaz se o brilho mudar demais).
  • Intrínsecos: carrega a calibração feita com calibrar_camera.py (focal real + distorção).

Depende de numpy e opencv. As partes Win32 falham de forma silenciosa em outros sistemas.
"""
from dataclasses import dataclass, asdict
from datetime import datetime
import ctypes
import json
import math
import os
import sys
import time

import cv2
import numpy as np

EH_WINDOWS = sys.platform.startswith("win")


# =========================================================================
# DPI
# =========================================================================

def ativar_dpi_awareness():
    """Chame ANTES de importar pyautogui e de criar qualquer janela. Devolve o modo obtido."""
    if not EH_WINDOWS:
        return "n/a (não é Windows)"
    try:
        # 2 = PROCESS_PER_MONITOR_DPI_AWARE
        if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:
            return "per-monitor"
    except Exception:
        pass
    try:
        if ctypes.windll.user32.SetProcessDPIAware():
            return "system"
    except Exception:
        pass
    return "já definido / indisponível"


def escala_dpi_windows():
    """Fator de escala do Windows (1.0 = 100%, 1.25 = 125%...). Só informativo."""
    if not EH_WINDOWS:
        return 1.0
    try:
        hdc = ctypes.windll.user32.GetDC(0)
        dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)  # LOGPIXELSX
        ctypes.windll.user32.ReleaseDC(0, hdc)
        return dpi / 96.0
    except Exception:
        return 1.0


# =========================================================================
# TELA (EDID)
# =========================================================================

@dataclass
class InfoTela:
    largura_px: int
    altura_px: int
    largura_mm: float
    altura_mm: float
    fonte: str

    @property
    def diagonal_pol(self):
        return math.hypot(self.largura_mm, self.altura_mm) / 25.4

    @property
    def px_por_mm(self):
        """Média dos dois eixos (pixels quadrados ⇒ praticamente iguais)."""
        return 0.5 * (self.largura_px / self.largura_mm + self.altura_px / self.altura_mm)

    def resumo(self):
        return (f"{self.largura_px}x{self.altura_px} px | {self.largura_mm:.0f}x{self.altura_mm:.0f} mm "
                f"({self.diagonal_pol:.1f}\") | fonte: {self.fonte}")


def tamanho_mm_do_edid(edid):
    """Extrai (largura_mm, altura_mm) de um bloco EDID. Prefere o descritor de timing
    detalhado (resolução de 1 mm); cai para o campo em cm do cabeçalho se necessário."""
    if edid is None or len(edid) < 128 or bytes(edid[:8]) != b"\x00\xff\xff\xff\xff\xff\xff\x00":
        return None
    e = bytes(edid)

    # Descritor de timing detalhado nº 1 (offset 54): pixel clock != 0 ⇒ é um timing
    if e[54] | e[55]:
        largura = e[66] | ((e[68] & 0xF0) << 4)
        altura = e[67] | ((e[68] & 0x0F) << 8)
        if largura > 0 and altura > 0:
            return float(largura), float(altura)

    if e[21] > 0 and e[22] > 0:
        return float(e[21] * 10), float(e[22] * 10)
    return None


def _ler_edid_monitor_principal():
    """Lê o EDID do monitor conectado ao adaptador principal (registro do Windows)."""
    if not EH_WINDOWS:
        return None
    try:
        import winreg
        from ctypes import wintypes

        class DISPLAY_DEVICEW(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("DeviceName", wintypes.WCHAR * 32),
                ("DeviceString", wintypes.WCHAR * 128),
                ("StateFlags", wintypes.DWORD),
                ("DeviceID", wintypes.WCHAR * 128),
                ("DeviceKey", wintypes.WCHAR * 128),
            ]

        DISPLAY_DEVICE_PRIMARY_DEVICE = 0x4
        EDD_GET_DEVICE_INTERFACE_NAME = 0x1
        user32 = ctypes.windll.user32

        adaptador = None
        i = 0
        while True:
            dd = DISPLAY_DEVICEW()
            dd.cb = ctypes.sizeof(dd)
            if not user32.EnumDisplayDevicesW(None, i, ctypes.byref(dd), 0):
                break
            if dd.StateFlags & DISPLAY_DEVICE_PRIMARY_DEVICE:
                adaptador = dd.DeviceName
                break
            i += 1
        if adaptador is None:
            return None

        mon = DISPLAY_DEVICEW()
        mon.cb = ctypes.sizeof(mon)
        if not user32.EnumDisplayDevicesW(adaptador, 0, ctypes.byref(mon), EDD_GET_DEVICE_INTERFACE_NAME):
            return None

        # Ex.: \\?\DISPLAY#GSM5B09#5&2a1b8e6&0&UID4352#{e6f07b5f-...}
        partes = mon.DeviceID.replace("\\\\?\\", "").split("#")
        if len(partes) < 3:
            return None
        chave = rf"SYSTEM\CurrentControlSet\Enum\{partes[0]}\{partes[1]}\{partes[2]}\Device Parameters"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, chave) as k:
            edid, _ = winreg.QueryValueEx(k, "EDID")
        return bytes(edid)
    except Exception:
        return None


def _tamanho_plausivel(largura_px, altura_px, largura_mm, altura_mm):
    """Rejeita valores típicos de TV/projetor (ex.: 1600x900 mm genérico) ou corrompidos."""
    if largura_mm <= 0 or altura_mm <= 0:
        return False
    diag_pol = math.hypot(largura_mm, altura_mm) / 25.4
    if not (10.0 <= diag_pol <= 65.0):
        return False
    aspecto_px = largura_px / altura_px
    aspecto_mm = largura_mm / altura_mm
    return abs(aspecto_mm / aspecto_px - 1.0) < 0.08


def detectar_tela(largura_px, altura_px, largura_mm_manual=None, altura_mm_manual=None,
                  diagonal_pol_fallback=34.0):
    """Ordem: valores manuais → EDID do monitor principal → diagonal de fallback
    (com a proporção tirada da própria resolução, assumindo pixels quadrados)."""
    if largura_mm_manual and altura_mm_manual:
        return InfoTela(largura_px, altura_px, float(largura_mm_manual), float(altura_mm_manual), "manual")

    tam = tamanho_mm_do_edid(_ler_edid_monitor_principal())
    if tam and _tamanho_plausivel(largura_px, altura_px, *tam):
        return InfoTela(largura_px, altura_px, tam[0], tam[1], "EDID")

    diag_mm = diagonal_pol_fallback * 25.4
    h_por_w = altura_px / largura_px
    largura_mm = diag_mm / math.sqrt(1.0 + h_por_w ** 2)
    motivo = "EDID inválido/indisponível" if tam is None else f"EDID implausível ({tam[0]:.0f}x{tam[1]:.0f} mm)"
    return InfoTela(largura_px, altura_px, round(largura_mm, 1), round(largura_mm * h_por_w, 1),
                    f"fallback {diagonal_pol_fallback:.0f}\" ({motivo})")


# =========================================================================
# CÂMERA
# =========================================================================

@dataclass
class InfoCamera:
    fonte: str
    largura: int
    altura: int
    fps_medido: float
    fourcc: str
    exposicao: str
    foco: str
    resolucoes_testadas: list

    def resumo(self):
        return (f"{self.largura}x{self.altura} @ {self.fps_medido:.1f} fps ({self.fourcc}) | "
                f"exposição: {self.exposicao} | foco: {self.foco}")


def _fourcc_str(cap):
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    s = "".join(chr((v >> 8 * i) & 0xFF) for i in range(4))
    return s if s.isprintable() and s.strip() else "?"


def _medir_fps(cap, n_aquecer=6, n_medir=24, timeout_s=4.0):
    for _ in range(n_aquecer):
        cap.read()
    t0 = time.perf_counter()
    ok = 0
    for _ in range(n_medir):
        r, _ = cap.read()
        ok += int(r)
        if time.perf_counter() - t0 > timeout_s:
            break
    dt = time.perf_counter() - t0
    return ok / dt if (dt > 0 and ok > 0) else 0.0


def _brilho_medio(cap, n=6):
    vals = []
    for _ in range(n):
        r, f = cap.read()
        if r:
            vals.append(float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()))
    return float(np.mean(vals)) if vals else 0.0


def _aplicar_modo(cap, largura, altura, fps):
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # antes da resolução
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, largura)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, altura)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def _travar_exposicao_e_foco(cap, tempo_estabilizar_s=1.5, tolerancia_brilho=0.30):
    """Deixa a exposição automática estabilizar, trava no valor atual e confere se o brilho
    se manteve. Se mudou demais (driver ignora o valor lido), volta para o automático."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < tempo_estabilizar_s:
        cap.read()

    estado_exp = "automática"
    brilho_antes = _brilho_medio(cap)
    valor_exp = cap.get(cv2.CAP_PROP_EXPOSURE)
    try:
        if cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25):      # DirectShow: 0.25 = manual
            cap.set(cv2.CAP_PROP_EXPOSURE, valor_exp)
            brilho_depois = _brilho_medio(cap, n=10)
            if brilho_antes > 1 and abs(brilho_depois - brilho_antes) / brilho_antes <= tolerancia_brilho:
                estado_exp = f"travada ({valor_exp:g})"
            else:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)   # volta ao automático
                estado_exp = (f"automática (trava revertida: brilho {brilho_antes:.0f}→{brilho_depois:.0f})")
    except Exception:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)

    estado_foco = "automático"
    try:
        if cap.set(cv2.CAP_PROP_AUTOFOCUS, 0):
            estado_foco = "travado"
    except Exception:
        pass
    return estado_exp, estado_foco


def abrir_camera(fonte, resolucoes=((1920, 1080), (1280, 720), (640, 480)), fps_desejado=30,
                 fps_minimo=24.0, travar_exposicao=True, log=print):
    """Abre a câmera e escolhe automaticamente a MAIOR resolução da lista que a câmera
    realmente aceita e entrega com FPS ≥ fps_minimo (medido, não o valor anunciado).
    Se nenhuma atingir o mínimo (pouca luz costuma derrubar o FPS), usa a de maior FPS."""
    eh_indice = isinstance(fonte, int)
    if eh_indice and EH_WINDOWS:
        cap = cv2.VideoCapture(fonte, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(fonte)
    if not cap.isOpened():
        return None, None

    testadas = []
    if not eh_indice:
        # Stream de rede: não há negociação; só reduz a latência do buffer
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = _medir_fps(cap)
        info = InfoCamera(str(fonte), int(cap.get(3)), int(cap.get(4)), fps, _fourcc_str(cap),
                          "n/a (stream)", "n/a (stream)", testadas)
        return cap, info

    log("[Câmera] Negociando resolução/FPS (alguns segundos)...")
    escolhida = None
    for (lw, lh) in resolucoes:
        obtida = _aplicar_modo(cap, lw, lh, fps_desejado)
        if obtida != (lw, lh):
            testadas.append({"pedida": [lw, lh], "obtida": list(obtida), "fps": None})
            log(f"  {lw}x{lh}: não suportada (câmera entregou {obtida[0]}x{obtida[1]})")
            continue
        fps = _medir_fps(cap)
        testadas.append({"pedida": [lw, lh], "obtida": list(obtida), "fps": round(fps, 1)})
        log(f"  {lw}x{lh}: {fps:.1f} fps medidos")
        if fps >= fps_minimo:
            escolhida = (lw, lh)
            break

    if escolhida is None:
        validas = [t for t in testadas if t["fps"]]
        if validas:
            melhor = max(validas, key=lambda t: (t["fps"], t["obtida"][0]))
            escolhida = tuple(melhor["obtida"])
            log(f"  Nenhuma resolução atingiu {fps_minimo:.0f} fps (pouca luz?). Usando {escolhida[0]}x{escolhida[1]}.")
        else:
            escolhida = (int(cap.get(3)), int(cap.get(4)))

    if (int(cap.get(3)), int(cap.get(4))) != escolhida:
        _aplicar_modo(cap, escolhida[0], escolhida[1], fps_desejado)

    exp, foco = ("automática", "automático")
    if travar_exposicao:
        exp, foco = _travar_exposicao_e_foco(cap)

    fps_final = _medir_fps(cap, n_aquecer=2, n_medir=20)
    info = InfoCamera(f"índice {fonte}", int(cap.get(3)), int(cap.get(4)), fps_final,
                      _fourcc_str(cap), exp, foco, testadas)
    return cap, info


# =========================================================================
# INTRÍNSECOS DA CÂMERA
# =========================================================================

@dataclass
class Intrinsecos:
    K: np.ndarray
    dist: np.ndarray
    fonte: str
    rms_px: float = None

    @property
    def fx(self):
        return float(self.K[0, 0])

    def fov_horizontal_graus(self, largura):
        return math.degrees(2 * math.atan(largura / (2 * self.fx)))

    def resumo(self, largura):
        rms = f", RMS {self.rms_px:.2f}px" if self.rms_px is not None else ""
        return f"fx={self.fx:.0f}px (FOV horiz. {self.fov_horizontal_graus(largura):.0f}°) | {self.fonte}{rms}"


def intrinsecos_estimados(largura, altura):
    """Mesmo chute do script original: focal = largura (≈53° de FOV horizontal), sem distorção."""
    K = np.array([[largura, 0, largura / 2], [0, largura, altura / 2], [0, 0, 1]], dtype=np.float64)
    return Intrinsecos(K, np.zeros((5, 1)), "estimado (f = largura; rode calibrar_camera.py)")


def salvar_intrinsecos(caminho, largura, altura, K, dist, rms_px, n_vistas):
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump({
            "largura": int(largura), "altura": int(altura),
            "K": np.asarray(K).tolist(), "dist": np.asarray(dist).ravel().tolist(),
            "rms_px": float(rms_px), "n_vistas": int(n_vistas),
            "frame_espelhado": True,
            "data": datetime.now().isoformat(timespec="seconds"),
        }, f, indent=2)


def carregar_intrinsecos(caminho, largura, altura, log=print):
    """Usa a calibração salva se bater com a resolução atual. Se só a escala mudou (mesma
    proporção), reescala K. Se a proporção mudou, o sensor pode estar recortado de outro
    jeito — aí a calibração não vale e volta para a estimativa."""
    if not caminho or not os.path.exists(caminho):
        return intrinsecos_estimados(largura, altura)
    try:
        with open(caminho, encoding="utf-8") as f:
            d = json.load(f)
        K = np.array(d["K"], dtype=np.float64)
        dist = np.array(d["dist"], dtype=np.float64).reshape(-1, 1)
        lw, lh = int(d["largura"]), int(d["altura"])
        rms = d.get("rms_px")
    except Exception as e:
        log(f"[Intrínsecos] Arquivo {caminho} ilegível ({e}). Usando estimativa.")
        return intrinsecos_estimados(largura, altura)

    if (lw, lh) == (largura, altura):
        return Intrinsecos(K, dist, f"calibrado ({os.path.basename(caminho)})", rms)

    if abs((lw / lh) / (largura / altura) - 1.0) < 0.01:
        s = largura / lw
        K2 = K.copy()
        K2[0, :] *= s
        K2[1, :] *= s
        K2[2, :] = [0, 0, 1]
        log(f"[Intrínsecos] Calibração feita em {lw}x{lh}; reescalada para {largura}x{altura}.")
        return Intrinsecos(K2, dist, f"calibrado em {lw}x{lh}, reescalado", rms)

    log(f"[Intrínsecos] Calibração feita em {lw}x{lh} (outra proporção) não vale para "
        f"{largura}x{altura}. Recalibre nessa resolução. Usando estimativa.")
    return intrinsecos_estimados(largura, altura)


def metadados_dict(tela, camera, intr, **extras):
    """Tudo o que é relevante para reproduzir/analisar uma sessão, num dict serializável."""
    d = {
        "tela": {**asdict(tela), "diagonal_pol": round(tela.diagonal_pol, 2), "px_por_mm": round(tela.px_por_mm, 4)},
        "camera": asdict(camera) if camera is not None else None,
        "intrinsecos": {
            "fonte": intr.fonte, "rms_px": intr.rms_px,
            "K": intr.K.tolist(), "dist": intr.dist.ravel().tolist(),
        } if intr is not None else None,
        "escala_dpi_windows": escala_dpi_windows(),
    }
    d.update(extras)
    return d
