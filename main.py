import os
import cv2
import mediapipe as mp
import numpy as np
import pyautogui
# from sklearn.linear_model import LinearRegression
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

os.system("cls")

CAMERA_URL   = "http://192.168.0.133:4747/video"
NARIZ        = 1
QUEIXO       = 152
AMPLIFICACAO = 15  # ← ajuste aqui para testar valores diferentes
ALPHA        = 0.10  # ← suavização do movimento (0.1 = mais suave, 0.3 = mais rápido)

# Índices dos cantos dos olhos (MediaPipe Face Mesh)
OLHO_ESQ_INTERNO = 133
OLHO_ESQ_EXTERNO = 33
OLHO_ESQ_TOPO    = 159
OLHO_ESQ_BASE    = 145

OLHO_DIR_INTERNO = 362
OLHO_DIR_EXTERNO = 263
OLHO_DIR_TOPO    = 386
OLHO_DIR_BASE    = 374

# Centros das íris
IRIS_ESQ = 468
IRIS_DIR = 473

PESO_IRIS = 3.0  # ← íris terá 3x mais influência que nariz

PONTOS_TELA = [
    (0, 0),  # canto superior esquerdo
    (1, 0),  # canto superior direito
    (0.5, 0.5),  # centro
    (0, 1),  # canto inferior esquerdo
    (1, 1),  # canto inferior direito
]

options = FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionTaskRunningMode.IMAGE,
    num_faces=1,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False
)

def get_iris_relativa(landmarks):
    """
    Calcula a posição da íris relativa ao contorno de cada olho.
    Retorna valores entre 0.0 e 1.0 (média dos dois olhos).
    0.5, 0.5 = olhando para o centro.
    """
    # --- olho esquerdo ---
    esq_interno = landmarks[OLHO_ESQ_INTERNO]
    esq_externo = landmarks[OLHO_ESQ_EXTERNO]
    esq_topo    = landmarks[OLHO_ESQ_TOPO]
    esq_base    = landmarks[OLHO_ESQ_BASE]
    iris_esq    = landmarks[IRIS_ESQ]

    largura_esq = esq_externo.x - esq_interno.x
    altura_esq  = esq_base.y   - esq_topo.y

    iris_esq_x = (iris_esq.x - esq_interno.x) / (largura_esq + 1e-6)
    iris_esq_y = (iris_esq.y - esq_topo.y)    / (altura_esq  + 1e-6)

    # --- olho direito ---
    dir_interno = landmarks[OLHO_DIR_INTERNO]
    dir_externo = landmarks[OLHO_DIR_EXTERNO]
    dir_topo    = landmarks[OLHO_DIR_TOPO]
    dir_base    = landmarks[OLHO_DIR_BASE]
    iris_dir    = landmarks[IRIS_DIR]

    largura_dir = dir_externo.x - dir_interno.x
    altura_dir  = dir_base.y   - dir_topo.y

    iris_dir_x = (iris_dir.x - dir_interno.x) / (largura_dir + 1e-6)
    iris_dir_y = (iris_dir.y - dir_topo.y)    / (altura_dir  + 1e-6)

    iris_esq_x = (iris_esq.x - esq_interno.x) / (largura_esq + 1e-6)
    iris_esq_y = (iris_esq.y - esq_topo.y)    / (altura_esq  + 1e-6)

    media_x = (iris_esq_x + iris_dir_x) / 2
    media_y = (iris_esq_y + iris_dir_y) / 2

    # ← inverte Y: olhar para baixo = valor maior (intuitivo)
    return media_x, 1.0 - media_y
    # Média dos dois olhos
    media_x = (iris_esq_x + iris_dir_x) / 2
    media_y = (iris_esq_y + iris_dir_y) / 2

    return media_x, media_y

def get_posicao(frame, landmarker):
    """Retorna posição do nariz, inclinação da cabeça e posição relativa da íris."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return None, None, None, None, None

    landmarks    = result.face_landmarks[0]
    nariz_x      = landmarks[NARIZ].x
    nariz_y      = landmarks[NARIZ].y
    inclinacao_y = landmarks[QUEIXO].y - landmarks[NARIZ].y

    # Íris relativa ao contorno do olho
    iris_x, iris_y = get_iris_relativa(landmarks)

    return nariz_x, nariz_y, inclinacao_y, iris_x * PESO_IRIS, iris_y * PESO_IRIS

def coletar_calibracao(cap, landmarker, ponto_tela):
    """Mostra o alvo fullscreen, espera 2s e coleta posição do nariz + íris."""
    screen_w, screen_h = pyautogui.size()
    alvo_x = int(ponto_tela[0] * screen_w)
    alvo_y = int(ponto_tela[1] * screen_h)

    cv2.namedWindow("Calibracao", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Calibracao", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    inicio = cv2.getTickCount()
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        frame = cv2.flip(frame, 1)

        tela = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
        cv2.circle(tela, (alvo_x, alvo_y), 20, (0, 255, 0), -1)
        cv2.circle(tela, (alvo_x, alvo_y), 25, (255, 255, 255), 2)
        cv2.putText(tela, "Olhe para o ponto verde e aguarde",
                    (screen_w//2 - 300, screen_h - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Calibracao", tela)
        cv2.waitKey(1)

        tempo = (cv2.getTickCount() - inicio) / cv2.getTickFrequency()
        if tempo >= 2.0:
            nx, ny, inc, iris_x, iris_y = get_posicao(frame, landmarker)
            cv2.destroyWindow("Calibracao")
            return nx, ny, inc, iris_x, iris_y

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

# ── programa principal ──────────────────────────────────────────

screen_w, screen_h = pyautogui.size()
cap = cv2.VideoCapture(CAMERA_URL)
pontos_nariz = []
pontos_tela_coletados = []
modelo_x = modelo_y = medias = None

with FaceLandmarker.create_from_options(options) as landmarker:

    # fase 1 — calibração
    print("Iniciando calibração...")
    print(f"Amplificação: {AMPLIFICACAO} | Alpha: {ALPHA}")
    for ponto in PONTOS_TELA:
        print(f"Olhe para o ponto {ponto}")
        nx, ny, inc, iris_x, iris_y = coletar_calibracao(cap, landmarker, ponto)

        if nx is not None:
            pontos_nariz.append([nx, ny, inc, iris_x, iris_y])  # 5 features
            pontos_tela_coletados.append(list(ponto))
            print(f"  nariz: ({nx:.4f}, {ny:.4f}) | inc: {inc:.4f} | íris: ({iris_x:.4f}, {iris_y:.4f})")
        else:
            print("  rosto não detectado, pulando ponto")

    if len(pontos_nariz) >= 3:
        modelo_x, modelo_y, medias = criar_modelo_calibracao(pontos_nariz, pontos_tela_coletados)
        print("Calibração concluída!")
    else:
        print("Poucos pontos coletados, calibração falhou")

    # fase 2 — loop principal
    smooth_x, smooth_y = 0.5, 0.5

    cv2.namedWindow("Gaze", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Gaze", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        frame = cv2.flip(frame, 1)
        nx, ny, inc, iris_x, iris_y = get_posicao(frame, landmarker)

        tela = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)

        if nx is not None and modelo_x is not None:
            tela_x, tela_y = prever_posicao_tela(
                nx, ny, inc, iris_x, iris_y, modelo_x, modelo_y, medias
            )

            smooth_x = ALPHA * tela_x + (1 - ALPHA) * smooth_x
            smooth_y = ALPHA * tela_y + (1 - ALPHA) * smooth_y

            quadrante = get_quadrante(smooth_x, smooth_y)

            gaze_px = int(smooth_x * screen_w)
            gaze_py = int(smooth_y * screen_h)

            cv2.circle(tela, (gaze_px, gaze_py), 40, (0, 255, 0), 2)
            cv2.circle(tela, (gaze_px, gaze_py), 5,  (0, 255, 0), -1)
            cv2.putText(tela, f"Quadrante: {quadrante}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(tela, f"nariz: ({nx:.3f}, {ny:.3f})",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(tela, f"iris:  ({iris_x:.3f}, {iris_y:.3f})",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(tela, f"amp: {AMPLIFICACAO} | alpha: {ALPHA}",
                        (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Gaze", tela)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()