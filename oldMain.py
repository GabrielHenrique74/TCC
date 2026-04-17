import os
import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from sklearn.linear_model import Ridge
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

os.system("cls")

CAMERA_URL = "http://192.168.1.8:4747/video"

# índices da íris no MediaPipe (478 landmarks no total com refine)
IRIS_ESQUERDA = [474, 475, 476, 477]
IRIS_DIREITA  = [469, 470, 471, 472]
# ponto do nariz como referência da cabeça
NARIZ = 1
# pontos conhecidos na tela (onde o usuário vai olhar)
PONTOS_TELA = [
    (0.1, 0.1),   # canto superior esquerdo
    #(0.5, 0.1),   # centro superior
    (0.9, 0.1),   # canto superior direito
    #(0.1, 0.5),   # centro esquerdo
    (0.5, 0.5),   # centro
    #(0.9, 0.5),   # centro direito
    (0.1, 0.9),   # canto inferior esquerdo
    #(0.5, 0.9),   # centro inferior
    (0.9, 0.9),   # canto inferior direito
]

pontos_iris = []    # vai guardar o que o MediaPipe retornou
pontos_tela = []    # vai guardar o ponto correspondente na tela

#Define como o MediaPipe vai rodar.
#VisionTaskRunningMode.IMAGE significa que processa um frame por vez.
#num_faces=1 limita para detectar só um rosto. 
#Os dois False desativam dados extras que não precisamos. '''

options = FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionTaskRunningMode.IMAGE,
    num_faces=1,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False
)

def get_iris_position(frame, landmarker):
    """Retorna posição da íris, cabeça e posição relativa."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    # ← retorna None se não detectar rosto
    if not result.face_landmarks:
        return None, None, None, None, None, None

    landmarks = result.face_landmarks[0]

    iris_x = np.mean([landmarks[i].x for i in IRIS_ESQUERDA + IRIS_DIREITA])
    iris_y = np.mean([landmarks[i].y for i in IRIS_ESQUERDA + IRIS_DIREITA])

    nariz_x = landmarks[NARIZ].x
    nariz_y = landmarks[NARIZ].y

    # posição relativa da íris em relação ao nariz
    rel_x = iris_x - nariz_x
    rel_y = iris_y - nariz_y

    return iris_x, iris_y, nariz_x, nariz_y, rel_x, rel_y

def coletar_calibracao(cap, landmarker, ponto_tela):
    """Mostra o alvo fullscreen, espera 2s e coleta posição da íris."""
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
            # ← agora recebe 6 valores corretamente
            ix, iy, nx, ny, rel_x, rel_y = get_iris_position(frame, landmarker)
            cv2.destroyWindow("Calibracao")
            return ix, iy, nx, ny, rel_x, rel_y

def criar_modelo_calibracao(pontos_iris, pontos_tela):
    """Cria modelo que converte features da íris para posição na tela."""
    iris_array = np.array(pontos_iris)
    tela_array = np.array(pontos_tela)

    modelo_x = Ridge().fit(iris_array, tela_array[:, 0])
    modelo_y = Ridge().fit(iris_array, tela_array[:, 1])

    return modelo_x, modelo_y

def prever_posicao_tela(features, modelo_x, modelo_y):
    """Converte features da íris para posição na tela."""
    entrada = np.array([features])
    tela_x = modelo_x.predict(entrada)[0]
    tela_y = modelo_y.predict(entrada)[0]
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

cap = cv2.VideoCapture(CAMERA_URL)
pontos_iris = []
pontos_tela_coletados = []
modelo_x = modelo_y = None

with FaceLandmarker.create_from_options(options) as landmarker:

    # fase 1 — calibração
    print("Iniciando calibração...")
    for ponto in PONTOS_TELA:
        print(f"Olhe para o ponto {ponto}")

        # ← recebe 6 valores agora
        ix, iy, nx, ny, rel_x, rel_y = coletar_calibracao(cap, landmarker, ponto)

        if ix is not None:
            # ← usa iris + nariz + relativo como features
            pontos_iris.append([ix, iy, nx, ny, rel_x * 10, rel_y * 10])
            pontos_tela_coletados.append(list(ponto))
            print(f"  íris: ({ix:.4f}, {iy:.4f}) | nariz: ({nx:.4f}, {ny:.4f}) | rel: ({rel_x:.4f}, {rel_y:.4f})")
        else:
            print("  rosto não detectado, pulando ponto")

    if len(pontos_iris) >= 3:
        modelo_x, modelo_y = criar_modelo_calibracao(pontos_iris, pontos_tela_coletados)
        print("Calibração concluída!")
    else:
        print("Poucos pontos coletados, calibração falhou")

    # fase 2 — loop principal
    screen_w, screen_h = pyautogui.size()
    smooth_x, smooth_y = 0.5, 0.5
    alpha = 0.15

    cv2.namedWindow("Gaze", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Gaze", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # ← recebe 6 valores
        ix, iy, nx, ny, rel_x, rel_y = get_iris_position(frame, landmarker)

        tela = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)

        if ix is not None and modelo_x is not None:
            features = [ix, iy, nx, ny, rel_x, rel_y]

            # suaviza
            tela_x, tela_y = prever_posicao_tela(features, modelo_x, modelo_y)
            smooth_x = alpha * tela_x + (1 - alpha) * smooth_x
            smooth_y = alpha * tela_y + (1 - alpha) * smooth_y

            quadrante = get_quadrante(smooth_x, smooth_y)

            gaze_px = int(np.clip(smooth_x, 0, 1) * screen_w)
            gaze_py = int(np.clip(smooth_y, 0, 1) * screen_h)

            cv2.circle(tela, (gaze_px, gaze_py), 40, (0, 255, 0), 2)
            cv2.circle(tela, (gaze_px, gaze_py), 5,  (0, 255, 0), -1)
            cv2.putText(tela, f"Quadrante: {quadrante}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Gaze", tela)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()