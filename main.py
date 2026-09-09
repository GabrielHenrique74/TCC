import cv2
import json
import math
import os
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =====================================================================
# 1. CONFIGURAÇÕES DA TELA E ARQUIVO DE CONFIGURAÇÃO
# =====================================================================
SCREEN_WIDTH_PX = 3440
SCREEN_HEIGHT_PX = 1440
SCREEN_INCHES = 34.0
CONFIG_FILE = "calibration.json"

<<<<<<< HEAD
def calcular_dimensoes_tela(largura_px, altura_px, polegadas):
    diagonal_mm = polegadas * 25.4
    aspect_ratio = largura_px / altura_px
    altura_mm = diagonal_mm / math.sqrt(aspect_ratio**2 + 1)
    largura_mm = altura_mm * aspect_ratio
    return largura_mm, altura_mm
=======
CAMERA_URL   = "http://192.168.10.127:4747/video"
NARIZ        = 1
QUEIXO       = 152
AMPLIFICACAO = 15  # ← ajuste aqui para testar valores diferentes
ALPHA        = 0.10  # ← suavização do movimento (0.1 = mais suave, 0.3 = mais rápido)
>>>>>>> 35f38341748290b0159ed019bcd1873ef662c194

SCREEN_WIDTH_MM, SCREEN_HEIGHT_MM = calcular_dimensoes_tela(
    SCREEN_WIDTH_PX, SCREEN_HEIGHT_PX, SCREEN_INCHES
)

camera_offset_x_mm = 0.0
camera_offset_y_mm = 0.0

if os.path.exists(CONFIG_FILE):
    try:
        with open(CONFIG_FILE, 'r') as f:
            data = json.load(f)
            camera_offset_x_mm = data.get("offset_x_mm", 0.0)
            camera_offset_y_mm = data.get("offset_y_mm", 0.0)
    except Exception as e:
        print(f"Erro ao ler {CONFIG_FILE}: {e}")

# =====================================================================
# 2. MODELO 3D PADRÃO E EIXOS DE VISUALIZAÇÃO
# =====================================================================
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),             # Ponta do nariz (1)
    (0.0, -330.0, -65.0),        # Queixo (152)
    (-225.0, 170.0, -135.0),     # Canto olho esquerdo (33)
    (225.0, 170.0, -135.0),      # Canto olho direito (263)
    (-150.0, -150.0, -125.0),    # Canto boca esquerda (61)
    (150.0, -150.0, -125.0)      # Canto boca direita (291)
], dtype=np.float64)

LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

AXIS_3D = np.array([
    [100.0, 0.0, 0.0],    # Eixo X (Vermelho)
    [0.0, 100.0, 0.0],    # Eixo Y (Verde)
    [0.0, 0.0, 300.0]     # Eixo Z (Gaze Ray - Ciano)
], dtype=np.float64)

base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

# =====================================================================
# 3. FUNÇÕES DE CÁLCULO E CALIBRAÇÃO DINÂMICA
# =====================================================================
def estimar_intersecao_bruta_mm(frame, detector_inst):
    """Calcula a interseção 3D bruta para ser usada durante a calibração."""
    img_h, img_w, _ = frame.shape
    camera_matrix = np.array([
        [img_w, 0, img_w / 2],
        [0, img_w, img_h / 2],
        [0, 0, 1]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector_inst.detect(mp_image)

    if not detection_result.face_landmarks:
        return None

    face_landmarks = detection_result.face_landmarks[0]
    image_points_2d = np.array([
        (face_landmarks[lm_id].x * img_w, face_landmarks[lm_id].y * img_h) 
        for lm_id in LANDMARK_IDS
    ], dtype=np.float64)

    success, rot_vec, trans_vec = cv2.solvePnP(
        MODEL_POINTS_3D, image_points_2d, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )

    if success:
        rot_mat, _ = cv2.Rodrigues(rot_vec)
        gaze_dir_world = np.dot(rot_mat, np.array([0.0, 0.0, 1.0]))
        cam_pos_world = trans_vec.reshape(3)
        if gaze_dir_world[2] != 0:
            t = -cam_pos_world[2] / gaze_dir_world[2]
            return cam_pos_world + t * gaze_dir_world
    return None

def executar_calibracao_dinamica(cap, detector_inst):
    global camera_offset_x_mm, camera_offset_y_mm
    cv2.namedWindow("Calibracao", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Calibracao", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    amostras_x, amostras_y = [], []
    frames_necessarios = 60
    center_x, center_y = SCREEN_WIDTH_PX // 2, SCREEN_HEIGHT_PX // 2

    while len(amostras_x) < frames_necessarios:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)

        canvas = np.zeros((SCREEN_HEIGHT_PX, SCREEN_WIDTH_PX, 3), dtype=np.uint8)
        progresso = int((len(amostras_x) / frames_necessarios) * 100)
        
        cv2.circle(canvas, (center_x, center_y), 25, (0, 0, 255), -1)
        cv2.circle(canvas, (center_x, center_y), 5, (255, 255, 255), -1)
        cv2.putText(canvas, f"Olhe para o alvo: {progresso}%", (center_x - 150, center_y - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        ponto = estimar_intersecao_bruta_mm(frame, detector_inst)
        if ponto is not None:
            amostras_x.append(ponto[0])
            amostras_y.append(ponto[1])
            cv2.circle(canvas, (center_x, center_y), 25, (0, 255, 0), -1)

        cv2.imshow("Calibracao", canvas)
        if cv2.waitKey(1) & 0xFF == 27: break

    cv2.destroyWindow("Calibracao")

    if len(amostras_x) >= frames_necessarios:
        camera_offset_x_mm = float(np.mean(amostras_x))
        camera_offset_y_mm = float(np.mean(amostras_y))
        with open(CONFIG_FILE, 'w') as f:
            json.dump({"offset_x_mm": camera_offset_x_mm, "offset_y_mm": camera_offset_y_mm}, f)

# =====================================================================
# 4. LOOP PRINCIPAL
# =====================================================================
url = 'http://192.168.1.7:4747/video'
cap = cv2.VideoCapture(url)

if not os.path.exists(CONFIG_FILE) and cap.isOpened():
    executar_calibracao_dinamica(cap, detector)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    img_h, img_w, _ = frame.shape

    camera_matrix = np.array([[img_w, 0, img_w / 2], [0, img_w, img_h / 2], [0, 0, 1]], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    res = detector.detect(mp_image)

    if res.face_landmarks:
        lms = res.face_landmarks[0]
        pts_2d = np.array([(lms[i].x * img_w, lms[i].y * img_h) for i in LANDMARK_IDS], dtype=np.float64)

        success, rot_vec, trans_vec = cv2.solvePnP(
            MODEL_POINTS_3D, pts_2d, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )

        if success:
            # --- Visualização 3D (Eixos e Gaze Ray) ---
            nose_2d, _ = cv2.projectPoints(np.array([(0.0, 0.0, 0.0)]), rot_vec, trans_vec, camera_matrix, dist_coeffs)
            axis_2d, _ = cv2.projectPoints(AXIS_3D, rot_vec, trans_vec, camera_matrix, dist_coeffs)

            p_nariz = (int(nose_2d[0][0][0]), int(nose_2d[0][0][1]))
            p_z = (int(axis_2d[2][0][0]), int(axis_2d[2][0][1]))

            cv2.arrowedLine(frame, p_nariz, p_z, (255, 255, 0), 3, tipLength=0.2)
            cv2.line(frame, p_nariz, (int(axis_2d[0][0][0]), int(axis_2d[0][0][1])), (0, 0, 255), 2)
            cv2.line(frame, p_nariz, (int(axis_2d[1][0][0]), int(axis_2d[1][0][1])), (0, 255, 0), 2)

            for pt in pts_2d:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 3, (0, 255, 255), -1)

            # --- Projeção na Tela com Offset ---
            rot_mat, _ = cv2.Rodrigues(rot_vec)
            gaze_world = np.dot(rot_mat, np.array([0.0, 0.0, 1.0]))
            cam_pos = trans_vec.reshape(3)

            if gaze_world[2] != 0:
                t = -cam_pos[2] / gaze_world[2]
                intersection = cam_pos + t * gaze_world

                x_mm = intersection[0] - camera_offset_x_mm
                y_mm = intersection[1] - camera_offset_y_mm

                x_px = int(((x_mm + (SCREEN_WIDTH_MM / 2)) / SCREEN_WIDTH_MM) * SCREEN_WIDTH_PX)
                y_px = int((((SCREEN_HEIGHT_MM / 2) - y_mm) / SCREEN_HEIGHT_MM) * SCREEN_HEIGHT_PX)

                x_px = max(0, min(SCREEN_WIDTH_PX, x_px))
                y_px = max(0, min(SCREEN_HEIGHT_PX, y_px))

                cv2.putText(frame, f"Tela: ({x_px}, {y_px})", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(frame, "Pressione 'C' para calibrar | 'Q' para sair", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imshow('Eye Tracker 3D', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'): break
    elif key == ord('c'): executar_calibracao_dinamica(cap, detector)

cap.release()
cv2.destroyAllWindows()