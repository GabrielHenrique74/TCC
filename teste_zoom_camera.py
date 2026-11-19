"""
Teste de zoom / resolução da webcam (Windows + DirectShow).

Teclas:
  +  / -   : aumenta / diminui o zoom (pelo driver, se suportado; senão, zoom digital)
  0        : zoom 1x
  s        : abre o diálogo de propriedades do driver da câmera (DirectShow)
  q / ESC  : sair
"""
import cv2

INDICE_CAMERA = 0
LARGURA, ALTURA, FPS = 1920, 1080, 30


def zoom_digital(frame, fator, centro=None):
    """Recorta a região central (ou em torno de 'centro') e amplia de volta ao tamanho original.
    NÃO adiciona detalhe real: só amplia pixels que já existiam."""
    if fator <= 1.0:
        return frame
    h, w = frame.shape[:2]
    cw, ch = int(w / fator), int(h / fator)
    cx, cy = centro if centro is not None else (w // 2, h // 2)
    x0 = min(max(0, cx - cw // 2), w - cw)
    y0 = min(max(0, cy - ch // 2), h - ch)
    recorte = frame[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(recorte, (w, h), interpolation=cv2.INTER_LINEAR)


cap = cv2.VideoCapture(INDICE_CAMERA, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit(f"Não foi possível abrir a câmera {INDICE_CAMERA}")

# MJPG antes da resolução: em 1080p o formato YUY2 costuma limitar o FPS
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, LARGURA)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTURA)
cap.set(cv2.CAP_PROP_FPS, FPS)

ok, frame = cap.read()
if not ok:
    raise SystemExit("Falha ao ler o primeiro frame.")

fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
fourcc_txt = "".join(chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4))
print(f"Resolução real: {frame.shape[1]}x{frame.shape[0]} | FPS informado: {cap.get(cv2.CAP_PROP_FPS):.1f} | Formato: {fourcc_txt}")

# ── Verifica se o driver expõe zoom (UVC). Com DirectShow, set() pode retornar True
#    mesmo ignorando o pedido, então a prova é ler o valor de volta.
zoom_inicial = cap.get(cv2.CAP_PROP_ZOOM)
cap.set(cv2.CAP_PROP_ZOOM, zoom_inicial + 10)
zoom_lido = cap.get(cv2.CAP_PROP_ZOOM)
driver_tem_zoom = zoom_lido != zoom_inicial
cap.set(cv2.CAP_PROP_ZOOM, zoom_inicial)
print(f"Zoom pelo driver: {'SUPORTADO' if driver_tem_zoom else 'NÃO suportado'} "
      f"(valor inicial={zoom_inicial}, após set={zoom_lido})")
if not driver_tem_zoom:
    print("-> Usando zoom digital (recorte). Tecla 's' abre as propriedades do driver para conferir.")

zoom_driver = zoom_inicial
fator_digital = 1.0

cv2.namedWindow("Teste de Zoom", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Teste de Zoom", 960, 540)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)

    if not driver_tem_zoom:
        frame = zoom_digital(frame, fator_digital)

    info = (f"Driver zoom: {zoom_driver:.0f}" if driver_tem_zoom else f"Zoom digital: {fator_digital:.1f}x")
    cv2.putText(frame, f"{frame.shape[1]}x{frame.shape[0]} | {info} | +/- 0 s q",
                (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.imshow("Teste de Zoom", frame)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla in (ord('q'), 27):
        break
    elif tecla in (ord('+'), ord('=')):
        if driver_tem_zoom:
            zoom_driver += 10
            cap.set(cv2.CAP_PROP_ZOOM, zoom_driver)
            zoom_driver = cap.get(cv2.CAP_PROP_ZOOM)
        else:
            fator_digital = min(4.0, fator_digital + 0.1)
    elif tecla in (ord('-'), ord('_')):
        if driver_tem_zoom:
            zoom_driver -= 10
            cap.set(cv2.CAP_PROP_ZOOM, zoom_driver)
            zoom_driver = cap.get(cv2.CAP_PROP_ZOOM)
        else:
            fator_digital = max(1.0, fator_digital - 0.1)
    elif tecla == ord('0'):
        if driver_tem_zoom:
            zoom_driver = zoom_inicial
            cap.set(cv2.CAP_PROP_ZOOM, zoom_driver)
        fator_digital = 1.0
    elif tecla == ord('s'):
        cap.set(cv2.CAP_PROP_SETTINGS, 1)   # diálogo nativo do driver (só DirectShow)

cap.release()
cv2.destroyAllWindows()