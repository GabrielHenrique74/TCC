"""
Calibração dos intrínsecos da webcam (focal real + distorção da lente) com tabuleiro de xadrez.

Faça UMA vez por câmera (e de novo se trocar a resolução/proporção usada pelo main.py).
O resultado vai para camera_intrinsecos.json, que o main.py carrega sozinho.

Como usar:
  1. Rode:  python calibrar_camera.py
     Na primeira vez ele gera "tabuleiro_calibracao.png". Imprima em folha A4 SEM
     "ajustar à página" distorcendo, ou abra no celular/tablet com o brilho alto.
     (O tamanho real dos quadrados não importa para os intrínsecos.)
  2. Cole a folha numa superfície rígida e plana (papelão, livro). Papel ondulado estraga.
  3. Mostre o tabuleiro para a câmera em várias posições: cantos e bordas da imagem,
     perto e longe, inclinado ~30° para os lados e para cima/baixo.
     A captura é AUTOMÁTICA quando o tabuleiro é detectado numa posição nova.
  4. Com 20+ vistas ele calibra sozinho (ou aperte C com pelo menos 10). Q sai.

Usa a MESMA negociação de resolução do main.py e espelha o quadro do mesmo jeito,
para que os parâmetros valham exatamente para as imagens que o rastreador processa.
"""
import os
import sys
import time

import cv2
import numpy as np

import hardware_auto

hardware_auto.ativar_dpi_awareness()

# ─── CONFIGURAÇÃO (deixe igual ao main.py) ───────────────────────────────
CAMERA_URL = 0
CAMERA_RESOLUCOES = [(1920, 1080), (1280, 720), (640, 480)]
CAMERA_FPS_DESEJADO = 30
CAMERA_FPS_MINIMO = 24
ARQUIVO_SAIDA = "camera_intrinsecos.json"
ARQUIVO_TABULEIRO = "tabuleiro_calibracao.png"

CANTOS_INTERNOS = (9, 6)     # cantos internos (colunas, linhas) => tabuleiro de 10x7 casas
VISTAS_ALVO = 22
VISTAS_MINIMAS = 10
INTERVALO_MIN_S = 0.7        # entre capturas automáticas
NOVIDADE_MIN = 0.07          # deslocamento médio mínimo (fração da largura) p/ ser "vista nova"


def gerar_tabuleiro(caminho, cantos=CANTOS_INTERNOS, casa_px=180, margem_px=120):
    cols, lins = cantos[0] + 1, cantos[1] + 1
    img = np.full((lins * casa_px + 2 * margem_px, cols * casa_px + 2 * margem_px), 255, np.uint8)
    for r in range(lins):
        for c in range(cols):
            if (r + c) % 2 == 0:
                y0, x0 = margem_px + r * casa_px, margem_px + c * casa_px
                img[y0:y0 + casa_px, x0:x0 + casa_px] = 0
    cv2.imwrite(caminho, img)


def pontos_objeto(cantos=CANTOS_INTERNOS):
    obj = np.zeros((cantos[0] * cantos[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:cantos[0], 0:cantos[1]].T.reshape(-1, 2)
    return obj


def detectar_cantos(cinza, cantos=CANTOS_INTERNOS):
    """Detector "SB" (mais robusto e já subpixel) com fallback para o clássico."""
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, pts = cv2.findChessboardCornersSB(
            cinza, cantos, flags=cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if ok:
            return pts.reshape(-1, 1, 2).astype(np.float32)
    ok, pts = cv2.findChessboardCorners(
        cinza, cantos, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    )
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    return cv2.cornerSubPix(cinza, pts, (11, 11), (-1, -1), crit)


def eh_vista_nova(pts, capturas, largura):
    if not capturas:
        return True
    p = pts.reshape(-1, 2)
    menor = min(float(np.mean(np.linalg.norm(p - c.reshape(-1, 2), axis=1))) for c in capturas)
    return menor / largura >= NOVIDADE_MIN


def calibrar(lista_cantos, tamanho_img, cantos=CANTOS_INTERNOS):
    """Devolve (rms, K, dist, erros_por_vista). Modelo de 5 coeficientes (k1,k2,p1,p2,k3),
    com k3 fixo em 0: webcams não têm distorção forte e k3 livre tende a sobreajustar."""
    obj = [pontos_objeto(cantos)] * len(lista_cantos)
    flags = cv2.CALIB_FIX_K3
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, lista_cantos, tamanho_img, None, None, flags=flags)
    erros = []
    for o, img_pts, r, t in zip(obj, lista_cantos, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        erros.append(float(np.sqrt(np.mean(np.sum((proj - img_pts) ** 2, axis=2)))))
    return rms, K, dist, erros


def calibrar_robusto(lista_cantos, tamanho_img):
    """Calibra, remove as vistas com erro muito acima da mediana (borrão, papel torto) e recalibra."""
    rms, K, dist, erros = calibrar(lista_cantos, tamanho_img)
    med = float(np.median(erros))
    boas = [c for c, e in zip(lista_cantos, erros) if e <= max(2.5 * med, 0.5)]
    if len(boas) >= VISTAS_MINIMAS and len(boas) < len(lista_cantos):
        print(f"Removidas {len(lista_cantos) - len(boas)} vistas ruins; recalibrando com {len(boas)}.")
        rms, K, dist, erros = calibrar(boas, tamanho_img)
        return rms, K, dist, erros, len(boas)
    return rms, K, dist, erros, len(lista_cantos)


def desenhar_cobertura(img, capturas):
    for c in capturas:
        hull = cv2.convexHull(c.reshape(-1, 2).astype(np.int32))
        cv2.polylines(img, [hull], True, (0, 180, 255), 1, cv2.LINE_AA)


def main():
    if not os.path.exists(ARQUIVO_TABULEIRO):
        gerar_tabuleiro(ARQUIVO_TABULEIRO)
        print(f"Tabuleiro gerado: {os.path.abspath(ARQUIVO_TABULEIRO)} (imprima ou abra no celular).")

    cap, info = hardware_auto.abrir_camera(
        CAMERA_URL, CAMERA_RESOLUCOES, CAMERA_FPS_DESEJADO, CAMERA_FPS_MINIMO,
        travar_exposicao=False   # durante a calibração, deixar a câmera se ajustar ao papel
    )
    if cap is None:
        print(f"Não foi possível abrir a câmera {CAMERA_URL}.")
        sys.exit(1)
    print(f"Câmera: {info.resumo()}")

    capturas = []
    ultimo = 0.0
    janela = "Calibracao da Camera (Q sai | C calibra)"
    cv2.namedWindow(janela, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(janela, min(1280, info.largura), int(min(1280, info.largura) * info.altura / info.largura))

    calibrar_agora = False
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Falha ao ler a câmera.")
            break
        frame = cv2.flip(frame, 1)   # igual ao main.py
        h, w = frame.shape[:2]

        # Detecção numa versão reduzida (rápida) e refinamento na resolução cheia
        escala = 960.0 / w if w > 960 else 1.0
        cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        peq = cv2.resize(cinza, None, fx=escala, fy=escala) if escala < 1 else cinza
        pts = detectar_cantos(peq)
        if pts is not None and escala < 1:
            pts = (pts / escala).astype(np.float32)
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
            pts = cv2.cornerSubPix(cinza, pts, (11, 11), (-1, -1), crit)

        vis = frame.copy()
        desenhar_cobertura(vis, capturas)
        agora = time.perf_counter()
        if pts is not None:
            cv2.drawChessboardCorners(vis, CANTOS_INTERNOS, pts, True)
            if agora - ultimo >= INTERVALO_MIN_S and eh_vista_nova(pts, capturas, w):
                capturas.append(pts)
                ultimo = agora
                vis[:] = 255 - vis   # "flash" de captura
                print(f"Vista {len(capturas)}/{VISTAS_ALVO} capturada")

        txt = (f"Vistas: {len(capturas)}/{VISTAS_ALVO}  |  mova o tabuleiro p/ cantos, perto/longe, inclinado"
               if len(capturas) < VISTAS_ALVO else "Calibrando...")
        cv2.rectangle(vis, (0, 0), (w, 44), (0, 0, 0), -1)
        cv2.putText(vis, txt, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow(janela, vis)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord('q'), ord('Q'), 27):
            break
        if tecla in (ord('c'), ord('C')):
            if len(capturas) >= VISTAS_MINIMAS:
                calibrar_agora = True
            else:
                print(f"Precisa de pelo menos {VISTAS_MINIMAS} vistas (tem {len(capturas)}).")
        if len(capturas) >= VISTAS_ALVO:
            calibrar_agora = True

        if calibrar_agora:
            rms, K, dist, erros, n = calibrar_robusto(capturas, (w, h))
            fov = np.degrees(2 * np.arctan(w / (2 * K[0, 0])))
            print("\n=== RESULTADO ===")
            print(f"Resolução: {w}x{h} | vistas usadas: {n}")
            print(f"Erro de reprojeção RMS: {rms:.3f} px  (bom: < 0,5 | aceitável: < 1,0)")
            print(f"fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f} | FOV horizontal ≈ {fov:.1f}°")
            print(f"Distorção (k1,k2,p1,p2,k3): {np.round(dist.ravel(), 4).tolist()}")
            if rms > 1.0:
                print("AVISO: erro alto. Verifique se o tabuleiro está plano e bem iluminado, e refaça.")
            hardware_auto.salvar_intrinsecos(ARQUIVO_SAIDA, w, h, K, dist, rms, n)
            print(f"Salvo em: {os.path.abspath(ARQUIVO_SAIDA)}")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
