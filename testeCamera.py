import cv2

print("Tentando conectar com a câmera...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) 

if not cap.isOpened():
    print("ERRO: O OpenCV não conseguiu acessar a câmera.")
else:
    print("SUCESSO: Câmera aberta! Pressione 'q' para sair.")
    
    NOME_JANELA = "Teste Brio 100"
    
    cv2.namedWindow(NOME_JANELA, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(NOME_JANELA, 640, 480) 

    ponto_calibracao_atual = "ESQUERDA"
    ponto_anterior = None 

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERRO: Câmera abriu, mas não está enviando imagens.")
            break
        
        cv2.imshow(NOME_JANELA, frame)

        if ponto_calibracao_atual != ponto_anterior:
            if ponto_calibracao_atual == "ESQUERDA":
                cv2.moveWindow(NOME_JANELA, 1000, 100) 
            elif ponto_calibracao_atual == "DIREITA":
                cv2.moveWindow(NOME_JANELA, 50, 100)   
            
            ponto_anterior = ponto_calibracao_atual

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('n'):
            if ponto_calibracao_atual == "ESQUERDA":
                ponto_calibracao_atual = "DIREITA"
            else:
                ponto_calibracao_atual = "ESQUERDA"

cap.release()
cv2.destroyAllWindows()