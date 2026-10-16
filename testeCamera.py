import cv2

print("Tentando conectar com a câmera...")
# Tente usar 0. Se não for, mude para 1.
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) 

if not cap.isOpened():
    print("ERRO: O OpenCV não conseguiu acessar a câmera.")
else:
    print("SUCESSO: Câmera aberta! Pressione 'q' para sair.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERRO: Câmera abriu, mas não está enviando imagens.")
            break
        
        cv2.imshow("Teste Brio 100", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()