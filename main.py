import cv2

# Pega o IP que aparece no app do Celular
cap = cv2.VideoCapture("http://192.168.1.13:4747/video")

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        print("Perdeu conexão com a câmera")
        break
        
    cv2.imshow("Camera S23", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()