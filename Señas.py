import cv2
import mediapipe as mp
import time

# cerebros del MP 
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# determine dedos 
# esto sirve para transformar las ubicaciones de dedos del mapeo  4 8 12 16 20  a seriales 1,1,1,1,1
def obtener_dedos(lm_list):
    dedos = []
    dedos.append(1 if lm_list[4][0] > lm_list[3][0] else 0)
    for id in [8, 12, 16, 20]:
        dedos.append(1 if lm_list[id][1] < lm_list[id - 2][1] else 0)
    return dedos

# identificar cual letra es 
def detectar_letra(dedos):
    if dedos == [1, 0, 0, 0, 0]:
        return "A"
    elif dedos == [0, 1, 1, 1, 1]:
        return "B"
    elif dedos == [1, 1, 1, 0, 0]:
        return "C"
    elif dedos == [0, 1, 1, 0, 0]:
        return "D"
    
    else:
        return None    

index = 0
cap = None

# verifica que se esten utilizando el identificador de dedos 
while index < 5:
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        break
    index += 1

if not cap or not cap.isOpened():
    print("No se detecto ninguno de los dedos 1 al 4 ")
    exit()
print(f"si se encontro") 

# inicializo variables para guardar las letras que se van generando
texto = ""
ultima_letra = ""
tiempo_ultima = 0 
espera = 1.2

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    letra_actual = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm_list = []
            h, w, _ = frame.shape
            
            for lm in hand_landmarks.landmark:
                lm_list.append((int(lm.x * w), int(lm.y * h)))
            
            dedos = obtener_dedos(lm_list)
            letra_actual = detectar_letra(dedos)
                            
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    
    # Acumula las letras con la condicion de que si se repite no envia la letra hasta que no pase el tiempo correspondiente 
    actual = time.time()

    if letra_actual and letra_actual != ultima_letra and (actual - tiempo_ultima) > espera:
        texto += letra_actual
        ultima_letra = letra_actual
        tiempo_ultima = actual
        
    # Imprimir resultados 
    cv2.putText(frame, f'Letra: {letra_actual if letra_actual else "..."}', (50, 100),cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
    cv2.putText(frame, f"texto: {texto}", (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
    
    cv2.imshow(" Lenguaje de Senas ", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('k'):
        break

cap.release()
cv2.destroyAllWindows()
