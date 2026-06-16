import cv2 
import mediapipe as mp 
import pickle

print("[*] Memuat model kecerdasan buatan...")
with open("model_isyarat.pkl", "rb") as f:
    model = pickle.load(f)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils 

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
) 

cap = cv2.VideoCapture(0) 
print("[*] Kamera siap! Tekan 'q' di jendela video untuk keluar.") 

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Gagal mengambil gambar dari webcam.")
        break 

    frame = cv2.flip(frame, 1)

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb) 

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
                mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2)
            )

            koordinat_mentah = []
            wrist = hand_landmarks.landmark[0]
            for lm in hand_landmarks.landmark:
                koordinat_mentah.append(lm.x - wrist.x)
                koordinat_mentah.append(lm.y - wrist.y)
                koordinat_mentah.append(lm.z - wrist.z)
            

            prediksi = model.predict([koordinat_mentah])[0]
            
            cv2.putText(frame, f"Deteksi: {prediksi}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

    cv2.imshow("Pathfinder Accessibility - Hand Tracking", frame) 
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break 

cap.release()
cv2.destroyAllWindows()