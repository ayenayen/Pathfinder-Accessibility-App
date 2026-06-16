import cv2
import mediapipe as mp
import csv
import os
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)

# Kita akan merekam 3 isyarat statis sebagai langkah awal: "Halo", "Mantap" (Thumbs Up), dan "I_Love_You"
pilihan_gesture = ["Halo", "Mantap", "I_Love_You","Terima_Kasih", "OK"]

print("Silakan pilih gesture yang ingin direkam sekarang:")
for i, gesture in enumerate(pilihan_gesture):
    print(f"[{i}] {gesture}")

pilihan = int(input("Masukkan angka pilihan (0/1/2/3/4): "))
nama_label = pilihan_gesture[pilihan]

nama_file = "dataset_isyarat.csv"
jumlah_sampel_target = 100
sampel_terekam = 0

cap = cv2.VideoCapture(0)

print(f"\n[*] Bersiap merekam untuk gesture: {nama_label}")
print("[*] Posisikan tanganmu di depan kamera. Tekan tombol 's' untuk MULAI MEREKAM.")

mulai_rekam = False

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    status_text = f"Gesture: {nama_label} | Sampel: {sampel_terekam}/{jumlah_sampel_target}"
    if mulai_rekam:
        cv2.putText(frame, "REKAMING...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        cv2.putText(frame, "TEKAN 's' UNTUK START", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
    cv2.putText(frame, status_text, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0] 
        
        mp.solutions.drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)


        if mulai_rekam and sampel_terekam < jumlah_sampel_target:
            koordinat_mentah = []
            
            wrist = hand_landmarks.landmark[0]
            
            for lm in hand_landmarks.landmark:
   
                koordinat_mentah.append(lm.x - wrist.x)
                koordinat_mentah.append(lm.y - wrist.y)
                koordinat_mentah.append(lm.z - wrist.z)
            
            koordinat_mentah.append(nama_label)


            file_exist = os.path.isfile(nama_file)
            with open(nama_file, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(koordinat_mentah)

            sampel_terekam += 1
            time.sleep(0.05) 
   
        if sampel_terekam >= jumlah_sampel_target:
            print(f"\n[✓] Sukses merekam {jumlah_sampel_target} sampel untuk '{nama_label}'!")
            break

    cv2.imshow("Pengumpul Data Isyarat", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'): 
        mulai_rekam = True
    elif key == ord('q'):  
        break

cap.release()
cv2.destroyAllWindows()