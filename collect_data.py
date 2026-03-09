import cv2
import mediapipe as mp
import csv

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

gesture_name = input("Enter gesture name: ")

with open("gestures.csv", "a", newline="") as f:
    writer = csv.writer(f)

    while True:
        success, img = cap.read()
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(imgRGB)

        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                landmarks = []
                for lm in hand.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                landmarks.append(gesture_name)
                writer.writerow(landmarks)

                mp_draw.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)

        cv2.imshow("Collecting Data", img)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
