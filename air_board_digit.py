import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf


model = tf.keras.models.load_model("digit_model.h5", compile=False)


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

canvas = None
prev_x, prev_y = None, None
result_text = ""


TOUCH_DISTANCE = 45


def preprocess_for_model(canvas):
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(thresh)
    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)
    digit = thresh[y:y + h, x:x + w]

    size = max(w, h) + 40
    square = np.zeros((size, size), dtype=np.uint8)

    x_offset = (size - w) // 2
    y_offset = (size - h) // 2

    square[y_offset:y_offset + h, x_offset:x_offset + w] = digit

    resized = cv2.resize(square, (28, 28))
    resized = resized.astype("float32") / 255.0
    resized = resized.reshape(1, 28, 28, 1)

    return resized


with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        if canvas is None:
            canvas = np.zeros_like(frame)

        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        status = "SAN SANG"

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            # Landmark 8: đầu ngón trỏ
            index_tip = hand_landmarks.landmark[8]

            # Landmark 4: đầu ngón cái
            thumb_tip = hand_landmarks.landmark[4]

            x = int(index_tip.x * w)
            y = int(index_tip.y * h)

            tx = int(thumb_tip.x * w)
            ty = int(thumb_tip.y * h)

            distance = ((x - tx) ** 2 + (y - ty) ** 2) ** 0.5

            # Ngón cái chạm ngón trỏ => ngắt nét
            if distance < TOUCH_DISTANCE:
                prev_x, prev_y = None, None
                status = "NGAT NET"
                cv2.circle(frame, (x, y), 12, (0, 0, 255), -1)

            # Không chạm => viết
            else:
                status = "DANG VIET"

                if prev_x is None:
                    prev_x, prev_y = x, y

                cv2.line(
                    canvas,
                    (prev_x, prev_y),
                    (x, y),
                    (255, 255, 255),
                    12
                )

                prev_x, prev_y = x, y

                cv2.circle(frame, (x, y), 12, (0, 255, 0), -1)

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

        else:
            prev_x, prev_y = None, None
            status = "KHONG THAY TAY"

        combined = cv2.addWeighted(frame, 0.6, canvas, 0.8, 0)

        cv2.putText(
            combined,
            f"Nhan dien: {result_text}",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (0, 255, 0),
            3
        )

        cv2.putText(
            combined,
            status,
            (30, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        cv2.putText(
            combined,
            "Ngon cai cham ngon tro: ngat net",
            (30, h - 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

        cv2.putText(
            combined,
            "R: nhan dien | C: xoa bang | Q: thoat",
            (30, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

        cv2.imshow("Bang viet bang tay", combined)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("c"):
            canvas = np.zeros_like(frame)
            result_text = ""
            prev_x, prev_y = None, None

        elif key == ord("r"):
            img = preprocess_for_model(canvas)

            if img is not None:
                pred = model.predict(img, verbose=0)
                result_text = str(np.argmax(pred))
            else:
                result_text = "Chua co chu viet"


cap.release()
cv2.destroyAllWindows()