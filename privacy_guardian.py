"""
Privacy Guardian v2.0
Real-Time Shoulder Surfing Detection
Author: Spoorthi M
"""

import cv2
import mediapipe as mp
import time
import os


class PrivacyGuardian:
    def __init__(self):
        # MediaPipe setup (model_selection=1 works better for far faces)
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils

        self.alert_active = False
        self.alert_trigger_time = 0
        self.alert_duration = 3  # seconds
        self.sound_cooldown = 0

        # macOS camera backend
        self.cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

        if not self.cap.isOpened():
            raise Exception("Error: Could not access webcam. Check macOS camera permissions.")

    def play_alert_sound(self):
        current_time = time.time()
        if current_time - self.sound_cooldown > 3:
            os.system("afplay /System/Library/Sounds/Glass.aiff")
            self.sound_cooldown = current_time

    def run(self):
        with self.mp_face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=0.4
        ) as face_detection:

            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_detection.process(rgb_frame)

                face_count = 0
                intruder_detected = False

                if results.detections:
                    face_count = len(results.detections)
                    faces = []

                    h, w, _ = frame.shape

                    for detection in results.detections:
                        bbox = detection.location_data.relative_bounding_box

                        x = int(bbox.xmin * w)
                        y = int(bbox.ymin * h)
                        width = int(bbox.width * w)
                        height = int(bbox.height * h)

                        area = width * height
                        faces.append((area, (x, y, width, height)))

                    # Sort by largest face first
                    faces.sort(reverse=True, key=lambda x: x[0])

                    for i, (_, (x, y, width, height)) in enumerate(faces):

                        # Keep inside frame bounds
                        x = max(0, x)
                        y = max(0, y)
                        width = min(width, w - x)
                        height = min(height, h - y)

                        if i == 0:
                            # Primary user
                            color = (0, 255, 0)
                        else:
                            # Intruder
                            color = (0, 0, 255)
                            intruder_detected = True

                            # Zoom intruder
                            intruder_face = frame[y:y+height, x:x+width]
                            if intruder_face.size != 0:
                                zoomed = cv2.resize(intruder_face, (300, 300))
                                cv2.imshow("⚠ Intruder Zoom", zoomed)

                        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 3)

                # Trigger alert
                if intruder_detected:
                    if not self.alert_active:
                        self.alert_active = True
                        self.alert_trigger_time = time.time()
                        self.play_alert_sound()

                # Display alert banner
                if self.alert_active:
                    overlay = frame.copy()
                    cv2.rectangle(
                        overlay,
                        (0, 0),
                        (frame.shape[1], 80),
                        (0, 0, 255),
                        -1
                    )
                    alpha = 0.7
                    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

                    cv2.putText(
                        frame,
                        "⚠ SHOULDER SURFING DETECTED",
                        (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (255, 255, 255),
                        2,
                    )

                    if time.time() - self.alert_trigger_time > self.alert_duration:
                        self.alert_active = False

                # Display face count
                cv2.putText(
                    frame,
                    f"Faces Detected: {face_count}",
                    (30, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow("Privacy Guardian", frame)

                if cv2.waitKey(1) & 0xFF == 27:
                    break

        self.cleanup()

    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = PrivacyGuardian()
    app.run()