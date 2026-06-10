from ultralytics import YOLO
import cv2
import os

model = YOLO('yolov8n.pt')

video_path = 'footage/seagull_ocean_boat_cruise_birds_401.mp4'

if not os.path.exists(video_path):
    print(f"Błąd: Nie znaleziono pliku {video_path} w folderze projektu!")
else:
    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        success, frame = cap.read()

        if success:
            results = model(frame, conf=0.5, stream=False)

            annotated_frame = results[0].plot()

            cv2.imshow("UAV Threat Detection", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            break

    cap.release()
    cv2.destroyAllWindows()