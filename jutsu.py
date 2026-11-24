import mediapipe as mp
import cv2
import time

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# Configuración de MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="jutsu.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
)

# Abrir cámara
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("No se pudo abrir la cámara.")
    exit()

start_time = time.monotonic()
last_timestamp = -1

# Inicializar modelo preentrenado
with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        # 1. Capturar fotograma
        ret, frame = cap.read()

        if not ret:
            print("No se pudo recibir el fotograma.")
            break

        # 2. Convertir BGR a RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 3. Convertir imagen al formato MediaPipe
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # 4. Calcular timestamp
        timestamp_ms = int(
            (time.monotonic() - start_time) * 1000
        )

        timestamp_ms = max(timestamp_ms, last_timestamp + 1)
        last_timestamp = timestamp_ms

        # 5. Detectar manos
        result = landmarker.detect_for_video(
            mp_image, timestamp_ms
        )

        # 6. Obtener dimensiones de la imagen
        h, w = frame.shape[:2]

        # 7. Dibujar landmarks y conexiones
        for hand in result.hand_landmarks:

            points = []

            for landmark in hand:

                x = int(landmark.x * w)
                y = int(landmark.y * h)

                points.append((x, y))

            # Dibujar conexiones
            for start, end in HAND_CONNECTIONS:
                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (0, 255, 0),
                    2
                )

            # Dibujar articulaciones
            for point in points:
                cv2.circle(
                    frame,
                    point,
                    4,
                    (0, 0, 255),
                    -1
                )

        # 8. Mostrar cámara
        cv2.imshow("Detector de Jutsus", frame)

        # Cerrar cámara con Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()