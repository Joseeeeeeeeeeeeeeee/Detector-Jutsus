import mediapipe as mp
import cv2 as cv
import time
import csv
from pathlib import Path

# --------------------------------
# CONFIGURACIÓN
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR/ "jutsu.task"
DATASET_DIR = BASE_DIR / "dataset"

ETIQUETA = input("Nombre del jutsu o sello que vas a grabar: ").strip().lower().replace(" ", "_")

if not ETIQUETA:
    raise SystemExit("Debes ingresar una etiqueta.")

CARPETA_CLASE = DATASET_DIR / ETIQUETA
CARPETA_CLASE.mkdir(parents=True, exist_ok=True)

sample_number = 1

while (CARPETA_CLASE / f"muestra_{sample_number:03d}").exists():
    sample_number += 1


# --------------------------------
# FUNCIONES
# --------------------------------

def obtener_vector(result):

    # 21 puntos x 3 coordenadas = 63 valores por mano
    manos = {
        "Left": [0.0] * 63,
        "Right": [0.0] * 63
    }

    for i, hand in enumerate(result.hand_landmarks):

        lado = "Left" if i == 0 else "Right"

        if i < len(result.handedness) and result.handedness[i]:
            lado = result.handedness[i][0].category_name

        if lado not in manos:
            lado = "Left" if i == 0 else "Right"

        valores = []

        for landmark in hand:
            valores.extend([
                float(landmark.x),
                float(landmark.y),
                float(landmark.z)
            ])

        manos[lado] = valores

    # Vector fijo de 126 características
    return manos["Left"] + manos["Right"]


def recortar_manos(frame, hand_landmarks):

    h, w = frame.shape[:2]

    xs = []
    ys = []

    for hand in hand_landmarks:
        for landmark in hand:

            x = max(0, min(w - 1, int(landmark.x * w)))
            y = max(0, min(h - 1, int(landmark.y * h)))

            xs.append(x)
            ys.append(y)

    if not xs:
        return None

    margen = 35

    x1 = max(0, min(xs) - margen)
    y1 = max(0, min(ys) - margen)
    x2 = min(w, max(xs) + margen)
    y2 = min(h, max(ys) + margen)

    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        return None

    return cv.resize(roi, (224, 224))


def guardar_muestra(numero, filas, imagenes):

    if not filas:
        print("No se guardó: no se detectaron manos.")
        return numero

    carpeta = CARPETA_CLASE / f"muestra_{numero:03d}"
    carpeta_frames = carpeta / "frames"

    carpeta_frames.mkdir(parents=True, exist_ok=True)

    # Nombres de las características del CSV
    nombres = []

    for lado in ["left", "right"]:
        for punto in range(21):
            for coord in ["x", "y", "z"]:
                nombres.append(f"{lado}_{punto}_{coord}")

    encabezado = [
        "frame",
        "tiempo_ms",
        "cantidad_manos"
    ] + nombres

    # Guardar coordenadas
    with open(
        carpeta / "landmarks.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as archivo:

        writer = csv.writer(archivo)
        writer.writerow(encabezado)
        writer.writerows(filas)

    # Guardar imágenes
    for frame_id, imagen in imagenes:

        ruta = carpeta_frames / f"frame_{frame_id:05d}.jpg"
        cv.imwrite(str(ruta), imagen)

    print(f"Muestra guardada en: {carpeta}")
    print(f"Fotogramas con manos: {len(filas)}")

    return numero + 1


# --------------------------------
# MEDIAPIPE
# --------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)


# --------------------------------
# CÁMARA
# --------------------------------

cap = cv.VideoCapture(0)

if not cap.isOpened():
    raise SystemExit("No se pudo abrir la cámara.")

cv.namedWindow("Grabador de Jutsus", cv.WINDOW_NORMAL)
cv.resizeWindow("Grabador de Jutsus", 1000, 700)

recording = False

sample_rows = []
sample_images = []

frame_index = 0
sample_start_time = 0

start_time = time.monotonic()
last_timestamp = -1


# --------------------------------
# BUCLE PRINCIPAL
# --------------------------------

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("No se pudo recibir el fotograma.")
            break

        # Copia sin dibujos para guardar las imágenes originales
        frame_original = frame.copy()

        rgb_frame = cv.cvtColor(
            frame,
            cv.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(
            (time.monotonic() - start_time) * 1000
        )

        timestamp_ms = max(timestamp_ms, last_timestamp + 1)
        last_timestamp = timestamp_ms

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        cantidad_manos = len(result.hand_landmarks)

        # --------------------------------
        # GRABAR DATOS
        # --------------------------------

        if recording:

            frame_index += 1

            if cantidad_manos > 0:

                vector = obtener_vector(result)

                tiempo_muestra = int(
                    (time.monotonic() - sample_start_time) * 1000
                )

                sample_rows.append([
                    frame_index,
                    tiempo_muestra,
                    cantidad_manos
                ] + vector)

                roi = recortar_manos(
                    frame_original,
                    result.hand_landmarks
                )

                if roi is not None:
                    sample_images.append((frame_index, roi))

        # --------------------------------
        # DIBUJAR LANDMARKS
        # --------------------------------

        h, w = frame.shape[:2]

        HAND_CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

        for hand in result.hand_landmarks:

            points = []

            for landmark in hand:

                x = int(landmark.x * w)
                y = int(landmark.y * h)

                points.append((x, y))

            for start, end in HAND_CONNECTIONS:

                cv.line(
                    frame,
                    points[start],
                    points[end],
                    (0, 255, 0),
                    2
                )

            for point in points:

                cv.circle(
                    frame,
                    point,
                    4,
                    (0, 0, 255),
                    -1
                )

        # --------------------------------
        # INFORMACIÓN EN PANTALLA
        # --------------------------------

        estado = "GRABANDO" if recording else "ESPERANDO"

        cv.putText(
            frame,
            f"Etiqueta: {ETIQUETA}",
            (10, 30),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv.putText(
            frame,
            f"Estado: {estado}",
            (10, 60),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255) if recording else (0, 255, 0),
            2
        )

        cv.imshow("Grabador de Jutsus", frame)

        # --------------------------------
        # CONTROLES
        # --------------------------------

        key = cv.waitKey(1) & 0xFF

        # R: comenzar grabación
        if key == ord("r") and not recording:

            recording = True

            sample_rows = []
            sample_images = []

            frame_index = 0
            sample_start_time = time.monotonic()

            print("Grabación iniciada.")

        # S: detener y guardar
        elif key == ord("s") and recording:

            recording = False

            sample_number = guardar_muestra(
                sample_number,
                sample_rows,
                sample_images
            )

            sample_rows = []
            sample_images = []

        # Q: salir
        elif key == ord("q"):

            if recording:

                sample_number = guardar_muestra(
                    sample_number,
                    sample_rows,
                    sample_images
                )

            break


cap.release()
cv.destroyAllWindows()
