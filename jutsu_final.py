import csv
import time
from pathlib import Path

import cv2 as cv
import mediapipe as mp
import numpy as np

import tensorflow as tf
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

from skimage.feature import hog

BASE = Path(__file__).resolve().parent

VIDEO = BASE / "Dataset_Jose" / "Dataset_Jutsu" / "Jutsus.mp4"
VIDEO_NELSON = BASE / "Dataset_Nelson" / "Datasetjutsu_Nelson" / "Jutsus_Nelson.mp4"
MODEL_TASK = BASE / "jutsu.task"
DATASET = BASE / "dataset_propio"

IMAGE_SIZE = (128, 128)
FPS_EXTRACCION = 5
FPS_CNN = 2

# Configuración de ejecución
MODO_EXPERIMENTAL = False
USAR_GEOMETRIA = True

USAR_CANNY = True

MIN_MUESTRAS = 20

PORCENTAJE_TRAIN = 0.70
PORCENTAJE_VAL = 0.15
PORCENTAJE_TEST = 0.15

SEED = 42

EPOCHS = 40
BATCH_SIZE = 32
LEARNING_RATE = 0.001

RESULTADOS = BASE / "resultados_combinado_v1"

MLP_FILE = RESULTADOS / "modelo_mlp.keras"
MLP_DATOS = RESULTADOS / "datos_mlp.joblib"

CNN_FILE = RESULTADOS / "modelo_cnn_v2.keras"
CNN_DATOS = RESULTADOS / "datos_cnn_v2.joblib"

CNN_SIN_CLAHE_FILE = RESULTADOS / "modelo_cnn_sin_clahe.keras"
CNN_SIN_CLAHE_DATOS = RESULTADOS / "datos_cnn_sin_clahe.joblib"

CNN_CANNY_FILE = RESULTADOS / "modelo_cnn_canny.keras"
CNN_CANNY_DATOS = RESULTADOS / "datos_cnn_canny.joblib"

CNN_SOBEL_FILE = RESULTADOS / "modelo_cnn_sobel.keras"
CNN_SOBEL_DATOS = RESULTADOS / "datos_cnn_sobel.joblib"

MLP_SIN_NORM_FILE = RESULTADOS / "modelo_mlp_sin_norm.keras"
MLP_SIN_NORM_DATOS = RESULTADOS / "datos_mlp_sin_norm.joblib"

MLP_HOG_FILE = RESULTADOS / "modelo_mlp_hog.keras"
MLP_HOG_DATOS = RESULTADOS / "datos_mlp_hog.joblib"

MLP_GEOMETRIA_FILE = RESULTADOS / "modelo_mlp_geometria.keras"
MLP_GEOMETRIA_DATOS = RESULTADOS / "datos_mlp_geometria.joblib"

CLAHE = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

SELLOS = [
    ("dragon", 5, 29),
    ("tiger", 33, 47),
    ("dog", 49, 67),
    ("rat", 71, 89),
    ("ram", 93, 111),
    ("horse", 115, 133),
    ("monkey", 137, 153),
    ("bird", 155, 175),
    ("ox", 179, 199),
    ("serpent", 203, 217),
    ("hare", 221, 259),
    ("boar", 263, 281),
]

# Intervalos del video de Nelson
SELLOS_NELSON = [
    ("dragon", 8, 30),
    ("tiger", 43, 64),
    ("dog", 77, 88),
    ("rat", 96, 113),
    ("ram", 123, 144),
    ("horse", 156, 179),
    ("monkey", 188, 207),
    ("bird", 218, 234),
    ("ox", 240, 253),
    ("serpent", 263, 285),
    ("hare", 290, 309),
    ("boar", 315, 330),
]

#Grabar nuevo jutsu:
def siguiente_muestra(sello):
    carpeta_sello = DATASET / sello
    carpeta_sello.mkdir(parents=True, exist_ok=True)
    numero = 1
    while (carpeta_sello / f"muestra_{numero:03d}").exists():
        numero += 1
    return f"muestra_{numero:03d}"


def recolectar_camara():
    sello = input("Nombre del nuevo jutsu o sello: ").strip().lower().replace(" ", "_")
    if not sello:
        print("Debes ingresar un nombre válido.")
        return

    muestra = siguiente_muestra(sello)

    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Error al abrir la cámara")

    cv.namedWindow("Recolector de Jutsus", cv.WINDOW_NORMAL)
    cv.resizeWindow("Recolector de Jutsus", 1000, 700)

    grabando = False
    registros = []
    numero_frame = 0
    ultimo_slot = -1
    inicio_grabacion = 0.0
    inicio_sesion = time.monotonic()
    ultimo_timestamp = -1

    print(f"Preparado para grabar '{sello}' en {muestra}.")
    print("Controles -> [r]: iniciar grabación | [s]: guardar muestra | [q]: salir")

    try:
        with crear_detector() as detector:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("No se pudo leer fotograma de la cámara.")
                    break

                frame_limpio = frame.copy()
                rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                timestamp = max(
                    int((time.monotonic() - inicio_sesion) * 1000),
                    ultimo_timestamp + 1
                )
                ultimo_timestamp = timestamp

                result = detector.detect_for_video(imagen, timestamp)
                limites = limites_roi(frame_limpio, result.hand_landmarks)

                if grabando:
                    segundos_muestra = time.monotonic() - inicio_grabacion
                    slot = int(segundos_muestra * FPS_EXTRACCION)

                    if slot > ultimo_slot:
                        vector = extraer_landmarks(result)
                        if vector is not None and limites is not None:
                            roi = recortar(frame_limpio, limites)
                            tiempo_ms = int(segundos_muestra * 1000)
                            registros.append((numero_frame, tiempo_ms, vector, roi))
                            numero_frame += 1
                            ultimo_slot = slot

                dibujar(frame, result)
                if limites is not None:
                    x1, y1, x2, y2 = limites
                    color_caja = (0, 255, 0) if grabando else (255, 255, 0)
                    cv.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), color_caja, 2)

                estado = "GRABANDO" if grabando else "ESPERA"
                cv.putText(
                    frame,
                    f"Jutsu: {sello} ({muestra}) | Estado: {estado} | Capturas: {len(registros)}",
                    (15, 30),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0) if grabando else (255, 255, 0),
                    2
                )
                cv.putText(
                    frame,
                    "Manos detectadas: "
                    f"{len(result.hand_landmarks)}/2 | [r] Grabar  [s] Guardar  [q] Salir",
                    (15, 62),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                cv.imshow("Recolector de Jutsus", frame)
                key = cv.waitKey(1) & 0xFF

                if key == ord("r") and not grabando:
                    grabando = True
                    registros = []
                    numero_frame = 0
                    ultimo_slot = -1
                    inicio_grabacion = time.monotonic()
                    print("Grabación iniciada...")

                elif key == ord("s") and grabando:
                    grabando = False
                    if registros:
                        guardar_muestra(sello, registros, muestra=muestra)
                        muestra = siguiente_muestra(sello)
                    else:
                        print("No se guardó la muestra: no hubo frames válidos con 2 manos.")
                    registros = []

                elif key == ord("q"):
                    if grabando and registros:
                        guardar_muestra(sello, registros, muestra=muestra)
                    break
    finally:
        cap.release()
        cv.destroyAllWindows()




# Carga del modelo preentrenado MediaPipe
def crear_detector():

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_buffer=MODEL_TASK.read_bytes()
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    return mp.tasks.vision.HandLandmarker.create_from_options(options)

# Conexiones entre las articulaciones de las manos
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# Calcular los límites de la ROI
def limites_roi(frame, hands, margen=35):

    h, w = frame.shape[:2]

    puntos = [(p.x * w, p.y * h)
              for hand in hands for p in hand]

    if not puntos or not np.isfinite(puntos).all():
        return None

    xs, ys = zip(*puntos)

    x1 = max(0, int(min(xs)) - margen)
    x2 = min(w, int(max(xs)) + margen + 1)

    y1 = max(0, int(min(ys)) - margen)
    y2 = min(h, int(max(ys)) + margen + 1)

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


# Extracción y redimensionamiento de la ROI
def recortar(frame, limites):

    x1, y1, x2, y2 = limites

    roi = frame[y1:y2, x1:x2]

    return cv.resize(roi, IMAGE_SIZE)

# Mejoramiento de contraste mediante CLAHE
def aplicar_clahe(roi):

    lab = cv.cvtColor(roi, cv.COLOR_BGR2LAB)

    l, a, b = cv.split(lab)

    l = CLAHE.apply(l)

    lab = cv.merge((l, a, b))

    return cv.cvtColor(lab, cv.COLOR_LAB2BGR)

# Detección de bordes mediante Canny
def aplicar_canny(roi_clahe):

    gris = cv.cvtColor(
        roi_clahe,
        cv.COLOR_BGR2GRAY
    )

    gris = cv.GaussianBlur(
        gris,
        (3, 3),
        0
    )

    bordes = cv.Canny(
        gris,
        50,
        150
    )

    return bordes

# Detección de gradientes mediante Sobel
def aplicar_sobel(roi_clahe):

    gris = cv.cvtColor(
        roi_clahe,
        cv.COLOR_BGR2GRAY
    )

    gris = cv.GaussianBlur(
        gris,
        (3, 3),
        0
    )

    gx = cv.Sobel(
        gris,
        cv.CV_32F,
        1, 0,
        ksize=3
    )

    gy = cv.Sobel(
        gris,
        cv.CV_32F,
        0, 1,
        ksize=3
    )

    magnitud = cv.magnitude(gx, gy)

    magnitud = cv.normalize(
        magnitud,
        None,
        0, 255,
        cv.NORM_MINMAX
    )

    return magnitud.astype(np.uint8)

# Extracción de características mediante HOG
def aplicar_hog(roi_clahe):

    gris = cv.cvtColor(
        roi_clahe,
        cv.COLOR_BGR2GRAY
    )

    descriptor, imagen_hog = hog(
        gris,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True,
        feature_vector=True
    )

    return descriptor.astype(np.float32), imagen_hog

# Concatenación de CLAHE y Canny
def preprocesar_canny(X_cnn_clahe):

    X_canny = []

    for imagen in X_cnn_clahe:

        bordes = aplicar_canny(imagen)

        imagen_combinada = np.dstack(
            (imagen, bordes)
        )

        X_canny.append(imagen_combinada)

    X_canny = np.array(
        X_canny,
        dtype=np.uint8
    )

    print("\n----- PREPROCESAMIENTO CANNY -----")
    print("ROI con CLAHE:", X_cnn_clahe.shape)
    print("ROI con CLAHE y Canny:", X_canny.shape)

    return X_canny

# Concatenación de CLAHE y Sobel
def preprocesar_sobel(X_cnn_clahe):

    X_sobel = []

    for imagen in X_cnn_clahe:

        gradientes = aplicar_sobel(imagen)

        imagen_combinada = np.dstack(
            (imagen, gradientes)
        )

        X_sobel.append(imagen_combinada)

    X_sobel = np.array(
        X_sobel,
        dtype=np.uint8
    )

    print("\n----- PREPROCESAMIENTO SOBEL -----")
    print("ROI con CLAHE:", X_cnn_clahe.shape)
    print("ROI con CLAHE y Sobel:", X_sobel.shape)

    return X_sobel

# Concatenación de landmarks y HOG
def preprocesar_hog(X_cnn_clahe, X_mlp_normalizado):

    X_hog = []

    for imagen in X_cnn_clahe:

        descriptor, _ = aplicar_hog(imagen)

        X_hog.append(descriptor)

    X_hog = np.array(
        X_hog,
        dtype=np.float32
    )

    X_mlp_hog = np.concatenate(
        (X_mlp_normalizado, X_hog),
        axis=1
    )

    print("\n----- PREPROCESAMIENTO HOG -----")
    print("Landmarks:", X_mlp_normalizado.shape)
    print("Descriptores HOG:", X_hog.shape)
    print("Landmarks y HOG:", X_mlp_hog.shape)

    return X_mlp_hog

# Concatenación de landmarks y geometría
def preprocesar_geometria(X_mlp_normalizado):

    X_geometria = []

    for vector in X_mlp_normalizado:

        descriptor = extraer_geometria(vector)

        X_geometria.append(descriptor)

    X_geometria = np.array(
        X_geometria,
        dtype=np.float32
    )

    X_mlp_geometria = np.concatenate(
        (X_mlp_normalizado, X_geometria),
        axis=1
    )

    print("\n----- PREPROCESAMIENTO GEOMETRICO -----")
    print("Landmarks:", X_mlp_normalizado.shape)
    print("Descriptores geometricos:", X_geometria.shape)
    print("Landmarks y geometria:", X_mlp_geometria.shape)

    return X_mlp_geometria

# Comparación visual de técnicas de PDI
def visualizar_canny(X_cnn, X_cnn_clahe, y, train):

    clases = np.unique(y[train])

    fig, axes = plt.subplots(
        len(clases),
        3,
        figsize=(8, 2.5 * len(clases))
    )

    for i, sello in enumerate(clases):

        indices = train[y[train] == sello]
        indice = indices[len(indices) // 2]

        original = X_cnn[indice]
        clahe = X_cnn_clahe[indice]
        canny = aplicar_canny(clahe)

        axes[i, 0].imshow(
            cv.cvtColor(original, cv.COLOR_BGR2RGB)
        )

        axes[i, 1].imshow(
            cv.cvtColor(clahe, cv.COLOR_BGR2RGB)
        )

        axes[i, 2].imshow(
            canny,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[i, 0].set_ylabel(
            sello.upper(),
            fontsize=11
        )

        for ax in axes[i]:

            ax.set_xticks([])
            ax.set_yticks([])

    axes[0, 0].set_title("ROI original")
    axes[0, 1].set_title("CLAHE")
    axes[0, 2].set_title("Canny")

    RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.tight_layout()

    plt.savefig(
        RESULTADOS / "comparacion_canny.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Comparacion Canny guardada correctamente")

# Comparación visual de CLAHE, Canny y Sobel
def visualizar_sobel(X_cnn, X_cnn_clahe, y, train):

    clases = np.unique(y[train])

    fig, axes = plt.subplots(
        len(clases),
        4,
        figsize=(11, 2.5 * len(clases))
    )

    for i, sello in enumerate(clases):

        indices = train[y[train] == sello]
        indice = indices[len(indices) // 2]

        original = X_cnn[indice]
        clahe = X_cnn_clahe[indice]

        canny = aplicar_canny(clahe)
        sobel = aplicar_sobel(clahe)

        axes[i, 0].imshow(
            cv.cvtColor(original, cv.COLOR_BGR2RGB)
        )

        axes[i, 1].imshow(
            cv.cvtColor(clahe, cv.COLOR_BGR2RGB)
        )

        axes[i, 2].imshow(
            canny, cmap="gray",
            vmin=0, vmax=255
        )

        axes[i, 3].imshow(
            sobel, cmap="gray",
            vmin=0, vmax=255
        )

        axes[i, 0].set_ylabel(
            sello.upper(),
            fontsize=11
        )

        for ax in axes[i]:

            ax.set_xticks([])
            ax.set_yticks([])

    titulos = [
        "ROI original",
        "CLAHE",
        "Canny",
        "Sobel"
    ]

    for i, titulo in enumerate(titulos):

        axes[0, i].set_title(titulo)

    RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.tight_layout()

    plt.savefig(
        RESULTADOS / "comparacion_sobel.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Comparacion Sobel guardada correctamente")

# Comparación visual de descriptores de forma
def visualizar_hog(X_cnn, X_cnn_clahe, y, train):

    clases = np.unique(y[train])

    fig, axes = plt.subplots(
        len(clases),
        5,
        figsize=(14, 2.5 * len(clases))
    )

    for i, sello in enumerate(clases):

        indices = train[y[train] == sello]
        indice = indices[len(indices) // 2]

        original = X_cnn[indice]
        clahe = X_cnn_clahe[indice]

        canny = aplicar_canny(clahe)
        sobel = aplicar_sobel(clahe)
        _, imagen_hog = aplicar_hog(clahe)

        axes[i, 0].imshow(
            cv.cvtColor(original, cv.COLOR_BGR2RGB)
        )

        axes[i, 1].imshow(
            cv.cvtColor(clahe, cv.COLOR_BGR2RGB)
        )

        axes[i, 2].imshow(
            canny, cmap="gray"
        )

        axes[i, 3].imshow(
            sobel, cmap="gray"
        )

        axes[i, 4].imshow(
            imagen_hog, cmap="gray"
        )

        axes[i, 0].set_ylabel(
            sello.upper(),
            fontsize=11
        )

        for ax in axes[i]:

            ax.set_xticks([])
            ax.set_yticks([])

    titulos = [
        "ROI original",
        "CLAHE",
        "Canny",
        "Sobel",
        "HOG"
    ]

    for i, titulo in enumerate(titulos):

        axes[0, i].set_title(titulo)

    RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.tight_layout()

    plt.savefig(
        RESULTADOS / "comparacion_hog.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Comparacion HOG guardada correctamente")

# Extracción de características para la MLP
def extraer_landmarks(result):

    if len(result.hand_landmarks) != 2:
        return None

    manos = {"Left": None, "Right": None}

    for i, hand in enumerate(result.hand_landmarks):

        if i >= len(result.handedness) or not result.handedness[i]:
            return None

        lado = result.handedness[i][0].category_name

        if lado not in manos or manos[lado] is not None:
            return None

        if len(hand) != 21:
            return None

        manos[lado] = [
            float(v)
            for p in hand
            for v in (p.x, p.y, p.z)
        ]

    if manos["Left"] is None or manos["Right"] is None:
        return None

    vector = np.array(
        manos["Left"] + manos["Right"],
        dtype=np.float32
    )

    if not np.isfinite(vector).all():
        return None

    return vector

# Normalización geométrica de los landmarks
def normalizar_landmarks(vector):

    puntos = vector.reshape(42, 3).copy()

    # Centro de ambas manos en el plano XY
    centro = np.mean(puntos[:, :2], axis=0)

    # Traslación respecto al centro
    puntos[:, :2] -= centro

    # Calcular la escala de ambas manos
    escala = np.max(
        np.ptp(puntos[:, :2], axis=0)
    )

    if escala <= 1e-8:
        raise ValueError("Landmarks sin escala válida")

    # Normalización de escala
    puntos = puntos / escala

    return puntos.flatten().astype(np.float32)

# Cálculo del ángulo entre tres puntos
def calcular_angulo(a, b, c):

    v1 = a - b
    v2 = c - b

    norma = np.linalg.norm(v1) * np.linalg.norm(v2)

    if norma <= 1e-8:
        return 0.0

    coseno = np.dot(v1, v2) / norma

    coseno = np.clip(coseno, -1.0, 1.0)

    return float(np.arccos(coseno))

# Extracción de distancias y ángulos
def extraer_geometria(vector):

    puntos = vector.reshape(2, 21, 3)

    # Utilizar coordenadas XY
    puntos = puntos[:, :, :2]

    caracteristicas = []

    puntas = [4, 8, 12, 16, 20]

    dedos = [
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20)
    ]

    for mano in puntos:

        # Distancias desde la muñeca
        for punta in puntas:

            distancia = np.linalg.norm(
                mano[punta] - mano[0]
            )

            caracteristicas.append(distancia)

        # Ángulos de los dedos
        for a, b, c, d in dedos:

            angulo_1 = calcular_angulo(
                mano[a], mano[b], mano[c]
            )

            angulo_2 = calcular_angulo(
                mano[b], mano[c], mano[d]
            )

            caracteristicas.extend(
                [angulo_1, angulo_2]
            )

    # Distancias entre ambas manos
    for punta in puntas:

        distancia = np.linalg.norm(
            puntos[0, punta] - puntos[1, punta]
        )

        caracteristicas.append(distancia)

    return np.array(
        caracteristicas,
        dtype=np.float32
    )

# Dibujar las articulaciones de las manos
def dibujar(frame, result):

    h, w = frame.shape[:2]

    for hand in result.hand_landmarks:

        puntos = [(int(p.x * w), int(p.y * h))
                  for p in hand]

        for a, b in CONNECTIONS:
            cv.line(frame, puntos[a], puntos[b],
                    (0, 255, 0), 2)

        for p in puntos:
            cv.circle(frame, p, 4, (0, 0, 255), -1)

# Guardar las ROI y los landmarks
def guardar_muestra(sello, registros, muestra="muestra_001"):

    carpeta = DATASET / sello / muestra
    frames = carpeta / "frames"

    frames.mkdir(parents=True, exist_ok=False)

    columnas = [
        f"{lado}_{i}_{c}"
        for lado in ("left", "right")
        for i in range(21)
        for c in ("x", "y", "z")
    ]

    with (carpeta / "landmarks.csv").open(
        "w", newline="", encoding="utf-8"
    ) as archivo:

        writer = csv.writer(archivo)

        writer.writerow(
            ["frame", "tiempo_ms", "cantidad_manos"]
            + columnas
        )

        for numero, timestamp, vector, roi in registros:

            nombre = f"frame_{numero:05d}.jpg"

            ok, buffer = cv.imencode(".jpg", roi)

            if not ok:
                raise RuntimeError("Error al guardar ROI")

            (frames / nombre).write_bytes(
                buffer.tobytes()
            )

            writer.writerow(
                [numero, timestamp, 2] + vector.tolist()
            )

    print(f"{sello}: {len(registros)} pares guardados")

# Procesamiento del video original
def procesar_video(video=VIDEO, sellos=SELLOS, muestra="muestra_001"):

    pendientes = []

    for sello, inicio, fin in sellos:

        carpeta = DATASET / sello / muestra

        if carpeta.exists():

            if (
                not (carpeta / "landmarks.csv").is_file()
                or not (carpeta / "frames").is_dir()
            ):
                raise RuntimeError(
                    f"Muestra incompleta: {carpeta}"
                )

            print(f"{sello}/{muestra}: ya existe")

        else:

            pendientes.append(
                (sello, inicio, fin)
            )

    if not pendientes:

        print(f"{muestra}: no hay muestras pendientes")
        return

    sellos = pendientes

    cap = cv.VideoCapture(str(video))

    if not cap.isOpened():
        raise RuntimeError("Error al abrir el video")

    fps = cap.get(cv.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise RuntimeError("FPS del video no válidos")

    registros = {
        sello: [] for sello, _, _ in sellos
    }

    ultimo_slot = {
        sello: -1 for sello, _, _ in sellos
    }

    numero = 0
    ultimo_timestamp = -1

    print(f"Procesando {video.name} - {muestra}...")

    try:

        with crear_detector() as detector:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                segundos = numero / fps

                timestamp = max(
                    int(segundos * 1000),
                    ultimo_timestamp + 1
                )

                ultimo_timestamp = timestamp

                rgb = cv.cvtColor(
                    frame, cv.COLOR_BGR2RGB
                )

                imagen = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                result = detector.detect_for_video(
                    imagen, timestamp
                )

                for sello, inicio, fin in sellos:

                    if inicio <= segundos < fin:

                        slot = int(
                            (segundos - inicio)
                            * FPS_EXTRACCION
                        )

                        if slot > ultimo_slot[sello]:

                            vector = extraer_landmarks(
                                result
                            )

                            limites = limites_roi(
                                frame,
                                result.hand_landmarks
                            )

                            if vector is not None and limites is not None:

                                roi = recortar(
                                    frame, limites
                                )

                                registros[sello].append(
                                    (
                                        numero,
                                        timestamp,
                                        vector,
                                        roi
                                    )
                                )

                                ultimo_slot[sello] = slot

                        break

                numero += 1

                if numero % 300 == 0:
                    print(
                        f"Fotogramas procesados: {numero}"
                    )

    finally:
        cap.release()

    print("\nGuardando dataset...")

    for sello, datos in registros.items():

        if datos:
            guardar_muestra(sello, datos, muestra)

        else:
            print(f"{sello}: sin detecciones válidas")

    total = sum(
        len(datos) for datos in registros.values()
    )

    print(f"\nTotal de pares guardados: {total}")

# Carga del dataset para las redes neuronales
def cargar_dataset(muestra="muestra_001"):

    X_mlp = []
    X_cnn = []
    y = []

    columnas = [
        f"{lado}_{i}_{c}"
        for lado in ("left", "right")
        for i in range(21)
        for c in ("x", "y", "z")
    ]

    print(f"\n----- CARGA DEL DATASET: {muestra} -----")

    for sello, _, _ in SELLOS:

        carpeta = DATASET / sello / muestra

        archivo = carpeta / "landmarks.csv"
        frames = carpeta / "frames"

        cantidad = 0

        if not archivo.is_file():

            print(f"{sello}: sin datos")
            continue

        with archivo.open(
            "r", newline="", encoding="utf-8"
        ) as f:

            reader = csv.DictReader(f)

            for fila in reader:

                numero = int(fila["frame"])

                ruta = frames / f"frame_{numero:05d}.jpg"

                if not ruta.is_file():
                    continue

                # Coordenadas para la MLP
                vector = np.array(
                    [float(fila[c]) for c in columnas],
                    dtype=np.float32
                )

                if not np.isfinite(vector).all():
                    continue

                # Imagen para la CNN
                imagen = cv.imdecode(
                    np.frombuffer(
                        ruta.read_bytes(),
                        dtype=np.uint8
                    ),
                    cv.IMREAD_COLOR
                )

                if imagen is None:
                    continue

                if imagen.shape != (128, 128, 3):
                    continue

                # Almacenar los datos
                X_mlp.append(vector)
                X_cnn.append(imagen)
                y.append(sello)

                cantidad += 1

        print(f"{sello}: {cantidad} muestras")

    if not y:
        raise RuntimeError("El dataset no contiene datos válidos")

    X_mlp = np.array(X_mlp, dtype=np.float32)
    X_cnn = np.array(X_cnn, dtype=np.uint8)
    y = np.array(y)

    print("\n----- DIMENSIONES -----")
    print("X_mlp:", X_mlp.shape)
    print("X_cnn:", X_cnn.shape)
    print("y:", y.shape)
    print("Clases:", len(np.unique(y)))

    return X_mlp, X_cnn, y

# Carga de ambos videos
def cargar_dataset_combinado():

    X_mlp_jose, X_cnn_jose, y_jose = cargar_dataset(
        "muestra_001"
    )

    X_mlp_nelson, X_cnn_nelson, y_nelson = cargar_dataset(
        "muestra_002"
    )

    X_mlp = np.concatenate(
        (X_mlp_jose, X_mlp_nelson),
        axis=0
    )

    X_cnn = np.concatenate(
        (X_cnn_jose, X_cnn_nelson),
        axis=0
    )

    y = np.concatenate(
        (y_jose, y_nelson)
    )

    # Identificar el origen de cada muestra
    grupos = np.array(
        ["muestra_001"] * len(y_jose)
        + ["muestra_002"] * len(y_nelson)
    )

    print("\n----- DATASET COMBINADO -----")

    print("Jose:", len(y_jose))
    print("Nelson:", len(y_nelson))
    print("Total:", len(y))

    print("X_mlp:", X_mlp.shape)
    print("X_cnn:", X_cnn.shape)

    for sello, _, _ in SELLOS:

        n_jose = np.sum(y_jose == sello)
        n_nelson = np.sum(y_nelson == sello)

        print(
            f"{sello}: "
            f"Jose={n_jose} | "
            f"Nelson={n_nelson} | "
            f"Total={n_jose + n_nelson}"
        )

    return X_mlp, X_cnn, y, grupos

# Preprocesamiento de las imágenes del dataset
def preprocesar_dataset(X_cnn):

    X_cnn_clahe = []

    for imagen in X_cnn:

        imagen_procesada = aplicar_clahe(imagen)

        X_cnn_clahe.append(imagen_procesada)

    X_cnn_clahe = np.array(
        X_cnn_clahe,
        dtype=np.uint8
    )

    print("\n----- PREPROCESAMIENTO -----")
    print("ROI originales:", X_cnn.shape)
    print("ROI con CLAHE:", X_cnn_clahe.shape)

    return X_cnn_clahe

# Preprocesamiento de las coordenadas para la MLP
def preprocesar_landmarks(X_mlp):

    X_mlp_normalizado = []

    for vector in X_mlp:

        vector_normalizado = normalizar_landmarks(
            vector
        )

        X_mlp_normalizado.append(
            vector_normalizado
        )

    X_mlp_normalizado = np.array(
        X_mlp_normalizado,
        dtype=np.float32
    )

    print("\n----- NORMALIZACION GEOMETRICA -----")
    print("Landmarks originales:", X_mlp.shape)
    print("Landmarks normalizados:", X_mlp_normalizado.shape)

    return X_mlp_normalizado

# Partición temporal del dataset
def dividir_dataset(y):

    train = []
    val = []
    test = []

    print("\n----- PARTICION DEL DATASET -----")

    for sello, _, _ in SELLOS:

        indices = np.where(y == sello)[0]

        n = len(indices)

        if n < MIN_MUESTRAS:

            print(
                f"{sello}: omitido ({n} muestras)"
            )

            continue

        corte_train = int(n * PORCENTAJE_TRAIN)

        corte_val = int(
            n * (PORCENTAJE_TRAIN + PORCENTAJE_VAL)
        )

        # Separación temporal entre conjuntos
        idx_train = indices[:corte_train - 1]

        idx_val = indices[corte_train:corte_val - 1]

        idx_test = indices[corte_val:]

        train.extend(idx_train)
        val.extend(idx_val)
        test.extend(idx_test)

        print(
            f"{sello}: "
            f"Train={len(idx_train)} | "
            f"Val={len(idx_val)} | "
            f"Test={len(idx_test)}"
        )

    train = np.array(train, dtype=int)
    val = np.array(val, dtype=int)
    test = np.array(test, dtype=int)

    print("\n----- RESUMEN PARTICION -----")
    print("Entrenamiento:", len(train))
    print("Validacion:", len(val))
    print("Prueba:", len(test))
    print("Clases utilizadas:", len(np.unique(y[train])))

    return train, val, test

# Partición temporal del dataset combinado
def dividir_dataset_combinado(y, grupos):

    train = []
    val = []
    test = []

    print("\n----- PARTICION DEL DATASET COMBINADO -----")

    for sello, _, _ in SELLOS:

        indices_sello = np.where(y == sello)[0]

        if len(indices_sello) < MIN_MUESTRAS:

            print(f"{sello}: omitido")
            continue

        train_sello = []
        val_sello = []
        test_sello = []

        for grupo in np.unique(grupos):

            indices = np.where(
                (y == sello) & (grupos == grupo)
            )[0]

            n = len(indices)

            # Grabaciones con pocas muestras
            if n < 15:

                train_sello.extend(indices)
                continue

            corte_train = int(
                n * PORCENTAJE_TRAIN
            )

            corte_val = int(
                n * (PORCENTAJE_TRAIN + PORCENTAJE_VAL)
            )

            # Separación temporal
            idx_train = indices[:corte_train - 1]

            idx_val = indices[
                corte_train:corte_val - 1
            ]

            idx_test = indices[corte_val:]

            train_sello.extend(idx_train)
            val_sello.extend(idx_val)
            test_sello.extend(idx_test)

        train.extend(train_sello)
        val.extend(val_sello)
        test.extend(test_sello)

        print(
            f"{sello}: "
            f"Train={len(train_sello)} | "
            f"Val={len(val_sello)} | "
            f"Test={len(test_sello)}"
        )

    train = np.array(train, dtype=int)
    val = np.array(val, dtype=int)
    test = np.array(test, dtype=int)

    print("\n----- RESUMEN PARTICION COMBINADA -----")

    print("Entrenamiento:", len(train))
    print("Validacion:", len(val))
    print("Prueba:", len(test))

    descartadas = (
        len(y) - len(train) - len(val) - len(test)
    )

    print("Muestras descartadas:", descartadas)

    print("Clases Train:", len(np.unique(y[train])))
    print("Clases Val:", len(np.unique(y[val])))
    print("Clases Test:", len(np.unique(y[test])))

    return train, val, test

# Arquitectura de la red neuronal MLP
def crear_mlp(n_clases, n_caracteristicas=126):

    modelo = tf.keras.Sequential([

        tf.keras.Input(shape=(n_caracteristicas,)),

        tf.keras.layers.Dense(
            128, activation="relu"
        ),

        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(
            64, activation="relu"
        ),

        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(
            32, activation="relu"
        ),

        tf.keras.layers.Dense(
            n_clases, activation="softmax"
        )
    ])

    modelo.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]
    )

    return modelo

# Entrenamiento de la red neuronal MLP
def entrenar_mlp(X_mlp, y, train, val, archivo_modelo=MLP_FILE, archivo_datos=MLP_DATOS, nombre_historial="historial_mlp.csv"):

    tf.keras.utils.set_random_seed(SEED)

    # Identificar las clases utilizadas
    clases = np.unique(y[train])

    diccionario = {
        clase: i
        for i, clase in enumerate(clases)
    }

    # Convertir las etiquetas a números
    y_train = np.array([
        diccionario[sello]
        for sello in y[train]
    ])

    y_val = np.array([
        diccionario[sello]
        for sello in y[val]
    ])

    # Estandarización de las características
    escalador = StandardScaler()

    X_train = escalador.fit_transform(
        X_mlp[train]
    ).astype(np.float32)

    X_val = escalador.transform(
        X_mlp[val]
    ).astype(np.float32)

    # Compensar el desequilibrio entre clases
    pesos = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(clases)),
        y=y_train
    )

    pesos_clases = {
        i: float(peso)
        for i, peso in enumerate(pesos)
    }

    # Construir la red
    modelo = crear_mlp(
        len(clases),
        n_caracteristicas=X_mlp.shape[1]
    )

    modelo.summary()

    # Control del entrenamiento
    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6
        )
    ]

    print("\n----- ENTRENAMIENTO MLP -----")

    historial = modelo.fit(

        X_train,
        y_train,

        validation_data=(X_val, y_val),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        class_weight=pesos_clases,

        callbacks=callbacks,

        verbose=1
    )

    # Guardar el modelo entrenado
    RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    modelo.save(archivo_modelo)

    joblib.dump(
        {
            "escalador": escalador,
            "clases": clases
        },
        archivo_datos
    )

    # Guardar el historial del entrenamiento
    with (RESULTADOS / nombre_historial).open(
        "w", newline="", encoding="utf-8"
    ) as archivo:

        writer = csv.writer(archivo)

        writer.writerow(
            historial.history.keys()
        )

        writer.writerows(
            zip(*historial.history.values())
        )

    print("\nModelo MLP guardado correctamente")

    return modelo, historial

# Carga del modelo MLP entrenado
def cargar_mlp(archivo_modelo=MLP_FILE, archivo_datos=MLP_DATOS):

    modelo = tf.keras.models.load_model(
        archivo_modelo
    )

    datos = joblib.load(
        archivo_datos
    )

    escalador = datos["escalador"]

    clases = datos["clases"]

    print("Modelo MLP cargado correctamente")
    print("Archivo:", archivo_modelo.name)
    print("Caracteristicas:", modelo.input_shape[-1])

    return modelo, escalador, clases

# Predicción de sellos mediante la MLP
def predecir_mlp(result, modelo, escalador, clases, usar_geometria=False):

    vector = extraer_landmarks(result)

    if vector is None:
        return None, 0.0

    try:

        vector = normalizar_landmarks(vector)

    except ValueError:

        return None, 0.0

    # Incorporar distancias y ángulos
    if usar_geometria:

        geometria = extraer_geometria(vector)

        vector = np.concatenate(
            (vector, geometria)
        )

    vector = vector.reshape(1, -1)

    vector = escalador.transform(vector)

    vector = vector.astype(np.float32)

    probabilidades = modelo(
        vector,
        training=False
    ).numpy()[0]

    indice = np.argmax(probabilidades)

    sello = clases[indice]

    confianza = float(probabilidades[indice])

    return sello, confianza

# Arquitectura de la red neuronal CNN:
def crear_cnn(n_clases, canales=3):

    modelo = tf.keras.Sequential([

        tf.keras.Input(shape=(128, 128, canales)),

        tf.keras.layers.Rescaling(1.0 / 255),

        tf.keras.layers.Conv2D(
            32, (3, 3),
            padding="same",
            activation="relu"
        ),

        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Conv2D(
            64, (3, 3),
            padding="same",
            activation="relu"
        ),

        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Conv2D(
            128, (3, 3),
            padding="same",
            activation="relu"
        ),

        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.AveragePooling2D((4, 4)),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            64, activation="relu"
        ),

        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(
            n_clases, activation="softmax"
        )
    ])

    modelo.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]
    )

    return modelo

# Entrenamiento de la red neuronal CNN:
def entrenar_cnn(
    X_cnn,
    y,
    train,
    val,
    archivo_modelo=CNN_FILE,
    archivo_datos=CNN_DATOS,
    nombre_historial="historial_cnn_v2.csv"
):

    tf.keras.utils.set_random_seed(SEED)

    clases = np.unique(y[train])

    diccionario = {
        clase: i
        for i, clase in enumerate(clases)
    }

    y_train = np.array([
        diccionario[sello]
        for sello in y[train]
    ])

    y_val = np.array([
        diccionario[sello]
        for sello in y[val]
    ])

    X_train = X_cnn[train]
    X_val = X_cnn[val]

    # Compensar el desequilibrio entre clases
    pesos = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(clases)),
        y=y_train
    )

    pesos_clases = {
        i: float(peso)
        for i, peso in enumerate(pesos)
    }

    modelo = crear_cnn(
        len(clases),
        canales=X_cnn.shape[-1]
    )

    modelo.summary()

    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6
        )
    ]

    print("\n----- ENTRENAMIENTO CNN -----")

    historial = modelo.fit(

        X_train,
        y_train,

        validation_data=(X_val, y_val),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        class_weight=pesos_clases,

        callbacks=callbacks,

        verbose=1
    )

    RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    modelo.save(archivo_modelo)

    joblib.dump(
        {"clases": clases},
        archivo_datos
    )

    # Guardar historial
    with (RESULTADOS / nombre_historial).open(
        "w", newline="", encoding="utf-8"
    ) as archivo:

        writer = csv.writer(archivo)

        writer.writerow(
            historial.history.keys()
        )

        writer.writerows(
            zip(*historial.history.values())
        )

    print("\nModelo CNN guardado correctamente")

    return modelo, historial

# Carga del modelo CNN entrenado
def cargar_cnn(
    archivo_modelo=CNN_FILE,
    archivo_datos=CNN_DATOS
):

    modelo = tf.keras.models.load_model(
        archivo_modelo
    )

    datos = joblib.load(
        archivo_datos
    )

    clases = datos["clases"]

    print("Modelo CNN cargado correctamente")
    print("Archivo:", archivo_modelo.name)
    print("Entrada:", modelo.input_shape)

    return modelo, clases

# Predicción de sellos mediante la CNN
def predecir_cnn(
    roi_clahe,
    modelo,
    clases,
    usar_canny=False
):

    if usar_canny:

        bordes = aplicar_canny(roi_clahe)

        roi_clahe = np.dstack(
            (roi_clahe, bordes)
        )

    imagen = np.expand_dims(
        roi_clahe,
        axis=0
    )

    probabilidades = modelo(
        imagen,
        training=False
    ).numpy()[0]

    indice = np.argmax(probabilidades)

    sello = clases[indice]

    confianza = float(probabilidades[indice])

    return sello, confianza

# Evaluación de las redes neuronales
def evaluar_modelo(y_real, y_pred, clases, nombre):

    print(f"\n----- EVALUACION {nombre.upper()} -----")

    accuracy = accuracy_score(y_real, y_pred)

    precision = precision_score(
        y_real, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_real, y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_real, y_pred,
        average="macro",
        zero_division=0
    )

    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1-score:  {f1 * 100:.2f}%")

    print(classification_report(
        y_real,
        y_pred,
        labels=clases,
        zero_division=0
    ))

    # Matriz de confusión
    fig, ax = plt.subplots(figsize=(9, 7))

    ConfusionMatrixDisplay.from_predictions(
        y_real,
        y_pred,
        labels=clases,
        cmap="Blues",
        xticks_rotation=45,
        ax=ax
    )

    ax.set_title(f"Matriz de confusion - {nombre}")
    ax.set_xlabel("Sello predicho")
    ax.set_ylabel("Sello real")

    plt.tight_layout()

    plt.savefig(
        RESULTADOS / f"matriz_{nombre.lower()}.png",
        dpi=300
    )

    plt.close(fig)

# Comparación de ambas redes sobre los mismos datos
def evaluar_redes(modelo, escalador, clases, modelo_cnn, clases_cnn, X_mlp, X_cnn, y, indices, conjunto="validacion"):

    y_real = y[indices]

    # Evaluación MLP
    X_eval_mlp = escalador.transform(
        X_mlp[indices]
    ).astype(np.float32)

    probabilidades_mlp = modelo.predict(
        X_eval_mlp,
        verbose=0
    )

    pred_mlp = clases[
        np.argmax(probabilidades_mlp, axis=1)
    ]

    evaluar_modelo(
        y_real,
        pred_mlp,
        clases,
        f"MLP_{conjunto}"
    )

    # Evaluación CNN
    probabilidades_cnn = modelo_cnn.predict(
        X_cnn[indices],
        verbose=0
    )

    pred_cnn = clases_cnn[
        np.argmax(probabilidades_cnn, axis=1)
    ]

    evaluar_modelo(
        y_real,
        pred_cnn,
        clases_cnn,
        f"CNN_v2_{conjunto}"
    )

# Experimento CNN sin CLAHE
def experimento_sin_clahe(X_cnn, y, train, val):

    print("\n----- EXPERIMENTO SIN CLAHE -----")

    if (
        not CNN_SIN_CLAHE_FILE.is_file()
        or not CNN_SIN_CLAHE_DATOS.is_file()
    ):

        entrenar_cnn(
            X_cnn,
            y,
            train,
            val,
            archivo_modelo=CNN_SIN_CLAHE_FILE,
            archivo_datos=CNN_SIN_CLAHE_DATOS,
            nombre_historial="historial_cnn_sin_clahe.csv"
        )

    modelo = tf.keras.models.load_model(
        CNN_SIN_CLAHE_FILE
    )

    datos = joblib.load(CNN_SIN_CLAHE_DATOS)

    clases = datos["clases"]

    probabilidades = modelo.predict(
        X_cnn[val],
        verbose=0
    )

    predicciones = clases[
        np.argmax(probabilidades, axis=1)
    ]

    evaluar_modelo(
        y[val],
        predicciones,
        clases,
        "CNN_sin_CLAHE_validacion"
    )

# Experimento MLP sin normalización geométrica
def experimento_sin_normalizacion(X_mlp, y, train, val):

    print("\n----- EXPERIMENTO SIN NORMALIZACION -----")

    if (
        not MLP_SIN_NORM_FILE.is_file()
        or not MLP_SIN_NORM_DATOS.is_file()
    ):

        entrenar_mlp(
            X_mlp,
            y,
            train,
            val,
            archivo_modelo=MLP_SIN_NORM_FILE,
            archivo_datos=MLP_SIN_NORM_DATOS,
            nombre_historial="historial_mlp_sin_norm.csv"
        )

    modelo = tf.keras.models.load_model(
        MLP_SIN_NORM_FILE
    )

    datos = joblib.load(MLP_SIN_NORM_DATOS)

    escalador = datos["escalador"]
    clases = datos["clases"]

    X_val = escalador.transform(
        X_mlp[val]
    ).astype(np.float32)

    probabilidades = modelo.predict(
        X_val,
        verbose=0
    )

    predicciones = clases[
        np.argmax(probabilidades, axis=1)
    ]

    evaluar_modelo(
        y[val],
        predicciones,
        clases,
        "MLP_sin_norm_validacion"
    )

# Experimento CNN con CLAHE y Canny
def experimento_canny(X_cnn_canny, y, train, val):

    print("\n----- EXPERIMENTO CON CANNY -----")

    if (
        not CNN_CANNY_FILE.is_file()
        or not CNN_CANNY_DATOS.is_file()
    ):

        entrenar_cnn(
            X_cnn_canny,
            y,
            train,
            val,
            archivo_modelo=CNN_CANNY_FILE,
            archivo_datos=CNN_CANNY_DATOS,
            nombre_historial="historial_cnn_canny.csv"
        )

    modelo = tf.keras.models.load_model(
        CNN_CANNY_FILE
    )

    datos = joblib.load(CNN_CANNY_DATOS)

    clases = datos["clases"]

    probabilidades = modelo.predict(
        X_cnn_canny[val],
        verbose=0
    )

    predicciones = clases[
        np.argmax(probabilidades, axis=1)
    ]

    evaluar_modelo(
        y[val],
        predicciones,
        clases,
        "CNN_canny_validacion"
    )

# Experimento CNN con CLAHE y Sobel
def experimento_sobel(X_cnn_sobel, y, train, val):

    print("\n----- EXPERIMENTO CON SOBEL -----")

    if (
        not CNN_SOBEL_FILE.is_file()
        or not CNN_SOBEL_DATOS.is_file()
    ):

        entrenar_cnn(
            X_cnn_sobel,
            y,
            train,
            val,
            archivo_modelo=CNN_SOBEL_FILE,
            archivo_datos=CNN_SOBEL_DATOS,
            nombre_historial="historial_cnn_sobel.csv"
        )

    modelo = tf.keras.models.load_model(
        CNN_SOBEL_FILE
    )

    datos = joblib.load(CNN_SOBEL_DATOS)

    clases = datos["clases"]

    probabilidades = modelo.predict(
        X_cnn_sobel[val],
        verbose=0
    )

    predicciones = clases[
        np.argmax(probabilidades, axis=1)
    ]

    evaluar_modelo(
        y[val],
        predicciones,
        clases,
        "CNN_sobel_validacion"
    )

# Experimento MLP con landmarks y HOG
def experimento_hog(X_mlp_hog, y, train, val):

    print("\n----- EXPERIMENTO CON HOG -----")

    if (
        not MLP_HOG_FILE.is_file()
        or not MLP_HOG_DATOS.is_file()
    ):

        entrenar_mlp(
            X_mlp_hog,
            y,
            train,
            val,
            archivo_modelo=MLP_HOG_FILE,
            archivo_datos=MLP_HOG_DATOS,
            nombre_historial="historial_mlp_hog.csv"
        )

    modelo = tf.keras.models.load_model(
        MLP_HOG_FILE
    )

    datos = joblib.load(MLP_HOG_DATOS)

    escalador = datos["escalador"]
    clases = datos["clases"]

    X_val = escalador.transform(
        X_mlp_hog[val]
    ).astype(np.float32)

    probabilidades = modelo.predict(
        X_val,
        verbose=0
    )

    predicciones = clases[
        np.argmax(probabilidades, axis=1)
    ]

    evaluar_modelo(
        y[val],
        predicciones,
        clases,
        "MLP_hog_validacion"
    )

# Experimento MLP con descriptores geometricos
def experimento_geometria(X_mlp_geometria, y, train, val):

    print("\n----- EXPERIMENTO CON GEOMETRIA -----")

    if (
        not MLP_GEOMETRIA_FILE.is_file()
        or not MLP_GEOMETRIA_DATOS.is_file()
    ):

        entrenar_mlp(
            X_mlp_geometria,
            y,
            train,
            val,
            archivo_modelo=MLP_GEOMETRIA_FILE,
            archivo_datos=MLP_GEOMETRIA_DATOS,
            nombre_historial="historial_mlp_geometria.csv"
        )

    modelo = tf.keras.models.load_model(
        MLP_GEOMETRIA_FILE
    )

    datos = joblib.load(MLP_GEOMETRIA_DATOS)

    escalador = datos["escalador"]
    clases = datos["clases"]

    X_val = escalador.transform(
        X_mlp_geometria[val]
    ).astype(np.float32)

    probabilidades = modelo.predict(
        X_val,
        verbose=0
    )

    predicciones = clases[
        np.argmax(probabilidades, axis=1)
    ]

    evaluar_modelo(
        y[val],
        predicciones,
        clases,
        "MLP_geometria_validacion"
    )

# Generación de curvas de aprendizaje
def graficar_historial(archivo_csv, nombre):

    ruta = RESULTADOS / archivo_csv

    if not ruta.is_file():
        print(f"Historial no encontrado: {archivo_csv}")
        return

    with ruta.open("r", encoding="utf-8") as archivo:

        datos = list(csv.DictReader(archivo))

    epocas = np.arange(1, len(datos) + 1)

    accuracy = [
        float(fila["accuracy"])
        for fila in datos
    ]

    val_accuracy = [
        float(fila["val_accuracy"])
        for fila in datos
    ]

    loss = [
        float(fila["loss"])
        for fila in datos
    ]

    val_loss = [
        float(fila["val_loss"])
        for fila in datos
    ]

    # Gráfica de accuracy
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        epocas, accuracy,
        label="Entrenamiento"
    )

    ax.plot(
        epocas, val_accuracy,
        label="Validacion"
    )

    ax.set_title(f"Accuracy - {nombre}")
    ax.set_xlabel("Epoca")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        RESULTADOS / f"accuracy_{nombre}.png",
        dpi=300
    )

    plt.close(fig)

    # Gráfica de loss
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        epocas, loss,
        label="Entrenamiento"
    )

    ax.plot(
        epocas, val_loss,
        label="Validacion"
    )

    ax.set_title(f"Loss - {nombre}")
    ax.set_xlabel("Epoca")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        RESULTADOS / f"loss_{nombre}.png",
        dpi=300
    )

    plt.close(fig)

    print(f"Graficas generadas: {nombre}")

# Generación de todas las curvas de aprendizaje
def graficar_resultados():

    historiales = [

        ("historial_mlp.csv", "MLP"),

        ("historial_mlp_sin_norm.csv",
         "MLP_sin_norm"),

        ("historial_cnn.csv", "CNN_V1"),

        ("historial_cnn_v2.csv", "CNN_V2"),

        ("historial_cnn_sin_clahe.csv",
         "CNN_sin_CLAHE"),

        ("historial_cnn_canny.csv",
         "CNN_Canny"),

        ("historial_cnn_sobel.csv",
         "CNN_Sobel"),

        ("historial_mlp_hog.csv",
         "MLP_HOG"),

        ("historial_mlp_geometria.csv",
         "MLP_Geometria")
    ]

    print("\n----- GRAFICAS DE ENTRENAMIENTO -----")

    for archivo, nombre in historiales:

        graficar_historial(archivo, nombre)

# Visualización de la cámara en tiempo real
def camara(modelo, escalador, clases, modelo_cnn, clases_cnn, usar_geometria=False):

    cap = cv.VideoCapture(0)

    if not cap.isOpened():
        print("Error al abrir la cámara")
        return

    # Configuración de la ventana principal
    cv.namedWindow("Detector de Jutsus", cv.WINDOW_NORMAL)
    cv.resizeWindow("Detector de Jutsus", 1280, 720)

    # Configuración de la ventana secundaria
    cv.namedWindow(
        "ROI Original - CLAHE - Canny",
        cv.WINDOW_NORMAL
    )

    cv.resizeWindow(
        "ROI Original - CLAHE - Canny",
        768, 256
    )

    inicio = time.monotonic()
    ultimo_timestamp = -1

    ultimo_cnn = float("-inf")
    texto_cnn = "CNN: Esperando..."

    with crear_detector() as detector:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

            imagen = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = max(
                int((time.monotonic() - inicio) * 1000),
                ultimo_timestamp + 1
            )

            ultimo_timestamp = timestamp

            result = detector.detect_for_video(
                imagen, timestamp
            )

            limites = None
            # Extracción de ROI
            if len(result.hand_landmarks) == 2:

                limites = limites_roi(
                    frame, result.hand_landmarks
                )

                if limites is not None:

                    roi = recortar(frame, limites)

                    x1, y1, x2, y2 = limites

                    cv.rectangle(
                        frame,
                        (x1, y1),
                        (x2 - 1, y2 - 1),
                        (0, 255, 0),
                        2
                    )

                    # Predicción del sello
                    sello, confianza = predecir_mlp(
                        result,
                        modelo,
                        escalador,
                        clases,
                        usar_geometria=usar_geometria
                    )

                    if sello is not None:

                        if confianza >= 0.75:

                            texto = (
                                f"MLP: {sello.upper()} "
                                f"{confianza * 100:.1f}%"
                            )

                        else:

                            texto = "MLP: Sello incierto"

                        cv.putText(
                            frame,
                            texto,
                            (x1, max(25, y1 - 10)),
                            cv.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2
                        )

                    roi_clahe = aplicar_clahe(roi)

                    # Predicción mediante la CNN
                    ahora = time.monotonic()

                    if ahora - ultimo_cnn >= 1.0 / FPS_CNN:

                        sello_cnn, confianza_cnn = predecir_cnn(
                            roi_clahe,
                            modelo_cnn,
                            clases_cnn,
                            usar_canny=USAR_CANNY
                        )

                        texto_cnn = (
                            f"CNN: {sello_cnn.upper()} "
                            f"{confianza_cnn * 100:.1f}%"
                        )

                        ultimo_cnn = time.monotonic()

                    cv.putText(
                        frame,
                        texto_cnn,
                        (x1, min(frame.shape[0] - 10, y2 + 25)),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 165, 255),
                        2
                    )

                    # Visualización de las técnicas de PDI
                    bordes = aplicar_canny(roi_clahe)

                    bordes_bgr = cv.cvtColor(
                        bordes,
                        cv.COLOR_GRAY2BGR
                    )

                    comparacion = np.hstack(
                        (roi, roi_clahe, bordes_bgr)
                    )

                    cv.imshow(
                        "ROI Original - CLAHE - Canny",
                        comparacion
                    )

            # Reiniciar cuando no existe una ROI válida
            if limites is None:

                ultimo_cnn = float("-inf")
                texto_cnn = "CNN: Esperando..."

                cv.imshow(
                    "ROI Original - CLAHE - Canny",
                    np.zeros((128, 384, 3), dtype=np.uint8)
                )

            # Dibujar las articulaciones
            dibujar(frame, result)

            cv.imshow("Detector de Jutsus", frame)

            if cv.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv.destroyAllWindows()


# Ejecución de los experimentos
def ejecutar_experimentos():

    # Carga del dataset de Jose y Nelson
    X_mlp, X_cnn, y, grupos = cargar_dataset_combinado()

    X_cnn_clahe = preprocesar_dataset(X_cnn)

    X_mlp_normalizado = preprocesar_landmarks(X_mlp)

    # Particion temporal por grabacion
    train, val, test = dividir_dataset_combinado(y, grupos)

    # Procesamiento mediante Canny
    X_cnn_canny = preprocesar_canny(X_cnn_clahe)

    # Comparación visual
    visualizar_canny(X_cnn, X_cnn_clahe, y, train)

    # Procesamiento mediante Sobel
    X_cnn_sobel = preprocesar_sobel(X_cnn_clahe)

    # Comparación visual
    visualizar_sobel(X_cnn, X_cnn_clahe, y, train)

    # Procesamiento mediante HOG
    X_mlp_hog = preprocesar_hog(X_cnn_clahe, X_mlp_normalizado)

    # Comparación visual
    visualizar_hog(X_cnn, X_cnn_clahe, y, train)

    # Extracción de características geométricas
    X_mlp_geometria = preprocesar_geometria(X_mlp_normalizado)

    # Entrenar MLP si no existe
    if not MLP_FILE.is_file() or not MLP_DATOS.is_file():

        entrenar_mlp(X_mlp_normalizado, y, train, val)

    # Entrenar CNN si no existe
    if not CNN_FILE.is_file() or not CNN_DATOS.is_file():

        entrenar_cnn(X_cnn_clahe, y, train, val)

    # Cargar ambas redes neuronales
    modelo, escalador, clases = cargar_mlp()

    modelo_cnn, clases_cnn = cargar_cnn()

    # Evaluación de ambas redes
    evaluar_redes(
        modelo,
        escalador,
        clases,
        modelo_cnn,
        clases_cnn,
        X_mlp_normalizado,
        X_cnn_clahe,
        y,
        val
    )

    # Comparación experimental sin CLAHE
    experimento_sin_clahe(X_cnn, y, train, val)

    # Comparación experimental sin normalización
    experimento_sin_normalizacion(X_mlp, y, train, val)

    # Evaluación final sobre el conjunto de prueba
#    evaluar_redes(
#        modelo,
#        escalador,
#        clases,
#        modelo_cnn,
#        clases_cnn,
#        X_mlp_normalizado,
#        X_cnn_clahe,
#        y,
#        test,
#        conjunto="test"
#    )

    # Comparación experimental con Canny
    experimento_canny(X_cnn_canny, y, train, val)

    # Comparación experimental con Sobel
    experimento_sobel(X_cnn_sobel, y, train, val)

    # Comparación experimental con HOG
    experimento_hog(X_mlp_hog, y, train, val)

    # Comparación experimental con geometría
    experimento_geometria(X_mlp_geometria, y, train, val)

    # Generación de curvas de aprendizaje
    graficar_resultados()

# Evaluación definitiva de los modelos seleccionados
def evaluar_modelos_finales():

    print("\n----- EVALUACION FINAL -----")

    # Cargar dataset combinado
    X_mlp, X_cnn, y, grupos = cargar_dataset_combinado()

    # Recuperar la partición original
    train, val, test = dividir_dataset_combinado(
        y,
        grupos
    )

    # Preprocesamiento para la MLP
    X_mlp_normalizado = preprocesar_landmarks(
        X_mlp[test]
    )

    X_mlp_geometria = preprocesar_geometria(
        X_mlp_normalizado
    )

    # Preprocesamiento para la CNN
    X_cnn_clahe = preprocesar_dataset(
        X_cnn[test]
    )

    X_cnn_canny = preprocesar_canny(
        X_cnn_clahe
    )

    # Cargar MLP seleccionada
    modelo, escalador, clases = cargar_mlp(
        MLP_GEOMETRIA_FILE,
        MLP_GEOMETRIA_DATOS
    )

    # Cargar CNN seleccionada
    modelo_cnn, clases_cnn = cargar_cnn(
        CNN_CANNY_FILE,
        CNN_CANNY_DATOS
    )

    # Estandarización de las características
    X_test_mlp = escalador.transform(
        X_mlp_geometria
    ).astype(np.float32)

    # Predicción MLP
    probabilidades_mlp = modelo.predict(
        X_test_mlp,
        verbose=0
    )

    pred_mlp = clases[
        np.argmax(probabilidades_mlp, axis=1)
    ]

    # Predicción CNN
    probabilidades_cnn = modelo_cnn.predict(
        X_cnn_canny,
        verbose=0
    )

    pred_cnn = clases_cnn[
        np.argmax(probabilidades_cnn, axis=1)
    ]

    # Etiquetas reales
    y_real = y[test]

    # Evaluación MLP
    evaluar_modelo(
        y_real,
        pred_mlp,
        clases,
        "MLP_geometria_test"
    )

    # Evaluación CNN
    evaluar_modelo(
        y_real,
        pred_cnn,
        clases_cnn,
        "CNN_canny_test"
    )

    print("\n----- EVALUACION FINAL COMPLETADA -----")


# Ejecución principal del programa
if __name__ == "__main__":

    # Ejecutar experimentos solamente cuando corresponda
    if MODO_EXPERIMENTAL:

        ejecutar_experimentos()

    # Selección de la MLP
    while True:
        print("¿Que desea?, Elija una opcion:")
        print("\n (1) Recolectar | (2) MLP y CNN | (s) Salir")
        op=input("Opcion: ").strip().lower()
        if op=="s":
            break
        try:
            if op=="1":
                recolectar_camara()
            elif op=="2":
                if USAR_GEOMETRIA:
                    modelo, escalador, clases = cargar_mlp(MLP_GEOMETRIA_FILE, MLP_GEOMETRIA_DATOS)
                    print("\nMLP seleccionada: GEOMETRIA")
                else:
                    modelo, escalador, clases = cargar_mlp()
                    print("\nMLP seleccionada: ORIGINAL")

                if USAR_CANNY:
                    modelo_cnn, clases_cnn = cargar_cnn(CNN_CANNY_FILE, CNN_CANNY_DATOS)
                    print("\nCNN seleccionada: CLAHE + CANNY")
                else:
                    modelo_cnn, clases_cnn = cargar_cnn()
                    print("\nCNN seleccionada: CLAHE")

                # Reconocimiento en tiempo real
                camara(modelo, escalador, clases, modelo_cnn, clases_cnn, usar_geometria=USAR_GEOMETRIA)
            else: 
                print("Opcion invalida")
        except KeyboardInterrupt:
            print("\nInterrupcion detectada. Saliendo...")
            break
        except (FileNotFoundError,ValueError,RuntimeError) as e: 
            print("Error:",e)
            break
