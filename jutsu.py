import mediapipe as mp
import cv2 as cv
import time
import csv
import numpy as np
import panda as pd
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
import tensorflow as tf
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence
from sklearn.model_selection import train_test.split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay,
    classification_report
)
import joblib


# CONFIGURACIÓN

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

# FUNCIONES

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

# MEDIAPIPE

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4,
    min_hand_tracking_confidence=0.6
)

# CÁMARA

cap = cv.VideoCapture(0)

if not cap.isOpened():
    raise SystemExit("No se pudo abrir la cámara.")

cv.namedWindow("Grabador de Jutsus", cv.WINDOW_NORMAL)
cv.resizeWindow("Grabador de Jutsus", 1200, 700)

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

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def grabar(options, sample_number):
    recording = False
    sample_rows = []
    sample_images = []

    frame_index = 0
    sample_start_time = 0.0

    start_time = time.monotonic()
    last_timestamp = -1

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("No se pudo recibir el fotograma.")
                break

            frame_original = frame.copy()
            rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            timestamp_ms = max(timestamp_ms, last_timestamp + 1)
            last_timestamp = timestamp_ms

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            cantidad_manos = len(result.hand_landmarks)

            if recording:
                frame_index += 1
                if cantidad_manos > 0:
                    vector = obtener_vector(result)
                    tiempo_muestra = int((time.monotonic() - sample_start_time) * 1000)
                    sample_rows.append([frame_index, tiempo_muestra, cantidad_manos] + vector)

                    roi = recortar_manos(frame_original, result.hand_landmarks)
                    if roi is not None:
                        sample_images.append((frame_index, roi))

            h, w = frame.shape[:2]
            for hand in result.hand_landmarks:
                points = [
                    (int(landmark.x * w), int(landmark.y * h))
                    for landmark in hand
                ]

                for start, end in HAND_CONNECTIONS:
                    cv.line(frame, points[start], points[end], (0, 255, 0), 2)

                for point in points:
                    cv.circle(frame, point, 4, (0, 0, 255), -1)

            estado = "GRABANDO" if recording else "ESPERANDO"
            cv.putText(frame, f"Etiqueta: {ETIQUETA}", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv.putText(frame, f"Estado: {estado}", (10, 60), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv.imshow("Grabador de Jutsus", frame)

            key = cv.waitKey(1) & 0xFF

            if key == ord("r") and not recording:
                recording = True
                sample_rows = []
                sample_images = []
                frame_index = 0
                sample_start_time = time.monotonic()
                print("Grabacion Iniciada")

            elif key == ord("s") and recording:
                recording = False
                sample_number = guardar_muestra(sample_number, sample_rows, sample_images)
                sample_rows = []
                sample_images = []

            elif key == ord("q"):
                if recording:
                    sample_number = guardar_muestra(sample_number, sample_rows, sample_images)
                break


#Red CNN:

def construir_columnas_landmarks():
    columnas = []
    for mano in ["left", "right"]:
        for punto in range(21):
            for coordenada in ["x", "y", "z"]:
                columnas.append(f"{mano}_{punto}_{coordenada}")
    return columnas

def configurar_entorno(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", dispositivo)
    return dispositivo

def ordenar_frames(ruta):
    extensiones = {".jpg", ".jpeg", ".png", ".bmp"}
    archivos = [
        p for p in ruta.iterdir()
        if p.is_file() and p.suffix.lower() in extensiones
    ]

    def numero_frame(path):
        coincidencia = re.search(r"frame_(\d+)", path.stem)
        if coincidencia:
            return int(coincidencia.group(1))
        return 10**12

    return sorted(archivos, key=numero_frame)

def cargar_muestra(ruta_muestra, etiqueta):
    ruta_csv = ruta_muestra / "landmarks.csv"
    ruta_frames = ruta_muestra / "frames"

    if not ruta_csv.exists():
        raise FileNotFoundError(f"No se encontró: {ruta_csv}")

    if not ruta_frames.exists():
        raise FileNotFoundError(f"No se encontró: {ruta_frames}")

    df = pd.read_csv(ruta_csv)

    faltantes = [
        columna for columna in COLUMNAS_LANDMARKS
        if columna not in df.columns
    ]
    if faltantes:
        raise ValueError(f"Faltan columnas en {ruta_csv}: {faltantes[:5]}")

    frames = ordenar_frames(ruta_frames)

    if len(frames) != len(df):
        raise ValueError(
            f"\nLa muestra {ruta_muestra} tiene "
            f"{len(frames)} imágenes, pero {len(df)} filas "
            f"en landmarks.csv.\n"
            "Se necesita una correspondencia de una fila "
            "por cada frame."
        )

    landmarks = (
        df[COLUMNAS_LANDMARKS]
        .fillna(0)
        .to_numpy(dtype=np.float32)
    )

    return {
        "nombre": ruta_muestra.name,
        "clase": etiqueta,
        "frames": frames,
        "landmarks": landmarks,
    }

def cargar_dataset(ruta_dataset=RUTA_DATASET):
    if not ruta_dataset.exists():
        raise FileNotFoundError(f"No existe la carpeta: {ruta_dataset}")

    clases = sorted([
        carpeta.name
        for carpeta in ruta_dataset.iterdir()
        if carpeta.is_dir()
    ])

    if len(clases) < 2:
        raise ValueError("Se necesitan al menos dos carpetas de jutsus.")

    muestras = []

    for indice_clase, nombre_clase in enumerate(clases):
        carpeta_clase = ruta_dataset / nombre_clase
        carpetas_muestras = sorted([
            carpeta for carpeta in carpeta_clase.iterdir()
            if carpeta.is_dir()
        ])

        cantidad = 0

        for carpeta_muestra in carpetas_muestras:
            ruta_csv = carpeta_muestra / "landmarks.csv"
            ruta_frames = carpeta_muestra / "frames"

            if not ruta_csv.exists() or not ruta_frames.is_dir():
                print("Se omite carpeta incompleta:", carpeta_muestra)
                continue

            muestra = cargar_muestra(carpeta_muestra, indice_clase)
            muestras.append(muestra)
            cantidad += 1

        print(f"Jutsu: {nombre_clase} | Muestras encontradas: {cantidad}")

        if cantidad < 2:
            raise ValueError(
                f"El jutsu '{nombre_clase}' necesita al menos "
                "2 muestras para separar entrenamiento y prueba."
            )

    return muestras, clases

def separar_dataset(muestras, clases):
    entrenamiento = []
    prueba = []

    for indice_clase in range(len(clases)):
        muestras_clase = [m for m in muestras if m["clase"] == indice_clase]
        random.shuffle(muestras_clase)

        prueba.append(muestras_clase[0])
        entrenamiento.extend(muestras_clase[1:])

    random.shuffle(entrenamiento)
    random.shuffle(prueba)

    print("\nSeparación del dataset:")
    print("Grabaciones de entrenamiento:", len(entrenamiento))
    print("Grabaciones de prueba:", len(prueba))

    if all(
        sum(m["clase"] == i for m in entrenamiento) == 1
        for i in range(len(clases))
    ):
        print(
            "\nADVERTENCIA: solo hay una grabación de "
            "entrenamiento por jutsu. El modelo podrá "
            "sobreajustarse y no generalizar bien."
        )

    return entrenamiento, prueba

class DatasetJutsus(Dataset):
    def __init__(self, muestras, tamano_imagen=TAMANO_IMAGEN):
        self.muestras = muestras
        self.tamano_imagen = tamano_imagen

    def __len__(self):
        return len(self.muestras)

    def __getitem__(self, indice):
        muestra = self.muestras[indice]
        imagenes = []

        for ruta in muestra["frames"]:
            imagen = Image.open(ruta).convert("RGB")
            imagen = imagen.resize((self.tamano_imagen, self.tamano_imagen))
            imagen = np.asarray(imagen, dtype=np.float32) / 255.0
            imagen = np.transpose(imagen, (2, 0, 1))
            imagenes.append(torch.from_numpy(imagen))

        imagenes = torch.stack(imagenes)
        landmarks = torch.tensor(muestra["landmarks"], dtype=torch.float32)
        etiqueta = torch.tensor(muestra["clase"], dtype=torch.long)

        return imagenes, landmarks, etiqueta

def preparar_lote(lote):
    imagenes, landmarks, etiquetas = zip(*lote)

    longitudes = torch.tensor([len(x) for x in imagenes], dtype=torch.long)
    max_frames = max(longitudes).item()
    cantidad = len(lote)
    tamano_img = imagenes[0].shape[-1]

    imagenes_pad = torch.zeros(cantidad, max_frames, 3, tamano_img, tamano_img)
    landmarks_pad = torch.zeros(cantidad, max_frames, len(COLUMNAS_LANDMARKS))

    for i in range(cantidad):
        n = longitudes[i].item()
        imagenes_pad[i, :n] = imagenes[i]
        landmarks_pad[i, :n] = landmarks[i]

    etiquetas = torch.stack(etiquetas)

    return imagenes_pad, landmarks_pad, longitudes, etiquetas

def crear_dataloaders(entrenamiento, prueba, batch_size=BATCH_SIZE):
    dataset_train = DatasetJutsus(entrenamiento)
    dataset_test = DatasetJutsus(prueba)

    loader_train = DataLoader(
        dataset_train,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=preparar_lote,
    )

    loader_test = DataLoader(
        dataset_test,
        batch_size=1,
        shuffle=False,
        collate_fn=preparar_lote,
    )

    return loader_train, loader_test

class CNNJutsu(nn.Module):
    def __init__(self, num_clases, dim_landmarks=None):
        super().__init__()
        if dim_landmarks is None:
            dim_landmarks = len(COLUMNAS_LANDMARKS)

        self.extractor = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        self.procesar_landmarks = nn.Sequential(
            nn.Linear(dim_landmarks, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=96,
            num_layers=1,
            batch_first=True,
        )

        self.clasificador = nn.Sequential(
            nn.Linear(96, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_clases),
        )

    def forward(self, imagenes, landmarks, longitudes):
        batch_size, frames, canales, alto, ancho = imagenes.shape

        imagenes_planas = imagenes.reshape(batch_size * frames, canales, alto, ancho)
        caracteristicas_imagen = self.extractor(imagenes_planas)
        caracteristicas_imagen = caracteristicas_imagen.reshape(batch_size, frames, 64)

        caracteristicas_landmarks = self.procesar_landmarks(landmarks)

        caracteristicas = torch.cat(
            [caracteristicas_imagen, caracteristicas_landmarks],
            dim=2,
        )

        secuencia = pack_padded_sequence(
            caracteristicas,
            longitudes.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        _, (estado_final, _) = self.lstm(secuencia)
        salida = estado_final[-1]

        return self.clasificador(salida)

#Entrenamiento de CNN:

def entrenar_epoca(modelo, loader, criterio, optimizador, dispositivo):
    modelo.train()
    perdida_total = 0.0
    aciertos = 0
    total = 0

    for imagenes, landmarks, longitudes, etiquetas in loader:
        imagenes = imagenes.to(dispositivo)
        landmarks = landmarks.to(dispositivo)
        etiquetas = etiquetas.to(dispositivo)

        optimizador.zero_grad()
        predicciones = modelo(imagenes, landmarks, longitudes)
        perdida = criterio(predicciones, etiquetas)
        perdida.backward()
        optimizador.step()

        perdida_total += perdida.item()
        clases_predichas = predicciones.argmax(dim=1)
        aciertos += (clases_predichas == etiquetas).sum().item()
        total += etiquetas.size(0)

    perdida_media = perdida_total / len(loader)
    exactitud = 100.0 * aciertos / total
    return perdida_media, exactitud


def entrenar(modelo, loader, dispositivo, epocas=EPOCAS, lr=LEARNING_RATE):
    criterio = nn.CrossEntropyLoss()
    optimizador = torch.optim.Adam(modelo.parameters(), lr=lr)

    for epoca in range(epocas):
        perdida_media, precision = entrenar_epoca(
            modelo, loader, criterio, optimizador, dispositivo
        )
        print(
            f"Época [{epoca + 1}/{epocas}] "
            f"| Pérdida: {perdida_media:.4f} "
            f"| Exactitud entrenamiento: {precision:.2f}%"
        )

    return modelo

def evaluar(modelo, loader, clases, dispositivo):
    modelo.eval()
    aciertos = 0
    total = 0

    with torch.no_grad():
        for imagenes, landmarks, longitudes, etiquetas in loader:
            imagenes = imagenes.to(dispositivo)
            landmarks = landmarks.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)

            predicciones = modelo(imagenes, landmarks, longitudes)
            clases_predichas = predicciones.argmax(dim=1)

            aciertos += (clases_predichas == etiquetas).sum().item()
            total += etiquetas.size(0)

            for real, predicha in zip(etiquetas.cpu(), clases_predichas.cpu()):
                print(
                    f"Real: {clases[real.item()]} "
                    f"| Predicción: {clases[predicha.item()]}"
                )

    exactitud = 100.0 * aciertos / total
    print(f"\nExactitud en prueba: {exactitud:.2f}%")
    return exactitud

def guardar_modelo(modelo, clases, ruta_modelo=RUTA_MODELO):
    torch.save(
        {
            "model_state_dict": modelo.state_dict(),
            "clases": clases,
            "tamano_imagen": TAMANO_IMAGEN,
            "columnas_landmarks": COLUMNAS_LANDMARKS,
        },
        ruta_modelo,
    )
    print("\nModelo guardado en:", ruta_modelo)

def CNN():
    dispositivo = configurar_entorno(SEED)
    muestras, clases = cargar_dataset(RUTA_DATASET)

    print("\nClases detectadas:", clases)
    print("Total de grabaciones:", len(muestras))

    entrenamiento, prueba = separar_dataset(muestras, clases)
    loader_train, loader_test = crear_dataloaders(
        entrenamiento, prueba, batch_size=BATCH_SIZE
    )

    modelo = CNNJutsu(num_clases=len(clases)).to(dispositivo)

    print("\nIniciando entrenamiento...\n")
    modelo = entrenar(modelo, loader_train, dispositivo, epocas=EPOCAS, lr=LEARNING_RATE)

    print("\nEvaluando modelo...\n")
    evaluar(modelo, loader_test, clases, dispositivo)

    guardar_modelo(modelo, clases, RUTA_MODELO)

#Red MLP:

# 2. CARGAR DATASET
# ============================================================

def cargar_dataset(ruta=ARCHIVO_DATOS):
    """
    Carga el CSV con los landmarks y las etiquetas.
    Cada fila debe tener una etiqueta y 126 características.
    """

    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {ruta}"
        )

    datos = pd.read_csv(ruta)

    if "etiqueta" not in datos.columns:
        raise ValueError(
            "El CSV debe contener una columna llamada 'etiqueta'."
        )

    X = datos.drop(columns=["etiqueta"]).to_numpy(
        dtype=np.float32
    )

    etiquetas = datos["etiqueta"].astype(str).to_numpy()

    if X.shape[1] != NUM_CARACTERISTICAS:
        raise ValueError(
            f"Se esperaban {NUM_CARACTERISTICAS} características, "
            f"pero se encontraron {X.shape[1]}."
        )

    if not np.isfinite(X).all():
        raise ValueError("Hay valores no válidos en el dataset.")

    if len(np.unique(etiquetas)) < 2:
        raise ValueError(
            "Se necesitan al menos dos clases para entrenar."
        )

    print("Cantidad de ejemplos:", len(X))
    print("Cantidad de características:", X.shape[1])
    print("Clases:", np.unique(etiquetas))

    return X, etiquetas


# ============================================================
# 3. PREPROCESAMIENTO
# ============================================================

def preprocesar_datos(X, etiquetas):
    """
    Codifica las etiquetas y divide los datos en:
    70% entrenamiento, 20% validación y 10% prueba.

    El escalador se ajusta únicamente con entrenamiento.
    """

    codificador = LabelEncoder()
    y = codificador.fit_transform(etiquetas)

    indices = np.arange(len(y))

    idx_train, idx_aux = train_test_split(
        indices,
        test_size=0.30,
        stratify=y,
        random_state=SEED
    )

    idx_val, idx_test = train_test_split(
        idx_aux,
        test_size=1/3,
        stratify=y[idx_aux],
        random_state=SEED
    )

    escalador = StandardScaler()

    X_train = escalador.fit_transform(
        X[idx_train]
    ).astype(np.float32)

    X_val = escalador.transform(
        X[idx_val]
    ).astype(np.float32)

    X_test = escalador.transform(
        X[idx_test]
    ).astype(np.float32)

    y_train = y[idx_train]
    y_val = y[idx_val]
    y_test = y[idx_test]

    print("Train:", len(X_train))
    print("Validación:", len(X_val))
    print("Test:", len(X_test))

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        escalador, codificador
    )


# ============================================================
# 4. CREAR ARQUITECTURA MLP
# ============================================================

def crear_mlp(num_clases):
    """
    Crea una MLP para clasificación multiclase.
    """

    modelo = tf.keras.Sequential([
        tf.keras.Input(shape=(NUM_CARACTERISTICAS,)),

        tf.keras.layers.Dense(
            128,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.30),

        tf.keras.layers.Dense(
            64,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.20),

        tf.keras.layers.Dense(
            32,
            activation="relu"
        ),

        tf.keras.layers.Dense(
            num_clases,
            activation="softmax"
        )
    ])

    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-3
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    modelo.summary()

    return modelo


# ============================================================
# 5. ENTRENAR MLP
# ============================================================

def entrenar_mlp(
    modelo,
    X_train,
    y_train,
    X_val,
    y_val
):
    """
    Entrena la MLP con Early Stopping
    y reducción automática del learning rate.
    """

    clases = np.unique(y_train)

    pesos = compute_class_weight(
        class_weight="balanced",
        classes=clases,
        y=y_train
    )

    class_weights = {
        int(clase): float(peso)
        for clase, peso in zip(clases, pesos)
    }

    parada = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,
        min_delta=1e-4,
        restore_best_weights=True
    )

    scheduler = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )

    historia = modelo.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCAS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=[parada, scheduler],
        verbose=1
    )

    return historia


# ============================================================
# 6. EVALUAR MLP
# ============================================================

def evaluar_mlp(
    modelo,
    X_test,
    y_test,
    codificador
):
    """
    Evalúa el modelo con datos que no fueron usados
    durante el entrenamiento.
    """

    probabilidades = modelo.predict(
        X_test,
        verbose=0
    )

    y_pred = np.argmax(
        probabilidades,
        axis=1
    )

    nombres = codificador.classes_

    metricas = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(
            y_test, y_pred,
            average="macro",
            zero_division=0
        ),
        "recall_macro": recall_score(
            y_test, y_pred,
            average="macro",
            zero_division=0
        ),
        "f1_macro": f1_score(
            y_test, y_pred,
            average="macro",
            zero_division=0
        )
    }

    print("\n===== MÉTRICAS MLP =====")

    for nombre, valor in metricas.items():
        print(f"{nombre}: {valor:.4f}")

    print("\nReporte de clasificación:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=np.arange(len(nombres)),
            target_names=nombres,
            zero_division=0
        )
    )

    RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=np.arange(len(nombres)),
        display_labels=nombres,
        xticks_rotation=45,
        cmap="Blues",
        colorbar=False
    )

    plt.title("Matriz de confusión - MLP")
    plt.tight_layout()

    plt.savefig(
        RESULTADOS / "matriz_confusion.png",
        dpi=180
    )

    plt.close()

    return metricas


# ============================================================
# 7. GRAFICAR ENTRENAMIENTO
# ============================================================

def graficar_entrenamiento(historia):
    """
    Grafica la pérdida y precisión de entrenamiento
    y validación.
    """

    RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.figure(figsize=(8, 4))

    plt.plot(
        historia.history["loss"],
        label="Entrenamiento"
    )

    plt.plot(
        historia.history["val_loss"],
        label="Validación"
    )

    plt.xlabel("Época")
    plt.ylabel("Pérdida")
    plt.title("Pérdida durante el entrenamiento")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        RESULTADOS / "curvas_perdida.png",
        dpi=180
    )

    plt.close()

    plt.figure(figsize=(8, 4))

    plt.plot(
        historia.history["accuracy"],
        label="Entrenamiento"
    )

    plt.plot(
        historia.history["val_accuracy"],
        label="Validación"
    )

    plt.xlabel("Época")
    plt.ylabel("Accuracy")
    plt.title("Precisión durante el entrenamiento")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        RESULTADOS / "curvas_accuracy.png",
        dpi=180
    )

    plt.close()


# ============================================================
# 8. GUARDAR MODELO Y PREPROCESAMIENTO
# ============================================================

def guardar_modelo(
    modelo,
    escalador,
    codificador
):
    """
    Guarda el modelo entrenado, el escalador
    y el codificador de etiquetas.
    """

    RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    modelo.save(MODELO_PATH)

    joblib.dump(
        escalador,
        ESCALADOR_PATH
    )

    joblib.dump(
        codificador,
        CODIFICADOR_PATH
    )

    print("\nModelo y componentes guardados en:")
    print(RESULTADOS.resolve())


# ============================================================
# 9. CARGAR MODELO ENTRENADO
# ============================================================

def cargar_modelo():
    """
    Recupera el modelo y los objetos de preprocesamiento.
    """

    modelo = tf.keras.models.load_model(
        MODELO_PATH
    )

    escalador = joblib.load(
        ESCALADOR_PATH
    )

    codificador = joblib.load(
        CODIFICADOR_PATH
    )

    return modelo, escalador, codificador


# ============================================================
# 10. PREDECIR UN JUTSU
# ============================================================

def predecir_jutsu(
    vector_landmarks,
    modelo,
    escalador,
    codificador
):
    """
    Recibe un vector de 126 landmarks y devuelve
    el sello predicho y su confianza.
    """

    vector = np.asarray(
        vector_landmarks,
        dtype=np.float32
    ).reshape(1, -1)

    if vector.shape[1] != NUM_CARACTERISTICAS:
        raise ValueError(
            "La predicción necesita exactamente 126 características."
        )

    if not np.isfinite(vector).all():
        raise ValueError("El vector contiene valores no válidos.")

    vector = escalador.transform(vector)

    probabilidades = modelo.predict(
        vector,
        verbose=0
    )[0]

    indice = int(np.argmax(probabilidades))

    sello = codificador.inverse_transform(
        [indice]
    )[0]

    confianza = float(probabilidades[indice])

    return sello, confianza


# ============================================================
# 11. PROGRAMA PRINCIPAL DE ENTRENAMIENTO
# ============================================================

def MLP():

    # Cargar ejemplos
    X, etiquetas = cargar_dataset()

    # Preprocesar
    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        escalador, codificador
    ) = preprocesar_datos(X, etiquetas)

    # Crear arquitectura
    modelo = crear_mlp(
        num_clases=len(codificador.classes_)
    )

    # Entrenar
    historia = entrenar_mlp(
        modelo,
        X_train,
        y_train,
        X_val,
        y_val
    )

    # Evaluar
    evaluar_mlp(
        modelo,
        X_test,
        y_test,
        codificador
    )

    # Graficar
    graficar_entrenamiento(historia)

    # Guardar
    guardar_modelo(
        modelo,
        escalador,
        codificador
    )


#Parametros:

SEED = 42
TAMANO_IMAGEN = 64
EPOCAS = 30
BATCH_SIZE = 2
LEARNING_RATE = 0.001

RUTA_DATASET = Path(__file__).parent / "dataset"

RUTA_MODELO = Path(__file__).parent / "modelo_jutsus.pth"

COLUMNAS_LANDMARKS = construir_columnas_landmarks()

#Ejecucion:

grabar(options, sample_number)
cap.release()
cv.destroyAllWindows()


if __name__ == "__main__":
    CNN()
