import argparse
import os
import subprocess
import uuid

import librosa
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  # needed for 3D plot
from pymongo import MongoClient, errors as pymongo_errors


MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "descom_cancion"
COLLECTION_NAME = "canciones"


_current_player = None


def play_song(path: str) -> None:
    """Reproduce una canción usando afplay (macOS), deteniendo la previa si existe."""
    global _current_player
    try:
        # Detener reproducción anterior si sigue activa
        if _current_player is not None and _current_player.poll() is None:
            _current_player.terminate()
        _current_player = subprocess.Popen(["afplay", path])
    except FileNotFoundError:
        print("No se encontró 'afplay'. Asegúrate de estar en macOS o instala una herramienta de reproducción compatible.")
    except Exception as e:
        print(f"Error al intentar reproducir {path}: {e}")


def extract_features(audio_path: str, sr: int = 22050):
    y, sr = librosa.load(audio_path, sr=sr, mono=True)

    # Espectrograma para graves/agudos
    n_fft = 2048
    hop_length = 512
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    low_mask = (freqs >= 20) & (freqs <= 250)
    high_mask = (freqs >= 4000) & (freqs <= 11025)

    low_band = S[low_mask, :]
    high_band = S[high_mask, :]

    low_energy = np.mean(low_band) if low_band.size > 0 else 0.0
    high_energy = np.mean(high_band) if high_band.size > 0 else 0.0

    graves = float(low_energy)
    agudos = float(high_energy)
    graves_norm = graves / (graves + agudos + 1e-6)
    agudos_norm = agudos / (graves + agudos + 1e-6)

    # Ritmo con onset detection: tempo y densidad de beats
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop_length)
    duration = librosa.get_duration(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=hop_length)
    beat_density = len(beat_times) / duration if duration > 0 else 0.0

    tempo_norm = float(np.clip((tempo - 60) / (200 - 60), 0, 1))
    beat_density_norm = float(np.clip(beat_density / 5.0, 0, 1))
    ritmo_norm = float(0.5 * tempo_norm + 0.5 * beat_density_norm)

    # Pausas: frames por debajo de un umbral de energía
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    max_rms = np.max(rms) if rms.size > 0 else 0.0
    silence_threshold = 0.05 * max_rms if max_rms > 0 else 0.0
    pause_ratio = float(np.mean(rms < silence_threshold)) if silence_threshold > 0 else 0.0
    pausas_norm = float(np.clip(pause_ratio, 0, 1))

    # Textura: variabilidad de MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    if mfcc.size > 0:
        mfcc_std = np.std(mfcc, axis=1)
        texture_raw = float(np.mean(mfcc_std))
    else:
        texture_raw = 0.0
    texture_norm = float(1 / (1 + np.exp(-0.2 * (texture_raw - 5))))

    # Devuelve valores crudos normalizados (~0-1) sin reescalado por canción
    return {
        "graves": float(graves_norm),
        "agudos": float(agudos_norm),
        "ritmo": float(ritmo_norm),
        "pausas": float(pausas_norm),
        "textura": float(texture_norm),
    }


def compute_distance_from_origin(features: dict) -> float:
    """Distancia euclidiana al origen en el espacio de 5 dimensiones."""
    vec = np.array([
        float(features.get("graves", 0.0)),
        float(features.get("agudos", 0.0)),
        float(features.get("ritmo", 0.0)),
        float(features.get("pausas", 0.0)),
        float(features.get("textura", 0.0)),
    ])
    return float(np.linalg.norm(vec))


def get_collection():
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    # Probar conexión rápida; si falla, propagar excepción
    client.admin.command("ping")
    db = client[DB_NAME]
    return db[COLLECTION_NAME]


def save_song_features(path: str, features: dict):
    col = get_collection()
    doc = {
        "_id": str(uuid.uuid4()),
        "path": path,
        **features,
    }
    col.insert_one(doc)
    return doc


def fetch_all_songs():
    col = get_collection()
    return list(col.find())


def plot_radar(songs):
    if not songs:
        print("No hay canciones en la base de datos para graficar.")
        return

    labels = ["graves", "agudos", "ritmo", "pausas", "textura"]
    num_vars = len(labels)

    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    # Configurar anillos radiales con etiquetas 0-10 (escala visual)
    num_rings = 6
    max_radius = 10.0
    ring_radii = np.linspace(0, max_radius, num_rings)
    ring_labels = [str(int(v)) for v in ring_radii]  # 0,2,4,6,8,10
    ax.set_yticks(ring_radii)
    ax.set_yticklabels(ring_labels)
    ax.set_ylim(0, max_radius)

    cmap = cm.get_cmap("tab10")

    for idx, song in enumerate(songs):
        values = [float(song.get(l, 0)) for l in labels]
        values += values[:1]
        ax.plot(angles, values, color=cmap(idx % 10), linewidth=2, label=song.get("path", f"song_{idx}"))
        ax.fill(angles, values, color=cmap(idx % 10), alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_title("Perfil de la canción (radar)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)

    plt.tight_layout()
    plt.show()


def plot_scatter_3d(songs):
    if not songs:
        print("No hay canciones en la base de datos para graficar.")
        return

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")

    xs = [float(s.get("graves", 0)) for s in songs]
    ys = [float(s.get("agudos", 0)) for s in songs]
    zs = [float(s.get("textura", 0)) for s in songs]

    cmap = cm.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(songs))]

    sc = ax.scatter(xs, ys, zs, c=colors, s=60, picker=True)

    for i, s in enumerate(songs):
        ax.text(xs[i], ys[i], zs[i], s.get("path", f"song_{i}"), fontsize=7)

    # Habilitar reproducción de la canción al hacer clic en un punto
    def on_pick(event):
        if event.artist is not sc:
            return
        if not hasattr(event, "ind") or len(event.ind) == 0:
            return
        idx = int(event.ind[0])
        if idx < 0 or idx >= len(songs):
            return
        song = songs[idx]
        path = song.get("path")
        if not path:
            return
        print(f"Reproduciendo: {path}")
        play_song(path)
        # Mostrar radar solo de la canción seleccionada
        plot_radar([song])

    fig.canvas.mpl_connect("pick_event", on_pick)

    # Detener reproducción al cerrar la ventana
    def on_close(event):
        global _current_player
        if _current_player is not None and _current_player.poll() is None:
            _current_player.terminate()
            _current_player = None

    fig.canvas.mpl_connect("close_event", on_close)

    ax.set_xlabel("Graves")
    ax.set_ylabel("Agudos")
    ax.set_zlabel("Textura")
    ax.set_title("Canciones en espacio 3D (graves-agudos-textura)")

    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="MVP descomposición de canción con librosa + Mongo + visualización")
    parser.add_argument("audio", help="Ruta al archivo de audio (mp3, wav, etc.)")
    parser.add_argument("--no-save", action="store_true", help="No guardar en Mongo, solo calcular y mostrar")
    args = parser.parse_args()

    target = args.audio

    songs_for_plots = []

    # Si es carpeta, procesar todos los archivos de audio dentro (modo solo memoria)
    if os.path.isdir(target):
        exts = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}
        files = [
            os.path.join(target, f)
            for f in sorted(os.listdir(target))
            if os.path.splitext(f)[1].lower() in exts
        ]

        if not files:
            print(f"No se encontraron archivos de audio en la carpeta: {target}")
            return

        print(f"Procesando carpeta: {target} ({len(files)} archivos de audio)")

        for path in files:
            print(f"Cargando y analizando: {path}")
            features = extract_features(path)
            print("Features extraídos:", features)
            distance = compute_distance_from_origin(features)
            print(f"Distancia desde el origen (norma L2 de los 5 features): {distance:.4f}")
            songs_for_plots.append({"path": path, **features})

    else:
        # Caso archivo único (comportamiento anterior)
        print(f"Cargando y analizando: {target}")
        features = extract_features(target)
        print("Features extraídos:", features)

        distance = compute_distance_from_origin(features)
        print(f"Distancia desde el origen (norma L2 de los 5 features): {distance:.4f}")

        current_song_doc = {"path": target, **features}

        if not args.no_save:
            try:
                doc = save_song_features(target, features)
                print("Guardado en Mongo con _id:", doc["_id"])
                # Intentar leer todas las canciones desde Mongo para las gráficas
                try:
                    songs_for_plots = fetch_all_songs()
                except pymongo_errors.PyMongoError as e:
                    print(f"No se pudieron leer canciones desde Mongo para graficar: {e}")
            except pymongo_errors.PyMongoError as e:
                print(f"No se pudo conectar/guardar en Mongo ({MONGO_URI}). Continuando sin Mongo. Detalle: {e}")

        if not songs_for_plots:
            songs_for_plots = [current_song_doc]

    # Reescalar para visualización: máximos globales por eje, escala 0-10
    if songs_for_plots:
        labels = ["graves", "agudos", "ritmo", "pausas", "textura"]
        # Construir matriz N x 5 con los valores crudos
        data = np.array([
            [float(song.get(k, 0.0)) for k in labels]
            for song in songs_for_plots
        ], dtype=float)

        max_per_axis = np.max(data, axis=0)
        # Evitar división por cero
        max_per_axis[max_per_axis == 0] = 1.0

        scaled_data = (data / max_per_axis) * 10.0

        # Sobrescribir solo para visualización
        for i, song in enumerate(songs_for_plots):
            for j, k in enumerate(labels):
                song[k] = float(scaled_data[i, j])

    plot_radar(songs_for_plots)
    plot_scatter_3d(songs_for_plots)


if __name__ == "__main__":
    main()
