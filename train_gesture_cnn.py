import json
import os

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import matplotlib
matplotlib.use("Agg")  # render ke file, tidak butuh display/GUI
import matplotlib.pyplot as plt

import config
import preprocessing as prep


def load_dataset():
    """Load semua gambar dari config.GESTURE_DATASET_DIR, terapkan
    preprocessing yang SAMA dengan yang dipakai saat inference nanti
    (lihat preprocessing.py -- satu sumber kebenaran tunggal)."""

    X = []
    y = []

    class_names = sorted(config.GESTURE_CLASSES)

    for label_idx, class_name in enumerate(class_names):

        class_dir = os.path.join(config.GESTURE_DATASET_DIR, class_name)

        if not os.path.isdir(class_dir):
            print(f"PERINGATAN: folder '{class_dir}' tidak ditemukan, dilewati.")
            continue

        files = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"Memuat kelas '{class_name}': {len(files)} gambar")

        for fname in files:

            img_path = os.path.join(class_dir, fname)
            img = cv2.imread(img_path)

            if img is None:
                continue

            tensor = prep.preprocess_for_model(img)
            X.append(tensor)
            y.append(label_idx)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    return X, y, class_names


def augment_flip(X, y):
    """Augmentasi sederhana: tambahkan versi cermin horizontal dari semua
    data training. Tangan bisa saja menghadap arah berlawanan, dan ini
    menggandakan data training tanpa perlu collect ulang -- sekaligus
    sedikit membantu menahan overfitting pada dataset kecil."""

    X_flipped = np.flip(X, axis=2)  
    X_aug = np.concatenate([X, X_flipped], axis=0)
    y_aug = np.concatenate([y, y], axis=0)
    return X_aug, y_aug


def build_model(input_shape, num_classes):
    """CNN kecil dari awal (bukan transfer learning) -- sengaja dipilih
    supaya tidak perlu download bobot pretrained dari internet, dan
    cukup ringan untuk dataset kecil hasil self-collect."""

    import keras
    from keras import layers, models

    model = models.Sequential([
        layers.Input(shape=input_shape),

        layers.Conv2D(16, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(2),

        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(2),

        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(2),

        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def plot_history(history_dict, save_path):

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(history_dict["accuracy"], label="train")
    axes[0].plot(history_dict["val_accuracy"], label="val")
    axes[0].set_title("Akurasi")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history_dict["loss"], label="train")
    axes[1].plot(history_dict["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_confusion_matrix(cm, class_names, save_path):

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label Asli")
    ax.set_title("Confusion Matrix (Test Set)")

    threshold = cm.max() / 2 if cm.max() > 0 else 0.5

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > threshold else "black"
            )

    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def main():

    print("Memuat dataset dari:", config.GESTURE_DATASET_DIR)
    X, y, class_names = load_dataset()

    if len(X) < len(config.GESTURE_CLASSES) * 10:
        print(f"ERROR: dataset terlalu sedikit ({len(X)} gambar total).")
        print("Jalankan collect_gesture_data.py dulu, kumpulkan minimal ~30-50")
        print("gambar per kelas (idealnya 150-300) sebelum training.")
        return

    print(f"Total {len(X)} gambar, {len(class_names)} kelas: {class_names}")

    counts_per_class = np.bincount(y, minlength=len(class_names))
    print("Jumlah per kelas:", dict(zip(class_names, counts_per_class)))

    if counts_per_class.min() < 30:
        print("PERINGATAN: ada kelas dengan gambar < 30. Hasil training mungkin")
        print("kurang stabil. Disarankan tambah data dulu kalau ada waktu.")

    # Split: 70% train, 15% val, 15% test (stratified -> proporsi kelas terjaga)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

    X_train, y_train = augment_flip(X_train, y_train)
    print(f"Setelah augmentasi flip, Train: {len(X_train)}")

    os.makedirs(config.GESTURE_MODEL_DIR, exist_ok=True)

    import tensorflow as tf
    import keras

    model = build_model(
        input_shape=(config.GESTURE_IMG_SIZE, config.GESTURE_IMG_SIZE, 2),
        num_classes=len(class_names),
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            config.GESTURE_MODEL_PATH, monitor="val_loss", save_best_only=True
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=40,
        batch_size=16,
        callbacks=callbacks,
        verbose=2,
    )

    model.save(config.GESTURE_MODEL_PATH)

    with open(config.GESTURE_CLASSNAMES_PATH, "w") as f:
        json.dump(class_names, f)

    plot_history(
        history.history,
        os.path.join(config.GESTURE_MODEL_DIR, "training_history.png")
    )

    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\n=== Classification Report (Test Set) ===")
    report = classification_report(y_test, y_pred, target_names=class_names)
    print(report)

    with open(os.path.join(config.GESTURE_MODEL_DIR, "classification_report.txt"), "w") as f:
        f.write(report)

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(
        cm, class_names,
        os.path.join(config.GESTURE_MODEL_DIR, "confusion_matrix.png")
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nAkurasi di Test Set: {test_acc:.4f}")
    print(f"Model & laporan tersimpan di folder: {config.GESTURE_MODEL_DIR}")


if __name__ == "__main__":
    main()
