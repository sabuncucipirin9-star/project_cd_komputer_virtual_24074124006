import json
import os

import numpy as np

import config
import preprocessing as prep

_model = None
_predict_fn = None
_class_names = None
_load_attempted = False


def _try_load():

    global _model, _predict_fn, _class_names, _load_attempted

    if _load_attempted:
        return

    _load_attempted = True

    if not os.path.isfile(config.GESTURE_MODEL_PATH):
        print(f"[gesture_classifier] Model belum ditemukan di {config.GESTURE_MODEL_PATH}.")
        print("[gesture_classifier] Jalankan collect_gesture_data.py lalu train_gesture_cnn.py dulu.")
        return

    if not os.path.isfile(config.GESTURE_CLASSNAMES_PATH):
        print(f"[gesture_classifier] File class_names tidak ditemukan: {config.GESTURE_CLASSNAMES_PATH}")
        return

    try:
        import tensorflow as tf

        try:
            tf.config.threading.set_inter_op_parallelism_threads(1)
            tf.config.threading.set_intra_op_parallelism_threads(1)
        except RuntimeError:
            pass

        _model = tf.keras.models.load_model(config.GESTURE_MODEL_PATH)

        img_size = config.GESTURE_IMG_SIZE

        _predict_fn = tf.function(
            lambda x: _model(x, training=False),
            input_signature=[tf.TensorSpec(shape=[1, img_size, img_size, 2], dtype=tf.float32)]
        )

        dummy_input = tf.zeros([1, img_size, img_size, 2], dtype=tf.float32)
        _predict_fn(dummy_input)

        with open(config.GESTURE_CLASSNAMES_PATH) as f:
            _class_names = json.load(f)

        print(f"[gesture_classifier] Model dimuat & di-compile (tf.function). Kelas: {_class_names}")

    except Exception as e:
        print(f"[gesture_classifier] Gagal load model: {e}")
        _model = None
        _predict_fn = None
        _class_names = None


def is_ready():

    _try_load()
    return _model is not None


def predict(bgr_crop, return_stages=False):

    _try_load()

    if _model is None:
        return None

    if return_stages:
        tensor, stages = prep.preprocess_for_model(bgr_crop, return_stages=True)
    else:
        tensor = prep.preprocess_for_model(bgr_crop)
        stages = None

    batch = np.expand_dims(tensor, axis=0).astype(np.float32)

    probs = _predict_fn(batch).numpy()[0]

    pred_idx = int(np.argmax(probs))
    class_name = _class_names[pred_idx]
    confidence = float(probs[pred_idx])

    result = {
        "class_name": class_name,
        "confidence": confidence,
        "probs": {name: float(p) for name, p in zip(_class_names, probs)},
    }

    if return_stages:
        result["stages"] = stages

    return result