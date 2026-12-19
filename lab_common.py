"""Спільні шляхи, налаштування та збереження результатів."""

import argparse
import csv
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_DIR = Path(__file__).resolve().parent
DEMO_IMAGE = PROJECT_DIR / "demo" / "chelsea.jpg"
DEMO_VIDEO = PROJECT_DIR / "demo" / "chelsea.mp4"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

RESNET_WEIGHTS = "resnet50_weights_tf_dim_ordering_tf_kernels.h5"
YOLO_WEIGHTS = "yolo.h5"
MODEL_FILES = {
    RESNET_WEIGHTS: (
        102853048,
        "bdc6c9f787f9f51dffd50d895f86e469cc0eb8ba95fd61f0801b1a264acb4819",
    ),
    YOLO_WEIGHTS: (
        248686624,
        "bcfda0f438f0a3db74a5e99ad9c6cd62e4773efdd6beee5ef13b5ad7cfb994f0",
    ),
}
DETECTION_SPEEDS = ("normal", "fast", "faster", "fastest", "flash")


def input_parser(description, default_input):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "input_file", nargs="?", type=Path, default=default_input,
        help=f"Шлях до вхідного файлу. Типово використовується {default_input.name}.",
    )
    return parser


def input_path(path):
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Вхідний файл не знайдено. {resolved}")
    return resolved


def model_path(name):
    path = MODELS_DIR / name
    expected_size, _ = MODEL_FILES[name]
    if not path.is_file() or path.stat().st_size != expected_size:
        raise FileNotFoundError(f"Потрібен файл {name}. Запустіть download_models.py.")
    return path


def load_rgb_image(path):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"))


def configure_yolo_session():
    from keras import backend
    from tensorflow import ConfigProto, Session
    from tensorflow.core.protobuf.rewriter_config_pb2 import RewriterConfig

    # Обхід збою оптимізатора remapper під час виконання графа YOLOv3 у TensorFlow 1.15.3.
    options = ConfigProto()
    options.graph_options.rewrite_options.remapping = RewriterConfig.OFF
    backend.set_session(Session(config=options))


@contextmanager
def result_folder(task_name):
    """Публікує папку результатів лише після завершення всіх записів."""
    RESULTS_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".lab-", dir=str(RESULTS_DIR)) as temporary:
        working = Path(temporary)
        staging = working / task_name
        staging.mkdir()
        finished = RESULTS_DIR / (task_name + "-" + working.name[len(".lab-"):])
        yield staging, finished
        staging.rename(finished)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(header)
        writer.writerows(rows)


def run_cli(main):
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    try:
        main()
    except ImportError as error:
        raise SystemExit(
            f"Помилка імпорту. Перевірте Python і встановіть requirements.txt.\n{error}"
        ) from None
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Помилка. {error}") from None
