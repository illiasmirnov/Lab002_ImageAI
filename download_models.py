"""Завантажує та перевіряє файли моделей з офіційного випуску ImageAI."""

import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from lab_common import MODEL_FILES, MODELS_DIR, run_cli


RELEASE_URL = "https://github.com/OlafenwaMoses/ImageAI/releases/download/1.0/"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(name, expected_size, expected_sha256):
    destination = MODELS_DIR / name
    if destination.is_file() and destination.stat().st_size == expected_size:
        if sha256_file(destination) == expected_sha256:
            print(f"{name} вже завантажено й перевірено.", flush=True)
            return

    print(f"Завантаження {name} ({expected_size / 1_000_000:.0f} МБ)...", flush=True)
    with NamedTemporaryFile(dir=str(MODELS_DIR), suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with urlopen(RELEASE_URL + name, timeout=90) as response:
            with temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
        if temporary.stat().st_size != expected_size or sha256_file(temporary) != expected_sha256:
            raise ValueError(f"Файл {name} пошкоджено. Запустіть завантаження ще раз.")
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"Збережено й перевірено {name}.", flush=True)


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    for name, (expected_size, expected_sha256) in MODEL_FILES.items():
        download_model(name, expected_size, expected_sha256)


if __name__ == "__main__":
    run_cli(main)
