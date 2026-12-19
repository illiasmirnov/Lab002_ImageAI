"""Завдання 1. Класифікація одного зображення моделлю ResNet50."""

from lab_common import (
    DEMO_IMAGE,
    RESNET_WEIGHTS,
    input_parser,
    input_path,
    load_rgb_image,
    model_path,
    result_folder,
    run_cli,
    write_csv,
)


def main():
    parser = input_parser("Класифікація зображення через ImageAI та ResNet50.", DEMO_IMAGE)
    source = input_path(parser.parse_args().input_file)
    weights = model_path(RESNET_WEIGHTS)

    from imageai.Prediction import ImagePrediction

    image = load_rgb_image(source)
    predictor = ImagePrediction()
    predictor.setModelTypeAsResNet()
    predictor.setModelPath(str(weights))
    predictor.loadModel()
    names, probabilities = predictor.predictImage(image, input_type="array", result_count=5)

    rows = []
    print(f"Зображення {source.name}. П'ять найімовірніших класів ResNet50.")
    for rank, (name, probability) in enumerate(zip(names, probabilities), start=1):
        rows.append((rank, source.name, name, f"{probability:.2f}"))
        print(f"{rank}. {name} — {probability:.2f}%")

    with result_folder("classification") as (staging, finished):
        write_csv(
            staging / "classification.csv",
            ("Місце", "Зображення", "Клас", "Імовірність, %"),
            rows,
        )
    print(f"Результат збережено в {finished}")


if __name__ == "__main__":
    run_cli(main)
