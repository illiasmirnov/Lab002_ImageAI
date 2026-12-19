"""Завдання 2. Виявлення об'єктів на фото та порівняння параметрів YOLOv3."""

from time import perf_counter

from lab_common import (
    DEMO_IMAGE,
    YOLO_WEIGHTS,
    configure_yolo_session,
    input_parser,
    input_path,
    load_rgb_image,
    model_path,
    result_folder,
    run_cli,
    write_csv,
)


# У кожному порівнянні з базовим режимом змінюємо один параметр.
EXPERIMENTS = (("normal", 30), ("normal", 60), ("fast", 30))


def main():
    parser = input_parser("Виявлення об'єктів на фото через ImageAI та YOLOv3.", DEMO_IMAGE)
    source = input_path(parser.parse_args().input_file)
    weights = model_path(YOLO_WEIGHTS)

    from imageai.Detection import ObjectDetection
    from PIL import Image

    image = load_rgb_image(source)
    configure_yolo_session()
    detector = ObjectDetection()
    detector.setModelTypeAsYOLOv3()
    detector.setModelPath(str(weights))

    summary = []
    boxes = []
    with result_folder("image-detection") as (staging, finished):
        for speed, threshold in EXPERIMENTS:
            detector.loadModel(detection_speed=speed)
            settings = {
                "input_image": image,
                "input_type": "array",
                "output_type": "array",
                "minimum_percentage_probability": threshold,
            }
            # Перший виклик прогріває модель. Час фіксуємо під час другого.
            detector.detectObjectsFromImage(**settings)
            started = perf_counter()
            annotated, detections = detector.detectObjectsFromImage(**settings)
            elapsed_ms = (perf_counter() - started) * 1000

            output_name = f"detections_{speed}_{threshold}.jpg"
            Image.fromarray(annotated).save(staging / output_name, quality=94)
            summary.append((source.name, speed, threshold, len(detections), f"{elapsed_ms:.2f}", output_name))
            print(f"{speed}, поріг {threshold}% — об'єктів {len(detections)}, час {elapsed_ms:.2f} мс.")

            for detection in detections:
                name = detection["name"]
                probability = detection["percentage_probability"]
                coordinates = detection["box_points"]
                boxes.append((speed, threshold, name, f"{probability:.2f}", *coordinates))
                print(f"  {name} — {probability:.2f}%, рамка {coordinates}")

        write_csv(
            staging / "comparison.csv",
            ("Зображення", "detection_speed", "Поріг, %", "Кількість", "Час, мс", "Результат"),
            summary,
        )
        write_csv(
            staging / "boxes.csv",
            ("detection_speed", "Поріг, %", "Клас", "Упевненість, %", "x1", "y1", "x2", "y2"),
            boxes,
        )

    print(f"Зображення та таблиці збережено в {finished}")


if __name__ == "__main__":
    run_cli(main)
