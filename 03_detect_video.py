"""Завдання 3. Виявлення об'єктів у відео та журнал обробки кадрів."""

import csv
import math
import os
from pathlib import Path

from lab_common import (
    DEMO_VIDEO,
    DETECTION_SPEEDS,
    YOLO_WEIGHTS,
    configure_yolo_session,
    input_parser,
    input_path,
    model_path,
    result_folder,
    run_cli,
)


def opencv_path(path):
    """Використовує відносний шлях, якщо файл і поточна папка на одному диску."""
    try:
        return os.path.relpath(str(path))
    except ValueError:
        return str(path)


class RGBVideoCapture:
    """Передає ImageAI кадри RGB, перетворюючи стандартні кадри OpenCV з BGR."""

    def __init__(self, capture, convert_rgb):
        self.capture = capture
        self.convert_rgb = convert_rgb

    def isOpened(self):
        return self.capture.isOpened()

    def get(self, prop):
        return self.capture.get(prop)

    def read(self):
        success, frame = self.capture.read()
        if success:
            frame = self.convert_rgb(frame)
        return success, frame

    def release(self):
        self.capture.release()


def main():
    parser = input_parser("Покадрове виявлення об'єктів через ImageAI та YOLOv3.", DEMO_VIDEO)
    parser.add_argument("--threshold", type=int, default=30, help="Поріг упевненості від 10 до 100.")
    parser.add_argument("--speed", choices=DETECTION_SPEEDS, default="normal", help="Режим обробки.")
    args = parser.parse_args()
    if not 10 <= args.threshold <= 100:
        parser.error("--threshold має бути в межах від 10 до 100.")

    source = input_path(args.input_file)
    weights = model_path(YOLO_WEIGHTS)

    import cv2
    from imageai.Detection import VideoObjectDetection

    with result_folder("video-detection") as (staging, finished):
        source_path = opencv_path(source)
        capture = RGBVideoCapture(
            cv2.VideoCapture(source_path),
            lambda frame: cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        )
        try:
            if not capture.isOpened():
                raise ValueError(f"OpenCV не зміг відкрити відео. {source}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                fps = 25.0

            configure_yolo_session()
            detector = VideoObjectDetection()
            detector.setModelTypeAsYOLOv3()
            detector.setModelPath(str(weights))
            detector.loadModel(detection_speed=args.speed)

            processed = 0
            print(f"Відео {source.name}. Режим {args.speed}, поріг {args.threshold}%.")
            with (staging / "frames.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream, delimiter=";")
                writer.writerow(("Кадр", "Час, с", "Кількість об'єктів", "Класи та кількість"))

                def report_frame(number, detections, counts):
                    nonlocal processed
                    processed = number
                    summary = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))
                    writer.writerow((number, f"{(number - 1) / fps:.3f}", len(detections), summary))
                    print(f"Кадр {number:04d} — об'єктів {len(detections)}" + (f" ({summary})" if summary else ""))

                # ImageAI самостійно додає розширення .avi.
                video_path = detector.detectObjectsFromVideo(
                    input_file_path=source_path,
                    camera_input=capture,
                    output_file_path=opencv_path(staging / "detected"),
                    frames_per_second=fps,
                    minimum_percentage_probability=args.threshold,
                    per_frame_function=report_frame,
                )
        finally:
            capture.release()

        if not processed or not video_path or not Path(video_path).is_file():
            raise RuntimeError("Не вдалося зберегти жодного обробленого кадру.")
        output = cv2.VideoCapture(video_path)
        try:
            readable, _ = output.read()
            saved_frames = int(output.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            output.release()
        if not readable or (saved_frames > 0 and saved_frames != processed):
            raise RuntimeError("Результат не читається або містить неповну кількість кадрів.")

    print(f"Оброблено кадрів {processed}. Відео та журнал збережено в {finished}")


if __name__ == "__main__":
    run_cli(main)
