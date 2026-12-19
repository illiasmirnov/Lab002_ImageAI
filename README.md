# Лабораторна робота №2. Основи комп’ютерного зору з ImageAI

Проєкт містить три окремі програми для класифікації зображення, виявлення об’єктів на фото та покадрової обробки відео. Моделі ResNet50 і YOLOv3 запускаються на процесорі.

## 1. Установлення на Windows

Установіть **Python 3.7.9 x64**. Для TensorFlow 1.15.3 опубліковано пакет під Python 3.7 x64. Проєкт використовує ImageAI 2.1.5 та інтерфейс із методичних вказівок, зокрема `ImagePrediction` і `detection_speed`. [Інсталятор Python](https://www.python.org/downloads/release/python-379/) · [Пакети TensorFlow 1.15.3](https://pypi.org/project/tensorflow/1.15.3/#files)

Розпакуйте архів. Відкрийте в VS Code папку `MMSLab02ImageAI`, у якій є цей README. Запустіть термінал PowerShell і послідовно виконайте команди.

```powershell
py -3.7 --version
py -3.7 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip==24.0
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_models.py
```

Остання команда завантажує до папки `models` два файли загальним обсягом близько 352 МБ. Скрипт перевіряє їхні контрольні суми й повторно використовує збережені копії. Ручне завантаження тих самих файлів доступне на сторінці випуску. [Моделі в репозиторії ImageAI](https://github.com/OlafenwaMoses/ImageAI/releases/tag/1.0)

## 2. Запуск трьох програм

Команди без аргументів використовують тестове фото та короткий відеоприклад із папки `demo`.

```powershell
.\.venv\Scripts\python.exe 01_classify_image.py
.\.venv\Scripts\python.exe 02_detect_objects.py
.\.venv\Scripts\python.exe 03_detect_video.py
```

- **`01_classify_image.py`** завантажує ResNet50, передає їй одне зображення та зберігає п’ять найімовірніших класів і відповідні ймовірності до `classification.csv`.
- **`02_detect_objects.py`** запускає YOLOv3 на одному фото з параметрами `normal/30%`, `normal/60%` і `fast/30%`. Зберігає зображення з рамками, `comparison.csv` із часом і кількістю об’єктів та `boxes.csv` із координатами рамок. Час вимірюється після одного прогрівального виклику для кожного набору параметрів.
- **`03_detect_video.py`** обробляє відео через `VideoObjectDetection`, зберігає `detected.avi` і створює `frames.csv`. Функція `per_frame_function` друкує номер кадру й кількість об’єктів. AVI містить оброблену відеодоріжку.

Кожен запуск створює власну папку в `results`. Її шлях з’являється в кінці виводу.

## 3. Власні матеріали

Передайте шлях до свого фото або відео першим аргументом. Шляхи з пробілами беріть у лапки.

```powershell
.\.venv\Scripts\python.exe 01_classify_image.py "C:\MMS\photo.jpg"
.\.venv\Scripts\python.exe 02_detect_objects.py "C:\MMS\photo.jpg"
.\.venv\Scripts\python.exe 03_detect_video.py "C:\MMS\video.mp4" --threshold 40 --speed fast
```

Для перевірки відео підійде короткий фрагмент із видимими людьми, транспортом чи іншими об’єктами. Щоб змінити режими порівняння на фото, відредагуйте `EXPERIMENTS` у файлі `02_detect_objects.py`.

## 4. Матеріали для звіту

1. Додайте вихідне фото та фактичні п’ять результатів ResNet50 із `classification.csv`.
2. Додайте фото з рамками та порівняйте рядки `normal/30%` і `normal/60%` за кількістю знайдених об’єктів. Щоб оцінити правильність, звірте рамки з об’єктами, які бачите на фото.
3. Порівняйте `normal/30%` і `fast/30%` за часом виконання та пропущеними або доданими рамками.
4. Вставте кадр із `detected.avi` і фрагмент власного виводу консолі з номерами кадрів і кількістю об’єктів.

Тестове зображення — фото кішки Челсі, автор Стефан ван дер Валт, CC0. Демонстраційний ролик створено з цього фото зі зміною масштабу. [Джерело зображення](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea)
