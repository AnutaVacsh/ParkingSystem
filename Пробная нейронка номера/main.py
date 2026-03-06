import cv2
import easyocr
import matplotlib.pyplot as plt
import numpy as np
import re

reader = easyocr.Reader(['en'], gpu=False)

# image_path = 'img/o999oo77.jpeg'
image_path = 'img/528.jpg'
image = cv2.imread(image_path)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

results = reader.readtext(image_rgb)

number_part = None
region_part = None

for (bbox, text, confidence) in results:

    text = text.upper()
    text = re.sub(r'[^A-Z0-9]', '', text)

    print(f"Найден текст: {text}, уверенность: {confidence}")

    if len(text) == 6 and confidence > 0.5:
        number_part = text

        bbox = np.array(bbox, dtype=int)
        cv2.rectangle(image_rgb, tuple(bbox[0]), tuple(bbox[2]), (0,255,0), 2)
        cv2.putText(image_rgb, text, tuple(bbox[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    if text.isdigit() and len(text) in [2,3] and confidence > 0.8:
        region_part = text

        bbox = np.array(bbox, dtype=int)
        cv2.rectangle(image_rgb, tuple(bbox[0]), tuple(bbox[2]), (255,0,0), 2)
        cv2.putText(image_rgb, text, tuple(bbox[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

# собираем номер (номер + регион)
if number_part and region_part:
    plate_text = f"{number_part}{region_part}"
elif number_part:
    plate_text = number_part
else:
    plate_text = "Не найден"

print(f"\nРаспознанный номер: {plate_text}")

plt.imshow(image_rgb)
plt.axis('off')
plt.show()