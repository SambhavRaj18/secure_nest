import glob
import cv2
import numpy as np
from ultralytics import YOLO

yolo = YOLO('face.pt')

for name in ['Harsh Raj', 'Prashant Kumar', 'Sambhav raj']:
    imgs = glob.glob(f'known_faces/{name}/*.jpeg')
    print(f'\n--- {name} ---')
    print(f'Total images: {len(imgs)}')
    valid = 0
    for p in imgs:
        frame = cv2.imread(p)
        res = yolo.predict(frame, conf=0.2, verbose=False)
        if res[0].boxes:
            valid += 1
            print(f' YOLO detected face in {p}')
        else:
            print(f' YOLO FAILED to detect face in {p}')
    print(f'Valid YOLO faces: {valid}')
