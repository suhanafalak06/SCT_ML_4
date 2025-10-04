"""Real-time inference from webcam using trained model.
Usage: python infer.py --model models/gesture_model.h5
"""
import argparse
import cv2
import numpy as np
from tensorflow.keras.models import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    args = parser.parse_args()

    model = load_model(args.model)
    class_indices = {v:k for k,v in model.class_indices.items()} if hasattr(model, 'class_indices') else None

    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        img = cv2.resize(frame, (64,64)) / 255.0
        x = np.expand_dims(img, 0)
        preds = model.predict(x)[0]
        idx = int(np.argmax(preds))
        label = str(idx)
        if class_indices:
            label = class_indices.get(idx, label)
        cv2.putText(frame, f'{label} {preds[idx]:.2f}', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow('infer', frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
