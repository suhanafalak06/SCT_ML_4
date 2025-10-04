"""Run real-time webcam inference using the sklearn fallback model.
"""
import joblib
import cv2
import numpy as np
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/gesture_skl.pkl')
    args = parser.parse_args()

    data = joblib.load(args.model)
    clf = data['model']
    labels = data['labels']

    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        img = cv2.resize(frame, (32,32)) / 255.0
        x = img.ravel().reshape(1, -1)
        pred = clf.predict_proba(x)[0]
        idx = int(np.argmax(pred))
        cv2.putText(frame, f'{labels[idx]} {pred[idx]:.2f}', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow('infer_skl', frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
