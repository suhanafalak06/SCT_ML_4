"""Simple webcam data collection for hand gesture images.
Usage: python data_collection.py --label NAME --count N
"""
import cv2
import os
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', required=True)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--output', default='data')
    args = parser.parse_args()

    out_dir = os.path.join(args.output, args.label)
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    print('Press SPACE to capture, ESC to quit')
    captured = 0
    while captured < args.count:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        cv2.putText(frame, f'{captured}/{args.count} {args.label}', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow('collect', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        if key == 32:  # SPACE
            path = os.path.join(out_dir, f'{captured:04d}.jpg')
            cv2.imwrite(path, frame)
            captured += 1
            print('Saved', path)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
