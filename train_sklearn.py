"""Train a simple sklearn classifier on the sample dataset.
This is a fallback when TensorFlow isn't available.
"""
import os
import argparse
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from PIL import Image


def load_dataset(data_dir):
    X = []
    y = []
    labels = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir,d))])
    for idx, lab in enumerate(labels):
        d = os.path.join(data_dir, lab)
        for f in os.listdir(d):
            if f.lower().endswith('.jpg'):
                img = Image.open(os.path.join(d,f)).convert('RGB').resize((32,32))
                X.append(np.array(img).ravel()/255.0)
                y.append(idx)
    return np.array(X), np.array(y), labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data')
    args = parser.parse_args()

    X, y, labels = load_dataset(args.data_dir)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=50)
    clf.fit(X_train, y_train)
    print('Train acc', clf.score(X_train, y_train), 'Val acc', clf.score(X_val, y_val))
    save_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'gesture_skl.pkl')
    joblib.dump({'model': clf, 'labels': labels}, save_path)
    print('Saved model to', save_path)


if __name__ == '__main__':
    main()
