"""Train a small CNN on the collected gesture images.
Usage: python train.py --data_dir data --epochs 5
"""
import argparse
import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint


def build_model(input_shape, num_classes):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2,2)),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    img_size = (64,64)
    train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2,
                                       rotation_range=10, width_shift_range=0.1, height_shift_range=0.1, horizontal_flip=True)

    train_gen = train_datagen.flow_from_directory(args.data_dir, target_size=img_size, batch_size=args.batch_size, subset='training')
    val_gen = train_datagen.flow_from_directory(args.data_dir, target_size=img_size, batch_size=args.batch_size, subset='validation')

    num_classes = len(train_gen.class_indices)
    model = build_model((img_size[0], img_size[1], 3), num_classes)

    os.makedirs('models', exist_ok=True)
    ckpt = ModelCheckpoint('models/gesture_model.h5', save_best_only=True)
    model.fit(train_gen, validation_data=val_gen, epochs=args.epochs, callbacks=[ckpt])


if __name__ == '__main__':
    main()
