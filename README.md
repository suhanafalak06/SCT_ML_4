# Hand Gesture Recognition

This project implements a basic hand gesture recognition pipeline using a webcam, including:

- Data collection script to capture labeled images from webcam.
- Training script using a small Keras CNN.
- Inference script for real-time webcam predictions.

Steps to run:

1. Create a Python virtual environment and install dependencies from `requirements.txt`.
2. Collect data: `python data_collection.py --label thumbs_up --count 200`
3. Train: `python train.py --data_dir data --epochs 10`
4. Run inference: `python infer.py --model models/gesture_model.h5`

See individual script help for options.
