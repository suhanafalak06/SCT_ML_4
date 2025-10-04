import os
from PIL import Image
import numpy as np


def load_image(path, size=(64,64)):
    img = Image.open(path).convert('RGB')
    img = img.resize(size)
    return np.array(img)/255.0


def list_labels(data_dir):
    return sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir,d))])
