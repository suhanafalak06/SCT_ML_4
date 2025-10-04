"""Create minimal sample dataset to smoke-test training.
This generates colored rectangles as fake 'gestures'.
"""
import os
from PIL import Image, ImageDraw


def make_sample(output='data', labels=('a','b'), per_label=10, size=(64,64)):
    os.makedirs(output, exist_ok=True)
    for lab in labels:
        d = os.path.join(output, lab)
        os.makedirs(d, exist_ok=True)
        for i in range(per_label):
            img = Image.new('RGB', size, color=(int(255*i/per_label), 50, 150))
            draw = ImageDraw.Draw(img)
            draw.rectangle([5,5, size[0]-5, size[1]-5], outline=(255,255,255))
            img.save(os.path.join(d, f'{i:03d}.jpg'))


if __name__ == '__main__':
    make_sample()
