from PIL import Image
import numpy as np
import os

files = [
    'uploads/Gemini_Generated_Image_rjd7ryrjd7ryrjd7_dire.png',
    'uploads/KakaoTalk_20251031_092423210_dire.png',
    'uploads/KakaoTalk_20251106_111941614_dire.png'
]

for f in files:
    if os.path.exists(f):
        img = Image.open(f).convert('RGB')
        arr = np.array(img)
        print(f"File: {f}")
        print(f"  Shape: {arr.shape}")
        print(f"  Min: {arr.min()}, Max: {arr.max()}")
        print(f"  Mean: {arr.mean():.2f}")
    else:
        print(f"File not found: {f}")
