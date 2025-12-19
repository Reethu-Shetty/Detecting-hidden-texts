import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import random

root = Path("dataset")

# Create directory structure
(root/"source_images").mkdir(parents=True, exist_ok=True)
(root/"crops_raw").mkdir(parents=True, exist_ok=True)
(root/"symbols"/"A").mkdir(parents=True, exist_ok=True)
(root/"symbols"/"B").mkdir(parents=True, exist_ok=True)
(root/"symbols"/"C").mkdir(parents=True, exist_ok=True)

# Load font
try:
    font = ImageFont.truetype("arial.ttf", 60)
except:
    font = ImageFont.load_default()

# Generate synthetic source images
def make_source(idx):
    img = Image.new("RGB",(600,300),(230,210,180))
    draw = ImageDraw.Draw(img)
    draw.text((50,100), "ABC ABC", fill=(30,30,30), font=font)
    img.save(root/f"source_images/source_{idx}.png")

for i in range(3):
    make_source(i)

# Generate raw crops
def make_crop(label, idx):
    img = Image.new("L",(64,64),255)
    draw = ImageDraw.Draw(img)
    draw.text((15,5), label, fill=0, font=font)
    img.save(root/f"crops_raw/{label}_{idx}.png")

for lbl in ["A","B","C"]:
    for ii in range(20):
        make_crop(lbl, ii)

# Generate labeled dataset
for lbl in ["A","B","C"]:
    for ii in range(40):
        img = Image.new("L",(64,64),255)
        d = ImageDraw.Draw(img)
        d.text((15,5), lbl, fill=0, font=font)
        img.save(root/f"symbols/{lbl}/{lbl}_{ii}.png")

print("Dataset created successfully!")