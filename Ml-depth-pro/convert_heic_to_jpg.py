# save this as convert_heic_to_jpg.py
from PIL import Image
import pillow_heif
import os

input_dir = r"C:\Projects\RVC\our_data"
output_dir = r"C:\Projects\RVC\our_data_jpg"

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Register HEIF opener
pillow_heif.register_heif_opener()

# Convert HEIC to JPG
for filename in os.listdir(input_dir):
    if filename.lower().endswith(('.heic', '.heif')):
        print(f"Converting {filename}...")
        img = Image.open(os.path.join(input_dir, filename))
        output_path = os.path.join(output_dir, os.path.splitext(filename)[0] + '.jpg')
        img.convert('RGB').save(output_path, 'JPEG', quality=95)

print("Conversion complete!")