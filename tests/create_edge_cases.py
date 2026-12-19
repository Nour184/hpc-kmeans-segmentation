
from PIL import Image
from pathlib import Path

output_dir = Path("tests/inputs")
output_dir.mkdir(parents=True, exist_ok=True)

# 1. Uniform image: every pixel is 50
Image.new("L", (16, 16), 50).save(
    output_dir / "edge_uniform.png"
)

# 2. Two distinct intensities: alternating 10 and 200
img = Image.new("L", (16, 16))
pixels = img.load()

for y in range(16):
    for x in range(16):
        pixels[x, y] = 10 if (x + y) % 2 == 0 else 200

img.save(output_dir / "edge_two_intensities.png")

# 3. Single-intensity image: K=1
Image.new("L", (16, 16), 120).save(
    output_dir / "edge_single_cluster.png"
)

# 4. Uneven pixel count: 7 x 5 = 35 pixels
img = Image.new("L", (7, 5))
pixels = img.load()

for y in range(5):
    for x in range(7):
        pixels[x, y] = (x * 30 + y * 20) % 256

img.save(output_dir / "edge_uneven.png")

# 5. Small image: 2 x 2
img = Image.new("L", (2, 2))
img.putdata([0, 85, 170, 255])
img.save(output_dir / "edge_small.png")

print("All edge-case images created successfully!")
