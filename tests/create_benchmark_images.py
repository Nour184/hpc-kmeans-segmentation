
from PIL import Image
from pathlib import Path

output_dir = Path("tests/inputs")
output_dir.mkdir(parents=True, exist_ok=True)

sizes = [
    (256, 256),
    (512, 512),
    (1024, 1024),
    (2048, 2048)
]

for width, height in sizes:
    img = Image.new("L", (width, height))
    pixels = img.load()

    for y in range(height):
        for x in range(width):
            pixels[x, y] = (x * 3 + y * 7) % 256

    filename = f"benchmark_{width}x{height}.png"
    img.save(output_dir / filename)

    print(f"Created {filename}")

print("All benchmark images created!")
