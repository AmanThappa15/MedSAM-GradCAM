
from pathlib import Path
from PIL import Image

image_dir = Path("Thyroid Dataset/tn3k/trainval-image")
mask_dir = Path("Thyroid Dataset/tn3k/trainval-mask")

images = {
    p.name for p in image_dir.iterdir()
    if p.is_file()
}

masks = {
    p.name for p in mask_dir.iterdir()
    if p.is_file()
}

missing_masks = images - masks
missing_images = masks - images

dimension_mismatches = []

for name in sorted(images & masks):

    img = Image.open(image_dir / name)
    mask = Image.open(mask_dir / name)

    if img.size != mask.size:
        dimension_mismatches.append(
            (name, img.size, mask.size)
        )

print("Total images:", len(images))
print("Total masks:", len(masks))

print("Images without masks:", len(missing_masks))
print("Masks without images:", len(missing_images))

print("Dimension mismatches:", len(dimension_mismatches))

if missing_masks:
    print("Missing mask examples:", list(missing_masks)[:10])

if missing_images:
    print("Missing image examples:", list(missing_images)[:10])

if dimension_mismatches:
    print("Dimension mismatch examples:")
    for item in dimension_mismatches[:10]:
        print(item)

if not missing_masks and not missing_images and not dimension_mismatches:
    print("\nSUCCESS: Dataset pairing and dimensions verified!")
