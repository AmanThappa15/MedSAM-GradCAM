
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent

datasets = {
    "TN3K": (
        BASE_DIR / "Thyroid Dataset/tn3k/trainval-image",
        BASE_DIR / "Thyroid Dataset/tn3k/trainval-mask",
        "same"
    ),
    "BUSBRA": (
        BASE_DIR / "BUSBRA/Images",
        BASE_DIR / "BUSBRA/Masks",
        "bus_to_mask"
    )
}

for name, (img_dir, mask_dir, naming) in datasets.items():

    print(f"\n========== {name} VALIDATION ==========")

    images = sorted(p for p in img_dir.iterdir() if p.is_file())
    masks = sorted(p for p in mask_dir.iterdir() if p.is_file())

    missing_masks = []
    dimension_mismatches = []
    unreadable_files = []

    for img_path in images:

        if naming == "same":
            mask_name = img_path.name
        else:
            mask_name = img_path.name.replace("bus_", "mask_")

        mask_path = mask_dir / mask_name

        if not mask_path.exists():
            missing_masks.append(img_path.name)
            continue

        try:
            with Image.open(img_path) as img, Image.open(mask_path) as mask:

                if img.size != mask.size:
                    dimension_mismatches.append(
                        (img_path.name, img.size, mask.size)
                    )

                img.verify()
                mask.verify()

        except Exception as e:
            unreadable_files.append((img_path.name, str(e)))

    print("Images:", len(images))
    print("Masks:", len(masks))
    print("Missing masks:", len(missing_masks))
    print("Dimension mismatches:", len(dimension_mismatches))
    print("Unreadable pairs:", len(unreadable_files))

    if missing_masks:
        print("Missing examples:", missing_masks[:10])

    if dimension_mismatches:
        print("Mismatch examples:", dimension_mismatches[:10])

    if unreadable_files:
        print("Unreadable examples:", unreadable_files[:10])

    if not missing_masks and not dimension_mismatches and not unreadable_files:
        print("RESULT: ALL IMAGE-MASK PAIRS PASSED")
