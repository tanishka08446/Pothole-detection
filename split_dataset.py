import argparse
import os
import random
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SOURCE = os.path.join(BASE_DIR, "Neha Pothole and normal dataset")
DEFAULT_DEST = os.path.join(BASE_DIR, "dataset")
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def split_dataset(
    source_dir: str = DEFAULT_SOURCE,
    dest_dir: str = DEFAULT_DEST,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
):
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"Source dataset folder not found: {source_dir}")

    if abs((train_ratio + val_ratio) - 1.0) < 1e-6 or (train_ratio + val_ratio) >= 1.0:
        raise ValueError("train_ratio + val_ratio must be strictly less than 1.0")

    rng = random.Random(seed)
    classes = [
        d for d in sorted(os.listdir(source_dir)) if os.path.isdir(os.path.join(source_dir, d))
    ]
    if not classes:
        raise ValueError(f"No class subdirectories found inside {source_dir}")

    for cls_name in classes:
        cls_src = os.path.join(source_dir, cls_name)
        files = [
            f for f in sorted(os.listdir(cls_src)) if f.lower().endswith(EXTS)
        ]
        rng.shuffle(files)

        n_total = len(files)
        n_train = int(round(n_total * train_ratio))
        n_val = int(round(n_total * val_ratio))

        splits = {
            "train": files[:n_train],
            "validation": files[n_train : n_train + n_val],
            "test": files[n_train + n_val :],
        }

        for split_name, split_files in splits.items():
            target_folder = os.path.join(dest_dir, split_name, cls_name)
            os.makedirs(target_folder, exist_ok=True)
            for fname in split_files:
                shutil.copy2(
                    os.path.join(cls_src, fname),
                    os.path.join(target_folder, fname),
                )
        print(
            f"[{cls_name}] total={n_total} -> "
            f"train={len(splits['train'])}, validation={len(splits['validation'])}, test={len(splits['test'])}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Split raw Normal/Pothole images into train, validation, and test folders."
    )
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Source dataset directory.")
    parser.add_argument("--dest", default=DEFAULT_DEST, help="Destination split directory.")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train split ratio (default: 0.70).")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio (default: 0.15).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    split_dataset(
        source_dir=args.source,
        dest_dir=args.dest,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
