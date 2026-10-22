from pathlib import Path
import json

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANNOTATION_DIR = PROJECT_ROOT / "data" / "kabr" / "annotation"


def main():
    # -------------------------
    # Classes
    # -------------------------
    classes_file = ANNOTATION_DIR / "classes.json"

    with open(classes_file, "r") as f:
        classes = json.load(f)

    print("=== Classes ===")
    print(classes)

    # -------------------------
    # Training data
    # -------------------------
    train_file = ANNOTATION_DIR / "train.csv"
    train = pd.read_csv(train_file, sep=" ")

    print("\n=== Training data ===")
    print(f"Rows: {len(train)}")
    print(f"Columns: {list(train.columns)}")
    print(train.head())

    # -------------------------
    # Validation data
    # -------------------------
    val_file = ANNOTATION_DIR / "val.csv"
    val = pd.read_csv(val_file, sep=" ")

    print("\n=== Validation data ===")
    print(f"Rows: {len(val)}")
    print(f"Columns: {list(val.columns)}")
    print(val.head())

    train_frames = train.groupby("video_id")["frame_id"].count()
    val_frames = val.groupby("video_id")["frame_id"].count()

    print("\n=== Frames per video ===")

    print("Training:")
    print(train_frames.value_counts().sort_index())

    print("\nValidation:")
    print(val_frames.value_counts().sort_index())
    print("\n=== Labels per sequence ===")
    train_labels = train.groupby("video_id")["labels"].nunique()
    print(train_labels.value_counts().sort_index())



if __name__ == "__main__":
    main()
