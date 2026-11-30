from collections import defaultdict
from pathlib import Path
import random
import re
import os

# Project root (the folder above scripts/), so paths work wherever the repo is cloned
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMAGES_DIR = Path(
    os.path.join(PROJECT_ROOT, "dataset", "images")
)

LABELS_DIR = Path(
    os.path.join(PROJECT_ROOT, "dataset", "labels")
)

file_extensions = [".jpg", ".jpeg", ".png"]

# augment.py names its copies "rotated_<deg>_<original name>"
ROTATION_PREFIX = re.compile(r"^(rotated_\d+_)+")

random.seed(42)

def source_image(image_name):
    '''Name of the original image an augmented copy was made from (itself if not augmented).'''
    return ROTATION_PREFIX.sub("", image_name)

def split_data(train_dir, split=0.7):
    '''
    1. Collect every image that has a label
    2. Group each original image with its rotated copies
    3. Shuffle the groups and put whole groups into train or val, so a rotated
       copy of a validation image never ends up in the training set
    4. Write the image paths to train.txt and val.txt in train_dir
    '''

    label_path_list = os.listdir(LABELS_DIR)
    annotation_set = set(map(lambda x: x[:-4], label_path_list))
    image_path_list = os.listdir(IMAGES_DIR)

    groups = defaultdict(list)
    for image_path in image_path_list:
        if image_path[:-4] in annotation_set:
            groups[source_image(image_path)].append(image_path)

    group_names = sorted(groups)
    random.shuffle(group_names)

    total_images = sum(len(images) for images in groups.values())
    split_index = total_images * split

    os.makedirs(train_dir, exist_ok=True)
    train_text = os.path.join(train_dir, "train.txt")
    val_text = os.path.join(train_dir, "val.txt")

    with (
        open(train_text, "w") as train_file,
        open(val_text, "w") as val_file
    ):
        file_count = 0
        for group_name in group_names:
            out_file = train_file if file_count < split_index else val_file

            for image_path in sorted(groups[group_name]):
                out_file.write(os.path.join(IMAGES_DIR, image_path) + "\n")
                file_count += 1

if __name__ == "__main__":
    split_data(os.path.join(PROJECT_ROOT, "model_configs", "model4"))
