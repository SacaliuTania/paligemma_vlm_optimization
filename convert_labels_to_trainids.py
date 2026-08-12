import os
import numpy as np
from PIL import Image
from glob import glob

GT_ROOT = r"D:\facultate\proiecte_bune\segmentare_semantica\gtFine_trainvaltest\gtFine"

# Maparea standard Cityscapes: id original -> trainId (0-18, 255 = ignorat la antrenare)
# Sursa: cityscapesscripts/helpers/labels.py (tabelul oficial)
ID_TO_TRAINID = {
    0: 255, 1: 255, 2: 255, 3: 255, 4: 255, 5: 255, 6: 255,
    7: 0,    # road
    8: 1,    # sidewalk
    9: 255, 10: 255,
    11: 2,   # building
    12: 3,   # wall
    13: 4,   # fence
    14: 255, 15: 255, 16: 255,
    17: 5,   # pole
    18: 255,
    19: 6,   # traffic light
    20: 7,   # traffic sign
    21: 8,   # vegetation
    22: 9,   # terrain
    23: 10,  # sky
    24: 11,  # person
    25: 12,  # rider
    26: 13,  # car
    27: 14,  # truck
    28: 15,  # bus
    29: 255, 30: 255,
    31: 16,  # train
    32: 17,  # motorcycle
    33: 18,  # bicycle
    -1: 255,
}

# Tabel de lookup vectorizat (rapid, in loc de bucla pixel cu pixel)
lookup_table = np.full(256, 255, dtype=np.uint8)
for orig_id, train_id in ID_TO_TRAINID.items():
    if 0 <= orig_id < 256:
        lookup_table[orig_id] = train_id


def convert_split(split):
    pattern = os.path.join(GT_ROOT, split, "*", "*_gtFine_labelIds.png")
    files = glob(pattern)
    print(f"[{split}] {len(files)} fisiere labelIds gasite.")

    converted = 0
    for label_ids_path in files:
        label_train_ids_path = label_ids_path.replace(
            "_gtFine_labelIds.png", "_gtFine_labelTrainIds.png"
        )
        if os.path.exists(label_train_ids_path):
            continue  # deja convertit, sarim

        label_ids_img = Image.open(label_ids_path)
        label_ids_arr = np.array(label_ids_img, dtype=np.uint8)

        label_train_ids_arr = lookup_table[label_ids_arr]

        Image.fromarray(label_train_ids_arr, mode="L").save(label_train_ids_path)
        converted += 1

    print(f"[{split}] {converted} fisiere noi convertite (restul existau deja).")


if __name__ == "__main__":
    for split in ["train", "val"]:
        convert_split(split)
    print("Conversie terminata.")