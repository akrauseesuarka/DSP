#collect_samples.py
#turns a page of YOUR handwriting into labeled training samples, so the CNN learns your pen
#
#usage:   python collect_samples.py handwrittenequations.png truth.txt
#
#truth.txt = one label for every box, in the same order as the red numbers in colorcopywithbox.png,
#separated by spaces/newlines. labels are the names from classes.json:
#   digits 0-9, letters a-z, and symbols like  + - = ( ) , \int \infty \sqrt{}
#   use _ for a box you want to skip (e.g. two touching letters that got one box)
#
#run it once per page. samples pile up in samples/, then run training.py again.
import os
import sys
import json
from PIL import Image

from common import to_mnist_style
from segmentation import preprocess_and_segment, load_latex_mapping, ALLOWED_HASY

OUT_DIR = "samples"


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: python collect_samples.py <image> <truth.txt>")
        sys.exit(1)

    img_path, truth_path = sys.argv[1], sys.argv[2]

    lines, cleaned = preprocess_and_segment(img_path)      #(also rewrites colorcopywithbox.png with the numbers)
    symbols = [s for line in lines for s in line]
    tokens = open(truth_path).read().split()

    if len(tokens) != len(symbols):
        print(f"truth.txt has {len(tokens)} labels but the image has {len(symbols)} boxes.")
        print("open colorcopywithbox.png and compare the red numbers with your labels (use _ to skip a box).")
        sys.exit(1)

    known = set(load_latex_mapping().values())
    unknown = sorted({t for t in tokens if t != "_" and t not in known})
    #symbols the datasets don't have (HASY has no plain ( ) or ,) are fine if they are in our vocabulary:
    #training.py creates a new class for them from your samples
    typos = [t for t in unknown if t not in ALLOWED_HASY]
    if typos:
        print("these labels are not in classes.json or in the allowed symbols (typo?):", typos)
        sys.exit(1)
    if unknown:
        print("new classes that training.py will create from your samples:", unknown)

    os.makedirs(OUT_DIR, exist_ok=True)
    labels_path = os.path.join(OUT_DIR, "labels.json")
    labels = json.load(open(labels_path)) if os.path.exists(labels_path) else {}

    stamp = os.path.splitext(os.path.basename(img_path))[0]
    saved = 0
    for i, (s, tok) in enumerate(zip(symbols, tokens)):
        if tok == "_":
            continue
        crop = cleaned[s['y']:s['y'] + s['h'], s['x']:s['x'] + s['w']]
        fname = f"{stamp}_{i}.png"
        #we store the raw crop, training.py runs it through to_mnist_style itself
        Image.fromarray(crop).save(os.path.join(OUT_DIR, fname))
        labels[fname] = tok
        saved += 1

    with open(labels_path, "w") as f:
        json.dump(labels, f, indent=1)
    print(f"saved {saved} samples to {OUT_DIR}/ ({len(labels)} total). now run: python training.py")