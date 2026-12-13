#make_submission.py - run from your project folder AFTER training finished and you ran segmentation.py:
#   python make_submission.py        ->  submission.zip
import glob
import os
import shutil
import zipfile
import pandas as pd

PATTERNS = ["*.py", "README.md", "index.html", "results.json", "truth*.txt", "expected*.tex", "classes.json",
            "cnn_model.pth", "handwrittenequations*.png", "prof_*.png", "colorcopywithbox.png", "binarized.png",
            "fftspec.png", "output.tex"]
STAGE = "_stage"

shutil.rmtree(STAGE, ignore_errors=True)
os.makedirs(STAGE)
files = sorted({f for p in PATTERNS for f in glob.glob(p)})
for f in files:
    shutil.copy(f, STAGE)
print(f"  {len(files)} files")
for d in sorted(os.listdir(".")):                       #samples/, samplesp/, samplesi/ ...
    if d.startswith("samples") and os.path.isdir(d):
        shutil.copytree(d, os.path.join(STAGE, d))
        print(f"  folder {d}/")

#small piece of HASYv2: one image per symbol class (full dataset is >100 MB, EMNIST is downloaded by torchvision)
csv = "HASYv2/hasy-data-labels.csv"
if os.path.exists(csv):
    df = pd.read_csv(csv)
    sub = df.groupby("symbol_id").head(1)
    os.makedirs(os.path.join(STAGE, "data_sample", "HASYv2"), exist_ok=True)
    sub.to_csv(os.path.join(STAGE, "data_sample", "HASYv2", "hasy-data-labels.csv"), index=False)
    for p in sub["path"]:
        dst = os.path.join(STAGE, "data_sample", "HASYv2", p)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(os.path.join("HASYv2", p), dst)
    print(f"  HASYv2 sample: {len(sub)} images")

with zipfile.ZipFile("submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, fs in os.walk(STAGE):
        for f in fs:
            full = os.path.join(root, f)
            z.write(full, os.path.relpath(full, STAGE))
shutil.rmtree(STAGE)
print(f"wrote submission.zip ({os.path.getsize('submission.zip') / 1e6:.1f} MB)")