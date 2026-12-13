# Handwritten math -> LaTeX (EECS 351 final project)

**Team:** Amy Krause, Yui Matsumoto  |  **Website:** (https://sites.google.com/umich.edu/eecs351-handwriting2latex?usp=sharing)  |  **Tested with:** Python 3.12, macOS

Takes an image or PDF of handwritten equations and produces a compilable `output.tex`.
Pipeline: 2D FFT + Gaussian low-pass flattening + Otsu -> contour segmentation -> CNN symbol classifier -> spatial rules (fractions, exponents, subscripts, integral limits) -> LaTeX.

## 1. Quickest thing to run (30 seconds, no model, no PyTorch)
```
pip install opencv-python numpy
python demo.py handwrittenequations.png
```
Prints `found 56 symbol boxes` and writes `demo_fft_spectrum.png`, `demo_binarized.png`, `demo_boxes.png` (the signal-processing front end and the symbol boxes).

## 2. Tiny training demo (about a minute on CPU, no big downloads)
```
pip install "numpy<2" "scipy<1.14" "scikit-image<0.25" "opencv-python<4.12" torch torchvision pandas pillow
python demo_train.py
```
Trains the same CNN on our labeled handwriting (`samples*/` folders) plus one HASYv2 image per class (`data_sample/`) and prints the loss going down and the accuracy on held-out samples. This is a toy run to show the training code works; the real model comes from `training.py` (section 4).

## 3. Full pipeline (uses the trained weights included in this zip)
```
pip install "numpy<2" "scipy<1.14" "scikit-image<0.25" "opencv-python<4.12" torch torchvision pandas pillow pypdfium2
python segmentation.py handwrittenequations.png               # -> output.tex, colorcopywithbox.png, debug/ crops
python compare.py                                             # scores output.tex against expected.tex
python segmentation.py prof_test.png expected_prof_test.tex   # runs AND scores a page by a different writer
pdflatex output.tex                                           # optional: compile the result (needs LaTeX installed)
```
(`pypdfium2` is only needed for PDF input.)

## 4. Retraining (optional, slow)
Needs the full datasets, which are not in the zip: EMNIST downloads itself, but **HASYv2 must be downloaded** (link below) and unzipped so that `HASYv2/hasy-data-labels.csv` and `HASYv2/hasy-data/` exist.
```
python samples.py handwrittenequations.png truth.txt            # our handwriting -> labeled samples in samples/
python samplesp.py handwrittenequationsprof.png truthprof.txt   # Professor Ali's handwriting -> samplesp/
python samplesi.py handwrittenequationsia.png truthia.txt       # IA Matthew's handwriting -> samplesi/


#########################################################################################
######BIG WARNING: if you choose to run this it will take a significant amount of time (the first run preprocesses ~230k images into a cache)
######if it accidentally happens just press Control C!!      
python training.py    #EMNIST + HASYv2 + samples -> cnn_model.pth, classes.json
#########################################################################################

```

## Results (details, figures and interpretation are on the website)
- Held-out accuracy of the CNN on EMNIST + HASYv2: <fill in from the last epoch line of training.py>
- Token accuracy on our test page: <fill in from compare.py>; on a page by a different writer: <fill in>
- Layout rules (fractions, exponents, subscripts, limits) were correct on all lines of our test page.
- Overleaf link to results: https://www.overleaf.com/project/6b15c60b6791b95181614912/share#67d7d89508821a3533eaf06b7f9993c5ff3040966a5d9fa8

## Files
- `common.py` CNN, glyph normalization (`to_mnist_style`) shared by training and inference
- `training.py` dataset prep (cached), augmentation, training loop with held-out validation
- `segmentation.py` binarization, symbol boxes, merging/splitting, CNN inference, LaTeX layout rules
- `samples.py` / `samplesp.py` / `samplesi.py` label crops of handwriting; `compare.py` scores the result
- `demo.py`, `demo_train.py` the two quick demos above; `make_submission.py` builds the submission zip
- `cnn_model.pth`, `classes.json` trained weights and class->LaTeX table; `samples*/` labeled handwriting
- `truth*.txt`, `expected*.tex` labels and target LaTeX for the test pages; `index.html` the project website

## Data
- EMNIST (balanced, 112,800 train images): Cohen et al., 2017, https://arxiv.org/abs/1702.05373 (downloaded automatically by torchvision; not included, too large)
- HASYv2 (handwritten math symbols): Thoma, 2017, https://arxiv.org/abs/1701.08380 , https://github.com/MartinThoma/HASY (full set is >100 MB; `data_sample/` has one image per class)
- Our own handwriting: `samples/` and `handwrittenequations.png`
- Professor Ali's handwriting: `samplesp/` and `handwrittenequationsprof.png`
- IA Matthew's handwriting: `samplesi/` and `handwrittenequationsia.png`

## Notes and known limitations
- The FFT spectrum is computed to inspect the page's frequency content, usually there is not much noise to remove.
- Focused on math symbols and numbers. Written words tend to have more individual character, more connectivity and unique ways of writing the same letter etc., as opposed to numbers.
- One writer dominates the training samples; touching characters can still merge, although we tried to mitigate this by cutting the bigger blocks up; square roots, plus-minus and division signs have no layout rule; accuracy on unseen handwriting is much lower.
