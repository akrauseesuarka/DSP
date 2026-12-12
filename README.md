# Handwritten math -> LaTeX (EECS 351 final project)

Takes a image or PDF of handwritten equations and produces a compilable `output.tex`.
Pipeline: 2D FFT + Gaussian low-pass flattening + Otsu -> contour segmentation -> CNN symbol classifier -> spatial rules (fractions, exponents, subscripts, integral limits) -> LaTeX.

## Quickest thing to run (30 seconds, no model, no PyTorch)
    pip install opencv-python numpy
    python demo.py handwrittenequations.png
Writes `demo_fft_spectrum.png`, `demo_binarized.png`, `demo_boxes.png` (the signal-processing front end and the symbol boxes).

## Full pipeline (needs the trained weights included in this zip)
    pip install "numpy<2" "scipy<1.14" "scikit-image<0.25" "opencv-python<4.12" torch torchvision pandas pillow
    python segmentation.py handwrittenequations.png   #output.tex, colorcopywithbox.png, debug/ crops
    python compare.py                                 #scores output.tex against expected.tex

## Retraining (optional, slow the first time)
    python samples.py handwrittenequations.png truth.txt   #turns my handwriting into labeled samples (samples/)
    python samplesp.py handwrittenequationsprof.png truthprof.txt   #turns Professor Ali's handwriting into labeled samples (samplesp/)
    python samplesi.py handwrittenequationsia.png truthia.txt   #turns IA Matthew's handwriting into labeled samples (samplesi/)
    
    ######BIG WARNING: if you choose to run this it will take a significant amount of time     
    python training.py    #EMNIST + HASYv2 + samples -> cnn_model.pth, classes.json

## Files
- `common.py` CNN, glyph normalization (`to_mnist_style`) shared by training and inference
- `training.py` dataset prep (cached), augmentation, training loop with held-out validation
- `segmentation.py` binarization, symbol boxes, merging/splitting, CNN inference, LaTeX layout rules
- `samples.py` (= collect_samples.py) labels crops of my own handwriting; `compare.py` scores the result
- `cnn_model.pth`, `classes.json` trained weights and class->LaTeX table; `samples/` my labeled handwriting
- `truth.txt`, `expected.tex` labels and target LaTeX for the test page

## Data
- EMNIST (balanced, 112,800 train images): Cohen et al., 2017, https://arxiv.org/abs/1702.05373 (downloaded automatically by torchvision; not included, too large)
- HASYv2 (handwritten math symbols): Thoma, 2017, https://arxiv.org/abs/1701.08380 , https://github.com/MartinThoma/HASY (full set is >100 MB; `data_sample/` has one image per class)
- Our own handwriting: `samples/` and `handwrittenequations.png` 
- Professor Ali's handwriting: `samplesp/` and `handwrittenequationsprof.png`
- IA Matthew's handwriting: `samplesi/` and `handwrittenequationsprof.png`

## Note
The FFT spectrum is computed to inspect the page's frequency content; it is not used in any later decision.
