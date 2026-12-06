#code.py
#renamed to segmentation.py for clarity
import cv2
import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image

import pandas as pd


#loads HASYv2 labels to build a dynamic lookup dictionary
def load_latex_mapping(csv_file="HASYv2/hasy-data-labels.csv"):
  latex_map = {}
#EMNIST mapping(classes 0 to 46)
  emnist_chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
  for idx, char in enumerate(emnist_chars):
    latex_map[idx] = char

#HASYv2 mapping(classes 47- 415)
  if os.path.exists(csv_file):
    df = pd.read_csv(csv_file)
    _, unique_symbols = pd.factorize(df["symbol_id"])
    for i, sym in enumerate(unique_symbols):
      # Filter to get the corresponding LaTeX string for this symbol
      match = df[df["symbol_id"] == sym]["latex"].iloc[0]
      latex_map[i + 47] = match
  return latex_map

def helper_check_path(p):
    return p.lower().endswith('.pdf')

# TODOO: add pypdfium2 support later when we actually need pdfs
#ok we did this

class CNN(nn.Module):
    def __init__(self, num_classes):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 14 * 14, num_classes) 
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = x.view(-1, 32 * 14 * 14)
        x = self.fc1(x)
        return x

inference_transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(), 
    transforms.Normalize((0.5,), (0.5,))
])
#spellchecker
def clean_math_latex(latex_str):

    #filters out stray decorative symbols that shouldn't be in standard equations
    unwanted_symbols = [
        r'\female', r'\male', r'\blacktriangleright', 
        r'\blacktriangleleft', r'\mathds{N}', r'\mathds{Z}'
    ]
    for sym in unwanted_symbols:
        latex_str = latex_str.replace(sym, 'x') 
        
    #Fix empty or broken formatting wrappers
    latex_str = latex_str.replace(r'\sqrt{}', r'\sqrt{x}')
    
    #Clean up extra whitespace artifacts
    latex_str = " ".join(latex_str.split())
    
    return latex_str

def load_input_as_image(file_path):
    if helper_check_path(file_path):
        raise NotImplementedError("pdf stuff not done yet")
    return cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)

def parse_spatial_rules(symbols):
    if not symbols:
        return ""
    
    tokens = []
    med_h = np.median([s['h'] for s in symbols])
    med_y = np.median([s['y'] for s in symbols])

    i = 0
    while i < len(symbols):
        curr = symbols[i]
        curr_tex = curr.get('latex', f"sym_{i}")
        # fraction bar check
        if curr['w'] > med_h * 2.5 and curr['h'] < med_h * 0.4:
            bar_left, bar_right = curr['x'], curr['x'] + curr['w']
            bar_mid_y = curr['y'] + (curr['h'] / 2)
            
            num_syms = [
                s.get('latex', '') for s in symbols 
                if s is not curr and bar_left <= (s['x'] + s['w']/2) <= bar_right and (s['y'] + s['h']) < bar_mid_y
            ]
            den_syms = [
                s.get('latex', '') for s in symbols 
                if s is not curr and bar_left <= (s['x'] + s['w']/2) <= bar_right and s['y'] > bar_mid_y
            ]
            num_str = " ".join(num_syms) if num_syms else "numerator"
            den_str = " ".join(den_syms) if den_syms else "denominator"

            tokens.append(r"\frac{" + num_str + r"}{" + den_str + r"}")
            i += 1
            continue

        # exponent?
        if i + 1 < len(symbols):
            nxt = symbols[i + 1]
            nxt_tex = nxt.get('latex', f"sym_{i+1}")
            if nxt['y'] < curr['y'] and nxt['h'] < med_h * 0.8:
                tokens.append(f"{curr_tex}^{{{nxt_tex}}}")
                i += 2
                continue

        tokens.append(curr_tex)
        i += 1

    return " ".join(tokens)

def preprocess_and_segment(file_path):
    img = load_input_as_image(file_path)
    if img is None:
        raise FileNotFoundError(f"bad path: {file_path}")

    f_transform= np.fft.fft2(img)
    f_shift= np.fft.fftshift(f_transform)

    magnitude_spectrum= 20*np.log(np.abs(f_shift)+1)

    magnitude_spectrum= cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    cv2.imwrite('fftspec.png', magnitude_spectrum)


    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    cv2.imwrite('binarized.png', cleaned);
    cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    symbols = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w > 4 and h > 4:
            if w > h * 2.5:
                num_splits = int(w / h) + 1
                sub_w = w / num_splits
                for j in range(num_splits):
                    symbols.append({
                        'x': int(x + j * sub_w), 
                        'y': y, 
                        'w': int(sub_w), 
                        'h': h
                    })
            else:
                symbols.append({'x': x, 'y': y, 'w': w, 'h': h})

    symbols = sorted(symbols, key=lambda s: s['x'])

    colorcopy=  cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    for s in symbols:
        cv2.imwrite
        cv2.rectangle(colorcopy, (s['x'], s['y']), (s['x']+s['w'], s['y']+s['h']), (0,255, 0), 1)

    cv2.imwrite('colorcopywithbox.png', colorcopy)


    return symbols



if __name__ == "__main__":
    input_file = "handwrittenequations.png" 
    
    try:
        detected_symbols = preprocess_and_segment(input_file)
        print(f"found {len(detected_symbols)} symbols")

#load in trained CNN
        device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model= CNN(num_classes=416)

        if os.path.exists("cnn_model.pth"):
            model.load_state_dict(torch.load("cnn_model.pth", map_location=device))
            model.to(device)
            model.eval()
            print("Loaded cnn_model.pth successfully!")
        else:
            print("Warning: cnn_model.pth not found. Run training.py first.")
            exit()

#get the grayscale to crop
        img_gray= cv2.imread(input_file, cv2.IMREAD_GRAYSCALE)
#now we crop the bounding box and predict its class
        print("\nCNN infernence on symbol boxes: ")


        latex_lookup = load_latex_mapping()

        
        for i, s in enumerate(detected_symbols):
            x, y,w, h= s['x'], s['y'], s['w'], s['h']

#crop the symbol box from the grayscale image
            symbol_crop = img_gray[y:y+h, x:x+w]
            
#convert OpenCV numpy array to PIL Image
            pil_crop = Image.fromarray(symbol_crop).convert('L')
            
#apply transforms and add batch dimension
            tensor_crop = inference_transform(pil_crop).unsqueeze(0).to(device)
            
#predicts class
            with torch.no_grad():
                outputs = model(tensor_crop)
                _, predicted_class = torch.max(outputs, 1)
                class_id = predicted_class.item()
                
            print(f"  Symbol {i} at (x={x}, y={y}) ---> Predicted Class ID: {class_id}")

            

            
            symbol_latex = latex_lookup.get(class_id, f"\\text{{unknown}}_{class_id}")

            s['latex']= symbol_latex
            
            print(f"  Symbol {i} ---> Predicted LaTeX: {symbol_latex}")


        # rough_latex = parse_spatial_rules(detected_symbols)
        
        # words = rough_latex.split()
        # print("Draft LaTeX Structure (Formatted):")
        # for i in range(0, len(words), 15):
        #     print(" ".join(words[i:i+15]))
        
        final_latex = parse_spatial_rules(detected_symbols)
        
      #_latex.split()
        print("Final LaTeX Output:")
        print(final_latex)

#spellchecker
        final_latex = parse_spatial_rules(detected_symbols)
        final_latex = clean_math_latex(final_latex)
        
        print("Final Cleaned LaTeX Output:")
        print(final_latex)


#export to tex file
        tex_content = (
            "\\documentclass{article}\n"
            "\\usepackage{amsmath}\n"
            "\\begin{document}\n"
            "\\[\n"
            f"{final_latex}\n"
            "\\]\n"
            "\\end{document}\n"
        )
        with open("output.tex", "w") as f:
            f.write(tex_content)
        print("\nSaved compilable LaTeX file to output.tex!!")

    except Exception as e:
        print(f"Error: {e}")


