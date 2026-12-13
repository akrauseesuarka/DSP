#code.py
#renamed to segmentation.py for clarity
import cv2
import numpy as np
import os
import sys
import json
import traceback
import torch
from PIL import Image

from common import CNN, to_mnist_style, to_tensor_norm


MAX_SIDE= 1600    #big phone photos get shrunk so stroke widths / kernel sizes stay sane
LINE_GAP= 0.4     #whitespace (in median symbol heights) needed to split two lines of equations
LOW_CONF= 0.5     #softmax confidence under this usually means segmentation handed the CNN garbage
DEBUG= True       #saves every crop the CNN sees to debug/ so you can eyeball them

#small + low-sitting symbols that are punctuation, NOT subscripts
SCRIPT_BLOCKLIST= {',', '.', ';', ':', '!', "'"}
MAX_SCRIPT= 5     #a base can have at most this many exponent/subscript symbols (stops runaway chains)

#---- what the CNN is allowed to predict ----
#HASY has ~260 symbols, most of them exotic. When the CNN is unsure it picks one of those instead of the
#digit/letter you wrote, so at inference we only allow a vocabulary of symbols that really show up in equations
#(EMNIST digits + letters are always allowed)
#NOTE: \times, \circ and | are left out on purpose, handwritten x / 0 / 1 get mistaken for them
ALLOWED_HASY= {
    '+', '-', '=', '<', '>', '(', ')', '[', ']', '/', ',', '.', '|',
    r'\pm', r'\leq', r'\geq', r'\cdot',
    r'\int', r'\sum', r'\sqrt{}', r'\infty',
}
#want more? add them here, e.g. r'\neq', r'\approx', r'\partial', r'\rightarrow', r'\forall'
#(every extra symbol is one more thing the CNN can wrongly pick, so only add what you actually write)
#greek letters look like latin ones (a/alpha, y/gamma, d/alpha, b/beta...) so they are OFF by default
#set USE_GREEK= True if your equations really have greek letters
USE_GREEK= False
GREEK= {r'\alpha', r'\beta', r'\gamma', r'\delta', r'\epsilon', r'\theta', r'\lambda', r'\mu',
        r'\pi', r'\sigma', r'\phi', r'\omega', r'\Delta', r'\Sigma', r'\Omega', r'\Pi'}

#EMNIST can't tell 2/Z, 0/O/D, 1/I/l, 5/S apart, and in math digits and + - = are much more common than those letters
#these multiply the probabilities before picking the winner (1.0 = no change)
DIGIT_BOOST= 2.5
SYMBOL_BOOST= 3.0
BOOSTED_SYMBOLS= {'+', '-', '='}

#capital letters that are NOT merged with a lowercase one in EMNIST. they show up as noise (0->D, dx->Q) far more than as real variables
UPPERCASE_ONLY= set("ABDEFGHNQRT")
UPPER_PENALTY= 0.3

#geometry rules. the CNN only sees a 28x28 crop so it can't tell how BIG a symbol was, but we can
TALL_ONLY= {r'\int', r'\sum', r'\prod', r'\sqrt{}'}   #only allowed when the box is much taller than the line
SMALL_ONLY= {'.', ',', r'\cdot'}                         #only allowed when the box is tiny
FLAT_OK= {'-', '=', r'\infty'}                           #the only things a very flat box can be


def build_class_prior(latex_lookup):
    #per-class multiplier: 0 = banned, 1 = normal, >1 = boosted, <1 = penalized
    allowed = set(ALLOWED_HASY) | (GREEK if USE_GREEK else set())
    prior = torch.ones(len(latex_lookup))
    for cid, tex in latex_lookup.items():
        if cid >= 47 and tex not in allowed:
            prior[cid] = 0.0
        elif cid < 10:
            prior[cid] = DIGIT_BOOST
        elif cid < 47 and tex in UPPERCASE_ONLY:
            prior[cid] = UPPER_PENALTY
        elif tex in BOOSTED_SYMBOLS:
            prior[cid] = SYMBOL_BOOST
    found = {t for c, t in latex_lookup.items() if c >= 47}
    missing = sorted(allowed - found)
    return prior, missing


def build_geometry_mask(lines, latex_lookup):
    #one row per symbol (same order as detected_symbols), 0 = this class is impossible for a box of that shape
    n_cls = len(latex_lookup)
    def ids(names):
        return [c for c, t in latex_lookup.items() if c >= 47 and t in names]
    tall_ids, small_ids, flat_ids = ids(TALL_ONLY), ids(SMALL_ONLY), ids(FLAT_OK)
    small_ok_ids = ids(SMALL_ONLY | {'-'})

    rows = []
    for line in lines:
        line_h = typical_height([(s['x'], s['y'], s['w'], s['h']) for s in line])
        for s in line:
            g = torch.ones(n_cls)
            if tall_ids and s['h'] <= 1.4 * line_h:
                g[tall_ids] = 0                      #not tall enough to be an integral / sum / sqrt
            if max(s['w'], s['h']) < 0.35 * line_h:
                if small_ok_ids:                     #tiny: dot, comma or a small minus
                    g = torch.zeros(n_cls)
                    g[small_ok_ids] = 1
            elif small_ids:
                g[small_ids] = 0                     #normal sized boxes are never a dot / comma
            if flat_ids and s['w'] > 2.2 * s['h']:   #very flat: minus, equals, infinity
                g = torch.zeros(n_cls)
                g[flat_ids] = 1
            rows.append(g)
    return torch.stack(rows)


#loads the label -> latex lookup that training.py saved
#(training decides the class order, so we read it instead of recomputing it and risking a mismatch)
def load_latex_mapping(json_file="classes.json"):
    if not os.path.exists(json_file):
        raise FileNotFoundError("classes.json not found. Run training.py first.")
    with open(json_file) as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}

def helper_check_path(p):
    return p.lower().endswith('.pdf')

# TODOO: add pypdfium2 support later when we actually need pdfs
#ok we did this (pip install pypdfium2) only first page is used

#spellchecker
def clean_math_latex(latex_str):

    #filters out stray decorative symbols that shouldn't be in standard equations
    #(training.py already drops these classes, this is just a safety net)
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
        import pypdfium2 as pdfium
        page = pdfium.PdfDocument(file_path)[0]
        img = np.array(page.render(scale=2).to_pil().convert('L'))
    else:
        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        return None

    scale = MAX_SIDE / max(img.shape)
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img

def save_fft_spectrum(img):
    #only here for the presentation (nothing downstream uses it)
    f_transform= np.fft.fft2(img)
    f_shift= np.fft.fftshift(f_transform)

    magnitude_spectrum= 20*np.log(np.abs(f_shift)+1)

    magnitude_spectrum= cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    cv2.imwrite('fftspec.png', magnitude_spectrum)


#---------------- segmentation helpers ----------------

def typical_height(boxes):
    #median height of the "normal sized" symbols (ignores flat bars, and the tiny bottom third: dots/noise/scripts)
    hs = sorted(b[3] for b in boxes if b[2] <= 3 * b[3]) or sorted(b[3] for b in boxes)
    return float(np.median(hs[len(hs) // 3:]))

def tighten(binary, box):
    #shrink a box so it hugs the ink inside it
    x, y, w, h = box
    ys, xs = np.where(binary[y:y+h, x:x+w] > 0)
    if len(xs) == 0:
        return None
    return (x + int(xs.min()), y + int(ys.min()),
            int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))

def split_touching(binary, box, med_h, med_w, depth=0):
    #only for blobs that are suspiciously wide AND tall (flat bars like minus / fraction bars are left alone)
    #wide = much wider than tall, or about twice as wide as a normal symbol (two touching letters like "dx")
    #cuts at the thinnest column of ink, which is where two touching characters meet
    x, y, w, h = box
    too_wide = w > 1.6 * h or (w > 1.7 * med_w and w > 0.9 * h)
    if depth >= 3 or not too_wide or h < 0.6 * med_h:
        return [box]
    profile = (binary[y:y+h, x:x+w] > 0).sum(axis=0).astype(float)
    profile = np.convolve(profile, np.ones(3) / 3, mode='same')
    lo, hi = int(w * 0.25), int(w * 0.75)
    if hi <= lo:
        return [box]
    cut = lo + int(np.argmin(profile[lo:hi]))
    if profile[cut] > 0.3 * profile.max():
        return [box]
    left, right = (x, y, cut, h), (x + cut, y, w - cut, h)
    return split_touching(binary, left, med_h, med_w, depth + 1) + split_touching(binary, right, med_h, med_w, depth + 1)

def should_merge(a, b, med_h):
    #multi part symbols are separate contours: i, j, :, ;, !, =  (no +- or division sign handling yet)
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap = min(ax + aw, bx + bw) - max(ax, bx)
    if overlap <= 0:
        return False
    x_frac = overlap / min(aw, bw)
    gap = max(ay, by) - min(ay + ah, by + bh)   #negative when they overlap vertically

    #two flat bars of similar width stacked close together -> '='
    if aw > 2 * ah and bw > 2 * bh:
        return x_frac > 0.7 and 0.5 < aw / bw < 2 and gap < 0.4 * min(aw, bw)

    #a flat bar right under/over a symbol of about the same width -> <=, >=, +-
    #(a fraction bar is much wider than the single symbol above it, so the width check keeps those apart)
    if (aw > 2 * ah) != (bw > 2 * bh):
        bar_w, oth_w = (aw, bw) if aw > 2 * ah else (bw, aw)
        if 0.75 < bar_w / oth_w < 1.4 and x_frac > 0.8 and gap < 0.25 * med_h:
            return True

    #a tiny dot sitting right above/below something -> i, j, :, ;, !
    a_small = max(aw, ah) < 0.35 * med_h
    b_small = max(bw, bh) < 0.35 * med_h
    if a_small or b_small:
        return x_frac > 0.5 and gap < 0.4 * med_h
    return False

def merge_parts(boxes, med_h):
    boxes = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if should_merge(boxes[i], boxes[j], med_h):
                    a, b = boxes[i], boxes[j]
                    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                    boxes[i] = [x0, y0, x1 - x0, y1 - y0]
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return [tuple(b) for b in boxes]

def group_lines(symbols, med_h):
    #a new line starts when there is a clear band of whitespace under everything so far
    #(this way fraction numerators/denominators and exponents stay on their line)
    symbols = sorted(symbols, key=lambda s: s['y'])
    lines = []
    current_line = [symbols[0]]
    bottom = symbols[0]['y'] + symbols[0]['h']
    for s in symbols[1:]:
        if s['y'] <= bottom + LINE_GAP * med_h:
            current_line.append(s)
            bottom = max(bottom, s['y'] + s['h'])
        else:
            lines.append(sorted(current_line, key=lambda item: item['x']))
            current_line = [s]
            bottom = s['y'] + s['h']
    lines.append(sorted(current_line, key=lambda item: item['x']))
    return lines


#---------------- spatial parsing ----------------

def parse_spatial_rules(symbols):
    #symbols = ONE line of symbols (each has x, y, w, h, latex). returns a latex string
    if not symbols:
        return ""

    symbols = sorted(symbols, key=lambda s: s['x'])
    med_h = float(np.median([s['h'] for s in symbols if s['w'] <= s['h'] * 3] or [s['h'] for s in symbols]))

    consumed = set()
    items = []

    # fraction bars: a flat symbol with stuff both above AND below it
    # (a plain minus sign has nothing above/below it so it is left alone)
    # widest bars first so nested fractions are handled by the recursive calls
    bars = sorted([i for i, s in enumerate(symbols) if s['w'] > s['h'] * 3],
                  key=lambda i: -symbols[i]['w'])
    for bi in bars:
        if bi in consumed:
            continue
        bar = symbols[bi]
        bar_left, bar_right = bar['x'], bar['x'] + bar['w']
        bar_mid_y = bar['y'] + bar['h'] / 2

        num_idx, den_idx = [], []
        for j, s in enumerate(symbols):
            if j == bi or j in consumed:
                continue
            cx = s['x'] + s['w'] / 2
            if bar_left <= cx <= bar_right:
                cy = s['y'] + s['h'] / 2
                (num_idx if cy < bar_mid_y else den_idx).append(j)

        if not num_idx or not den_idx:
            continue

        #numerator + denominator get eaten by the fraction so they don't show up twice
        consumed.add(bi)
        consumed.update(num_idx)
        consumed.update(den_idx)

        members = [symbols[j] for j in num_idx + den_idx] + [bar]
        top = min(m['y'] for m in members)
        bottom = max(m['y'] + m['h'] for m in members)
        num_str = parse_spatial_rules([symbols[j] for j in num_idx])
        den_str = parse_spatial_rules([symbols[j] for j in den_idx])
        items.append({'x': bar['x'], 'w': bar['w'], 'y': top, 'h': bottom - top, 'frac': True,
                      'tex': r"\frac{" + num_str + r"}{" + den_str + r"}"})

    for j, s in enumerate(symbols):
        if j not in consumed:
            items.append({'x': s['x'], 'w': s['w'], 'y': s['y'], 'h': s['h'], 'frac': False,
                          'tex': s.get('latex', f"sym_{j}")})

    items.sort(key=lambda it: it['x'])

    # exponents / subscripts, judged by POSITION relative to the symbol right before them:
    #   superscript = sits entirely in the upper half of the base
    #   subscript   = starts in the lower half of the base AND reaches down to about its baseline
    # (size doesn't matter, a_y has a subscript bigger than the a) and it must be close to the base horizontally,
    # otherwise it is just the next thing on the page
    tokens = []
    i = 0
    while i < len(items):
        base = items[i]
        base_cy = base['y'] + base['h'] / 2
        base_bottom = base['y'] + base['h']
        last_right = base['x'] + base['w']
        sup, sub = [], []
        j = i + 1

        #scripts are SMALL. next to a tall base (integral, sum, parentheses) normal sized text is never a script,
        #otherwise everything after a tall symbol gets swallowed as its exponent/subscript
        tall_base = base['h'] > 1.8 * med_h

        def is_sup(it):
            return it['y'] + it['h'] <= base_cy + 0.1 * base['h'] and it['h'] <= 0.85 * med_h

        def is_sub(it):
            max_h = 0.85 * med_h if tall_base else 2.5 * base['h']   #(a_y: the y is bigger than the a)
            return (it['y'] >= base_cy - 0.05 * base['h']
                    and it['y'] + it['h'] >= base_bottom - 0.15 * base['h']
                    and it['h'] <= max_h)

        if (not base['frac']) and base['h'] >= med_h * 0.5 and base['tex'] not in SCRIPT_BLOCKLIST:
            while j < len(items) and len(sup) + len(sub) < MAX_SCRIPT:
                nxt = items[j]
                if nxt['x'] - last_right > 0.5 * med_h:
                    break

                if nxt['tex'] in SCRIPT_BLOCKLIST:
                    #a comma inside a subscript (a_{1,2}) only counts if another subscript symbol follows it
                    if sub and is_sub(nxt) and j + 1 < len(items) and is_sub(items[j + 1]):
                        sub.append(nxt['tex'])
                        last_right = max(last_right, nxt['x'] + nxt['w'])
                        j += 1
                        continue
                    break

                if is_sup(nxt):
                    sup.append(nxt['tex'])
                elif is_sub(nxt):
                    sub.append(nxt['tex'])
                else:
                    break
                last_right = max(last_right, nxt['x'] + nxt['w'])
                j += 1

        tex = base['tex']
        if sub:
            tex += "_{" + " ".join(sub) + "}"
        if sup:
            tex += "^{" + " ".join(sup) + "}"
        tokens.append(tex)
        i = j

    return " ".join(tokens)


#---------------- preprocessing + segmentation ----------------

def preprocess_and_segment(file_path):
    img = load_input_as_image(file_path)
    if img is None:
        raise FileNotFoundError(f"bad path: {file_path}")

    save_fft_spectrum(img)

    #flatten shadows / uneven lighting first so otsu sees a clean ink vs paper histogram
    bg = cv2.GaussianBlur(img, (0, 0), 25)
    norm = cv2.divide(img, bg, scale=255)

    _, thresh = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    cv2.imwrite('binarized.png', cleaned)
    cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    H, W = cleaned.shape

    #drop pure noise and giant page-border contours. NOTE no more "w > 10 and h > 10",
    #that was deleting minus signs, dots and fraction bars
    boxes = [cv2.boundingRect(c) for c in cnts]
    boxes = [b for b in boxes if b[2] * b[3] >= 15 and not (b[2] > 0.9 * W and b[3] > 0.9 * H)]

    if not boxes:
        return [], cleaned

    med_h = typical_height(boxes)
    widths = [b[2] for b in boxes if b[2] <= 3 * b[3] and b[3] >= 0.5 * med_h]
    med_w = float(np.median(widths)) if widths else med_h

    #split blobs where two characters are touching (NOT flat bars, those are minus / fraction bars)
    pieces = []
    for b in boxes:
        for p in split_touching(cleaned, b, med_h, med_w):
            t = tighten(cleaned, p)
            if t is not None:
                pieces.append(t)

    #specks way smaller than a normal symbol (dots and commas are bigger than this so they survive)
    min_side = max(3, 0.1 * med_h)
    pieces = [b for b in pieces if max(b[2], b[3]) >= min_side]
    if not pieces:
        return [], cleaned

    #glue multi part symbols (i, j, :, =) back together before classification
    pieces = merge_parts(pieces, med_h)
    med_h = typical_height(pieces)

    raw_symbols = [{'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)} for (x, y, w, h) in pieces]

    #group into lines (one equation per line), left to right inside each line
    lines = group_lines(raw_symbols, med_h)

    colorcopy=  cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    n = 0
    for line in lines:
        for s in line:
            cv2.rectangle(colorcopy, (s['x'], s['y']), (s['x']+s['w'], s['y']+s['h']), (0,255, 0), 1)
            cv2.putText(colorcopy, str(n), (s['x'], max(10, s['y'] - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            n += 1

    cv2.imwrite('colorcopywithbox.png', colorcopy)


    return lines, cleaned



if __name__ == "__main__":
    input_file = sys.argv[1] if len(sys.argv) > 1 else "handwrittenequations.png"
    
    try:
        lines, cleaned_img = preprocess_and_segment(input_file)
        detected_symbols = [s for line in lines for s in line]
        print(f"found {len(detected_symbols)} symbols on {len(lines)} line(s)")

        if not detected_symbols:
            raise RuntimeError("no symbols found, check binarized.png")

#load in trained CNN
        latex_lookup = load_latex_mapping()
        device= torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        model= CNN(num_classes=len(latex_lookup))

        if os.path.exists("cnn_model.pth"):
            model.load_state_dict(torch.load("cnn_model.pth", map_location=device))
            model.to(device)
            model.eval()
            print("Loaded cnn_model.pth successfully!")
        else:
            raise FileNotFoundError("cnn_model.pth not found. Run training.py first.")

#now we crop the bounding box and predict its class
        print("\nCNN infernence on symbol boxes: ")

        if DEBUG:
            os.makedirs("debug", exist_ok=True)

        crops = []
        for i, s in enumerate(detected_symbols):
            x, y, w, h = s['x'], s['y'], s['w'], s['h']

#crop the symbol box from the binarized image (white ink on black, same as training)
            symbol_crop = cleaned_img[y:y+h, x:x+w]

#same centering/scaling function training used (glyph in a centered 20x20 box inside 28x28)
            pil_crop = to_mnist_style(Image.fromarray(symbol_crop))
            if DEBUG:
                pil_crop.save(f"debug/crop_{i}.png")

#apply transforms
            crops.append(to_tensor_norm(pil_crop))

#predicts class for every crop in one batch. on top of what the CNN says we apply
#  1) the vocabulary / boosts / penalties (build_class_prior)
#  2) the box shape (build_geometry_mask): integrals are tall, minus signs are flat, commas are tiny
        prior, missing = build_class_prior(latex_lookup)
        if missing:
            print("note: these ALLOWED symbols are not in classes.json (check spelling):", missing)
        geo = build_geometry_mask(lines, latex_lookup)

        with torch.no_grad():
            raw = torch.softmax(model(torch.stack(crops).to(device)), dim=1).cpu()
            masked = raw * prior * geo
            total = masked.sum(dim=1, keepdim=True)
            probs = torch.where(total > 1e-12, masked / total.clamp_min(1e-12), raw)
            confs, classes = probs.max(1)

        for i, s in enumerate(detected_symbols):
            x, y = s['x'], s['y']
            class_id = classes[i].item()
            conf = confs[i].item()

            symbol_latex = latex_lookup.get(class_id, "x")
            s['latex']= symbol_latex
            
            print(f"  Symbol {i} (x={x}, y={y}) ---> Class {class_id}: {symbol_latex}  (conf {conf:.2f})")

            if conf < LOW_CONF:
                top = probs[i].topk(3)
                alts = ", ".join(f"{latex_lookup.get(c.item(), '?')} {p.item():.2f}" for p, c in zip(top.values, top.indices))
                print(f"      ^ low confidence, top 3: {alts}")


#spellchecker
        line_latex = [clean_math_latex(parse_spatial_rules(line)) for line in lines]

        print("Final Cleaned LaTeX Output:")
        for l in line_latex:
            print(l)


#export to tex file
        body = " \\\\\n".join(line_latex)
        if len(line_latex) == 1:
            env_open, env_close = "\\[\n", "\n\\]\n"
        else:
            env_open, env_close = "\\begin{gather*}\n", "\n\\end{gather*}\n"

        tex_content = (
            "\\documentclass{article}\n"
            "\\usepackage{amsmath}\n"
            "\\begin{document}\n"
            f"{env_open}"
            f"{body}"
            f"{env_close}"
            "\\end{document}\n"
        )
        with open("output.tex", "w") as f:
            f.write(tex_content)
        print("\nSaved compilable LaTeX file to output.tex!!")

#optional: python segmentation.py page.png expected.tex  -> also scores the result against the real answer
        if len(sys.argv) > 2:
            import compare
            print()
            compare.report(sys.argv[2], "output.tex")

    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()