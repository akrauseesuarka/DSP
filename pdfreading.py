#pdfreading.py

import fitz  
from PIL import Image


def extract_images_from_pdf(pdf_path, output_dir="./pdf_extracted_pages"):
  """Opens a PDF and saves each page as an image."""
  os.makedirs(output_dir, exist_ok=True)
  doc = fitz.open(pdf_path)
  image_paths = []

  for page_num in range(len(doc)):
    page = doc[page_num]
#render page to a high-resolution pixmap

    pix = page.get_pixmap(dpi=300)
    img_path = os.path.join(output_dir, f"page_{page_num + 1}.png")
    pix.save(img_path)
    image_paths.append(img_path)
    print(f"Saved page {page_num + 1} to {img_path}")

  return image_paths

