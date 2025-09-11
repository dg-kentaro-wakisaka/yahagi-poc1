from bp_utils import pdf_utils
import pymupdf
import os
import glob
from tqdm import tqdm
import hashlib

pdf_path_list = glob.glob(os.path.join('data', '**/*.pdf'), recursive=True)
for pdf_path in tqdm(pdf_path_list):
    doc = pymupdf.open(pdf_path)
    output_dir_path = os.path.join('output', "/".join(pdf_path.split('data/')[1:]))
    os.makedirs(output_dir_path, exist_ok=True)

    page_list = pdf_utils.document_to_page_list(doc)
    for page in page_list:
        image, zoom = pdf_utils.page_to_zoom_pil_image(page, max_size=4096, min_char_size=32)
        hash_id = hashlib.md5(pdf_path.split('/')[-2].encode()).hexdigest()
        image.save(os.path.join(output_dir_path, f'{os.urandom(4).hex()}_{hash_id}--{page.number}.png'))
