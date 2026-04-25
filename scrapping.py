import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import cv2
import numpy as np
import os



def preprocess_image(image_path):
    # Read image
    img = cv2.imread(image_path)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply threshold (improves OCR accuracy)
    _, thresh = cv2.threshold(gray, 50, 100, cv2.THRESH_BINARY)

    return thresh


def extract_images_from_pdf(pdf_path, output_folder="images"):
    os.makedirs(output_folder, exist_ok=True)
    doc = fitz.open(pdf_path)

    image_paths = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        images = page.get_images(full=True)

        for img_index, img in enumerate(images):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]

            image_path = f"{output_folder}/page{page_num+1}_img{img_index+1}.png"

            with open(image_path, "wb") as f:
                f.write(image_bytes)

            image_paths.append(image_path)

    return image_paths


def perform_ocr(image_paths):
    extracted_text = ""

    for img_path in image_paths:
        processed_img = preprocess_image(img_path)

        # Save temp processed image
        temp_path = "temp.png"
        cv2.imwrite(temp_path, processed_img)

        # OCR
        text = pytesseract.image_to_string(Image.open(temp_path))
        extracted_text += text + "\n"

    return extracted_text


if __name__ == "__main__":
    pdf_path = "sample.pdf"

    images = extract_images_from_pdf(pdf_path)
    text = perform_ocr(images)

    print("Extracted Text:\n")
    print(text)