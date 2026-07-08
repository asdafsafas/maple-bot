import cv2
import numpy as np


def load_image(image_path):
    """Load and return an image from the given path."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Image not found at path: {image_path}")
    return image


def preprocess_image(image):
    """Preprocess the image for recognition."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(blurred, 50, 150)


def recognize_image(template_path, search_path):
    """Recognize a template image within a search image."""
    template = load_image(template_path)
    search_image = load_image(search_path)

    template = preprocess_image(template)
    search_image = preprocess_image(search_image)

    result = cv2.matchTemplate(search_image, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    if max_val > 0.8:  # Threshold for recognition
        return True, max_loc
    else:
        return False, None


if __name__ == "__main__":
    template_path = 'docs/rune_screenshots/dragon.png'
    search_path = 'docs/rune_screenshots/ellinia.png'
    recognized, location = recognize_image(template_path, search_path)
    if recognized:
        print(f"Template recognized at location: {location}")
    else:
        print("Template not recognized")
