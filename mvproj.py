import cv2
import numpy as np

def preprocess_image(image_path: str, target_height: int = 32) -> np.ndarray:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Noise reduction
    img = cv2.GaussianBlur(img, (3, 3), 0)
    # Binarization with Otsu's thresholding
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Deskew
    coords = np.column_stack(np.where(img > 0))
    if len(coords) == 0:
        return img
    # Get rotation angle
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    # Calculate rotation matrix around image center
    (h, w) = img.shape
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    # Straighten image: KNN interpolation for sharpness
    # Border replicate:
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

    # Resize and preserve aspect ratio
    h, w = img.shape
    aspect = w / h
    new_width = max(int(target_height * aspect), 1)
    img = cv2.resize(img, (new_width, target_height), interpolation=cv2.INTER_AREA)
    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0

    # Return img shape (H, W)
    return img