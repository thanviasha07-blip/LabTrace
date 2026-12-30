import cv2
import numpy as np
import torch

from src.digit_model import DigitCNN


class DigitRecognizer:

    def __init__(self, model_path="models/digit_cnn.pth"):

        self.model = DigitCNN()

        self.model.load_state_dict(
            torch.load(
                model_path,
                map_location="cpu",
                weights_only=True
            )
        )

        self.model.eval()

    def prepare(self, gray):

        if gray.ndim == 3:
            gray = cv2.cvtColor(
                gray, cv2.COLOR_BGR2GRAY
            )

        _, binary = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY_INV
            + cv2.THRESH_OTSU
        )

        points = cv2.findNonZero(binary)

        if points is None:
            return None

        x, y, w, h = cv2.boundingRect(points)

        digit = binary[y:y+h, x:x+w]

        scale = 20 / max(w, h)

        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))

        digit = cv2.resize(
            digit,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )

        canvas = np.zeros(
            (28, 28), dtype=np.uint8
        )

        x = (28 - new_w) // 2
        y = (28 - new_h) // 2

        canvas[
            y:y+new_h, x:x+new_w
        ] = digit

        return canvas

    def predict(self, gray):

        prepared = self.prepare(gray)

        if prepared is None:
            return "?", 0.0

        tensor = torch.from_numpy(
            prepared.astype(np.float32) / 255.0
        ).unsqueeze(0).unsqueeze(0)

        with torch.inference_mode():

            probabilities = torch.softmax(
                self.model(tensor), dim=1
            )

            confidence, digit = (
                probabilities.max(dim=1)
            )

        return str(digit.item()), confidence.item()
