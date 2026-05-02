from __future__ import annotations

import re


class PlateOCR:
    def __init__(self):
        import easyocr
        self.reader = easyocr.Reader(["en"], gpu=False)

    @staticmethod
    def clean(text: str) -> str:
        return re.sub(r"[^A-Za-z0-9]", "", text or "").upper()

    def read(self, image, min_conf: float = 0.25):
        try:
            results = self.reader.readtext(image)
        except Exception:
            return None
        best_text = None
        best_conf = 0.0
        for _, text, conf in results:
            cleaned = self.clean(text)
            if conf >= min_conf and len(cleaned) >= 6 and conf > best_conf:
                best_text = cleaned
                best_conf = float(conf)
        return best_text, best_conf if best_text else None
