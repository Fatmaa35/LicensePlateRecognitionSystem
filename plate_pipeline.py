from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import cv2
except ImportError:  # pragma: no cover - exercised only on minimal test runtimes.
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised only on minimal test runtimes.
    np = None


OCR_ALLOWLIST = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TEXT_TRANSLATION = str.maketrans(
    {
        "İ": "I",
        "I": "I",
        "ı": "I",
        "Ö": "O",
        "Ü": "U",
        "Ş": "S",
        "Ç": "C",
        "Ğ": "G",
    }
)

CHAR_TO_DIGIT = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "T": "7",
    "B": "8",
    "S": "5",
    "G": "6",
    "Z": "2",
}

DIGIT_TO_CHAR = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "7": "T",
    "8": "B",
}

PLATE_PATTERN = re.compile(
    r"^(0[1-9]|[1-7][0-9]|8[0-1])[A-Z]{1,3}\d{2,4}$"
)


@dataclass(frozen=True)
class DetectionSettings:
    yolo_conf: float = 0.18
    yolo_iou: float = 0.45
    ocr_conf: float = 0.30
    imgsz: int = 960
    frame_stride: int = 2
    cooldown_seconds: int = 30
    crop_padding: float = 0.12
    min_plate_width: int = 35
    min_plate_height: int = 12
    max_detections: int = 12
    max_ocr_variants: int = 4


@dataclass(frozen=True)
class PlateCandidate:
    text: str
    ocr_conf: float
    source: str


@dataclass
class PlateDetection:
    plate: str
    bbox: Tuple[int, int, int, int]
    crop: np.ndarray
    ocr_conf: float
    yolo_conf: float
    source: str
    detected_at: float


def _require_vision_dependencies() -> None:
    if cv2 is None or np is None:
        raise RuntimeError(
            "OpenCV ve NumPy yüklü olmalı. Kurulum için: pip install -r requirements.txt"
        )


def sanitize_plate_text(text: str) -> str:
    normalized = text.upper().translate(TEXT_TRANSLATION)
    return re.sub(r"[^A-Z0-9]", "", normalized)


def is_valid_turkish_plate(plate: str) -> bool:
    plate = sanitize_plate_text(plate)
    if len(plate) < 7 or len(plate) > 9:
        return False
    return bool(PLATE_PATTERN.match(plate))


def _as_digit(char: str) -> str:
    return char if char.isdigit() else CHAR_TO_DIGIT.get(char, char)


def _as_letter(char: str) -> str:
    return char if char.isalpha() else DIGIT_TO_CHAR.get(char, char)


def _chunks_for_plate_search(text: str) -> Iterable[str]:
    cleaned = sanitize_plate_text(text)
    if 7 <= len(cleaned) <= 9:
        yield cleaned

    for size in (9, 8, 7):
        if len(cleaned) <= size:
            continue
        for start in range(0, len(cleaned) - size + 1):
            yield cleaned[start : start + size]


def _candidate_from_roles(province_text: str, letters_text: str, serial_text: str) -> Optional[str]:
    province = "".join(_as_digit(char) for char in province_text)
    letters = "".join(_as_letter(char) for char in letters_text)
    serial = "".join(_as_digit(char) for char in serial_text)
    candidate = f"{province}{letters}{serial}"
    return candidate if is_valid_turkish_plate(candidate) else None


def _correct_grouped_plate(raw_text: str) -> Optional[str]:
    tokens = [
        sanitize_plate_text(match.group(0))
        for match in re.finditer(r"[A-Za-z0-9İıÖÜŞÇĞ]+", raw_text)
    ]
    tokens = [token for token in tokens if token]

    for start in range(0, max(0, len(tokens) - 2)):
        province_text, letters_text, serial_text = tokens[start : start + 3]
        if len(province_text) != 2:
            continue
        if not 1 <= len(letters_text) <= 3:
            continue
        if not 2 <= len(serial_text) <= 4:
            continue

        candidate = _candidate_from_roles(province_text, letters_text, serial_text)
        if candidate is not None:
            return candidate

    return None


def _slot_score(raw_char: str, expected: str) -> float:
    if expected == "digit":
        if raw_char.isdigit():
            return 2.0
        return 0.0 if raw_char in CHAR_TO_DIGIT else -4.0

    if raw_char.isalpha():
        return 2.0
    return 0.0 if raw_char in DIGIT_TO_CHAR else -4.0


def _score_split(chunk: str, letter_count: int, candidate: str) -> float:
    province_raw = chunk[:2]
    letters_raw = chunk[2 : 2 + letter_count]
    serial_raw = chunk[2 + letter_count :]

    score = 0.0
    score += sum(_slot_score(char, "digit") for char in province_raw)
    score += sum(_slot_score(char, "letter") for char in letters_raw)
    score += sum(_slot_score(char, "digit") for char in serial_raw)

    if len(serial_raw) > 2 and _as_digit(serial_raw[0]) == "0":
        score -= 2.5

    score += letter_count * 0.15
    if sanitize_plate_text(chunk) == candidate:
        score += 0.25
    return score


def correct_plate_candidate(raw_text: str) -> Optional[str]:
    """Return a normalized Turkish plate when OCR text can be repaired."""
    grouped_candidate = _correct_grouped_plate(raw_text)
    if grouped_candidate is not None:
        return grouped_candidate

    seen = set()
    best_candidate = None
    best_score = float("-inf")

    for chunk in _chunks_for_plate_search(raw_text):
        if chunk in seen:
            continue
        seen.add(chunk)

        for letter_count in (1, 2, 3):
            digit_count = len(chunk) - 2 - letter_count
            if digit_count < 2 or digit_count > 4:
                continue

            province = "".join(_as_digit(char) for char in chunk[:2])
            letters = "".join(
                _as_letter(char) for char in chunk[2 : 2 + letter_count]
            )
            serial = "".join(_as_digit(char) for char in chunk[2 + letter_count :])
            candidate = f"{province}{letters}{serial}"

            if is_valid_turkish_plate(candidate):
                score = _score_split(chunk, letter_count, candidate)
                if score > best_score:
                    best_candidate = candidate
                    best_score = score

    return best_candidate


def expand_box(
    xyxy: Sequence[float],
    frame_shape: Tuple[int, int, int],
    padding_ratio: float,
) -> Tuple[int, int, int, int]:
    frame_h, frame_w = frame_shape[:2]
    x1, y1, x2, y2 = xyxy
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)

    pad_x = width * padding_ratio
    pad_y = height * padding_ratio * 1.5

    return (
        max(0, int(round(x1 - pad_x))),
        max(0, int(round(y1 - pad_y))),
        min(frame_w, int(round(x2 + pad_x))),
        min(frame_h, int(round(y2 + pad_y))),
    )


def preprocess_plate_variants(crop: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    _require_vision_dependencies()
    if crop is None or crop.size == 0:
        return []

    height, width = crop.shape[:2]
    if height == 0 or width == 0:
        return []

    target_width = 260
    target_height = 72
    scale = max(target_width / width, target_height / height, 1.0)
    scale = min(scale, 4.0)

    if scale > 1.0:
        new_size = (int(round(width * scale)), int(round(height * scale)))
        crop = cv2.resize(crop, new_size, interpolation=cv2.INTER_CUBIC)

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(gray)
    denoised = cv2.bilateralFilter(clahe, 7, 50, 50)

    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(denoised, -1, sharpen_kernel)

    adaptive = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5,
    )

    _, otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return [
        ("renkli", rgb),
        ("kontrast", denoised),
        ("keskin", sharpened),
        ("adaptif", adaptive),
        ("otsu", otsu),
    ]


def _safe_readtext(reader, image: np.ndarray):
    try:
        return reader.readtext(
            image,
            allowlist=OCR_ALLOWLIST,
            detail=1,
            paragraph=False,
        )
    except TypeError:
        return reader.readtext(image, detail=1, paragraph=False)


def _bbox_sort_key(item) -> Tuple[float, float]:
    bbox = item[0]
    xs = [point[0] for point in bbox]
    ys = [point[1] for point in bbox]
    return (min(xs), min(ys))


def _ocr_raw_candidates(ocr_items, min_conf: float) -> List[Tuple[str, float]]:
    confidence_floor = max(0.10, min_conf - 0.20)
    usable = [
        item
        for item in ocr_items
        if len(item) >= 3 and float(item[2]) >= confidence_floor
    ]
    usable.sort(key=_bbox_sort_key)

    raw_candidates: List[Tuple[str, float]] = []

    for _, text, conf in usable:
        raw_candidates.append((str(text), float(conf)))

    for start in range(len(usable)):
        for end in range(start + 2, min(len(usable), start + 4) + 1):
            group = usable[start:end]
            text = "".join(str(item[1]) for item in group)
            conf = sum(float(item[2]) for item in group) / len(group)
            raw_candidates.append((text, conf))

    if usable:
        text = "".join(str(item[1]) for item in usable)
        conf = sum(float(item[2]) for item in usable) / len(usable)
        raw_candidates.append((text, conf))

    return raw_candidates


def read_plate_candidate(
    reader,
    crop: np.ndarray,
    min_conf: float,
    max_variants: int,
) -> Optional[PlateCandidate]:
    best_by_text: Dict[str, PlateCandidate] = {}
    variants = preprocess_plate_variants(crop)[:max(1, max_variants)]

    for variant_name, image in variants:
        try:
            ocr_items = _safe_readtext(reader, image)
        except Exception:
            continue

        for raw_text, raw_conf in _ocr_raw_candidates(ocr_items, min_conf):
            candidate_text = correct_plate_candidate(raw_text)
            if candidate_text is None:
                continue

            exact_bonus = 0.05 if sanitize_plate_text(raw_text) == candidate_text else 0.0
            score = min(1.0, raw_conf + exact_bonus)
            previous = best_by_text.get(candidate_text)
            if previous is None or score > previous.ocr_conf:
                best_by_text[candidate_text] = PlateCandidate(
                    text=candidate_text,
                    ocr_conf=score,
                    source=variant_name,
                )

    if not best_by_text:
        return None

    return max(best_by_text.values(), key=lambda item: item.ocr_conf)


def get_plate_class_ids(model) -> Optional[List[int]]:
    names = getattr(model, "names", None)
    if names is None:
        return None

    if isinstance(names, dict):
        items = list(names.items())
    else:
        items = list(enumerate(names))

    if len(items) == 1:
        return [int(items[0][0])]

    plate_terms = ("plate", "plaka", "license", "licence", "numberplate", "plat")
    matches = []
    for class_id, class_name in items:
        normalized = str(class_name).lower().replace("_", "").replace("-", "")
        if any(term in normalized for term in plate_terms):
            matches.append(int(class_id))

    return matches or None


def detect_plates_in_frame(
    model,
    reader,
    frame: np.ndarray,
    settings: DetectionSettings,
    plate_class_ids: Optional[List[int]],
) -> List[PlateDetection]:
    _require_vision_dependencies()
    predict_kwargs = {
        "conf": settings.yolo_conf,
        "iou": settings.yolo_iou,
        "imgsz": settings.imgsz,
        "max_det": settings.max_detections,
        "verbose": False,
    }
    if plate_class_ids:
        predict_kwargs["classes"] = plate_class_ids

    result = model.predict(frame, **predict_kwargs)[0]
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    detections: List[PlateDetection] = []

    for box in boxes:
        xyxy = box.xyxy[0].detach().cpu().tolist()
        x1, y1, x2, y2 = expand_box(xyxy, frame.shape, settings.crop_padding)
        width = x2 - x1
        height = y2 - y1
        if width < settings.min_plate_width or height < settings.min_plate_height:
            continue

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        candidate = read_plate_candidate(
            reader,
            crop,
            min_conf=settings.ocr_conf,
            max_variants=settings.max_ocr_variants,
        )
        if candidate is None:
            continue

        yolo_conf = float(box.conf[0].detach().cpu().item())
        detections.append(
            PlateDetection(
                plate=candidate.text,
                bbox=(x1, y1, x2, y2),
                crop=crop.copy(),
                ocr_conf=candidate.ocr_conf,
                yolo_conf=yolo_conf,
                source=candidate.source,
                detected_at=time.time(),
            )
        )

    return detections


def draw_detections(frame: np.ndarray, detections: Sequence[PlateDetection]) -> np.ndarray:
    _require_vision_dependencies()
    output = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox
        color = (19, 146, 139)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        label = f"{detection.plate} %{detection.ocr_conf * 100:.0f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2
        )
        label_y = max(text_h + baseline + 8, y1)
        cv2.rectangle(
            output,
            (x1, label_y - text_h - baseline - 8),
            (x1 + text_w + 12, label_y),
            color,
            -1,
        )
        cv2.putText(
            output,
            label,
            (x1 + 6, label_y - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return output


def should_store_detection(
    seen_plates: Dict[str, float],
    plate: str,
    now: float,
    cooldown_seconds: int,
) -> bool:
    last_seen = seen_plates.get(plate)
    return last_seen is None or now - last_seen >= cooldown_seconds


def save_detection_crop(output_dir: Path, detection: PlateDetection) -> Path:
    _require_vision_dependencies()
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(detection.detected_at))
    millis = int((detection.detected_at % 1) * 1000)
    file_name = f"{detection.plate}_{timestamp}_{millis:03d}.jpg"
    path = output_dir / file_name
    cv2.imwrite(str(path), detection.crop)
    return path


def append_detection_log(log_path: Path, detection: PlateDetection) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(detection.detected_at))
    line = (
        f"{timestamp} - {detection.plate} "
        f"(OCR: {detection.ocr_conf:.2f}, YOLO: {detection.yolo_conf:.2f}, "
        f"Kaynak: {detection.source})\n"
    )
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line)
