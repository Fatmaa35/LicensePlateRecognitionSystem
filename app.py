import html
import os
import tempfile
import time
from pathlib import Path

import cv2
import easyocr
import streamlit as st
import torch
from ultralytics import YOLO

from plate_pipeline import (
    DetectionSettings,
    append_detection_log,
    detect_plates_in_frame,
    draw_detections,
    get_plate_class_ids,
    save_detection_crop,
    should_store_detection,
)


BASE_DIR = Path(__file__).resolve().parent
PLATE_IMAGE_DIR = BASE_DIR / "plaka_fotograflari"
LOG_FILE = BASE_DIR / "plates.txt"
DEFAULT_MODEL_PATH = BASE_DIR / "runs" / "detect" / "train2" / "weights" / "best.pt"


st.set_page_config(
    page_title="Plaka Tanıma Paneli",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
        :root {
            --bg: #f6f7f2;
            --surface: #ffffff;
            --surface-soft: #eef4f1;
            --text: #1f2933;
            --muted: #667085;
            --line: #d8ded8;
            --accent: #0f766e;
            --accent-soft: #d7f0ea;
            --warn: #b7791f;
        }

        .stApp {
            background: var(--bg);
            color: var(--text);
        }

        .block-container {
            max-width: 1440px;
            padding-top: 1.2rem;
            padding-bottom: 2rem;
        }

        h1, h2, h3, p, label, span, div {
            letter-spacing: 0;
        }

        .app-header {
            align-items: flex-end;
            border-bottom: 1px solid var(--line);
            display: flex;
            gap: 1.25rem;
            justify-content: space-between;
            margin-bottom: 1rem;
            padding-bottom: 0.85rem;
        }

        .app-title {
            color: var(--text);
            font-size: 2.15rem;
            font-weight: 760;
            line-height: 1.12;
            margin: 0;
        }

        .app-kicker {
            color: var(--accent);
            font-size: 0.78rem;
            font-weight: 720;
            margin: 0 0 0.35rem 0;
            text-transform: uppercase;
        }

        .app-chip {
            background: var(--surface-soft);
            border: 1px solid var(--line);
            border-radius: 8px;
            color: var(--muted);
            font-size: 0.88rem;
            padding: 0.55rem 0.75rem;
            white-space: nowrap;
        }

        .panel-title {
            color: var(--text);
            font-size: 1.05rem;
            font-weight: 720;
            margin: 0.25rem 0 0.65rem 0;
        }

        .plate-card {
            background: var(--surface);
            border: 1px solid var(--line);
            border-left: 5px solid var(--accent);
            border-radius: 8px;
            margin-bottom: 0.75rem;
            padding: 0.75rem;
        }

        .plate-id {
            color: var(--text);
            display: inline-block;
            font-family: Consolas, "Courier New", monospace;
            font-size: 1.35rem;
            font-weight: 780;
            letter-spacing: 0;
            line-height: 1.15;
        }

        .plate-meta {
            color: var(--muted);
            font-size: 0.82rem;
            line-height: 1.45;
            margin-top: 0.4rem;
        }

        .empty-state {
            background: var(--surface);
            border: 1px dashed var(--line);
            border-radius: 8px;
            color: var(--muted);
            padding: 1rem;
        }

        .small-note {
            color: var(--muted);
            font-size: 0.84rem;
            margin-top: 0.25rem;
        }

        div[data-testid="stMetric"] {
            background: var(--surface) !important;
            border: 1px solid var(--line) !important;
            border-radius: 8px !important;
            padding: 0.8rem 0.9rem;
        }

        /* Metric values (make them dark) */
        div[data-testid="stMetric"] [data-testid="stMetricValue"],
        div[data-testid="stMetric"] [data-testid="stMetricValue"] > div,
        div[data-testid="stMetric"] [data-testid="stMetricValue"] span {
            color: var(--text) !important;
        }

        /* Metric labels */
        div[data-testid="stMetric"] [data-testid="stMetricLabel"],
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] > div,
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] span,
        div[data-testid="stMetric"] label {
            color: var(--muted) !important;
        }

        .stButton > button {
            border-radius: 8px;
            font-weight: 680;
            min-height: 2.7rem;
        }

        .stFileUploader section {
            background-color: var(--surface) !important;
            border: 2px dashed var(--accent) !important;
            border-radius: 12px !important;
            padding: 1.5rem !important;
            transition: border-color 0.3s ease, background-color 0.3s ease, box-shadow 0.3s ease !important;
        }

        .stFileUploader section:hover {
            border-color: var(--accent) !important;
            background-color: var(--accent-soft) !important;
            box-shadow: 0 4px 12px rgba(15, 118, 110, 0.08) !important;
        }

        /* Set text colors inside the uploader to match the theme */
        .stFileUploader section [data-testid="stMarkdownContainer"] p,
        .stFileUploader section span,
        .stFileUploader section div {
            color: var(--text) !important;
            font-weight: 500 !important;
        }

        /* Browse files button styling */
        .stFileUploader section button {
            background-color: var(--accent) !important;
            color: white !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.5rem 1rem !important;
            transition: background-color 0.2s ease, transform 0.1s ease !important;
        }

        .stFileUploader section button:hover {
            background-color: #0d5e58 !important;
            transform: scale(1.02) !important;
        }

        /* Uploaded file container background and text */
        .stFileUploader [data-testid="stFileUploaderFileData"],
        .stFileUploader [data-testid="stFileUploaderFile"] {
            background-color: var(--surface-soft) !important;
            border: 1px solid var(--line) !important;
            border-radius: 8px !important;
            padding: 0.5rem 1rem !important;
            margin-top: 0.5rem !important;
        }

        .stFileUploader [data-testid="stFileUploaderFileData"] *,
        .stFileUploader [data-testid="stFileUploaderFile"] * {
            color: var(--text) !important;
            fill: var(--text) !important;
        }

        @media (max-width: 760px) {
            .app-header {
                align-items: flex-start;
                flex-direction: column;
            }

            .app-title {
                font-size: 1.75rem;
            }

            .app-chip {
                white-space: normal;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    defaults = {
        "seen_plates": {},
        "detections": [],
        "last_run_summary": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def resolve_model_path(raw_path: str) -> Path:
    path = Path(raw_path.strip()).expanduser()
    if not path.is_absolute():
        path = BASE_DIR / path
    return path


@st.cache_resource(show_spinner=False)
def load_yolo_model(model_path: str, use_gpu: bool):
    path = Path(model_path)
    if not path.exists():
        return None

    model = YOLO(str(path))
    device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
    try:
        model.to(device)
    except Exception:
        pass
    return model


@st.cache_resource(show_spinner=False)
def load_ocr_reader(use_gpu: bool):
    return easyocr.Reader(["en"], gpu=use_gpu)


def render_header(cuda_enabled: bool, model_path: Path) -> None:
    model_label = html.escape(model_path.name if model_path.exists() else "Model yok")
    device_label = "CUDA" if cuda_enabled else "CPU"
    st.markdown(
        f"""
        <div class="app-header">
            <div>
                <p class="app-kicker">Araç Plaka Tanıma</p>
                <h1 class="app-title">Plaka Tanıma Paneli</h1>
            </div>
            <div class="app-chip">{model_label} · {device_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics(model_path: Path, cuda_enabled: bool) -> None:
    detections = st.session_state.detections
    last_plate = detections[0]["plate"] if detections else "-"

    metric_cols = st.columns(4)
    metric_cols[0].metric("Toplam kayıt", len(detections))
    metric_cols[1].metric("Son plaka", last_plate)
    metric_cols[2].metric("Cihaz", "CUDA" if cuda_enabled else "CPU")
    metric_cols[3].metric("Model", model_path.name if model_path.exists() else "Eksik")


def render_detection_feed(placeholder) -> None:
    with placeholder.container():
        if not st.session_state.detections:
            st.markdown(
                '<div class="empty-state">Henüz kayıtlı plaka yok.</div>',
                unsafe_allow_html=True,
            )
            return

        for detection in st.session_state.detections[:10]:
            image_col, info_col = st.columns([0.42, 0.58])
            image_path = Path(detection["image_path"])
            if image_path.exists():
                image_col.image(str(image_path), use_container_width=True)
            else:
                image_col.caption("Görsel bulunamadı")

            plate = html.escape(detection["plate"])
            timestamp = html.escape(detection["timestamp"])
            source = html.escape(detection["source"])
            info_col.markdown(
                f"""
                <div class="plate-card">
                    <span class="plate-id">{plate}</span>
                    <div class="plate-meta">
                        Zaman: {timestamp}<br>
                        OCR: %{detection["ocr_conf"] * 100:.1f} ·
                        YOLO: %{detection["yolo_conf"] * 100:.1f}<br>
                        OCR kaynak: {source}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_history_table() -> None:
    rows = [
        {
            "Plaka": detection["plate"],
            "Zaman": detection["timestamp"],
            "OCR": f'%{detection["ocr_conf"] * 100:.1f}',
            "YOLO": f'%{detection["yolo_conf"] * 100:.1f}',
            "Kaynak": detection["source"],
        }
        for detection in st.session_state.detections
    ]

    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("Kayıt tablosu boş.")


def register_detection(detection) -> bool:
    now = detection.detected_at
    if not should_store_detection(
        st.session_state.seen_plates,
        detection.plate,
        now,
        st.session_state.settings.cooldown_seconds,
    ):
        return False

    image_path = save_detection_crop(PLATE_IMAGE_DIR, detection)
    append_detection_log(LOG_FILE, detection)
    st.session_state.seen_plates[detection.plate] = now

    st.session_state.detections.insert(
        0,
        {
            "plate": detection.plate,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "ocr_conf": detection.ocr_conf,
            "yolo_conf": detection.yolo_conf,
            "source": detection.source,
            "image_path": str(image_path),
        },
    )
    st.session_state.detections = st.session_state.detections[:100]
    return True


def process_video(uploaded_file, model, reader, class_ids, feed_placeholder) -> None:
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    temp_path = None
    video_slot = st.empty()
    progress_slot = st.empty()
    status_slot = st.empty()

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            temp_path = temp_file.name

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            status_slot.error("Video açılamadı.")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_index = 0
        new_records = 0
        started_at = time.time()

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame_index += 1
            detections = []
            should_analyze = frame_index == 1 or (
                frame_index % st.session_state.settings.frame_stride == 0
            )

            if should_analyze:
                detections = detect_plates_in_frame(
                    model,
                    reader,
                    frame,
                    st.session_state.settings,
                    class_ids,
                )

                for detection in detections:
                    if register_detection(detection):
                        new_records += 1
                        render_detection_feed(feed_placeholder)

            preview = draw_detections(frame, detections) if detections else frame
            should_refresh_preview = should_analyze or frame_index == 1
            if should_refresh_preview:
                video_slot.image(
                    cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    use_container_width=True,
                )

            if total_frames > 0:
                progress = min(frame_index / total_frames, 1.0)
                progress_slot.progress(
                    progress,
                    text=f"{frame_index}/{total_frames} kare işlendi",
                )
            else:
                status_slot.info(f"{frame_index} kare işlendi")

        elapsed = time.time() - started_at
        progress_slot.progress(1.0, text="Analiz tamamlandı")
        status_slot.success(
            f"Analiz tamamlandı. {new_records} yeni kayıt, {elapsed:.1f} saniye."
        )
        st.session_state.last_run_summary = (
            f"Son analiz: {new_records} yeni kayıt, {elapsed:.1f} saniye."
        )

    except Exception as exc:
        status_slot.error(f"Video işlenirken hata oluştu: {exc}")

    finally:
        try:
            if "cap" in locals():
                cap.release()
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)


def render_sidebar() -> DetectionSettings:
    st.sidebar.title("Ayarlar")

    cuda_available = torch.cuda.is_available()
    use_gpu = st.sidebar.checkbox(
        "CUDA kullan",
        value=cuda_available,
        disabled=not cuda_available,
    )
    if not cuda_available:
        st.sidebar.caption("CUDA bulunamadı; işlem CPU ile çalışır.")

    model_mode = st.sidebar.radio(
        "Model",
        options=["Eğitilmiş model", "Özel yol"],
        horizontal=True,
    )

    if model_mode == "Eğitilmiş model":
        model_path = DEFAULT_MODEL_PATH
    else:
        raw_model_path = st.sidebar.text_input(
            "Model dosyası",
            value=str(DEFAULT_MODEL_PATH),
        )
        model_path = resolve_model_path(raw_model_path)

    st.session_state.model_path = model_path
    st.session_state.use_gpu = use_gpu

    st.sidebar.divider()
    st.sidebar.subheader("Algılama")

    yolo_conf = st.sidebar.slider(
        "YOLO güven eşiği",
        min_value=0.05,
        max_value=0.80,
        value=0.18,
        step=0.01,
    )
    yolo_iou = st.sidebar.slider(
        "YOLO IoU eşiği",
        min_value=0.20,
        max_value=0.80,
        value=0.45,
        step=0.05,
    )
    imgsz = st.sidebar.select_slider(
        "Analiz çözünürlüğü",
        options=[640, 800, 960, 1120, 1280],
        value=960,
    )
    frame_stride = st.sidebar.slider(
        "Kare aralığı",
        min_value=1,
        max_value=8,
        value=2,
        step=1,
    )
    crop_padding = st.sidebar.slider(
        "Plaka kırpma payı",
        min_value=0.00,
        max_value=0.30,
        value=0.12,
        step=0.02,
    )

    st.sidebar.subheader("OCR")
    ocr_conf = st.sidebar.slider(
        "OCR güven eşiği",
        min_value=0.10,
        max_value=0.90,
        value=0.30,
        step=0.05,
    )
    max_ocr_variants = st.sidebar.slider(
        "OCR deneme sayısı",
        min_value=1,
        max_value=5,
        value=4,
        step=1,
    )
    cooldown_seconds = st.sidebar.slider(
        "Tekrar kayıt aralığı",
        min_value=5,
        max_value=180,
        value=30,
        step=5,
    )

    if st.sidebar.button("Ekran geçmişini temizle", use_container_width=True):
        st.session_state.seen_plates = {}
        st.session_state.detections = []
        st.session_state.last_run_summary = ""
        st.rerun()

    return DetectionSettings(
        yolo_conf=yolo_conf,
        yolo_iou=yolo_iou,
        ocr_conf=ocr_conf,
        imgsz=imgsz,
        frame_stride=frame_stride,
        cooldown_seconds=cooldown_seconds,
        crop_padding=crop_padding,
        max_ocr_variants=max_ocr_variants,
    )


init_session_state()
st.session_state.settings = render_sidebar()

model_path = st.session_state.model_path
use_gpu = st.session_state.use_gpu

render_header(use_gpu and torch.cuda.is_available(), model_path)
render_metrics(model_path, use_gpu and torch.cuda.is_available())

left_col, right_col = st.columns([1.55, 1.0], gap="large")

with left_col:
    st.markdown('<div class="panel-title">Video</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Video dosyası",
        type=["mp4", "avi", "mov", "mkv"],
        accept_multiple_files=False,
        label_visibility="collapsed",
    )

    start_col, note_col = st.columns([0.35, 0.65])
    start_clicked = start_col.button(
        "Analizi başlat",
        type="primary",
        use_container_width=True,
        disabled=uploaded is None,
    )
    if st.session_state.last_run_summary:
        note_col.markdown(
            f'<div class="small-note">{html.escape(st.session_state.last_run_summary)}</div>',
            unsafe_allow_html=True,
        )

    video_area = st.container()

with right_col:
    st.markdown('<div class="panel-title">Son tespitler</div>', unsafe_allow_html=True)
    feed_placeholder = st.empty()
    render_detection_feed(feed_placeholder)

    with st.expander("Kayıt tablosu", expanded=False):
        render_history_table()


if not model_path.exists():
    st.error(f"Model dosyası bulunamadı: {model_path}")
elif start_clicked:
    model = load_yolo_model(str(model_path), use_gpu)
    if model is None:
        st.error("Model yüklenemedi.")
    else:
        with st.spinner("OCR modeli hazırlanıyor..."):
            reader = load_ocr_reader(use_gpu and torch.cuda.is_available())

        class_ids = get_plate_class_ids(model)
        if class_ids is None:
            st.warning(
                "Model sınıf adlarında plaka sınıfı bulunamadı; tüm tespit kutuları OCR'a gönderilecek."
            )

        with video_area:
            process_video(uploaded, model, reader, class_ids, feed_placeholder)
