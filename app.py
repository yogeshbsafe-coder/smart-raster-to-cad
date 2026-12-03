import io

import cv2
import ezdxf
import fitz
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Smart Raster to CAD",
    page_icon="📐",
    layout="wide",
)

st.title("📐 Smart Raster to CAD Converter")
st.write("Upload a PDF, JPG, or PNG drawing and convert detected straight lines into an AutoCAD-compatible DXF file.")

uploaded_file = st.file_uploader(
    "Upload your drawing",
    type=["pdf", "jpg", "jpeg", "png"],
)

def load_image(file_bytes: bytes, filename: str, page_number: int = 0, dpi: int = 200):
    """Load one image or one selected PDF page as an OpenCV BGR image."""
    if filename.lower().endswith(".pdf"):
        pdf = fitz.open(stream=file_bytes, filetype="pdf")
        if page_number < 0 or page_number >= len(pdf):
            raise ValueError("Selected PDF page does not exist.")
        page = pdf.load_page(page_number)
        pix = page.get_pixmap(
            dpi=dpi,
            colorspace=fitz.csRGB,
            alpha=False,
        )
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    pil_image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    rgb = np.array(pil_image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def detect_lines(image, threshold: int, min_length: int, max_gap: int):
    """Detect straight line segments using the probabilistic Hough transform."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    edges = cv2.Canny(gray, 50, 150)

    detected = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=threshold,
        minLineLength=min_length,
        maxLineGap=max_gap,
    )

    segments = []
    preview = image.copy()

    if detected is not None:
        # OpenCV may return Hough lines in slightly different array shapes.
        # Flatten to rows of four coordinates before iterating.
        detected_segments = np.asarray(detected).reshape(-1, 4)
        for x1, y1, x2, y2 in detected_segments:
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            segments.append((x1, y1, x2, y2))
            cv2.line(preview, (x1, y1), (x2, y2), (0, 0, 255), 2)

    return segments, preview


def create_dxf(segments, mm_per_pixel: float, image_height: int):
    """Create a DXF containing one LINE entity for each detected segment."""
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    doc.layers.new(name="DETECTED_LINES", dxfattribs={"color": 1})
    modelspace = doc.modelspace()

    for x1, y1, x2, y2 in segments:
        start = (
            x1 * mm_per_pixel,
            (image_height - y1) * mm_per_pixel,
        )
        end = (
            x2 * mm_per_pixel,
            (image_height - y2) * mm_per_pixel,
        )
        modelspace.add_line(
            start,
            end,
            dxfattribs={"layer": "DETECTED_LINES"},
        )

    output = io.StringIO()
    doc.write(output)
    return output.getvalue().encode("utf-8")


if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    is_pdf = uploaded_file.name.lower().endswith(".pdf")
    page_number = 0
    dpi = 200

    if is_pdf:
        try:
            pdf_info = fitz.open(stream=file_bytes, filetype="pdf")
            page_count = len(pdf_info)
            st.info(f"PDF pages: {page_count}")
            page_number = st.number_input(
                "Select PDF page",
                min_value=1,
                max_value=page_count,
                value=1,
                step=1,
            ) - 1
        except Exception as exc:
            st.error(f"Could not read this PDF: {exc}")
            st.stop()

    st.subheader("Detection settings")
    col1, col2, col3 = st.columns(3)

    with col1:
        threshold = st.slider("Line sensitivity", 10, 200, 50)
    with col2:
        min_length = st.slider("Minimum line length (pixels)", 5, 500, 30)
    with col3:
        max_gap = st.slider("Maximum line gap (pixels)", 0, 100, 10)

    dpi = st.select_slider(
        "PDF rendering quality (DPI)",
        options=[100, 150, 200, 300, 400],
        value=200,
        disabled=not is_pdf,
    )

    mm_per_pixel = st.number_input(
        "CAD scale (millimetres per pixel)",
        min_value=0.0001,
        max_value=1000.0,
        value=1.0,
        step=0.1,
        format="%.4f",
        help="This is a manual scale setting. Calibrate it using a known drawing dimension for real-world measurements.",
    )

    if st.button("🔍 Detect lines and generate CAD", type="primary"):
        try:
            with st.spinner("Processing drawing..."):
                image = load_image(
                    file_bytes,
                    uploaded_file.name,
                    page_number,
                    dpi,
                )
                segments, preview = detect_lines(
                    image,
                    threshold,
                    min_length,
                    max_gap,
                )
                st.session_state["cad_segments"] = segments
                st.session_state["cad_preview"] = preview
                st.session_state["cad_original"] = image
                st.session_state["cad_height"] = image.shape[0]
                st.session_state["cad_scale"] = mm_per_pixel
                st.session_state["cad_filename"] = uploaded_file.name
        except Exception as exc:
            st.error(f"Processing failed: {exc}")

    if "cad_segments" in st.session_state:
        segments = st.session_state["cad_segments"]
        preview = st.session_state["cad_preview"]
        original = st.session_state["cad_original"]

        st.success(f"Detected {len(segments)} straight-line segments.")

        left, right = st.columns(2)
        with left:
            st.image(
                cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
                caption="Original drawing",
                use_container_width=True,
            )
        with right:
            st.image(
                cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
                caption="Detected lines (red overlay)",
                use_container_width=True,
            )

        if segments:
            dxf_bytes = create_dxf(
                segments,
                st.session_state["cad_scale"],
                st.session_state["cad_height"],
            )
            st.download_button(
                "⬇️ Download CAD file (DXF)",
                data=dxf_bytes,
                file_name="converted_drawing.dxf",
                mime="application/dxf",
            )
            st.caption(
                "Note: This first version detects straight line segments only. "
                "It does not yet reliably recognize text, dimensions, circles, "
                "arcs, or complete polylines. Check the DXF in AutoCAD and set "
                "the scale using a known measurement."
            )
        else:
            st.warning(
                "No lines detected. Try lowering the minimum line length or "
                "line sensitivity, or increase the maximum line gap."
            )
