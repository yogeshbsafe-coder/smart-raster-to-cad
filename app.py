import io
import cv2
import ezdxf
import fitz
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Color Raster to CAD", page_icon="📐", layout="wide")
st.title("📐 Color-Based Raster to CAD Converter")
st.write(
    "Select the colors of the lines in your drawing. The converter will trace "
    "only those colors and create separate colored CAD layers."
)

PRESETS = {
    "Blue": {"h": (90, 135), "s": (55, 255), "v": (35, 255), "rgb": (0, 0, 255), "aci": 5},
    "Yellow": {"h": (15, 40), "s": (65, 255), "v": (80, 255), "rgb": (255, 255, 0), "aci": 2},
    "Red": {"h": (0, 10), "h2": (170, 179), "s": (65, 255), "v": (50, 255), "rgb": (255, 0, 0), "aci": 1},
    "Green": {"h": (40, 85), "s": (45, 255), "v": (35, 255), "rgb": (0, 255, 0), "aci": 3},
    "Cyan": {"h": (80, 100), "s": (45, 255), "v": (40, 255), "rgb": (0, 255, 255), "aci": 4},
    "Magenta": {"h": (135, 170), "s": (45, 255), "v": (35, 255), "rgb": (255, 0, 255), "aci": 6},
}

def load_image(file_bytes: bytes, filename: str, page_number: int = 0, dpi: int = 200):
    if filename.lower().endswith(".pdf"):
        pdf = fitz.open(stream=file_bytes, filetype="pdf")
        if not 0 <= page_number < len(pdf):
            raise ValueError("Selected PDF page does not exist.")
        page = pdf.load_page(page_number)
        pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    rgb = np.array(Image.open(io.BytesIO(file_bytes)).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def make_color_mask(hsv, color_name, tolerance, custom_rgb=None):
    if color_name == "Custom":
        rgb = custom_rgb
        one = np.uint8([[rgb]])
        h, s, v = cv2.cvtColor(one, cv2.COLOR_RGB2HSV)[0, 0]
        h = int(h)
        s = int(s)
        v = int(v)
        h_tol = max(4, tolerance // 2)
        low_h = max(0, h - h_tol)
        high_h = min(179, h + h_tol)
        lower = np.array([low_h, max(25, s - tolerance * 3), max(20, v - tolerance * 3)])
        upper = np.array([high_h, 255, 255])
        return cv2.inRange(hsv, lower, upper)

    preset = PRESETS[color_name]
    h_tol = max(0, tolerance // 3)
    s_floor = max(0, preset["s"][0] - tolerance * 2)
    v_floor = max(0, preset["v"][0] - tolerance * 2)

    lower = np.array([max(0, preset["h"][0] - h_tol), s_floor, v_floor])
    upper = np.array([min(179, preset["h"][1] + h_tol), 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    if "h2" in preset:
        lower2 = np.array([max(0, preset["h2"][0] - h_tol), s_floor, v_floor])
        upper2 = np.array([min(179, preset["h2"][1] + h_tol), 255, 255])
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower2, upper2))
    return mask

def skeletonize(mask):
    """Morphological skeleton; returns a one-pixel-wide representation of the mask."""
    img = (mask > 0).astype(np.uint8) * 255
    skel = np.zeros(img.shape, np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    max_iterations = max(img.shape)  # safety bound
    for _ in range(max_iterations):
        if cv2.countNonZero(img) == 0:
            break
        eroded = cv2.erode(img, kernel)
        opened = cv2.dilate(eroded, kernel)
        opened = cv2.bitwise_and(opened, img)
        residue = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, residue)
        img = eroded
    return skel

def trace_color(image, color_name, tolerance, min_area, simplify, custom_rgb=None):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = make_color_mask(hsv, color_name, tolerance, custom_rgb)

    # Remove isolated speckles and reconnect tiny breaks in the same colored stroke.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    thin = skeletonize(mask)
    contours, _ = cv2.findContours(thin, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    paths = []
    for contour in contours:
        if len(contour) < 2 or cv2.arcLength(contour, False) < min_area:
            continue
        approx = cv2.approxPolyDP(contour, simplify, False)
        points = [(int(p[0][0]), int(p[0][1])) for p in approx]
        # Remove consecutive duplicate points.
        clean = []
        for point in points:
            if not clean or point != clean[-1]:
                clean.append(point)
        if len(clean) >= 2:
            paths.append(clean)

    return mask, thin, paths

def create_dxf(all_paths, image_height, mm_per_pixel):
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()

    for color_name, paths, rgb, aci in all_paths:
        layer_name = f"TRACE_{color_name.upper()}"
        if layer_name not in doc.layers:
            layer = doc.layers.new(name=layer_name, dxfattribs={"color": aci})
            layer.dxf.true_color = (int(rgb[0]) << 16) | (int(rgb[1]) << 8) | int(rgb[2])

        for path in paths:
            cad_points = [
                (x * mm_per_pixel, (image_height - y) * mm_per_pixel)
                for x, y in path
            ]
            if len(cad_points) >= 2:
                msp.add_lwpolyline(
                    cad_points,
                    dxfattribs={"layer": layer_name},
                )

    output = io.StringIO()
    doc.write(output)
    return output.getvalue().encode("utf-8")

uploaded_file = st.file_uploader("Upload PDF, JPG, JPEG or PNG", type=["pdf", "jpg", "jpeg", "png"])

if uploaded_file:
    file_bytes = uploaded_file.getvalue()
    is_pdf = uploaded_file.name.lower().endswith(".pdf")
    page_number = 0
    dpi = 200

    if is_pdf:
        try:
            pdf_info = fitz.open(stream=file_bytes, filetype="pdf")
            page_count = len(pdf_info)
            st.info(f"PDF pages: {page_count}")
            page_number = st.number_input("Select PDF page", 1, page_count, 1) - 1
        except Exception as exc:
            st.error(f"Could not read PDF: {exc}")
            st.stop()

    if is_pdf:
        dpi = st.select_slider("PDF rendering quality (DPI)", [100, 150, 200, 300, 400], value=200)

    st.subheader("1. Select the line colors to trace")
    selected_colors = st.multiselect(
        "You can select more than one color",
        options=list(PRESETS.keys()) + ["Custom"],
        default=["Blue", "Yellow"],
    )

    custom_rgb = (255, 0, 255)
    if "Custom" in selected_colors:
        # Convert the hex picker value safely to RGB.
        hex_color = st.color_picker("Choose custom line color", "#FF00FF")
        custom_rgb = tuple(int(hex_color[i:i+2], 16) for i in (1, 3, 5))

    st.subheader("2. Adjust tracing accuracy")
    c1, c2, c3 = st.columns(3)
    with c1:
        tolerance = st.slider("Color tolerance", 5, 60, 25, help="Increase if parts of the colored line are missed. Decrease if unwanted similar colors are selected.")
    with c2:
        min_area = st.slider("Ignore tiny marks (pixels)", 2, 100, 8)
    with c3:
        simplify = st.slider("Polyline simplification", 0.5, 5.0, 1.5, 0.5, help="Lower values follow the source line more closely but create more CAD vertices.")

    mm_per_pixel = st.number_input(
        "CAD scale (millimetres per pixel)",
        min_value=0.0001, max_value=1000.0, value=1.0, step=0.1, format="%.4f",
        help="For real-world dimensions, calibrate this using a known measurement in the drawing."
    )

    if st.button("🎯 Trace selected colors and create CAD", type="primary"):
        if not selected_colors:
            st.warning("Please select at least one color.")
        else:
            try:
                with st.spinner("Tracing selected color lines..."):
                    image = load_image(file_bytes, uploaded_file.name, page_number, dpi)
                    combined_preview = image.copy()
                    all_paths = []
                    stats = []
                    for color_name in selected_colors:
                        paths_rgb = PRESETS[color_name]["rgb"] if color_name in PRESETS else custom_rgb
                        aci = PRESETS[color_name]["aci"] if color_name in PRESETS else 6
                        mask, thin, paths = trace_color(
                            image, color_name, tolerance, min_area, simplify,
                            custom_rgb if color_name == "Custom" else None
                        )
                        # Draw the traced vector paths in their selected source color.
                        bgr = (int(paths_rgb[2]), int(paths_rgb[1]), int(paths_rgb[0]))
                        for path in paths:
                            pts = np.array(path, dtype=np.int32).reshape((-1, 1, 2))
                            cv2.polylines(combined_preview, [pts], False, bgr, 2, cv2.LINE_AA)
                        all_paths.append((color_name, paths, paths_rgb, aci))
                        stats.append((color_name, int(cv2.countNonZero(mask)), len(paths)))

                    st.session_state["color_cad_image"] = image
                    st.session_state["color_cad_preview"] = combined_preview
                    st.session_state["color_cad_paths"] = all_paths
                    st.session_state["color_cad_height"] = image.shape[0]
                    st.session_state["color_cad_scale"] = mm_per_pixel
                    st.session_state["color_cad_stats"] = stats
            except Exception as exc:
                st.error(f"Processing failed: {exc}")

    if "color_cad_paths" in st.session_state:
        all_paths = st.session_state["color_cad_paths"]
        total_paths = sum(len(item[1]) for item in all_paths)
        st.success(f"Traced {total_paths} vector paths across {len(all_paths)} selected color layer(s).")

        for color_name, pixel_count, path_count in st.session_state["color_cad_stats"]:
            st.write(f"**{color_name}:** {path_count} traced paths")

        left, right = st.columns(2)
        with left:
            st.image(cv2.cvtColor(st.session_state["color_cad_image"], cv2.COLOR_BGR2RGB),
                     caption="Original drawing", use_container_width=True)
        with right:
            st.image(cv2.cvtColor(st.session_state["color_cad_preview"], cv2.COLOR_BGR2RGB),
                     caption="Selected colors traced (colored overlay)", use_container_width=True)

        if total_paths:
            dxf_data = create_dxf(
                all_paths,
                st.session_state["color_cad_height"],
                st.session_state["color_cad_scale"],
            )
            st.download_button(
                "⬇️ Download colored CAD file (DXF)",
                data=dxf_data,
                file_name="color_traced_drawing.dxf",
                mime="application/dxf",
            )
            st.caption(
                "Each selected color is saved on its own CAD layer (for example, "
                "TRACE_BLUE and TRACE_YELLOW). The DXF contains traced polylines. "
                "Please check the result and calibrate scale in AutoCAD before using "
                "it for measurement or official survey work."
            )
        else:
            st.warning("No paths found in the selected colors. Increase color tolerance or check the selected colors.")
