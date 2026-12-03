import io
from collections import deque

import cv2
import ezdxf
import fitz
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Exact Color Line to CAD", page_icon="📐", layout="wide")
st.title("📐 Exact Color Line to CAD")
st.write(
    "Trace only the selected colored strokes from your drawing. "
    "The background and unrelated image edges are ignored."
)

# Narrow HSV ranges are intentional: broad ranges pick up roads, roofs and shadows.
PRESETS = {
    "Blue boundary": {
        "h": (96, 132), "s_min": 105, "v_min": 35,
        "rgb": (0, 0, 255), "aci": 5,
    },
    "Yellow parcel lines": {
        "h": (18, 39), "s_min": 125, "v_min": 105,
        "rgb": (255, 255, 0), "aci": 2,
    },
    "Red": {"h": (0, 9), "h2": (171, 179), "s_min": 125, "v_min": 60, "rgb": (255, 0, 0), "aci": 1},
    "Green": {"h": (40, 85), "s_min": 100, "v_min": 40, "rgb": (0, 255, 0), "aci": 3},
    "Cyan": {"h": (82, 99), "s_min": 100, "v_min": 50, "rgb": (0, 255, 255), "aci": 4},
    "Magenta": {"h": (135, 169), "s_min": 100, "v_min": 40, "rgb": (255, 0, 255), "aci": 6},
}

def load_image(file_bytes, filename, page_number=0, dpi=250):
    if filename.lower().endswith(".pdf"):
        pdf = fitz.open(stream=file_bytes, filetype="pdf")
        page = pdf.load_page(page_number)
        pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    rgb = np.array(Image.open(io.BytesIO(file_bytes)).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def build_mask(image_bgr, color_name, tolerance, custom_rgb=None):
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    if color_name == "Custom":
        rgb = np.uint8([[custom_rgb]])
        h, s, v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0, 0]
        h = int(h)
        s = int(s)
        v = int(v)
        # Custom colors use a tight hue band and require reasonably saturated pixels.
        h_delta = max(2, tolerance // 5)
        lo = np.array([max(0, h - h_delta), max(65, s - tolerance * 2), max(35, v - tolerance * 2)])
        hi = np.array([min(179, h + h_delta), 255, 255])
        return cv2.inRange(hsv, lo, hi)

    p = PRESETS[color_name]
    h_delta = tolerance // 8
    s_floor = max(75, p["s_min"] - tolerance)
    v_floor = max(25, p["v_min"] - tolerance)
    lo = np.array([max(0, p["h"][0] - h_delta), s_floor, v_floor])
    hi = np.array([min(179, p["h"][1] + h_delta), 255, 255])
    mask = cv2.inRange(hsv, lo, hi)

    if "h2" in p:
        lo2 = np.array([max(0, p["h2"][0] - h_delta), s_floor, v_floor])
        hi2 = np.array([min(179, p["h2"][1] + h_delta), 255, 255])
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo2, hi2))
    return mask

def skeletonize(binary_mask):
    """Morphological skeletonization using OpenCV operations only."""
    img = (binary_mask > 0).astype(np.uint8) * 255
    skel = np.zeros(img.shape, np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    # Bound iterations by the smaller image dimension to avoid needless work.
    for _ in range(max(img.shape)):
        if cv2.countNonZero(img) == 0:
            break
        eroded = cv2.erode(img, kernel)
        opened = cv2.dilate(eroded, kernel)
        residue = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, residue)
        img = eroded
    return skel

def pixel_graph_paths(skeleton, min_component_pixels, min_path_length, simplify):
    """
    Convert skeleton pixels to ordered paths by walking pixel-neighbour links.
    This avoids using contour outlines, which create doubled/jagged CAD traces.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (skeleton > 0).astype(np.uint8), connectivity=8
    )
    output_paths = []

    for label in range(1, n):
        if stats[label, cv2.CC_STAT_AREA] < min_component_pixels:
            continue

        ys, xs = np.where(labels == label)
        pixels = set(zip(xs.tolist(), ys.tolist()))
        if len(pixels) < 2:
            continue

        neighbours = {}
        for x, y in pixels:
            near = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    q = (x + dx, y + dy)
                    if q in pixels:
                        near.append(q)
            neighbours[(x, y)] = near

        visited_edges = set()

        def edge_key(a, b):
            return (a, b) if a < b else (b, a)

        # Endpoints and junctions are natural places to start individual segments.
        nodes = [p for p in pixels if len(neighbours[p]) != 2]
        starts = sorted(nodes, key=lambda p: (p[1], p[0]))

        def walk(start, nxt):
            path = [start, nxt]
            visited_edges.add(edge_key(start, nxt))
            previous, current = start, nxt

            while len(neighbours[current]) == 2:
                candidates = [q for q in neighbours[current] if q != previous]
                if not candidates:
                    break
                following = candidates[0]
                key = edge_key(current, following)
                if key in visited_edges:
                    break
                visited_edges.add(key)
                path.append(following)
                previous, current = current, following
            return path

        # Trace every branch leaving endpoints/junctions.
        for start in starts:
            for nxt in neighbours[start]:
                if edge_key(start, nxt) in visited_edges:
                    continue
                path = walk(start, nxt)
                if len(path) >= 2:
                    output_paths.append(path)

        # Remaining edges are closed loops whose pixels all have degree two.
        for start in sorted(pixels, key=lambda p: (p[1], p[0])):
            for nxt in neighbours[start]:
                if edge_key(start, nxt) in visited_edges:
                    continue
                path = walk(start, nxt)
                if len(path) >= 3:
                    output_paths.append(path)

    cleaned = []
    for path in output_paths:
        pts = np.array(path, dtype=np.int32).reshape((-1, 1, 2))
        arc_len = cv2.arcLength(pts, False)
        if arc_len < min_path_length:
            continue
        approx = cv2.approxPolyDP(pts, simplify, False)
        coords = [(int(p[0][0]), int(p[0][1])) for p in approx]
        if len(coords) >= 2:
            cleaned.append(coords)
    return cleaned

def trace_color(image, color_name, tolerance, min_component_pixels,
                min_path_length, simplify, custom_rgb=None,
                close_gaps=0):
    mask = build_mask(image, color_name, tolerance, custom_rgb)

    # Remove isolated pixels; optional tiny closing bridges only small breaks
    # in a colored stroke. No Canny/Hough edge detection is used.
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    )
    if close_gaps > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=close_gaps)

    skeleton = skeletonize(mask)
    paths = pixel_graph_paths(
        skeleton, min_component_pixels, min_path_length, simplify
    )
    return mask, skeleton, paths

def create_dxf(all_paths, image_height, mm_per_pixel):
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()

    for color_name, paths, rgb, aci in all_paths:
        layer_name = "TRACE_" + "".join(
            c if c.isalnum() else "_" for c in color_name.upper()
        )
        if layer_name not in doc.layers:
            layer = doc.layers.new(name=layer_name, dxfattribs={"color": aci})
            layer.dxf.true_color = (int(rgb[0]) << 16) | (int(rgb[1]) << 8) | int(rgb[2])

        for path in paths:
            points = [
                (x * mm_per_pixel, (image_height - y) * mm_per_pixel)
                for x, y in path
            ]
            if len(points) >= 2:
                msp.add_lwpolyline(points, dxfattribs={"layer": layer_name})

    out = io.StringIO()
    doc.write(out)
    return out.getvalue().encode("utf-8")

uploaded = st.file_uploader("Upload original PDF / JPG / PNG drawing", type=["pdf", "jpg", "jpeg", "png"])

if uploaded:
    data = uploaded.getvalue()
    is_pdf = uploaded.name.lower().endswith(".pdf")
    page_no = 0
    dpi = 250

    if is_pdf:
        pdf = fitz.open(stream=data, filetype="pdf")
        st.info(f"PDF pages: {len(pdf)}")
        page_no = st.number_input("PDF page number", min_value=1, max_value=len(pdf), value=1) - 1
        dpi = st.select_slider("PDF rendering DPI", options=[150, 200, 250, 300, 400], value=250)

    image = load_image(data, uploaded.name, page_no, dpi)
    st.subheader("Select only the colors you want to trace")
    chosen = st.multiselect(
        "Line colors (multiple selection allowed)",
        list(PRESETS.keys()) + ["Custom"],
        default=["Blue boundary", "Yellow parcel lines"],
    )

    custom_rgb = (255, 0, 255)
    if "Custom" in chosen:
        hex_value = st.color_picker("Custom line color", "#FF00FF")
        custom_rgb = tuple(int(hex_value[i:i+2], 16) for i in (1, 3, 5))

    with st.expander("Fine-tune tracing (start with defaults)", expanded=True):
        a, b, c, d = st.columns(4)
        with a:
            tolerance = st.slider("Color tolerance", 0, 80, 18, help="Lower = stricter color match and fewer unwanted marks.")
        with b:
            min_component = st.slider("Minimum connected pixels", 2, 300, 5, help="Increase to remove small scattered color specks.")
        with c:
            min_path = st.slider("Minimum path length (pixels)", 2, 200, 12)
        with d:
            simplify = st.slider("Polyline smoothing", 0.2, 4.0, 0.8, 0.2, help="Lower follows the original colored stroke more closely.")

        close_gaps = st.select_slider(
            "Join tiny gaps",
            options=[0, 1, 2],
            value=0,
            help="Keep at 0 for strict tracing. Increase only if the source colored line has small breaks."
        )

    scale = st.number_input(
        "CAD scale (mm per image pixel)",
        min_value=0.0001, max_value=1000.0, value=1.0, step=0.1, format="%.4f",
        help="Set this from a known distance if real-world dimensions are required."
    )

    if st.button("🎯 Trace exact selected color lines", type="primary"):
        if not chosen:
            st.warning("Select at least one color.")
        else:
            results = []
            preview = image.copy()
            mask_previews = []
            for name in chosen:
                rgb = PRESETS[name]["rgb"] if name in PRESETS else custom_rgb
                aci = PRESETS[name]["aci"] if name in PRESETS else 6
                mask, skeleton, paths = trace_color(
                    image, name, tolerance, min_component, min_path,
                    simplify, custom_rgb if name == "Custom" else None,
                    close_gaps
                )
                # Draw the actual traced centerline, not every detected image edge.
                bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
                for path in paths:
                    pts = np.asarray(path, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(preview, [pts], False, bgr, 2, cv2.LINE_AA)
                results.append((name, paths, rgb, aci))
                mask_previews.append((name, mask, skeleton))

            st.session_state["trace_results"] = results
            st.session_state["trace_preview"] = preview
            st.session_state["trace_source"] = image.copy()
            st.session_state["trace_height"] = image.shape[0]
            st.session_state["trace_scale"] = scale
            st.session_state["trace_masks"] = mask_previews

    if "trace_results" in st.session_state:
        results = st.session_state["trace_results"]
        count = sum(len(r[1]) for r in results)
        st.success(f"Created {count} traced line paths.")
        col1, col2 = st.columns(2)
        with col1:
            st.image(cv2.cvtColor(st.session_state["trace_source"], cv2.COLOR_BGR2RGB),
                     caption="Original drawing", use_container_width=True)
        with col2:
            st.image(cv2.cvtColor(st.session_state["trace_preview"], cv2.COLOR_BGR2RGB),
                     caption="Only selected color lines traced", use_container_width=True)

        st.subheader("Color mask check")
        st.caption("White pixels show exactly which source pixels are selected before CAD tracing. If unwanted areas are white, reduce color tolerance.")
        for name, mask, skeleton in st.session_state["trace_masks"]:
            with st.expander(f"{name} – mask and centerline preview"):
                x, y = st.columns(2)
                with x:
                    st.image(mask, caption="Selected color mask", clamp=True, use_container_width=True)
                with y:
                    st.image(skeleton, caption="One-pixel centerline", clamp=True, use_container_width=True)

        if count:
            dxf = create_dxf(results, st.session_state["trace_height"], st.session_state["trace_scale"])
            st.download_button(
                "⬇️ Download traced CAD (DXF)",
                data=dxf,
                file_name="exact_color_traced.dxf",
                mime="application/dxf",
            )
        else:
            st.warning("No usable line paths found. Increase tolerance slightly or lower minimum path length.")

        st.info(
            "Important: upload the original colored map, not a screenshot of the black AutoCAD result. "
            "This method follows selected-color pixels only; it does not use general edge detection. "
            "Check the mask preview before downloading and calibrate the CAD scale using a known distance."
        )
