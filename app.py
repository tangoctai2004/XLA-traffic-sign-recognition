import streamlit as st
import cv2
import numpy as np
import os
from PIL import Image
from ultralytics import YOLO
from skimage.metrics import structural_similarity as ssim
import time

# --- APP CONFIG ---
st.set_page_config(
    page_title="Traffic Sign Recognition System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants
MODEL_PATH = 'best.pt'
TEMPLATE_DIR = 'templates'

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stAlert {
        border-radius: 10px;
    }
    .reportview-container .main .block-container {
        padding-top: 2rem;
    }
    h1 {
        color: #1e1e1e;
        font-family: 'Outfit', sans-serif;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# --- CORE FUNCTIONS ---

@st.cache_resource
def load_model():
    """Load the YOLOv8 model."""
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found at: {MODEL_PATH}")
        return None
    try:
        model = YOLO(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_data
def get_templates():
    """Load all templates from the template directory."""
    templates = []
    if not os.path.exists(TEMPLATE_DIR):
        st.warning(f"Template directory not found at: {TEMPLATE_DIR}")
        return templates
    
    for filename in os.listdir(TEMPLATE_DIR):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            path = os.path.join(TEMPLATE_DIR, filename)
            img = cv2.imread(path)
            if img is not None:
                h, w = img.shape[:2]
                aspect_ratio = w / float(h)
                templates.append({
                    "name": os.path.splitext(filename)[0],
                    "path": path,
                    "filename": filename,
                    "aspect_ratio": aspect_ratio
                })
    return templates

def detect_by_color(image):
    """Fallback: Detect potential traffic signs by color contours."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define color masks
    # Red (two ranges)
    lower_red1, upper_red1 = np.array([0, 100, 100]), np.array([10, 255, 255])
    lower_red2, upper_red2 = np.array([160, 100, 100]), np.array([180, 255, 255])
    mask_red = cv2.bitwise_or(cv2.inRange(hsv, lower_red1, upper_red1), 
                              cv2.inRange(hsv, lower_red2, upper_red2))
    # Yellow
    mask_yellow = cv2.inRange(hsv, np.array([20, 100, 100]), np.array([35, 255, 255]))
    # Blue
    mask_blue = cv2.inRange(hsv, np.array([100, 100, 100]), np.array([140, 255, 255]))
    # Green
    mask_green = cv2.inRange(hsv, np.array([40, 100, 100]), np.array([90, 255, 255]))
    
    # Combined mask
    combined_mask = cv2.bitwise_or(cv2.bitwise_or(mask_red, mask_yellow), 
                                  cv2.bitwise_or(mask_blue, mask_green))
    
    # Morphology to clean up
    kernel = np.ones((5,5), np.uint8)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    cnts, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    best_box = None
    max_area = 500 # Minimum area threshold
    
    for c in cnts:
        area = cv2.contourArea(c)
        if area > max_area:
            x, y, w, h = cv2.boundingRect(c)
            # Basic squareness/aspect ratio check to avoid very long lines
            aspect_ratio = w / float(h)
            if 0.2 < aspect_ratio < 5.0:
                if area > max_area:
                    max_area = area
                    best_box = (x, y, w, h)
                    
    return best_box

def compare_images(roi, template_path):
    # 1. Load template (Handle Transparency/Alpha/Grayscale)
    template_raw = cv2.imread(template_path, cv2.IMREAD_UNCHANGED)
    if template_raw is None: return 0
    
    # Force to 3-channel BGR regardless of input format
    if len(template_raw.shape) == 2: # If grayscale
        template = cv2.cvtColor(template_raw, cv2.COLOR_GRAY2BGR)
    elif len(template_raw.shape) > 2 and template_raw.shape[2] == 4: # If BGRA (4 channels)
        alpha = template_raw[:, :, 3]
        mask = alpha < 128
        template_bgr = template_raw[:, :, :3].copy()
        template_bgr[mask] = [255, 255, 255]
        template = template_bgr
    else:
        template = template_raw

    # 2. Aspect-Ratio Aware Resizing (Fix height at 128px)
    def resize_with_ratio(img, height=128):
        h, w = img.shape[:2]
        ratio = height / float(h)
        return cv2.resize(img, (int(w * ratio), height))

    roi_proc = resize_with_ratio(roi)
    tmp_proc = resize_with_ratio(template)

    # 3. Color Scoring (HSV Histogram)
    hsv_roi = cv2.cvtColor(roi_proc, cv2.COLOR_BGR2HSV)
    hsv_tmp = cv2.cvtColor(tmp_proc, cv2.COLOR_BGR2HSV)
    hist_roi = cv2.calcHist([hsv_roi], [0, 1], None, [32, 32], [0, 180, 0, 256])
    hist_tmp = cv2.calcHist([hsv_tmp], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist_roi, hist_roi, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist_tmp, hist_tmp, 0, 1, cv2.NORM_MINMAX)
    color_score = max(0, cv2.compareHist(hist_roi, hist_tmp, cv2.HISTCMP_CORREL))

    # 4. Pattern Scoring (Template Matching)
    match_res = cv2.matchTemplate(roi_proc, tmp_proc, cv2.TM_CCOEFF_NORMED)
    _, pattern_score, _, _ = cv2.minMaxLoc(match_res)
    pattern_score = max(0, pattern_score)

    return (0.4 * color_score) + (0.6 * pattern_score)

def recognize_sign(roi_image, templates):
    """Iterate through templates and return the best match, filtered by aspect ratio."""
    h_roi, w_roi = roi_image.shape[:2]
    roi_aspect = w_roi / float(h_roi)
    
    # Filter templates by aspect ratio (+/- 20%)
    filtered_templates = [t for t in templates if abs(t["aspect_ratio"] - roi_aspect) / t["aspect_ratio"] < 0.20]
    
    # If no templates match the ratio, fallback to all (e.g., for very distorted crops)
    if not filtered_templates:
        filtered_templates = templates
        
    best_score = -1
    best_match = None
    
    for temp in filtered_templates:
        score = compare_images(roi_image, temp["path"])
        if score > best_score:
            best_score = score
            best_match = temp
            
    return best_match, best_score

# --- UI LAYOUT ---

def main():
    st.title("🚦 Traffic Sign Recognition System")
    st.markdown("---")
    
    # Sidebar Info
    st.sidebar.header("System Configuration")
    st.sidebar.info("Upload an image to detect and recognize traffic signs using YOLOv8 and Template Matching.")
    
    # Check dependencies
    model = load_model()
    templates = get_templates()
    
    if not model:
        st.error("Please ensure 'best.pt' is in the root directory.")
        return
    
    if not templates:
        st.warning("No templates found in 'templates/' folder. Recognition will not work.")

    # File Uploader
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Load Image
        image = Image.open(uploaded_file)
        image_np = np.array(image)
        
        # Convert RGB to BGR for OpenCV
        frame = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(image, width="stretch")
        
        # Run Detection
        with st.spinner("Detecting traffic signs..."):
            results = model(frame, conf=0.15, imgsz=800)
            
        found_sign = False
        using_fallback = False
        boxes_list = []
        
        # 1. Process YOLO results
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                boxes_list.append({'box': (x1, y1, x2-x1, y2-y1), 'conf': conf, 'type': 'YOLO'})
        
        # 2. Fallback to Color Detection if YOLO finds nothing
        if not boxes_list:
            fallback_box = detect_by_color(frame)
            if fallback_box:
                boxes_list.append({'box': fallback_box, 'conf': 0.5, 'type': 'Color'})
                using_fallback = True
                st.info("YOLO không thấy, đang sử dụng nhận diện màu sắc (Color Fallback)...")
        
        # Sort by confidence/area
        boxes_list.sort(key=lambda x: x['conf'], reverse=True)
        
        for item in boxes_list:
            found_sign = True
            x, y, w, h = item['box']
            roi = frame[y:y+h, x:x+w]
            
            if roi.size == 0: continue
            
            # Draw on display
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
            label_text = f"{item['type']}"
            cv2.putText(frame, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            with col2:
                st.subheader("Detection Result")
                st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
            
            st.markdown("---")
            
            # Recognition Phase
            if templates:
                with st.spinner("Recognizing sign..."):
                    best_match, score = recognize_sign(roi, templates)
                    
                if best_match and score >= 0.10: # VERY LOW THRESHOLD AS REQUESTED
                    st.success(f"Nhận diện: **{best_match['name']}**")
                    st.info(f"Độ tin cậy: {score*100:.1f}%")
                    
                    # Side-by-side comparison
                    res_col1, res_col2 = st.columns(2)
                    with res_col1:
                        st.caption("Ảnh biển báo phát hiện")
                        st.image(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB), width=200)
                    with res_col2:
                        st.caption(f"Ảnh mẫu khớp nhất: {best_match['name']}")
                        disp_temp = cv2.imread(best_match['path'], cv2.IMREAD_COLOR)
                        if disp_temp is not None:
                            st.image(cv2.cvtColor(disp_temp, cv2.COLOR_BGR2RGB), width=200)
                else:
                    st.warning("Không chắc chắn về loại biển báo này (Độ tin cậy thấp)")
            
            break # Process only the best one
            
        if not found_sign:
            st.warning("Không tìm thấy biển báo nào (YOLO & Color Fallback đều thất bại).")

if __name__ == "__main__":
    main()
