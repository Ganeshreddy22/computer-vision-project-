import streamlit as st
import cv2
import numpy as np
import os
import tempfile
import time
from pathlib import Path

from modules.image_processing import ImageProcessing
from modules.image_segmentation import ImageSegmentation
from modules.feature_extraction import FeatureExtraction
from modules.face_detection import FaceDetection
from modules.object_detection import ObjectDetection
from modules.motion_detection import MotionDetection
from modules.object_tracking import ObjectTracking
from modules.ocr_detection import OCRDetection


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Smart Surveillance System",
    page_icon="📹",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# LOAD EXTERNAL CSS
# =====================================================

def load_css():

    css_path = Path(__file__).parent / "static" / "style.css"

    if css_path.exists():

        with open(css_path, "r", encoding="utf-8") as css_file:

            st.markdown(
                f"<style>{css_file.read()}</style>",
                unsafe_allow_html=True
            )

    else:

        st.warning("CSS file not found: static/style.css")


# =====================================================
# COMMON FUNCTIONS
# =====================================================

def read_uploaded_image(uploaded_file):

    file_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    return image


def display_image(image, title, grayscale=False):

    st.subheader(title)

    if grayscale:

        st.image(
            image,
            clamp=True,
            use_container_width=True
        )

    else:

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            rgb_image,
            use_container_width=True
        )


def save_image_result(image, filename, folder):

    output_dir = Path(__file__).parent / "outputs" / folder

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / filename

    success = cv2.imwrite(
        str(output_path),
        image
    )

    if success:

        return str(output_path)

    return None


def show_page_header(title, description):

    st.title(title)

    st.markdown(
        f"<p class='page-description'>{description}</p>",
        unsafe_allow_html=True
    )

    st.markdown("---")


def module_card(icon, title, description):

    st.markdown(
        f"""
        <div class="dashboard-card">
            <div class="card-icon">{icon}</div>
            <h3>{title}</h3>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# HOME DASHBOARD
# =====================================================

def home_page():

    st.markdown(
        """
        <div class="hero-section">
            <div class="hero-tag">COMPUTER VISION PROJECT</div>
            <h1>AI-Powered Smart Surveillance System</h1>
            <p>
                Intelligent image analysis, object detection,
                motion monitoring and text recognition
                in one unified dashboard.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("")

    # Dashboard statistics

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Computer Vision Modules", "8")

    with col2:
        st.metric("Detection Engine", "YOLOv8")

    with col3:
        st.metric("OCR Engine", "Tesseract")

    with col4:
        st.metric("Dashboard", "Streamlit")

    st.markdown("---")

    st.subheader("Computer Vision Modules")

    st.write(
        "Select a module from the sidebar to start processing."
    )

    # Module cards

    col1, col2, col3 = st.columns(3)

    with col1:

        module_card(
            "🖼️",
            "Image Processing",
            "Resize, grayscale and enhance images."
        )

        module_card(
            "📐",
            "Image Segmentation",
            "Edge detection, thresholding and contours."
        )

        module_card(
            "🔍",
            "Feature Extraction",
            "Extract HOG features and image statistics."
        )

    with col2:

        module_card(
            "👤",
            "Face Detection",
            "Detect faces using Haar Cascade."
        )

        module_card(
            "🎯",
            "Object Detection",
            "Identify multiple objects using YOLOv8."
        )

        module_card(
            "🚶",
            "Motion Detection",
            "Identify movement using background subtraction."
        )

    with col3:

        module_card(
            "📍",
            "Object Tracking",
            "Track selected objects in uploaded videos."
        )

        module_card(
            "📝",
            "OCR Detection",
            "Extract text from images using Tesseract."
        )

        module_card(
            "📊",
            "Result Dashboard",
            "View and download processing results."
        )

    st.markdown(
        """
        <div class="dashboard-footer">
            AI-Powered Smart Surveillance System
            <br>
            Computer Vision | Python | OpenCV | YOLOv8 | Streamlit
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# IMAGE PROCESSING
# =====================================================

def image_processing_page():

    show_page_header(
        "🖼️ Image Processing",
        "Upload an image to resize, convert and enhance it."
    )

    uploaded_file = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"],
        key="processing_image"
    )

    if uploaded_file is not None:

        image = read_uploaded_image(uploaded_file)

        if image is None:

            st.error("Unable to load the uploaded image.")
            return

        processor = ImageProcessing()

        resized = processor.resize_image(image)

        grayscale = processor.convert_grayscale(resized)

        enhanced = processor.enhance_image(grayscale)

        st.success("Image processing completed successfully!")

        col1, col2 = st.columns(2)

        with col1:

            display_image(
                image,
                "Original Image"
            )

        with col2:

            display_image(
                resized,
                "Resized Image"
            )

        col3, col4 = st.columns(2)

        with col3:

            display_image(
                grayscale,
                "Grayscale Image",
                grayscale=True
            )

        with col4:

            display_image(
                enhanced,
                "Enhanced Image",
                grayscale=True
            )

        st.markdown("---")

        st.subheader("Image Information")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Original Width",
                image.shape[1]
            )

        with col2:
            st.metric(
                "Original Height",
                image.shape[0]
            )

        if st.button("Save Enhanced Image"):

            output_path = save_image_result(
                enhanced,
                "enhanced_image.jpg",
                "processed_images"
            )

            if output_path:
                st.success(f"Saved: {output_path}")
            else:
                st.error("Unable to save image.")


# =====================================================
# IMAGE SEGMENTATION
# =====================================================

def image_segmentation_page():

    show_page_header(
        "📐 Image Segmentation",
        "Perform edge detection, thresholding and contour detection."
    )

    uploaded_file = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"],
        key="segmentation_image"
    )

    if uploaded_file is not None:

        image = read_uploaded_image(uploaded_file)

        if image is None:

            st.error("Unable to load image.")
            return

        segmenter = ImageSegmentation()

        edges = segmenter.edge_detection(image)

        threshold = segmenter.thresholding(image)

        contours, count = segmenter.contour_detection(image)

        st.success("Image segmentation completed!")

        st.metric(
            "Contours Detected",
            count
        )

        col1, col2 = st.columns(2)

        with col1:

            display_image(
                image,
                "Original Image"
            )

        with col2:

            display_image(
                edges,
                "Edge Detection",
                grayscale=True
            )

        col3, col4 = st.columns(2)

        with col3:

            display_image(
                threshold,
                "Thresholding",
                grayscale=True
            )

        with col4:

            display_image(
                contours,
                "Contour Detection"
            )

        if st.button("Save Segmentation Result"):

            output_path = save_image_result(
                contours,
                "segmentation_result.jpg",
                "processed_images"
            )

            if output_path:
                st.success(f"Saved: {output_path}")
            else:
                st.error("Unable to save result.")


# =====================================================
# FEATURE EXTRACTION
# =====================================================

def feature_extraction_page():

    show_page_header(
        "🔍 Feature Extraction",
        "Extract Histogram of Oriented Gradients and image statistics."
    )

    uploaded_file = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"],
        key="feature_image"
    )

    if uploaded_file is not None:

        image = read_uploaded_image(uploaded_file)

        if image is None:

            st.error("Unable to load image.")
            return

        extractor = FeatureExtraction()

        features, hog_image = extractor.extract_hog(image)

        basic_features = extractor.extract_basic_features(image)

        st.success("Feature extraction completed!")

        col1, col2 = st.columns(2)

        with col1:

            display_image(
                image,
                "Original Image"
            )

        with col2:

            st.subheader("HOG Visualization")

            st.image(
                hog_image,
                clamp=True,
                use_container_width=True
            )

        st.markdown("---")

        st.subheader("HOG Feature Information")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Total HOG Features",
                len(features)
            )

        with col2:

            st.metric(
                "Feature Vector Shape",
                str(features.shape)
            )

        st.subheader("Basic Image Statistics")

        columns = st.columns(4)

        for column, (label, value) in zip(
            columns,
            basic_features.items()
        ):

            with column:

                st.metric(
                    label,
                    f"{value:.2f}"
                )

        if st.button("Download HOG Features"):

            feature_text = np.array2string(
                features,
                threshold=features.size
            )

            st.download_button(
                "Download Feature File",
                data=feature_text,
                file_name="hog_features.txt",
                mime="text/plain"
            )


# =====================================================
# FACE DETECTION
# =====================================================

def face_detection_page():

    show_page_header(
        "👤 Face Detection",
        "Detect faces using the Haar Cascade classifier."
    )

    uploaded_file = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"],
        key="face_image"
    )

    if uploaded_file is not None:

        image = read_uploaded_image(uploaded_file)

        if image is None:

            st.error("Unable to load image.")
            return

        detector = FaceDetection()

        result, count = detector.detect_faces(image)

        st.success("Face detection completed!")

        st.metric(
            "Faces Detected",
            count
        )

        col1, col2 = st.columns(2)

        with col1:

            display_image(
                image,
                "Original Image"
            )

        with col2:

            display_image(
                result,
                "Face Detection Result"
            )

        if st.button("Save Face Detection Result"):

            output_path = save_image_result(
                result,
                "face_detection_result.jpg",
                "detected_objects"
            )

            if output_path:
                st.success(f"Saved: {output_path}")
            else:
                st.error("Unable to save result.")


# =====================================================
# OBJECT DETECTION
# =====================================================

def object_detection_page():

    show_page_header(
        "🎯 YOLO Object Detection",
        "Detect and classify multiple objects using YOLOv8."
    )

    uploaded_file = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"],
        key="object_image"
    )

    if uploaded_file is not None:

        image = read_uploaded_image(uploaded_file)

        if image is None:

            st.error("Unable to load image.")
            return

        with st.spinner("Loading YOLO model and detecting objects..."):

            detector = ObjectDetection()

            result, detected_objects = detector.detect_objects(image)

        st.success("Object detection completed!")

        col1, col2 = st.columns(2)

        with col1:

            display_image(
                image,
                "Original Image"
            )

        with col2:

            display_image(
                result,
                "YOLO Detection Result"
            )

        st.markdown("---")

        st.subheader("Detection Information")

        st.metric(
            "Total Objects Detected",
            len(detected_objects)
        )

        if detected_objects:

            st.dataframe(
                detected_objects,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning("No objects detected.")

        if st.button("Save Object Detection Result"):

            output_path = save_image_result(
                result,
                "yolo_detection_result.jpg",
                "detected_objects"
            )

            if output_path:
                st.success(f"Saved: {output_path}")
            else:
                st.error("Unable to save result.")


# =====================================================
# MOTION DETECTION
# =====================================================

def motion_detection_page():

    show_page_header(
        "🚶 Motion Detection",
        "Detect movement using webcam background subtraction."
    )

    st.info(
        "The webcam will run for the selected duration "
        "and then stop automatically."
    )

    duration = st.slider(
        "Capture Duration (seconds)",
        min_value=5,
        max_value=60,
        value=10
    )

    if st.button("Start Motion Detection"):

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():

            st.error("Unable to access webcam.")
            return

        detector = MotionDetection()

        frame_placeholder = st.empty()

        status_placeholder = st.empty()

        progress_placeholder = st.empty()

        start_time = time.time()

        max_motion_count = 0

        try:

            while time.time() - start_time < duration:

                ret, frame = cap.read()

                if not ret:

                    status_placeholder.error(
                        "Unable to read webcam frame."
                    )

                    break

                result, mask, count = detector.detect_motion(frame)

                max_motion_count = max(
                    max_motion_count,
                    count
                )

                frame_placeholder.image(
                    cv2.cvtColor(
                        result,
                        cv2.COLOR_BGR2RGB
                    ),
                    channels="RGB",
                    use_container_width=True
                )

                status_placeholder.metric(
                    "Motion Regions Detected",
                    count
                )

                elapsed = time.time() - start_time

                progress_placeholder.progress(
                    min(int(elapsed / duration * 100), 100)
                )

        finally:

            cap.release()

        progress_placeholder.empty()

        st.success("Motion detection session completed!")

        st.metric(
            "Maximum Motion Regions",
            max_motion_count
        )


# =====================================================
# OBJECT TRACKING
# =====================================================

def object_tracking_page():

    show_page_header(
        "📍 Object Tracking",
        "Select and track an object in an uploaded video."
    )

    st.warning(
        "Object selection uses an OpenCV desktop window. "
        "This feature is intended for local execution."
    )

    uploaded_video = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov"],
        key="tracking_video"
    )

    if uploaded_video is not None:

        file_extension = Path(
            uploaded_video.name
        ).suffix or ".mp4"

        video_path = None

        output_path = (
            Path(__file__).parent
            / "outputs"
            / "tracked_videos"
            / "tracked_result.mp4"
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=file_extension
            ) as temp_file:

                temp_file.write(
                    uploaded_video.getvalue()
                )

                video_path = temp_file.name

            cap = cv2.VideoCapture(video_path)

            ret, first_frame = cap.read()

            if not ret:

                st.error("Unable to read uploaded video.")
                cap.release()
                return

            st.video(uploaded_video.getvalue())

            if st.button("Start Object Tracking"):

                st.info(
                    "Select the object in the OpenCV window "
                    "and press ENTER."
                )

                bbox = cv2.selectROI(
                    "Select Object",
                    first_frame,
                    False
                )

                cv2.destroyWindow("Select Object")

                if bbox[2] <= 0 or bbox[3] <= 0:

                    st.warning("No object selected.")

                else:

                    cap.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        0
                    )

                    tracker = ObjectTracking()

                    ret, first_frame = cap.read()

                    if not ret:

                        st.error("Unable to read first frame.")
                        return

                    tracker.initialize_tracker(
                        first_frame,
                        bbox
                    )

                    fps = cap.get(cv2.CAP_PROP_FPS)

                    if not fps or fps <= 0:
                        fps = 20.0

                    height, width = first_frame.shape[:2]

                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width, height)
                    )

                    if not writer.isOpened():

                        st.error("Unable to create output video.")
                        cap.release()
                        return

                    progress = st.progress(0)

                    total_frames = int(
                        cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    )

                    frame_count = 0

                    preview = st.empty()

                    while True:

                        ret, frame = cap.read()

                        if not ret:
                            break

                        result, success = tracker.track_object(
                            frame
                        )

                        writer.write(result)

                        frame_count += 1

                        if frame_count % 10 == 0:

                            preview.image(
                                cv2.cvtColor(
                                    result,
                                    cv2.COLOR_BGR2RGB
                                ),
                                channels="RGB",
                                use_container_width=True
                            )

                        if total_frames > 0:

                            progress.progress(
                                min(
                                    frame_count / total_frames,
                                    1.0
                                )
                            )

                    writer.release()
                    cap.release()

                    st.success("Object tracking completed!")

                    if output_path.exists():

                        st.video(str(output_path))

                        with open(output_path, "rb") as file:

                            st.download_button(
                                "Download Tracked Video",
                                data=file.read(),
                                file_name="tracked_video.mp4",
                                mime="video/mp4"
                            )

        except Exception as error:

            st.error(f"Tracking error: {error}")

        finally:

            if video_path and os.path.exists(video_path):

                os.remove(video_path)

            cv2.destroyAllWindows()

            if "cap" in locals():
                cap.release()


# =====================================================
# OCR DETECTION
# =====================================================

def ocr_detection_page():

    show_page_header(
        "📝 OCR Text Detection",
        "Extract text from images using Tesseract OCR."
    )

    uploaded_file = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"],
        key="ocr_image"
    )

    if uploaded_file is not None:

        image = read_uploaded_image(uploaded_file)

        if image is None:

            st.error("Unable to load image.")
            return

        detector = OCRDetection()

        with st.spinner("Extracting text from image..."):

            extracted_text = detector.extract_text(image)

        st.success("OCR text extraction completed!")

        col1, col2 = st.columns(2)

        with col1:

            display_image(
                image,
                "Original Image"
            )

        with col2:

            st.subheader("Extracted Text")

            st.text_area(
                "OCR Result",
                extracted_text,
                height=250
            )

        st.metric(
            "Extracted Characters",
            len(extracted_text)
        )

        if st.button("Save OCR Result"):

            output_path = detector.save_text(
                extracted_text,
                "dashboard_ocr_result.txt"
            )

            st.success(
                f"OCR result saved: {output_path}"
            )

        st.download_button(
            "Download OCR Text",
            data=extracted_text,
            file_name="ocr_result.txt",
            mime="text/plain"
        )


# =====================================================
# MAIN APPLICATION
# =====================================================

def main():

    # Load CSS before displaying the interface
    load_css()

    # Sidebar branding
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-icon">📹</div>
            <h2>AI SURVEILLANCE</h2>
            <p>INTELLIGENT MONITORING SYSTEM</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.sidebar.markdown("---")

    st.sidebar.subheader("Navigation")

    menu = st.sidebar.radio(
        "Select Module",
        [
            "Home",
            "Image Processing",
            "Image Segmentation",
            "Feature Extraction",
            "Face Detection",
            "Object Detection",
            "Motion Detection",
            "Object Tracking",
            "OCR Detection"
        ],
        label_visibility="collapsed"
    )

    st.sidebar.markdown("---")

    st.sidebar.markdown(
        """
        <div class="sidebar-status">
            <span class="status-dot"></span>
            System Interface Active
        </div>
        """,
        unsafe_allow_html=True
    )

    st.sidebar.caption(
        "AI Smart Surveillance System | Python & OpenCV"
    )

    # Page routing

    if menu == "Home":

        home_page()

    elif menu == "Image Processing":

        image_processing_page()

    elif menu == "Image Segmentation":

        image_segmentation_page()

    elif menu == "Feature Extraction":

        feature_extraction_page()

    elif menu == "Face Detection":

        face_detection_page()

    elif menu == "Object Detection":

        object_detection_page()

    elif menu == "Motion Detection":

        motion_detection_page()

    elif menu == "Object Tracking":

        object_tracking_page()

    elif menu == "OCR Detection":

        ocr_detection_page()


# =====================================================
# APPLICATION ENTRY POINT
# =====================================================

if __name__ == "__main__":

    main()