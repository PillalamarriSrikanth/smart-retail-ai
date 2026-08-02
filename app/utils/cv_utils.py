import cv2


def resize_image(image, width=640, height=480):
    """
    Resize image to a fixed size.
    """
    return cv2.resize(image, (width, height))


def convert_to_grayscale(image):
    """
    Convert BGR image to grayscale.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_gaussian_blur(image, kernel_size=(5, 5)):
    """
    Apply Gaussian Blur.
    """
    return cv2.GaussianBlur(image, kernel_size, 0)


def detect_edges(image, threshold1=100, threshold2=200):
    """
    Detect edges using Canny.
    """
    return cv2.Canny(image, threshold1, threshold2)


def load_face_detector():
    """
    Load Haar Cascade face detector.
    """
    return cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )


def detect_faces(gray_image, face_detector):
    """
    Detect faces.
    """
    faces = face_detector.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    return faces


def draw_faces(image, faces):
    """
    Draw rectangles around detected faces.
    """
    for (x, y, w, h) in faces:
        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    return image