import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cv2

from app.utils.cv_utils import (
    resize_image,
    convert_to_grayscale,
    apply_gaussian_blur,
    detect_edges,
    load_face_detector,
    detect_faces,
    draw_faces
)


camera = cv2.VideoCapture(0)

face_detector = load_face_detector()

while True:

    success, frame = camera.read()

    if not success:
        break

    frame = resize_image(frame)

    gray = convert_to_grayscale(frame)

    blurred = apply_gaussian_blur(gray)

    edges = detect_edges(blurred)

    faces = detect_faces(gray, face_detector)

    output = draw_faces(frame.copy(), faces)

    cv2.imshow("Original", frame)

    cv2.imshow("Gray", gray)

    cv2.imshow("Blur", blurred)

    cv2.imshow("Edges", edges)

    cv2.imshow("Face Detection", output)

    key = cv2.waitKey(1)

    if key == ord("q"):
        break


camera.release()

cv2.destroyAllWindows()