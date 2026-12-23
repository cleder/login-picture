"""Recognize my face."""

import pathlib
import sys
import time
from collections.abc import Callable
from functools import partial
from multiprocessing import cpu_count
from multiprocessing.pool import Pool

import cv2
import face_recognition
from numpy import ndarray

from login_picture.gallery import Gallery, default_path
from login_picture.session import RecognitionSession

__all__ = [
    "CAMERA_TIMEOUT",
    "DETECTION_METHOD",
    "ENROLMENT_THRESHOLD",
    "QUIT_KEYS",
    "WARM_UP_FRAMES",
    "capture_and_display",
    "choose_check",
    "create_window",
    "detect_face",
    "encode_faces",
    "enrol_face",
    "get_camera_capture",
    "get_face_detector",
    "get_max_workers",
    "recognize",
    "recognize_face",
    "watch_camera",
]

DETECTION_METHOD = "cnn"
WARM_UP_FRAMES = 10
CAMERA_TIMEOUT = 3.0
# below this many encodings, faces are enrolled instead of recognized
ENROLMENT_THRESHOLD = 20
QUIT_KEYS = (27, ord("q"))  # Esc or q


def create_window() -> str:
    """Create an output window and set it to full screen."""
    window_name = "Recognize me"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
    return window_name


def get_camera_capture(
    camera: int = 0,
    ratio: float = 3,
) -> tuple[cv2.VideoCapture, int]:
    """Define a video capture object."""
    vid = cv2.VideoCapture(camera)
    # set the resolution to the maximum value
    vid.set(cv2.CAP_PROP_FRAME_WIDTH, 10_000)
    vid.set(cv2.CAP_PROP_FRAME_HEIGHT, 10_000)
    w: int = vid.get(cv2.CAP_PROP_FRAME_WIDTH)
    h: int = vid.get(cv2.CAP_PROP_FRAME_HEIGHT)
    return vid, int(min(w, h) / ratio)


def get_face_detector(min_size: int) -> Callable[[ndarray], ndarray]:
    """Create a face detection classifier and return a detection function."""
    datapath = (  # noqa: ECE001
        pathlib.Path(__file__).resolve().parent
        / "data"
        / "haarcascade_frontalface_default.xml"
    )
    haar_face_cascade = cv2.CascadeClassifier(str(datapath))
    return partial(
        haar_face_cascade.detectMultiScale,
        scaleFactor=1.1,
        minNeighbors=3,
        minSize=(min_size, min_size),
    )


def detect_face(
    flipped: ndarray,
    detector: Callable[[ndarray], ndarray],
    skip: bool = False,
) -> tuple[bool, ndarray]:
    """Detect faces in an image and draw a bounding box around them."""
    gray = cv2.cvtColor(flipped, cv2.COLOR_BGR2GRAY)
    detected = False
    faces = detector(gray)
    rectangle_color = (0, 0, 255) if skip else (0, 255, 0)
    for x, y, w, h in faces:
        cv2.rectangle(
            img=flipped,
            pt1=(x, y),
            pt2=(x + w, y + h),
            color=rectangle_color,
            thickness=3,
        )
        text_size, _ = cv2.getTextSize(f"Face {w}x{h}", cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        cv2.rectangle(
            img=flipped,
            pt1=(x, y - text_size[1]),
            pt2=(x + text_size[0], y),
            color=(255, 255, 255),
            thickness=cv2.FILLED,
        )
        cv2.putText(
            img=flipped,
            text=f"Face {w}x{h}",
            org=(x, y),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1,
            color=(0, 0, 0),
            thickness=2,
        )
        detected = len(faces) == 1

    return detected, flipped


def encode_faces(frame: ndarray) -> list[ndarray]:
    """Return one encoding for each face in the frame."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes = face_recognition.face_locations(rgb, model=DETECTION_METHOD)
    return face_recognition.face_encodings(rgb, boxes, model="large")


def recognize_face(
    data: tuple[ndarray, ...],
    frame: ndarray,
) -> tuple[int, list[ndarray]]:
    """
    Recognize a face in an image.

    Return the number of matches and the encodings.
    """
    encodings = encode_faces(frame)
    # loop over the facial embeddings
    matches = []
    for encoding in encodings:
        # attempt to match each face in the input image to our known encodings
        # tolerance: How much distance between faces to consider it a match.
        # Lower is more strict. 0.6 is typical best performance.
        matches = face_recognition.compare_faces(
            known_face_encodings=data,
            face_encoding_to_check=encoding,
            tolerance=0.4,
        )
    return len([m for m in matches if m]), encodings


def enrol_face(frame: ndarray) -> tuple[int, list[ndarray]]:
    """
    Accept any face, as long as it is the only one in the frame.

    Return 1 for an accepted frame, 0 otherwise, and the encodings.
    """
    _, encodings = recognize_face((), frame)
    return int(len(encodings) == 1), encodings


def choose_check(
    known: tuple[ndarray, ...],
    capture_count: int,
) -> Callable[[ndarray], tuple[int, list[ndarray]]] | None:
    """
    Choose between recognition and enrolment.

    Enrolment accepts any face, so it is only for a new gallery: ``None`` means
    there are plenty of captures but too few encodings to do either safely.
    """
    if len(known) >= ENROLMENT_THRESHOLD:
        return partial(recognize_face, known)
    if capture_count < ENROLMENT_THRESHOLD:
        return enrol_face
    return None


def get_max_workers() -> int:
    """
    Get the maximum number of workers for the ProcessPoolExecutor.

    Only use half of the reported CPUs x86_64 CPUs report 2 threads per core.
    The upper limit is 32 workers.
    """
    return min(max((cpu_count() // 2) - 1, 1), 32)


def capture_and_display(
    vid: cv2.VideoCapture,
    window_name: str,
    detector: Callable[[ndarray], ndarray],
    skip: bool,
) -> tuple[bool, ndarray | None]:
    """
    Capture a frame from the camera and display it.

    Return whether the camera delivered a frame, and that frame if it shows a
    face that is worth checking.
    """
    ret, frame = vid.read()
    if not ret:
        time.sleep(0.1)
        return False, None
    frame.flags.writeable = False
    # Flip the frame so that it is the mirror view
    detected, flipped = detect_face(cv2.flip(frame, 1), detector, skip)
    cv2.imshow(window_name, flipped)
    return True, frame if detected and not skip else None


def watch_camera(
    vid: cv2.VideoCapture,
    window_name: str,
    detector: Callable[[ndarray], ndarray],
    session: RecognitionSession,
) -> None:
    """Feed camera frames to the session until it finishes or the user quits."""
    frame_count = 0
    last_frame_at = time.monotonic()
    while not session.finished:
        # the first frames are skipped to allow the camera to adjust
        delivered, face = capture_and_display(
            vid, window_name, detector, skip=frame_count < WARM_UP_FRAMES
        )
        if delivered:
            frame_count += 1
            last_frame_at = time.monotonic()
        elif time.monotonic() - last_frame_at >= CAMERA_TIMEOUT:
            sys.exit("The camera stopped delivering frames.")
        session.advance(face)
        if cv2.waitKey(30) & 0xFF in QUIT_KEYS:
            return


def recognize(camera: int = 0) -> None:
    """Save pictures of your face, enrolling it first if it is not yet known."""
    gallery = Gallery(default_path(), DETECTION_METHOD)
    check = choose_check(gallery.known_encodings(), gallery.capture_count())
    if check is None:
        sys.exit("Too few encodings. Run `login-picture encode` first.")
    vid, min_size = get_camera_capture(camera=camera)
    if not vid.isOpened():
        sys.exit(f"Camera {camera} could not be opened.")
    try:
        with Pool(processes=get_max_workers()) as pool:
            session = RecognitionSession(
                start_check=lambda frame: pool.apply_async(check, (frame,)),
                save=gallery.add,
                max_checks=get_max_workers() + 1,
            )
            watch_camera(vid, create_window(), get_face_detector(min_size), session)
    finally:
        vid.release()
        cv2.destroyAllWindows()
