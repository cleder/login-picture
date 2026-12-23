"""Compute the face encodings for images."""

import pathlib
import pickle

import cv2
import face_recognition

from login_picture.recognize import DETECTION_METHOD, get_image_path

__all__ = ["encode"]


def encode() -> None:
    """Write the missing encoding for every captured picture."""
    path = get_image_path()
    jpg_files = path.glob("*.jpg")
    for picture in jpg_files:
        fname = f"{picture}.{DETECTION_METHOD}-encoded.pickle"
        if pathlib.Path(fname).exists():
            print(f"Encoding for {picture} exists.")
            continue
        print(picture)
        image = cv2.imread(str(picture))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # detect the (x, y)-coordinates of the bounding boxes
        # corresponding to each face in the input image
        boxes = face_recognition.face_locations(rgb, model=DETECTION_METHOD)
        if len(boxes) != 1:
            # skip this image when multiple face where detected
            print(f"Multiple or no faces detected in {picture}.")
            continue
        encodings = face_recognition.face_encodings(rgb, boxes, model="large")
        with open(fname, "wb") as encoded:
            encoded.write(pickle.dumps(encodings[0]))
