# Login Picture

Takes pictures of the person at the keyboard on login and recognizes its owner.

## Language

**Gallery**:
The owner's stored captures and their encodings.
_Avoid_: Store, image folder, login-capture

**Recognition session**:
One run of looking for the owner's face, from opening the camera until it has
enough matching pictures or gives up.
_Avoid_: Main loop

**Enrolment**:
Collecting the first encodings, accepting any face that is alone in the frame,
until there are enough to recognize the owner.
_Avoid_: Training, bootstrapping

**Check**:
The comparison of one frame against the stored encodings.
_Avoid_: Task, future, recognition job

**Match**:
A check that finds the owner in the frame.
_Avoid_: Hit, success

**Facing match**:
A match in which the owner's head is turned towards the camera. Where the eyes
look does not matter.
_Avoid_: Frontal match

**Capture**:
A saved picture of a face.
_Avoid_: Photo, snapshot, image

**Aligned capture**:
A copy of a capture, cropped and rotated so that the face is in the same place
in every picture.
_Avoid_: Normalized image

**Encoding**:
The numeric description of the face in one capture, used as a reference in later
checks.
_Avoid_: Embedding, pickle
