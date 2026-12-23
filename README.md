# Login Picture

python script that takes a picture from you webcam when it detects or recognizes
a face.
![Timelapse](https://raw.githubusercontent.com/cleder/login-picture/main/timelapse.gif)

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first.
The dependencies are declared in `pyproject.toml`.

### Linux

Execute the installation script with `./install.sh`. This will run `uv sync` and
create the executable bash script `recognize-login.sh` in your home directory.
You can run it as a
[startup script](https://www.howtogeek.com/686952/how-to-manage-startup-programs-on-ubuntu-linux/)
to take your photo whenever you login.

### macOS

This is untested on a Mac.

You need macOS 15 or newer for the prebuilt OpenCV. `dlib` is built from
source, so install the build tools first:

```sh
xcode-select --install
brew install cmake
```

Execute `./install.sh`. This will run `uv sync` and create
`recognize-login.command` in your home directory. Run it once by hand and allow
Terminal to use the camera. Then add it under **System Settings → General →
Login Items & Extensions → Open at Login**. A Terminal window opens with it at
each login.

If it picks the wrong camera, such as an iPhone, add `--camera=1` to the command
in the script.

### Windows

Run `install.cmd`, then create a shortcut to `takepicture.cmd` on your Desktop.
You can run this shortcut
[on startup](https://superuser.com/questions/954950/run-a-script-on-start-up-on-windows-10)
to take a photo when you login.

### Commands

- `login-picture recognize`: save pictures of your face
- `login-picture encode`: compute the missing face encodings
- `login-picture align`: write aligned copies of your captures

`recognize` saves pictures in which you face the camera. The box around your
face turns orange when you look away. If you never face the camera, it saves the
picture that looked away the least. While it is still learning your face (fewer
than 20 encodings) it saves pictures at any angle.

Prefix them with `uv run`, for example `uv run login-picture recognize`. Use
`--camera` to select another camera.

### Face recognition

#### Required libraries for ubuntu

```sh
sudo apt-get install build-essential cmake libopenblas-dev liblapack-dev libx11-dev libgtk-3-dev
```

#### Enrolment

While there are fewer than 20 pictures and encodings, `recognize` saves pictures
whenever exactly one face is in view, up to four per run. It does not check
whose face it is, so make sure it is yours during the first five logins or so.

#### When do I need to run `encode`?

Normally never. An encoding is the numeric description of the face in a
picture, which `recognize` compares new frames against. Every picture that
`recognize` saves gets its encoding at the same time, both during the first
logins and afterwards.

You only need `encode` for pictures that have no encoding, for example when

- you copied pictures into `~/Pictures/login-capture/` yourself
- you have pictures from an older version, without encodings
- encodings were deleted or are damaged

As long as there are at least 20 usable encodings, `recognize` works without
them; running `encode` only adds them as references. If there are 20 or more
pictures but fewer than 20 usable encodings, `recognize` stops with
`Too few encodings. Run login-picture encode first.` It does not fall back to
accepting any face, because your gallery is no longer new.

```sh
uv run login-picture encode
```

This goes through every picture that needs an encoding and prints what it did
with each one. It can take several seconds per picture. You can stop it with
Ctrl+C and run it again later; it carries on with the pictures that are left.

Each encoding is written next to its picture with the extension
`.cnn-encoded.pickle`. Damaged encodings are rebuilt. A picture without exactly
one face gets a `.cnn-noface` marker and is not tried again; delete the marker
to have it tried once more.

If `recognize` still reports too few encodings after `encode`, the pictures do
not show a single face often enough. Move the pictures out of
`~/Pictures/login-capture/` to start over with a new gallery.

Deleting a picture also removes its encoding from recognition.

#### Recognize your face on login

From 20 encodings on, `recognize` only saves pictures of a face it recognizes.
Test it with `uv run login-picture recognize` and see how it performs. You may
want to fine tune the `tolerance` parameter in
`src/login_picture/check.py`.

Run `recognize-login.sh` (`recognize-login.command` on macOS) on startup. It
saves up to four pictures with their encodings, at least one second apart, into
`~/Pictures/login-capture/`, to be used for future recognitions. The window
closes after the fourth picture, five seconds after the first one, or after 30
seconds without one. Press `Esc` or `q` to close it earlier.

If the camera given with `--camera` is not responding, the nearest other colour
camera is used instead.

The face recognition will run in separate processes, to not slow down the main
window.

### Face detection

Live frames are searched with
[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet),
licensed under MIT. `encode` and `align` use the slower CNN detector of
`face_recognition`.

### Background

I used [howdy](https://github.com/boltgolt/howdy) to have a facial recognition
login. With this tool you can capture a picture on every login which can be used
to train the howdy models. It may also be fun to
[create a video how you look over time](https://www.youtube.com/watch?v=wAIZ36GI4p8)

#### Create time lapse of your pictures

First align your captures, so that the face is in the same place in every
picture:

```sh
uv run login-picture align
```

The aligned copies are written to `~/Pictures/login-capture-aligned/`, or to the
directory given with `--output`. Captures that are already aligned are skipped.
Your captures are not changed.

One output directory holds one kind of background. Use `--background blur` or
`--background remove` to blur the background or to replace it with black. Those
copies go to `login-capture-aligned-blur/` and `login-capture-aligned-remove/`.
The person is found with the
[PP-HumanSeg](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg)
model, licensed under Apache 2.0.

Use `--max-angle 0.12` to leave out faces that look away from the camera. A
smaller number is stricter. These copies go to their own directory, such as
`login-capture-aligned-angle0.12/`.

##### Animated GIF with imagemagic

The images were resized and converted to gray-scale with the `convert` command
of imagemagick:

```text
find /path/to/input/ -iname '*.jpg' -exec convert \{} -verbose -colorspace Gray -set filename:base "%[basename]" -resize 256\> "/path/to/output/%[filename:base].jpg" \;
```

Afterwards you can create an animated GIF in the `/path/to/output/` directory
with:

```text
 convert -delay 15 -loop 0 *.jpg timelapse.gif
```

##### Video with ffmpeg

Alternatively you can create a video with ffmpeg:

```text
ffmpeg -framerate 5 -pattern_type glob -i '*.jpg' -c:v libx264 -r 30 -vf format=gray,scale=256:256 output.mp4
```
