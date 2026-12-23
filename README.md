# Login Picture

python script that takes a picture from you webcam when it detects or recognizes
a face.
![Timelapse](https://raw.githubusercontent.com/cleder/login-picture/main/timelapse.gif)

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first.
The dependencies are declared in `pyproject.toml`.

### Linux

Execute the installation script with `./install.sh`. This will run `uv sync` and
create the executable bash scripts `capture-login.sh` and `recognize-login.sh`
in your home directory. You can run either as a
[startup script](https://www.howtogeek.com/686952/how-to-manage-startup-programs-on-ubuntu-linux/)
to take your photo whenever you login.

### Windows

Run `install.cmd`, then create a shortcut to `takepicture.cmd` on your Desktop.
You can run this shortcut
[on startup](https://superuser.com/questions/954950/run-a-script-on-start-up-on-windows-10)
to take a photo when you login.

### Commands

- `login-picture capture`: show the camera and save a picture of a face
- `login-picture recognize`: save a picture once your face is recognized
- `login-picture encode`: compute the missing face encodings
- `login-picture stealth`: save a picture without any interaction

Prefix them with `uv run`, for example `uv run login-picture capture`. Use
`--camera` to select another camera.

### Face detection

The script `capture-login.sh` will terminate and write a picture of you into the
directory `~/Pictures/login-capture` once it detected a face looking into the
webcam.

### Face recognition

#### Required libraries for ubuntu

```sh
sudo apt-get install build-essential cmake libopenblas-dev liblapack-dev libx11-dev libgtk-3-dev
```

#### Training

Once you have captured a decent amount of pictures you can compute face
embedding vectors for your images with `uv run login-picture encode`. This will
write an encoding file next to the original captured image of your face with the
extension `.cnn-encoded.pickle`. No embeddings will be written for pictures
where more than one face was detected.

#### Recognize your face on login

Test the recognizer with `uv run login-picture recognize` and see how it
performs. It will save the recognized image along with the embedding once your
face was recognized. You may want to fine tune the `tolerance` parameter in
`src/login_picture/recognize.py`.

Run `recognize-login.sh` on startup. It saves up to four pictures with their
encodings, at least one second apart, into `~/Pictures/login-capture/`, to be
used for future recognitions. The window closes after the fourth picture, five
seconds after the first match, or after 30 seconds without a match. Press `Esc`
or `q` to close it earlier.

The face recognition will run in separate processes, to not slow down the main
window.

### Background

I used [howdy](https://github.com/boltgolt/howdy) to have a facial recognition
login. With this tool you can capture a picture on every login which can be used
to train the howdy models. It may also be fun to
[create a video how you look over time](https://www.youtube.com/watch?v=wAIZ36GI4p8)

#### Create time lapse of your pictures

I used [Face-Alignment](https://github.com/SajjadAemmi/Face-Alignment) as a
preprocessor.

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
