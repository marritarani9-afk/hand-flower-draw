# Hand Gesture Flower Drawing

Draw in the air with your index finger — instead of a plain line, your
trail is made of small flowers, using your webcam.

No dataset needed. This uses **MediaPipe Hands**, a free pretrained hand
landmark model, plus **OpenCV** for the webcam feed and drawing. All the
drawing logic (finger tracking → flower stamping) is plain Python you can
read and edit — nothing here is AI-generated at runtime.

## Setup in VS Code

1. Open this folder in VS Code (`File > Open Folder...`).
2. Open a terminal inside VS Code: `` Terminal > New Terminal ``.
3. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate      # on Windows: venv\Scripts\activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Run it:
   ```bash
   python flower_draw.py
   ```
6. A webcam window titled "Hand Gesture Flower Drawing" opens.
   - Hold up **only your index finger** to draw. Move it around like a
     pen — a trail of little flowers appears where your fingertip goes.
   - Hold up **index + middle finger together** to move without drawing
     (lift your "pen" to reposition, e.g. before writing the next letter).
   - Press **c** to clear the canvas.
   - Press **s** to save your drawing as `flower_drawing_output.png`
     (saved in this same folder).
   - Press **q** to quit.

## Writing letters/your name

Air-writing takes a bit of practice since there's no physical surface to
rest your hand on. Tips:
- Keep your hand roughly the same distance from the camera the whole time.
- Move slowly and lift (index+middle mode) between letters, the same way
  you'd lift a pen between strokes.
- If flowers look too sparse/dense along your strokes, adjust
  `MIN_STAMP_DISTANCE` in `flower_draw.py` (smaller = denser trail).

## Customizing the flowers

Everything about how a flower looks lives in the `draw_flower()` function
and the `CONFIG` section at the top of `flower_draw.py`:
- `PETAL_COLORS` — list of BGR colors flowers are randomly picked from.
- `PETAL_COUNT` — how many petals each flower has.
- `FLOWER_SIZE_RANGE` — min/max flower radius, for size variety.
- `SMOOTHING` — how much the fingertip position is smoothed (reduces jitter).

## Troubleshooting

- **Webcam doesn't open**: try changing `CAM_INDEX = 0` to `1` in the
  config section (common if you have more than one camera, e.g. a laptop
  cam plus an external one).
- **Hand not detected reliably**: make sure your hand is well lit and
  fully in frame; MediaPipe's detector struggles with strong backlight.
- **mediapipe install fails**: mediapipe currently supports Python 3.9–3.12
  on most platforms — check your Python version with `python3 --version`.
