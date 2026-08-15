"""
Hand-Gesture Flower Drawing
----------------------------
Draw in the air using your index finger. Instead of a plain line, every
stroke leaves behind a trail of small flowers.

Controls (keyboard, while the webcam window is focused):
    c  -> clear the canvas
    s  -> save the current drawing as a PNG (flower_drawing_output.png)
    q  -> quit

Gestures:
    Only INDEX finger up            -> Draw mode (stamps flowers)
    INDEX + MIDDLE fingers up       -> Hover mode (move without drawing)
    Anything else                   -> Idle (no drawing, no trail reset)

No dataset or pretrained custom model is needed. MediaPipe Hands ships
with its own pretrained hand-landmark model, so this whole project is
just: detect landmarks -> read finger positions -> draw shapes with
OpenCV. Everything below is plain, editable Python.
"""

import math
import random
import time

import cv2
import mediapipe as mp
import numpy as np

# --------------------------------------------------------------------------
# CONFIG - tweak these to change how the drawing looks/behaves
# --------------------------------------------------------------------------
CAM_INDEX = 0                 # change if you have multiple webcams
FRAME_W, FRAME_H = 1280, 720

MIN_STAMP_DISTANCE = 18        # min pixel distance between two flowers on a stroke
FLOWER_SIZE_RANGE = (10, 16)    # radius range for petals, gives organic variety
PETAL_COUNT = 5                 # number of petals per flower

# Pastel flower color palette (BGR because OpenCV uses BGR, not RGB)
PETAL_COLORS = [
    (203, 192, 255),   # pink
    (221, 160, 221),   # plum / light purple
    (180, 105, 255),   # hot pink
    (230, 216, 173),   # light blue-ish lilac
    (147, 20, 255),    # deep pink
]
CENTER_COLOR = (0, 215, 255)   # golden yellow flower center

SMOOTHING = 0.35   # 0 = no smoothing (jittery), 1 = frozen. 0.3-0.5 feels natural

# --------------------------------------------------------------------------
# MediaPipe setup
# --------------------------------------------------------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

# Landmark indices we care about (see MediaPipe hand landmark diagram)
TIP_IDS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
PIP_IDS = {"thumb": 2, "index": 6, "middle": 10, "ring": 14, "pinky": 18}


def fingers_up(landmarks, handedness_label):
    """Return dict {finger_name: True/False} for whether each finger is extended."""
    up = {}
    # Thumb: compare x instead of y since it moves sideways, and direction
    # depends on whether it's the left or right hand in the mirrored frame.
    if handedness_label == "Right":
        up["thumb"] = landmarks[TIP_IDS["thumb"]].x < landmarks[PIP_IDS["thumb"]].x
    else:
        up["thumb"] = landmarks[TIP_IDS["thumb"]].x > landmarks[PIP_IDS["thumb"]].x

    for name in ("index", "middle", "ring", "pinky"):
        up[name] = landmarks[TIP_IDS[name]].y < landmarks[PIP_IDS[name]].y
    return up


def draw_flower(canvas, center, size):
    """Stamp one small flower onto `canvas` at `center` (x, y)."""
    petal_color = random.choice(PETAL_COLORS)
    cx, cy = center

    for i in range(PETAL_COUNT):
        angle = (2 * math.pi / PETAL_COUNT) * i
        # petal center offset from the flower's center
        px = int(cx + size * 0.6 * math.cos(angle))
        py = int(cy + size * 0.6 * math.sin(angle))
        axis_major = int(size * 0.6)
        axis_minor = int(size * 0.35)
        rotation_deg = math.degrees(angle)
        cv2.ellipse(
            canvas,
            (px, py),
            (axis_major, axis_minor),
            rotation_deg,
            0,
            360,
            petal_color,
            -1,
            lineType=cv2.LINE_AA,
        )

    # flower center
    cv2.circle(canvas, (cx, cy), int(size * 0.35), CENTER_COLOR, -1, lineType=cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap.isOpened():
        print("Could not open webcam. Check CAM_INDEX or camera permissions.")
        return

    # Transparent-ish drawing canvas, same size as the frame, kept across frames.
    canvas = None
    prev_point = None       # last (x, y) where a flower was stamped
    smooth_point = None     # smoothed fingertip position

    prev_time = 0

    print("Flower Draw running. Press 'c' clear, 's' save, 'q' quit.")

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)  # mirror, feels natural like a mirror/webcam
        h, w, _ = frame.shape

        if canvas is None:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        mode_text = "Idle"

        if result.multi_hand_landmarks and result.multi_handedness:
            landmarks = result.multi_hand_landmarks[0].landmark
            handedness_label = result.multi_handedness[0].classification[0].label

            state = fingers_up(landmarks, handedness_label)

            index_tip = landmarks[TIP_IDS["index"]]
            x, y = int(index_tip.x * w), int(index_tip.y * h)

            # Smooth the point so the trail isn't jittery
            if smooth_point is None:
                smooth_point = (x, y)
            else:
                smooth_point = (
                    int(smooth_point[0] + (x - smooth_point[0]) * (1 - SMOOTHING)),
                    int(smooth_point[1] + (y - smooth_point[1]) * (1 - SMOOTHING)),
                )

            only_index = state["index"] and not state["middle"] and not state["ring"] and not state["pinky"]
            index_and_middle = state["index"] and state["middle"] and not state["ring"] and not state["pinky"]

            if only_index:
                mode_text = "Drawing"
                if prev_point is None:
                    draw_flower(canvas, smooth_point, random.uniform(*FLOWER_SIZE_RANGE))
                    prev_point = smooth_point
                else:
                    dist = math.hypot(smooth_point[0] - prev_point[0], smooth_point[1] - prev_point[1])
                    if dist >= MIN_STAMP_DISTANCE:
                        draw_flower(canvas, smooth_point, random.uniform(*FLOWER_SIZE_RANGE))
                        prev_point = smooth_point
            elif index_and_middle:
                mode_text = "Hover (moving, not drawing)"
                prev_point = None  # lift the "pen" so next stroke starts fresh
            else:
                prev_point = None

            # Optional: draw the hand skeleton lightly for feedback
            mp_draw.draw_landmarks(
                frame, result.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(80, 80, 80), thickness=1, circle_radius=1),
                mp_draw.DrawingSpec(color=(80, 80, 80), thickness=1),
            )
        else:
            prev_point = None
            smooth_point = None

        # Blend canvas onto frame: wherever canvas has a stamp (non-black), overlay it
        mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)

        bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        fg = cv2.bitwise_and(canvas, canvas, mask=mask)
        combined = cv2.add(bg, fg)

        # HUD text
        cur_time = time.time()
        fps = 1 / (cur_time - prev_time) if prev_time else 0
        prev_time = cur_time

        cv2.putText(combined, f"Mode: {mode_text}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(combined, "c: clear   s: save   q: quit", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(combined, f"FPS: {int(fps)}", (w - 150, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Hand Gesture Flower Drawing", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            prev_point = None
        elif key == ord('s'):
            filename = "flower_drawing_output.png"
            cv2.imwrite(filename, canvas)
            print(f"Saved drawing to {filename}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
