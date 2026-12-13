"""data_portrait: your webcam as a black-and-white "data sculpture".

Keys (click the video window first):
    b  learn the background (step out of the picture, then press it)
    r  start / stop recording
    q  quit
"""
import math
import os
import random

import cv2
import numpy as np

W, H = 540, 960              # size of the output picture (tall, like a phone)
CELL = 5                     # size of one small block, in pixels
BLUE = (255, 60, 10)         # OpenCV colours are (blue, green, red)
GREY = (90, 90, 90)
WHITE = (235, 235, 235)


def crop_tall(frame):
    """Cut a tall 9:16 piece out of the middle of the camera picture."""
    h, w = frame.shape[:2]
    new_w = min(w, h * 9 // 16)
    x = (w - new_w) // 2
    return cv2.resize(frame[:, x:x + new_w], (W, H))


def find_person(img, background):
    """A mask that is 1 where you are and 0 everywhere else."""
    if background is None:   # no background learned yet: keep a soft oval in the middle
        mask = np.zeros((H, W), np.uint8)
        cv2.ellipse(mask, (W // 2, H // 2), (W * 2 // 5, H * 2 // 5), 0, 0, 360, 255, -1)
    else:                    # keep the pixels that changed compared with the empty room
        diff = cv2.absdiff(img, background).max(axis=2)
        mask = np.where(diff > 28, 255, 0).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    return cv2.GaussianBlur(mask, (21, 21), 0) / 255.0


def make_blocks(grey):
    """Rebuild the picture out of small separate blocks."""
    small = cv2.resize(grey, (W // CELL, H // CELL), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)
    big[::CELL, :] = 0       # black gaps between the rows...
    big[:, ::CELL] //= 3     # ...and dimmer gaps between the columns
    return big


def glitch(pic, rng):
    """Copy a few random rectangles a little to the side, and smear some rows."""
    for _ in range(30):
        w, h = rng.randint(30, 120), rng.randint(15, 80)
        x, y = rng.randint(60, W - w - 60), rng.randint(100, H - h - 100)
        dx = rng.randint(-60, 60)
        pic[y:y + h, x + dx:x + dx + w] = pic[y:y + h, x:x + w].copy()
    for _ in range(22):
        y, x = rng.randint(150, H - 150), rng.randint(W // 2, W * 3 // 4)
        h = rng.randint(3, 18)
        pic[y:y + h, x:] = pic[y:y + h, x:x + 1]     # stretch one column to the edge


def draw_box(out, t):
    """A see-through 3D box that slowly turns from side to side."""
    turn = math.sin(t * 0.4) * 0.35 + 0.6
    corners = []
    for y in (-1, 1):
        for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            rx = x * math.cos(turn) - z * math.sin(turn)
            rz = x * math.sin(turn) + z * math.cos(turn)
            far = 1 / (1 + rz * 0.12)                # far corners look smaller
            corners.append((int(W / 2 + rx * 190 * far), int(H / 2 + y * 340 * far)))
    for i in range(4):
        for a, b in ((i, (i + 1) % 4), (i + 4, (i + 1) % 4 + 4), (i, i + 4)):
            cv2.line(out, corners[a], corners[b], GREY, 1, cv2.LINE_AA)


class Portrait:
    def __init__(self):
        self.background = None
        self.points = None       # the spots we are following
        self.old_grey = None
        self.count = 0
        self.wave = [0.0] * 200

    def render(self, frame):
        img = crop_tall(frame)
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = find_person(img, self.background)

        sharp = cv2.createCLAHE(2.5, (8, 8)).apply(grey)          # more local contrast
        dark = (255 * (sharp / 255.0) ** 1.6 * mask).astype(np.uint8)
        pic = make_blocks(dark)
        # a new glitch pattern only every 8 frames, so it doesn't flicker too much
        glitch(pic, random.Random(self.count // 3))
        out = cv2.cvtColor(pic, cv2.COLOR_GRAY2BGR)
        draw_box(out, self.count / 30)
        self.follow_points(out, grey, mask)
        self.draw_readouts(out, grey)

        self.old_grey = grey
        self.count += 1
        return out

    def follow_points(self, out, grey, mask):
        # every 45 frames pick new corners on you; in between, track the old ones
        if self.points is None or len(self.points) < 4 or self.count % 45 == 0:
            where = np.where(mask > 0.5, 255, 0).astype(np.uint8)
            self.points = cv2.goodFeaturesToTrack(grey, 7, 0.02, 70, mask=where)
        else:
            moved, ok, _ = cv2.calcOpticalFlowPyrLK(self.old_grey, grey, self.points, None)
            self.points = moved[ok[:, 0] == 1].reshape(-1, 1, 2)
        if self.points is None or len(self.points) == 0:
            return
        spots = [(int(p[0][0]), int(p[0][1])) for p in self.points]
        for a, b in zip(spots, spots[1:]):
            cv2.line(out, a, b, WHITE, 1, cv2.LINE_AA)
        for i, (x, y) in enumerate(spots):
            cv2.ellipse(out, (x, y), (9, 4 + i % 3 * 3), 0, 0, 360, BLUE, -1, cv2.LINE_AA)
            cv2.putText(out, str(408200 + i * 17 + self.count // 45), (x + 6, y - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, WHITE, 1, cv2.LINE_AA)

    def draw_readouts(self, out, grey):
        rng = random.Random(self.count // 12)
        for i in range(6):
            cv2.putText(out, str(rng.randint(100000, 999999)), (30, 40 + i * 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (170, 170, 170), 1, cv2.LINE_AA)
        moving = 0.0 if self.old_grey is None else float(cv2.absdiff(grey, self.old_grey).mean())
        self.wave = self.wave[1:] + [min(moving * 4, 25) * (1 if self.count % 2 else -1)]
        cv2.rectangle(out, (40, H - 100), (W - 40, H - 30), GREY, 1)
        line = [[60 + i * 2, int(H - 65 + v)] for i, v in enumerate(self.wave)]
        cv2.polylines(out, [np.array(line, np.int32)], False, WHITE, 1, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if not cap.isOpened():
        print("Could not open the camera.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    art, writer = Portrait(), None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)               # mirror view
        out = art.render(frame)
        if writer:
            writer.write(out)
        cv2.imshow("data portrait", out)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            art.background = crop_tall(frame).copy()
            print("Background learned.")
        if key == ord("r"):
            if writer:
                writer.release()
                writer = None
                print("Saved portrait.mp4")
            else:
                writer = cv2.VideoWriter("portrait.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H))
                print("Recording...")
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
