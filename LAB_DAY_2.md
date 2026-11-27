# Lab session 2: the robot types "hello world" with computer vision

## Safety

- **Emergency stop = switch off the robot's power.** The arm drops, so keep a hand near it.
- **Hold the arm before pressing `t` (limp).**
- **Keys like `t`, `p`, `c` only work after you click on the OpenCV picture window**, not in the terminal.
- Only one program talks to the robot at a time. Quit one (`q`) before starting the next.

## Before you leave home

1. **Turn key repeat off** on your Mac: System Settings → Keyboard → **Key repeat rate → Off**. This fixes the "hhhhello" problem.
2. Open **TextEdit** with a new empty document. The robot types into it.
3. Charge the laptop and phone (you'll record the video on the phone).

## 1. Connect (5 min)

Every command runs from the project folder:

```bash
cd ~/Developer/MyRobot
```

Plug in the robot's power and USB. Find the robot's port:

```bash
ls /dev/tty.usb*
```

If the name is different from `PORT` in `Python/config.py`, copy it in, keeping the quotes.

Find the camera number (the C270 shows the arm's view):

```bash
uv run python Python/camera.py --list
```

If it isn't `0`, put the number into `CAMERA_INDEX` in `config.py`.

Check that config and IK still work. It must end with `Self-test passed.`:

```bash
uv run python Python/kinematics.py
```

## 1b. Measure the arm (10 min, do it before step 3)

Use a ruler or calliper. Measure from the **centre of one joint's axle to the centre of the next one**, not along the plastic edges.

| In `config.py` | From | To |
|---|---|---|
| `D1` | where the robot's base sits on the table | the shoulder axle (joint 2) |
| `A2` | the shoulder axle (joint 2) | the elbow axle (joint 3) |
| `A3` | the elbow axle (joint 3) | the wrist axle (joint 4) |
| `STYLUS_LENGTH` | the wrist axle (joint 4) | the stylus tip, measured along the stylus |

Type the numbers into `config.py` (with `.0`, e.g. `A3 = 94.5`) and save with Cmd+S. Then run the self-test again: it must still end with `Self-test passed.`

**If the stylus tip is not in line with the forearm** (it sticks out sideways or downward), the model can't describe that. Write down how far off it is. The touch calibration absorbs most of that error.

After changing any length, steps 2 and 3 **must** be done again. `type_text.py` refuses to run with old calibration data and tells you so.

## 2. Choose the scan pose (5 min)

Put the keyboard in front of the robot, where it was last time.

```bash
uv run python Python/calibrate.py scan
```

- Hold the arm, press `t` (limp), and move the camera by hand until **H E L O W R D and the space bar** are all in the picture, as big as possible.
- Press `t` (hold), then `p` (save). Then `q`.

**From now on, don't move the robot or the table.** If either one moves, redo steps 2 and 3. (The keyboard itself may slide on the table later: the vision finds the keys again.)

## 3. Touch calibration (15 min)

This finds **where the camera is** (its position and angle in robot mm). The lens itself is already calibrated from the checkerboard (`camera_intrinsics.json`). With both, every pixel becomes a ray from the camera, and the ray hits the keytops at one (x, y, z) (the pinhole model).

```bash
uv run python Python/calibrate.py touch
```

Do this for **6–8 keys spread far apart**: Q, P, Z, M, both ends of the space bar, and G.

1. Click the centre of the key in the photo (a red cross appears).
2. Hold the arm, press `t` (limp), and put the stylus tip on that key by hand. Press `t` again (hold). The stylus turns to point straight down, 3 mm above where it was.
3. Fine-tune with `w`/`s` (away from / toward the base), `a`/`d` (your left/right), and `r`/`f` (up/down). Use `[` `]` to change the step size. Stop when the tip **just touches** the key without pressing it.
4. Press **Enter** to record the point. The stylus lifts 15 mm.

After 6–8 points, press `c`. Read the result:

- `pinhole error: rms` **under 3 mm** is good. If it's over 5 mm, press `q` and redo the touches more carefully.
- `camera position` should look sensible: the camera is roughly above the robot, z around 80–200 mm.

Then check how well each model predicts a key it was **not** given (1 min, no robot needed):

```bash
uv run python Python/pinhole.py
```

It leaves out each touched point in turn and asks both models to predict it. Under about 5 mm on the `leave-one-out rms` line is good. Write the two numbers down for the report.

## 4. Dry run: computer vision only, robot doesn't type (2 min)

```bash
uv run python Python/type_text.py --dry-run
```

It takes a photo, reads the letters, and prints a plan. Check:

- `read N letters, M agree with the layout`: M should be **at least 10**.
- Every key says **OK** (not UNREACHABLE).
- `other model differs by` is **under 5 mm** for every key. The pinhole model and the homography must agree. If they don't, one of the touches was bad: redo step 3.
- Ignore the yellow `UserWarning` lines from torch. They are EasyOCR loading.
- Open `Python/captures/plan_overlay.png`. Green dots are letters it read and trusted, red dots are misreads it threw away, and **yellow circles must sit on H E L O W R D and the space bar.**

## 5. Hover test: the robot points at each key but doesn't press (3 min)

```bash
uv run python Python/type_text.py --hover
```

Answer `y`. The stylus stops 6 mm above each key, and you press Enter for the next one.

- **All keys centred:** go to step 6.
- **All off in the same direction:** set `KEY_OFFSET_X` (+ = away from the robot) or `KEY_OFFSET_Y` (+ = the robot's left) in `config.py`, in mm, for example `KEY_OFFSET_Y = 4.0`. Run the hover test again.
- **Only one or two keys off:** redo step 3 with more points near those keys.

## 6. Type it, and film it (2 min)

Start recording on your phone, with the robot **and** the TextEdit screen in view.

```bash
uv run python Python/type_text.py
```

Answer `y`, then **click into the TextEdit window within 5 seconds.** The robot types `HELLO WORLD`.

To type something else: `--text "dtu"`.

## If something goes wrong

| Problem | Fix |
|---|---|
| `Could not open /dev/tty...` | Robot power on? USB in? Is `PORT` in config.py right (step 1)? |
| `Could not open camera` | Wrong `CAMERA_INDEX` (step 1). Allow camera access for Terminal in System Settings → Privacy & Security → Camera. |
| `only N letters were read` | Too dark or too far. Turn on more light, or redo the scan pose closer. If letters look much bigger or smaller than before, change `LETTER_MIN_HEIGHT` / `LETTER_MAX_HEIGHT` (pixels). |
| A yellow circle is on the wrong key | Redo the scan pose so more letters are visible, then run the dry run again. |
| `UNREACHABLE` | Move the keyboard closer to the robot, then redo steps 2–3. |
| A key doesn't register | Increase `PRESS_DEPTH` from 9 to 11. |
| Double letters | Key repeat isn't off (see "Before you leave home"). |
| `servo N: overload` | The stylus pushed into something hard. Switch the power off and on, then start again from step 1. |
| Hover is off with the pinhole model but the homography looked better in `pinhole.py` | Add `--homography` to steps 4–6 to use the homography instead |
| `camera_intrinsics.json is for ... photos` | `CAMERA_WIDTH/HEIGHT` in config.py must stay 1280×720 (the checkerboard photos' size) |
| Vision fails completely | Fallback: `uv run python Python/type_text.py --click` (you click each key once in the photo, the robot does the rest). Use this only for a backup video. CV is the requirement. |

## Optional, for the report: the pure hand-eye result

```bash
uv run python Python/pinhole.py handeye
```

This solves the camera mount from the 21 checkerboard photos of 19 Nov (`cv2.calibrateHandEye`). Tested on 27 Nov, it predicts the touched keys only to about 12 mm, which is too far off with keys 19 mm apart. The reason: the 21 poses were very similar, and the FK model uses an unmeasured `STYLUS_LENGTH`. That's why the camera pose comes from PnP on the touched points instead.

The old code is untouched in `Python_backup_2026-11-26/`.
