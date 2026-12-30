# pmidi

Turn a live piano performance or a video into an MP4 with glowing bars
that rise from the keys. pmidi detects notes from the audio on your
computer, so you can use an acoustic piano without a MIDI connection.

![A landscape visible through the rising notes above the keyboard](docs/note-reveal.png)

## How to use pmidi

You'll need [Node.js 24](https://nodejs.org/) with npm, Git and Google Chrome.
Clone the project in a terminal.

```sh
git clone https://github.com/C0derTang/pmidi.git
cd pmidi
(cd web && npm ci)
```

### Try the demo

```sh
(cd web && npm run dev)
```

Open [the demo](http://localhost:5173/?demo=1) in Chrome. Scripted notes
play on a drawn keyboard without a camera, Python or model downloads.
Choose **Effects → Note reveal → Aurora** and set **Bar width** to 200%
to try the effect shown above. Press **Ctrl+C** in the terminal to stop
the demo before continuing.

### Set up note detection

For your own video or live piano, install [uv](https://docs.astral.sh/uv/)
to manage Python 3.12. Run these commands from the `pmidi` directory.

```sh
(cd server && uv sync --locked)
scripts/fetch_model.sh            # required note model, 179 MB
```

These downloads are optional. You can add any of them later and restart
the app.

```sh
scripts/fetch_pedal_model.sh      # detect sustain from audio, 172 MB
scripts/fetch_refine_model.sh     # correct notes on a second pass, 104 MB
scripts/fetch_hand_model.sh       # track hands and draw bars behind the player, 24 MB
```

### Start the app

```sh
scripts/dev.sh
```

Open [localhost:5173](http://localhost:5173) in Chrome. Keep the terminal
running while you use pmidi. Press **Ctrl+C** there to stop both servers.

1. **Choose a source.** Click **or play a recording** to open a video with
   clear piano audio and a fixed view of the keyboard. For live input,
   click **Start camera and microphone**, allow access and select your
   devices. See [iPhone setup](#using-an-iphone-as-your-camera) below.
2. **Line up the keys.** Click the near corner of the lowest key, then the
   near corner of the highest key. Drag the corners until the outline
   fits the keyboard, with the amber edge at the back. Click **Confirm**.
3. **Check the bars.** Play a few notes or watch the video. The top-right
   readout shows the server connection, input level and detected notes.
   Press `W` to hide the outline. Click **Effects** to change the look.
4. **Save an MP4.** Keep **Include the bars** checked. Press `R` to start
   recording and `R` again to finish. Keep the tab visible until the
   download completes. See [Recording](#recording) for sync options.

### Using an iPhone as your camera

On a Mac, you can use an iPhone as the camera and microphone through
Continuity Camera. Mount it in landscape facing the keys and lock it.
Both devices need the same Apple Account, with Wi-Fi and Bluetooth on,
or a USB cable. Select the iPhone in the Camera and Microphone menus.
In the macOS video menu, set **Mic Mode** to **Standard** or **Wide
Spectrum**. Voice Isolation can filter out the piano.

### Framing and calibration

Calibration is saved per camera and checked against the video resolution.
Local files have their own calibration. **Recalibrate** after moving the camera.

The readout shows estimated sustain. Pedal changes never draw a line in
the picture, including when opening an older link with `pedalLine=1`.

The camera requests native 1080p at 30 fps and, where supported, focuses on
the middle keys after calibration. Mount the camera high enough to see both
hands, light the keys evenly and leave a clear background above them.

When there is room, **Frame the keyboard** crops the preview and recording
together, keeping the aspect ratio, keys and space for the wrists. Untick it
before recording to keep the full picture. Calibration uses the full frame.

### Recording

**Record** (or the `R` key) saves the picture, the bars and the microphone
sound to an MP4 in your Downloads folder, named `pmidi-<date>-<time>.mp4`.
The key outline, the panel and the readout are never in the file.

- **Include the bars**: untick to record the camera and sound alone. Such a
  file can be played back through the visualizer later (below).
- **Start each bar on its note** buffers the recording for 500 ms, or
  2.5 seconds with the second-pass model. This lets the recorder place bars
  at the estimated strikes and apply corrections before encoding the frame.
  The live view stays responsive. Untick to record what the live view shows.

The recorder uses fresh camera frames and timestamps the bars with the
same pictures. A slow camera can produce fewer frames than the requested
rate. Synced recordings fade out the overlay over the final buffered frames.
Missing frames or baked-in effects in an imported file remain in the source.

Keep the tab visible while recording: a hidden tab stops drawing, so the
picture freezes while the sound carries on.

**Performance mode** (or the `P` key) hides the panel, the readout, the key
outline and the pointer, leaving the picture and the bars as a recording will
show them. `R` still records (a small red dot says so); `P` or `Esc` leaves.

### The player in front

The page finds the player in the picture (MediaPipe's selfie segmenter) and
draws the bars behind them: body, arms and hands cover the bars that rise
behind them, live and in recordings. This follows the camera's angle: from the
player's side of the keyboard they are in front; filmed from beyond the
keyboard, looking at the player, the bars are nearer the camera and stay in
front. `?person=0` turns it off.

### Effects

**Effects** in the panel (while playing) sets the look, and it is kept for the
next visit. Start from a preset (Classic white, Ice, Sakura, Twilight,
Rainbow) and change anything:

- **Note reveal** places one stationary picture across the keyboard, from
  the back edge up to **Fade height**. Try **Aurora** or **Choose image…**
  to use a local picture. Each rising bar reveals only the slice it covers.
  The slice disappears as the bar moves on. **Crop position** shifts the
  picture in the preview and **Image mix** blends it with the bar colour.
  Select **Remove** to return to ordinary bars. Pictures stay in your browser.
- **Light planes**: the thin bars of light that rise from the keys. Their
  colour (one, a blend from low to high keys, or a rainbow), white core,
  opacity, glow, glow size, width, thickness, rise speed and fade height.
  **Bar width** scales the visible width from 50% to 200% in the preview and
  recordings. **Thickness** changes the depth of the 3D effect.
- **Particles**: sparkles, petals or glow motes that burst from each struck
  key, in the bar colour or their own.
- **Keyboard**: a skin over the keys (the colours, or a picture you choose),
  keys lighting up while they sound, and a rim light along the edges. The
  hands, when the tracker finds them, stay in front of the skin.
- **Video**: darken the picture so the light stands out.

Effects are drawn into recordings that include the bars.

### Notes, silence and fingers

- While the input level reads -∞ dB, no note is shown, and notes still on
  end after a quarter of a second of silence.
- A confident attack on an inactive key can appear one audio block (32 ms)
  early. The next block confirms it or withdraws it. The page also compensates
  note timestamps for 120 ms of model delay to align them with camera frames.
  Each bar starts at zero height at the calibrated key and rises at a
  constant speed. On release, the bottom edge follows at the same speed,
  preserving the length of the note. Reports on the same key less than
  48 ms apart count as one strike.
- When both hands are visible and the view is clear, the page checks for
  nearby fingers. With one hand hidden, a tracker dropout, or a steep side
  angle, it trusts the audio. A continuous fingertip on the same key can
  briefly protect a note the detector cut off in its first 96 ms. Moving
  away or losing the hand ends this protection. Hovering never starts a note.
- A visible lift followed by continued sound can indicate sustain. The page
  combines that evidence with the audio pedal estimate. Neither source can
  establish the physical pedal position with certainty.

### Playing a recording

Use **Back 10 s** to repeat a passage, **Restart** to return to the beginning,
or drag the timeline to a specific point. At the end, **Restart** changes to
**Replay**. Seeking keeps the calibration and briefly buffers fresh analysis.
Stop recording before seeking.

When you choose an iPhone MOV or MP4 with Apple spatial audio and a stereo
AAC track, the app automatically uses stereo for playback, note detection,
and recording. The original file stays unchanged.

**or play a recording** on the start panel (or `?src=<url>`) uses a video file
in place of the camera and microphone: the picture is shown, the sound is
played and analysed, and the bars follow the visible video. After calibration
the app listens ahead on a muted copy of the soundtrack for 2.5 seconds
with the second pass, or 300 ms with the live detector alone. This gives
the detector time to settle before playback. The original video supplies
the sound you hear and record. Use a file recorded without bars to avoid
drawing a second set of bars. For live latency tests, use `?fileAhead=0`.

## How it works

The browser draws the bars with three.js and uses MediaPipe for optional
hand tracking. A local Python server runs [online_amt](https://github.com/jdasam/online_amt)
to detect notes and optionally uses the [Kong et al.](https://github.com/qiuqiangkong/piano_transcription_inference)
networks to detect sustain and refine notes.

### Without the phone or the model

- `http://localhost:5173/?demo=1` shows scripted notes on a drawn keyboard.
- `scripts/dev.sh --fake` serves scripted notes instead of running the model.

## Tuning

`riseSpeedMps`, `fadeHeightM` and `barDepthM` seed the Effects panel; given
in the URL, they win over what the panel saved. Page settings go in the URL, for example
`http://localhost:5173/?barOffsetMs=120&riseSpeedMps=0.2`:

| Setting | Default | Meaning |
|---|---|---|
| `barOffsetMs` | 0 | Delay bars by this much, to line them up with the video |
| `riseSpeedMps` | 0.18 | How fast bars rise, in metres per second |
| `fadeHeightM` | 0.35 | Height above the keys at which a bar has faded out |
| `barDepthM` | 0.001 | Thickness of a bar front to back |
| `wireframeOpacity` | 0.35 | Key outline opacity while playing |
| `hands` | 1 | 0 turns hand tracking and the hand check off |
| `showHands` | 0 | 1 draws what the hand tracker sees over the video |
| `person` | 1 | 0 stops finding the player, so bars are drawn over them |
| `recordFps` | 30 | Frames per second of recordings |
| `fusion.gateMarginKeys` | 2 | A note is dropped when no hand is within this many white keys of it |
| `fusion.fingerGate` | 1 | 1 drops a note with no fingertip by its key |
| `predict` | 1 | 0 disables one-block note previews |
| `fusion.gateMinHands` | 2 | Minimum visible hands before rejecting an implausible pitch |
| `fusion.requireHands` | 0 | 1 requires hands when the tracker is running |
| `fusion.inferSustain` | 1 | 0 disables sustain estimates from finger lifts |
| `fusion.contactHoldMs` | 350 | Maximum additional time to protect an early cut with continuous fingertip contact. Set to 0 to disable |
| `fusion.release` | 0 | 1 lets visible releases shorten notes when the pedal appears up |
| `fusion.releaseMinHands` | 2 | Minimum visible hands for a release |
| `fusion.pedalGuardMs` | 550 | Time allowed for pedal evidence before shortening a note |
| `record.syncDelayMs` | 500 | How far recordings run behind; 0 records as live |
| `record.refineDelayMs` | 2500 | Recording buffer with second-pass correction enabled. Set to 0 to use the normal sync delay |

The remaining `fusion.*` and `hands.*` settings are listed with their defaults
in `web/src/hands/fusion.ts` and `web/src/hands/handTracker.ts`.

Detector settings go on the server command line, for example
`scripts/dev.sh --set input_gain=2 --set release_drop_db=35`. The names are
the keyword arguments of `OnlineAmtDetector` in
`server/pmidi_server/online_amt_detector.py`. Start with the original input
level. If quiet attacks are missing, compare the same take at different
values of `input_gain`. Extra gain can also introduce false notes. It only
affects the live note detector and leaves the recording volume unchanged.

Pedal settings take a `pedal.` prefix, for example
`scripts/dev.sh --set pedal.on_threshold=0.7`; they are the keyword arguments
of `AudioPedalDetector` in `server/pmidi_server/pedal_detector.py`.
`scripts/dev.sh --no-pedal` runs without pedal detection.

### Second pass

With its weights present, the server also runs the Kong et al.
note network with the noise-, EQ- and reverb-augmented weights of Edwards et
al. (2024) over the last few seconds of audio. It can withdraw an unconfirmed
note, add a missed one, shorten a bar that lasted too long, and restore a
soft note through C5 when its pitch continues after an early cut. New attacks,
withdrawals and redraws have a 70-block age limit (2.24 seconds), leaving room
for transport and rendering within the default recording buffer. A slow
machine or a shorter buffer can still miss the deadline.

The screen and the recording each commit notes as their frames are drawn.
Before the first frame, a correction can cancel or replace a note. After
that, a withdrawal releases a held bar from the key and leaves a rising
tail alone. A missed attack cannot be inserted partway through its flight.
This keeps live camera latency low, at the cost of leaving occasional wrong
strikes visible and omitting notes recovered only by the second pass from
the live view. Buffered recordings and file playback can use those notes.

Tune it with `refine.` followed by a keyword argument of `RefineDetector`
in `server/pmidi_server/refine_detector.py` or `Reconciler` in
`server/pmidi_server/reconcile.py`. For example, `refine.add=0` disables
late additions and `refine.retract=0` disables removal of false strikes.
`scripts/dev.sh --no-refine` turns it off.

## Tests

```sh
(cd server && uv run python -m tools.make_fixtures)   # once; downloads a 37 MB soundfont
(cd server && uv run pytest)
(cd web && npm test && npm run e2e)
```

`npm run e2e` drives installed Google Chrome with a fake camera and
microphone. `e2e/full.spec.ts` plays a piano recording through the real model
and checks the right bars appear; it skips if the weights or fixtures are
missing.

### Measuring on real performances

```sh
scripts/fetch_eval_data.sh        # four clips from PianoVAM (CC BY-NC), ~200 MB
(cd server && uv run python -m tools.eval_clip --set pedal.synchronous=1)
(cd web && PMIDI_EVAL=1 PMIDI_WEB_PORT=5176 npx playwright test e2e/eval.spec.ts)
```

The offline evaluation scores note and pedal detection against MIDI. Use
`--realtime-pedal` instead of synchronous mode to measure worker delivery
under real-time load. The browser evaluation includes hand checks, arrival
times, combined sustain, and corrections that missed the recording deadline.
Compare receipt times separately from scores aligned to the musical timeline.
These recordings use an overhead camera and close microphones.

## Known limits

- Input buffering, inference and display refresh all contribute to live delay.
  One-block previews only apply to confident new strikes. Repeated notes on
  held keys wait for confirmation.
- Soft bass notes can be missed. Octaves, re-strikes and long resonances can
  produce extra notes or overly long bars. Hands can reject distant pitches
  but are less useful for mistakes close to the fingers.
- Quick pedal changes can be missed. Room noise and lingering resonance can
  resemble pedal sustain. With `fusion.release=1`, a missed pedal change
  can cut a sustained bar short.
- The piano models' weights were trained on the MAESTRO dataset (CC BY-NC-SA 4.0);
  see `THIRD_PARTY_NOTICES.md`.

## License

pmidi's original code is available under the [MIT License](LICENSE).
See [Third-party notices](THIRD_PARTY_NOTICES.md) for the separate terms
and credits for vendored code, downloaded models and datasets.
