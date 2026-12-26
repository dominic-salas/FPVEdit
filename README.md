# FPVEdit

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/fpvedit-dark.png">
  <img src="docs/images/fpvedit-light.png" height="66" alt="FPVEdit">
</picture>

[![CI](https://github.com/dominic-salas/FPVEdit/actions/workflows/ci.yml/badge.svg)](https://github.com/dominic-salas/FPVEdit/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/dominic-salas/FPVEdit)](https://github.com/dominic-salas/FPVEdit/releases/latest)
[![MIT licence](https://img.shields.io/github/license/dominic-salas/FPVEdit)](LICENSE)
[![Support on Ko-fi](https://img.shields.io/badge/Ko--fi-support-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/dvsalas)

**Website: [dvsalas.com/fpvedit](https://dvsalas.com/fpvedit)**

FPVEdit turns raw FPV freestyle recordings (`.ts` or `.mp4` from your goggles' DVR) into one
montage of their best shots: flips, rolls, spins and close passes, with the crashes, menus,
static and dull cruising left out. It runs entirely on your computer; nothing is uploaded.

![The montage page: the picked shots on a timeline coloured by rating, with background music](docs/images/montage.png)

## Download (Windows)

1. Download `FPVEdit-<version>-setup.exe` from the
   [latest release](https://github.com/dominic-salas/FPVEdit/releases/latest).
2. Run it. It installs for your user only (no administrator rights needed) and includes
   everything it needs, FFmpeg too. Windows may warn that the installer is from an unknown
   publisher (it is not code-signed): choose **More info > Run anyway**.
3. Start **FPVEdit** from the Start menu or the desktop shortcut.

Requirements: Windows 10 or 11 (64-bit). An NVIDIA graphics card is used for faster video
encoding when there is one; without it everything works on the CPU.

To uninstall: Windows Settings > Apps > Installed apps > FPVEdit > Uninstall, or
**Uninstall FPVEdit** in the Start menu. It asks whether to also remove your ratings, saved
measurements, settings and log (No unless you choose Yes). Your videos and montages are
never touched.

## okFPV: the tools in one window

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/okfpv-dark.png">
  <img src="docs/images/okfpv-light.png" height="60" alt="okFPV">
</picture>

okFPV is FPVEdit together with FlowFlight, which plays a rising sound for every trick you
link and scores your flights, and [AnaHD](https://dvsalas.com/anahd), which cleans up analog recordings (an optional download
inside the app). It is a preview, with its own installer under
[Releases](https://github.com/dominic-salas/FPVEdit/releases), and installs beside FPVEdit.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/flowflight-dark.png">
    <img src="docs/images/flowflight-light.png" height="33" alt="FlowFlight">
  </picture>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/fpvedit-dark.png">
    <img src="docs/images/fpvedit-light.png" height="33" alt="FPVEdit">
  </picture>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/anahd-dark.png">
    <img src="docs/images/anahd-light.png" height="33" alt="AnaHD">
  </picture>
</p>

### FlowFlight: hear your combos build

Every trick in a combo lands with a sound, and each sound is a step higher than the last, as in
a skateboarding game. When you reach the top sound it repeats for as long as you keep the combo
going, and the next combo starts again from the bottom. The trick's name and points appear on
the video at the same moment.

Eight chiptune sounds are built in, made by the app's own code. To use yours instead, put WAV,
MP3, OGG, FLAC or M4A files in
`%LOCALAPPDATA%\okFPV\streak sounds` (in FPVEdit, `%LOCALAPPDATA%\FPVEdit\streak sounds`), named
in the order they should play: `1.wav`, `2.wav`, `3.wav` and so on. Any number works.

You hear them in the videos the app makes:

- **Save replay**: the whole flight with its combos.
- **Save score clip**: a 15 to 30 second vertical video of the flight's best combo.
- **Export a montage** with **Combo score** ticked and no music. Music replaces the combo sounds.

To turn them off, open Settings and untick **Combo sounds** under FlowFlight. The previews inside
the app are silent, and the command line does not add combo sounds.

FlowFlight also gives each flight a Freestyle and a Flow score and tracks them over time.

## Making a montage

1. **Add clips**: drop recordings or folders onto the window (a folder adds the `.ts` and
   `.mp4` files in it). Each clip is analysed in the background as soon as it is added.
2. **Find shots**: FPVEdit picks every distinct moment worth showing and builds an
   8-15 second shot around it, with the cuts in calm moments, never in the middle of a trick.
3. **Your montage**: the shots play one after another. Click a shot on the timeline to loop
   it; trim its start or end, remove it, drag it to a new place, swap it for another shot
   from the same clip, or add any shot from any clip. Drag the playhead to scan through.
   Add background music if you like; without it the exported video keeps the
   recordings' own sound, which the preview does not play. Ctrl+Z undoes.
   If you have edited the montage, the app asks before anything starts it again.
4. **Export**: an H.264 MP4, as recorded (landscape) or **vertical 1080x1920 for Reels, Shorts
   and TikTok** (the middle of each shot, filling the screen). Tick **Combo score** for the combo
   sounds, trick names and points. Your recordings are never changed.

**Rate shots** (1-5 stars, on the montage page or the Rate shots screen) to teach FPVEdit
what you like. With Settings > My ratings turned on, the next montage leaves out shots it
predicts you would rate low; you can always add them back. Ratings never change the montage
you are editing. **Label tricks** teaches it the tricks' names. Both are under Menu > Teach the app.

<p>
  <img src="docs/images/clips.png" width="49%" alt="Clips being analysed in the background as soon as they are added">
  <img src="docs/images/rate-shots.png" width="49%" alt="The Rate shots screen: one shot at a time, 1 to 5 stars">
</p>

### How it decides

- **What gets cut**: everything outside armed flight (boot screens, menus, the stats screen
  after disarming, static), time on the ground, crashes and repeated re-arming. It reads the
  Betaflight OSD burned into the DVR picture; without an OSD it uses the camera's motion.
- **What makes a shot**: flips and rolls (the camera turning 180 degrees or more within a
  second), spins and orbits, and sudden close passes, measured from the picture's motion.
  A short flight between two crashes can be a shot of its own; the moment just before a
  crash is kept, the impact is not.
- **Trick names**: each flip or roll gets a name from the axes it turned about (back flip,
  roll, yaw spin, combos such as a rodeo or hurricane flip, corkscrew, tic-toc, power loop,
  trippy spin). [docs/tricks.md](docs/tricks.md) lists 93 freestyle tricks, what each looks
  like on camera and which name the app gives it.
- **What it does not do**: it does not recognise tricks the way a person does, or gates;
  tricks defined by where the quad is (wall rides, taps, perches, orbits) are not named.
  Its star ratings are estimates, not judgements. You always have the final say in the
  montage page.

## Supported recordings

FPVEdit reads recordings of any size and frame rate (540p to 4K, 25 to 120 fps, 16:9 or 4:3,
with or without sound) and works out for itself what made each one:

- **Analog**: goggle recordings with analog grain, usually with the picture inside black bars. The Betaflight OSD burned
  into the picture marks arming, disarming and crashes.
- **HDZero**: digital goggle recordings: a clean picture, filling the frame or, in 4:3, inside bars.
- **Action cam** (for example a RunCam Thumb 2): recognised by a frame size or rate the goggles
  never record, by the maker named in the file, or by a `.gcsv` gyro file with the same name
  beside it (the file is not read). An action cam has no OSD, so it is edited by its motion
  alone: stretches on the ground or in the hand are cut, flying is kept.

The kind is shown for each recording when the command line finishes. If it guesses wrong, name
it yourself with `--source analog|hdzero|action`. In the app the kind is on each clip's card: click
it to choose another.

## Privacy

Everything runs on your computer. Nothing is uploaded and there is no account or telemetry
([privacy policy](docs/privacy.md)).
Your ratings, saved measurements and log are kept in `%LOCALAPPDATA%\FPVEdit`
(Linux: `~/.local/share/FPVEdit`) and settings in the registry under
`HKEY_CURRENT_USER\Software\FPVEdit`. Settings > Saved measurements > Clear and
Settings > Clear my ratings empty them. FlowFlight > Remove flight takes one flight out of your scores.

okFPV, the combined app, keeps its own in `%LOCALAPPDATA%\okFPV` and
`HKEY_CURRENT_USER\Software\okFPV`. Its first start copies your ratings, scores and settings
from FPVEdit (saved measurements are made again); after that the two apps are separate.

## Troubleshooting

- **A clip is left out**: recordings with no flying in them (a bench test, a quad on a desk)
  give no shots, and recordings with a variable frame rate (phone or screen captures) are
  refused; convert them first with `ffmpeg -i in.mp4 -fps_mode cfr -r 60 out.mp4`.
- **Export is slow**: without an NVIDIA GPU (or with Settings > Video encoding set to CPU)
  the video is encoded on the CPU, which takes longer.
- **Something went wrong**: the app says so in one sentence and keeps the details in its log.
  Menu > Open the log folder, and attach `fpvedit.log` to a
  [bug report](https://github.com/dominic-salas/FPVEdit/issues/new/choose).

Known limitations are listed in [docs/limitations.md](docs/limitations.md).

## Report a bug or request a feature

For okFPV, FPVEdit and FlowFlight alike:

- [**Report a bug**](https://github.com/dominic-salas/FPVEdit/issues/new?template=bug_report.yml)
- [**Request a feature**](https://github.com/dominic-salas/FPVEdit/issues/new?template=feature_request.yml)

You need a free GitHub account, and what you post is public. Versions after FPVEdit 1.1.0 and
okFPV 0.1.0 have the same two links in their menu; **Report a bug** there fills in the app's and
Windows' versions. The app only opens the page: nothing is sent until you submit it.

## Command line

The installer includes the command-line tool `fpvedit-cli.exe` (in the install folder; in
version 1.1.0 and earlier it was called `fpvedit.exe`). From the source code the same tool is
`uv run fpvedit`, and the examples here call it `fpvedit`:

```
fpvedit flight1.ts flight2.ts flight3.mp4
```

writes `flight1_montage.mp4` next to the first recording. Options:

- `-o/--output out.mp4`: where to write the montage.
- `--length SECONDS`: make the montage about this long, best shots first (by default every
  distinct shot is kept).
- `--vertical`: a 1080x1920 video for Reels, Shorts and TikTok.
- `--music FILE` (repeatable): background music, cut and faded at the end.
- `--trim`: edit one recording as a whole flight instead (cut downtime, crashes and dull
  stretches, keep the rest), written as `<name>_highlight.mp4`.
- `--lines`: a montage of each recording's longest lines instead of its best shots (see
  below), written as `<first recording>_lines.mp4`. It works with `--vertical`, `--music`
  and `--analyze-only`; `--length`, `--min-stars` and `--trim` do not apply to it.
- `--source auto|analog|hdzero|action`: what made the recordings (default `auto`; see
  Supported recordings).
- `--force`: replace an existing output (never done otherwise).
- `--device auto|cpu|cuda`: NVIDIA GPU encoding when available (default), or force CPU/GPU.
- `--keep-intermediates`, `--analyze-only`, `--cache-dir DIR`: write the chosen shots or
  analysis as JSON, only that, and reuse measurements between runs.

Clips of different sizes or frame rates are fitted to the largest size (letterboxed, never
stretched) at the frame rate of the clip that fills most of the montage. The recordings'
own sound is kept, cut with the picture (AAC stereo); music you add replaces it. Either way
the montage's sound is set to about -14 LUFS with peaks under -1 dBTP, by one overall volume
change, so it plays at a normal level on YouTube.

### Longest lines

`fpvedit --lines flight1.ts flight2.mp4` makes the same kind of montage from each recording's
longest unbroken runs of flying instead of short shots. A line is a stretch where something
keeps happening: flips and spins, close passes, or fast flying, with no more than 8 s of
nothing between them. It ends at a landing, after 8 s of calm flying, at the end of the
recording, or at a crash: a crash does not erase the run before it, only the impact is cut,
and the failed move just before it stays in. A line needs 10 s or more.

Each recording gives its longest line and any other line at least 80% as long (at most 3).
Every line plays whole, with its own sound, in input order. Recordings may be 4:3 or 16:9
and with or without sound, as in a normal montage. If two recordings hold the same flight
(for example an AnaHD-cleaned copy and its original), the newer file's line is used once.
The command prints each line's recording, length, number of tricks and how it ended.

## Running from source (Windows or Linux)

Requires Python 3.12+, FFmpeg 6+ on PATH and [uv](https://docs.astral.sh/uv/).

```
uv sync --extra app          # the desktop app and the command line
uv run fpvedit-app           # the app
uv run okfpv-app             # okFPV
uv run fpvedit a.ts b.ts     # the command line
```

On Windows the app then runs from a copy of Python named after it (`.venv\apps`), so the
taskbar and Task Manager show it and not Python. `uv run python -m fpvedit.app.ownexe okFPV`
(or `FPVEdit`) adds a Start menu shortcut to it.

Optional image model: `uv sync --extra app --extra ml` adds SigLIP 2 (Apache-2.0, about
1.5 GB of weights downloaded from Hugging Face on first use) and PyTorch with CUDA. It
compares what each shot shows (indoors or outdoors, people, gaps, trees, sky...) so the
learned ratings can follow what you like to see. It runs on an NVIDIA GPU when there is one,
else on the CPU; `--no-scenery` skips it. Its similarity scores are compared between shots
only: they are not probabilities and do not recognise tricks. The Windows installer does not
include it (PyTorch with CUDA is several GB).

The same extra adds GeoCalib (code Apache-2.0, weights CC-BY-4.0, about 110 MB downloaded
from GitHub on first use), which reads which way is down in the frames just before and just
after each fast turn. That fixes how far the turn really went, which the motion alone
under-counts in the blur: a flip that came back round is named as a whole flip (or a double),
one that did not by how far it got ("half roll", "3/4 back flip"). Without it, trick names
come from the motion alone, as before.

Development: see [CONTRIBUTING.md](CONTRIBUTING.md). The installer is built by
`.github/workflows/release.yml` (standalone app with PyInstaller, FFmpeg, Inno Setup).
`eval/annotations/` holds hand-labelled test flights and `scripts/evaluate.py` scores an
edit against them.

## Support

FPVEdit is free and open source. If it saves you editing time, you can buy me a coffee on
[Ko-fi](https://ko-fi.com/dvsalas) or support me on [Patreon](https://www.patreon.com/dvsalas).
Bug reports and pull requests help just as much.

## Licence

FPVEdit is MIT licensed ([LICENSE](LICENSE)). The Windows build includes FFmpeg (GPL build,
run as a separate program; source at https://ffmpeg.org), Qt for Python (LGPL-3.0), Python,
NumPy, OpenCV and the fonts Sofia Sans, Martian Mono and Bungee (SIL Open Font License); their
licences are in the `licenses` folder of the installation, and
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) lists them all. The
optional image model's weights are Google's SigLIP 2 (Apache-2.0), downloaded on first use
and never shipped. The optional gravity model is GeoCalib by Veicht, Sarlin, Lindenberger and
Pollefeys (ECCV 2024, https://github.com/cvg/GeoCalib): code Apache-2.0, weights CC-BY-4.0,
downloaded on first use and never shipped.
