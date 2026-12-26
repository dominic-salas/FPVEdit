# okFPV's Microsoft Store page

The texts to paste in Partner Center. Everything here must be true of the package submitted with
it: go through it again before each submission.

## Short description

Scores your FPV flights and turns their best moments into one video, on your own computer.

## Description

okFPV is a free toolbox for FPV pilots. It reads the recordings from your goggles or action
camera and works entirely on your computer: nothing is uploaded and there is no account.

FPVEDIT finds the best moments in your recordings (flips, rolls, spins and close passes) and
makes one montage of them. Crashes, menus, static and time on the ground are left out. Trim,
swap or reorder the shots, add your own music, and export for YouTube or as a vertical video.

FLOWFLIGHT scores each flight for Freestyle and Flow and tracks your scores over time. Save a
replay with your tricks and combo points over the picture.

ANAHD cleans up analog recordings. It is a separate free program, not included: okFPV opens its
web page, and shows it in a tab once it is installed. It needs an NVIDIA graphics card (GTX 16 or
RTX 20 series or newer).

Good to know:
- Windows 10 (version 2004) or 11, 64-bit. An NVIDIA graphics card makes exporting faster but
  is not needed.
- Trick names and ratings are worked out from the picture and can be wrong. You always have
  the last word.
- It was made with analog and HDZero recordings; other systems are less tested. Recordings
  with a variable frame rate have to be converted first.
- Uninstalling deletes your ratings and scores. Your recordings and exported videos stay.

okFPV is open source (MIT): https://github.com/dominic-salas/FPVEdit

## Features

- Finds the best shots in your FPV recordings
- One montage, landscape or vertical
- Freestyle and Flow scores for every flight
- Replays with trick names and combo points
- Works offline; your footage never leaves your computer

## Search terms

fpv, drone, freestyle, montage, video editor, dvr, betaflight

## Screenshots

At least one, four or more advised, PNG, 1366 x 768 or larger, taken from the version submitted:
Home, FPVEdit's review page, a FlowFlight flight, the FlowFlight overlay on a replay, the export
window. Use footage the maintainer may publish, with no people, addresses or home location.

## Licence terms

okFPV is under the MIT licence. It includes FFmpeg (GPL-3.0-or-later, a separate program), Qt for
Python (LGPL-3.0) and other open-source parts. The list, and how to get their source:
https://github.com/dominic-salas/FPVEdit/blob/main/THIRD_PARTY_LICENSES.md

## Why it needs runFullTrust

okFPV is a desktop program (Python and Qt) packed as MSIX. It runs the bundled FFmpeg as a
separate process to read and write the user's own video files in the folders the user chooses, and
starts helper processes of itself to analyse recordings. These need a normal desktop process. It
does not ask for administrator rights, install drivers or services, or change system settings.

## Notes for certification

No account or special hardware is needed. To test: open FPVEdit, add any constant-frame-rate MP4
of 10 seconds or more, and wait for it to be read. A recording with no flying in it correctly
gives no shots; a sample FPV recording is at: (add a link before submitting). The AnaHD tab opens
a web page for a separate, optional program by the same developer. The app makes no network
connections itself.

## Age rating questionnaire

A utility with no violence, no sexual content, no gambling, no purchases, no user-to-user
communication, no sharing of location, and no content from the internet. The maintainer answers
and confirms it.
