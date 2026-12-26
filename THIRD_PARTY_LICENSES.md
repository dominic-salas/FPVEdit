# Third-party licences

FPVEdit and okFPV are MIT licensed ([LICENSE](LICENSE)). Their Windows builds include
what is listed here; the licence texts are in the installation's `licenses` folder.
`scripts/third_party.py` writes this file.

| Component | Version | Licence |
|---|---|---|
| PySide6-Essentials | 6.12.0 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only |
| shiboken6 | 6.12.0 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only |
| numpy | 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| opencv-python-headless | 5.0.0.93 | Apache Software License |
| Python | | PSF License: `Python-LICENSE.txt` |
| OpenSSL and others in Python | | see `Python-bundled-software-LICENSES.txt` |
| PyInstaller bootloader | | GPL-2.0 with an exception for bundled programs |
| Bungee (font) | | SIL Open Font License 1.1 |
| Martian Mono (font) | | SIL Open Font License 1.1 |
| Sofia Sans (font) | | SIL Open Font License 1.1 |
| Sofia Sans Condensed (font) | | SIL Open Font License 1.1 |

## Qt for Python (LGPL-3.0)

PySide6, shiboken6 and the Qt libraries are used unmodified, as separate library files,
under the LGPL-3.0: `LGPL-3.0.txt`, which adds to `GPL-3.0.txt`.
You may use your own build of them: replace the files in an installed copy, or, for the
Microsoft Store version, whose files Windows protects, build the app from its public
source with `scripts/build_windows.py`. Qt's source: https://download.qt.io.

## FFmpeg

The `ffmpeg` folder holds FFmpeg build `n9.1-60-g6e8d120833`, unchanged. As built it is
under the GNU General Public License, version 3 or later: it includes GPL parts such
as x264 and x265. Its licence text is in the same folder.

- The app runs FFmpeg as a separate program and does not link to it, so the app's own
  code stays under the MIT licence.
- Source: https://ffmpeg.org/download.html (commit `6e8d120833` of its Git repository).
  The scripts that build it, which name every library inside, are at
  https://github.com/BtbN/FFmpeg-Builds.
- Written offer: for three years after a release, the complete corresponding source of
  the FFmpeg build in it is available on request, at no more than the cost of providing
  it. Ask at https://github.com/dominic-salas/FPVEdit/issues.

FFmpeg is a trademark of Fabrice Bellard, originator of the FFmpeg project.
