# Releasing okFPV

GitHub Actions is turned off, so the builds are made and checked on a Windows PC. Publishing
and submitting are always done by the maintainer.

## Before any release

1. Merge what belongs in it, and set `OKFPV_VERSION` in `src/fpvedit/__init__.py`.
2. Move "Unreleased" in `CHANGELOG.md` under the version, with its date.
3. If FFmpeg, a font or a package changed: update `FFMPEG_BUILD` in `scripts/third_party.py`
   and the pinned download in `.github/workflows/release.yml`, then run
   `uv run python scripts/third_party.py`.
4. Run the checks in [CONTRIBUTING.md](../CONTRIBUTING.md).
5. Build the app:

   ```
   uv sync --locked --extra app --group build
   uv run --no-sync python scripts/build_windows.py --app okFPV --ffmpeg <ffmpeg bin folder>
   ```

## GitHub installer

```
iscc /DAppName=okFPV /DAppVersion=<version> packaging\installer.iss
```

Write `dist\SHA256SUMS.txt` with one line, `<sha256> *okFPV-<version>-setup.exe`. Install it over
the previous version, make a short montage, and uninstall it. Publish both files under the tag
`okfpv-v<version>`, with the release notes.

## Microsoft Store package

The package is the same build in another wrapper: [the manifest](../packaging/store/AppxManifest.xml)
and pictures drawn from the logo.

```
uv run --no-sync python scripts/build_store.py --tools <folder with makeappx.exe and makepri.exe>
```

It writes `dist\okFPV-<store version>-store.msix`. The Store does not allow a version that starts
with 0, so the script adds 1 to the first number: 0.1.0 is 1.1.0.0 there. The package is
unsigned; the Store signs it.

### What a Store app does differently

- Data, settings and temporary files are in the package's own folder
  (`src/fpvedit/app/storeapp.py`). Uninstalling deletes them.
- The first start copies ratings, scores and settings from an okFPV installed from GitHub, or
  else from FPVEdit.
- The AnaHD page opens AnaHD's web page instead of running its installer. AnaHD is found where
  its own installer puts it (`%LOCALAPPDATA%\Programs\AnaHD`); a copy from the Store is not.

### Check on Windows before submitting

An unsigned package installs only with Developer Mode on. With it on, run
`Add-AppxPackage -Register build\store\package\AppxManifest.xml`, and check:

- it starts from the Start menu, with the logo there and on the taskbar, in light and dark mode;
- add a recording, find shots, export: the video is in `Videos\okFPV` and plays with sound;
- a FlowFlight score, and a saved replay with the score over it;
- Menu > Open the data folder and Open the log folder show the real files;
- with the GitHub okFPV installed as well, both open and neither changes the other's ratings;
- the AnaHD page opens the website, and opens AnaHD once that is installed;
- close it, start it again: settings and ratings are still there;
- the Windows App Certification Kit passes
  (`appcert.exe test -appxpackagepath <msix> -reportoutputpath <xml>`).

Remove it with `Get-AppxPackage dvsalas.okFPV | Remove-AppxPackage`.

### Submit in Partner Center

1. Apps and games > okFPV > Start your submission.
2. **Pricing and availability:** free. Private audience first, if wanted: a public app cannot be
   made private again.
3. **Properties:** category Photo & video; the privacy policy is
   `https://github.com/dominic-salas/FPVEdit/blob/main/docs/privacy.md`; the texts are in
   [store-listing.md](store-listing.md).
4. **Age ratings:** the answers are in store-listing.md.
5. **Packages:** drop in the `.msix`.
6. **Store listing:** description, screenshots, licence terms.
7. **Submission options:** paste the reason for `runFullTrust` and the notes for certification.
8. Submit for certification.
