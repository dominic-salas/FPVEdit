# okFPV interface evaluation

2026-12-23, on `restyle-dvsalas` at 6f6efd5. The new look is taken as decided: this judges layout, flow, wording and features against it.

**Short answer:** it holds together as one app to look at, and FPVEdit's path from clips to montage is sound. It does not yet work as one app: FlowFlight cannot be started from FlowFlight, edits can vanish without a question, and the window does not fit a 1080p screen at 150%.

## How it was checked

- Every page, dialog and menu was drawn offscreen in dark and light, at 100% and 150%, as a new pilot (nothing saved) and as a pilot with clips, flights and trick answers. Four real goggle recordings, one unreadable file.
- Picture names below (`dark-100/28-lines`) are those renders. They hold real footage, so they are kept out of the repository.
- **Checked** means seen in a render, measured, or triggered in that run. **Code** means read in the source only. Line numbers are for 6f6efd5, under `src/fpvedit/app/`.
- The gravity and image models were switched off for the run, so trick names and scores in the pictures are not evidence about accuracy.

## What was done

All 30 findings were worked through in the 12 steps of [the plan](okfpv-ui-plan.md). 28 are fixed. Two were left on purpose:

- **18**, flights marked as sped up: scoring is being rewritten elsewhere, so it is to be checked again with the models on after that.
- **24**, empty space on wide screens: left for later, as the table says.

The findings below are kept as they were written, so "goes wrong" describes the app before the fixes.

## Findings, worst first

### A. Loses work, blocks the job, or says something false

| # | Screen | What goes wrong | Evidence | Fix |
|---|---|---|---|---|
| 1 | Whole window | Does not fit 1080p at 150% (about 1280 x 672 usable). The smallest window is 1260 x 837 empty. With flights saved the FlowFlight page alone needs 834, and the Review caption, which never shortens, pushes the width to 1565. Export, Find shots and half the trick keys fall below the screen. | Checked: `dark-150/18-label`, `21-review`, `32-flowflight` (blue line = screen edge); `pilotpage.py:76`, `review.py:339` | Let FlowFlight scroll; shorten the caption with an ellipsis. Every other page already needs 621 or less. |
| 2 | Review, Clips | Any change to the clip list throws away every edit in Review without asking: dropping a file on the window, reordering, removing, changing the recording type. Find shots again, Remove all clips and New montage do the same. Undo does not bring it back. | Checked: 24 edited shots became 0, no question asked; `window.py:1226`, `994`, `1209`, `1222`, `1315` | Ask once, only when the montage was edited. |
| 3 | Review, Export | "No music. The montage is silent." It is not: without music, the recordings' own sound is kept. (With music that ends early, "the last 0:20 are silent" is right, because music replaces that sound.) | Checked: `dark-100/21-review`, `dlg-export`; `review.py:280` against `../render.py:3`, `573` | "No music. You will hear the recordings' own sound." |
| 4 | Review, Longest lines | Switching tab stops on a black picture. The button still says Pause and the caption still names the last shot of the other tab. | Checked: `dark-100/28-lines`, player not playing; `review.py` `set_montage`, `window.py:1493` | Start playing the new list, as opening the page does. |
| 5 | FlowFlight | A new pilot has nothing to press. "Find shots in some clips to score your flights" names a button in another module, and scores only appear after that whole job. | Checked: `dark-100/03-flowflight-new` | An Add flights button that analyses and scores here. |
| 6 | Everywhere, while busy | During finding or exporting, Home, the module tabs, Rate and Label do nothing and say nothing. Add clips is worse: it opens the file picker, then ignores what was picked. Dropped files get only the "no drop" pointer. | Checked for Home and tabs, code for the rest; `window.py:839`, `855`, `1075`, `1095` | Show those controls as unavailable, with one line saying why. |
| 26 | Review | Removing the last shot says "Ctrl+Z brings it back", but the app jumps to Clips, closes the Review step, and Undo only works in Review. The edit is gone until Find shots runs again. | Code; `window.py:1514`, `1549`, `review.py:867` | Stay in Review with an empty timeline, Undo and Add a shot. |
| 27 | Closing okFPV with AnaHD open | If you press close and then cancel in AnaHD, okFPV remembers the close. Shutting AnaHD later shuts okFPV too. Closing during Find shots does not ask at all. | Code; `window.py:1772` | Forget the close when it was cancelled; ask in both cases. |
| 28 | Label tricks | With no clips, picking a folder without recordings opens the folder picker again, and again, until Cancel, with no reason given. | Code; `window.py:1114` | Say "No recordings in that folder" and stop. |

### B. Confusing or buried

| # | Screen | What goes wrong | Evidence | Fix |
|---|---|---|---|---|
| 7 | FlowFlight, flight card | The video overlay (Save replay, Save score clip) is the module's best output and sits at the bottom of the card, under ten rows. On a card with a warning the last button is cut off, even in a 994-high window. | Checked: `dark-100/32-flowflight`; `pilotpage.py:311` | Move the save buttons under the score. |
| 8 | Label tricks | Mouse Back does nothing, unlike every other page. | Checked: stayed on the page; `window.py:739` | Add the page to Back and Forward. |
| 9 | Teaching the app | Three places ask similar questions with different words: Rate shots, Label tricks, and "Right name?" plus stars in Review. Nothing says they feed the same thing. | Checked: `16-rate`, `18-label`, `22-review-shot` | Keep all three, one name for the group ("Teach the app"), same wording. |
| 10 | Rate and Label with no clips | The Rate button on the empty page asks for a folder; Ctrl+R only says "Add some clips first". Label adds up to 12 of the newest recordings from the last folder without saying so. | Checked and code; `window.py:1124` | One behaviour for button, menu and shortcut; say what was added. |
| 11 | Names | Inside okFPV: "About FPVEdit", "FPVEdit needs FFmpeg", "Pilot: my scores" and "the Pilot page" for FlowFlight. | Checked: `menu-main`, `dlg-about`, `dlg-settings2`; `window.py:669`, `670`, `review.py:268` | The app is okFPV, the module is FlowFlight. FPVEdit alone keeps its name. |
| 12 | Menu | "Show my shot ratings" opens a data folder, not ratings. "Show the log file" opens the log's folder. | Code; `window.py:1806` | "Open the data folder", "Open the log folder". |
| 13 | Notes | Shows raw FFmpeg output and `uv sync --extra ml` to a pilot. | Checked: `dlg-notes` | A plain sentence per clip; details stay in the log. |
| 14 | Home | FlowFlight's status is "54 / 64" with no words. | Checked: `35-home`; `window.py:852` | "Freestyle 54, Flow 64". |
| 15 | Header | The three module tabs are icons only; their names are in tooltips. | Checked, all pages | Add the name beside the icon when there is room. |
| 16 | AnaHD | "Opening AnaHD" is a bare title for up to 60 s. If it never opens, the page says "AnaHD stopped", as if it had run. | Checked: `10-anahd-opening`; `anahdpage.py:42`, `424`, `441` | Show the running bar; separate text for "did not open", with the log folder. |
| 17 | AnaHD | Nothing says a cleaned recording can go back into an edit. | Code | One line on the page and in the docs. |
| 18 | FlowFlight list | Two real, full-speed recordings were disqualified as possibly "sped up". | Partly checked: seen with the models off, so it may differ in normal use; `../scoring.py:220` | Re-check with the models on before touching the limit. The trick branch changes scoring too. |
| 29 | Review messages | Messages show only on the overview panel. With a shot open, a rating or name that could not be saved, or a swap that is not possible, looks like a dead button. | Code; `review.py:426`, `1074`, `1098`, `1479` | Show messages where every panel can see them. |
| 30 | FlowFlight, Tricks | Changing the conditions filter updates the totals and chart but not the tricks below. | Code; `pilotpage.py:363` | Update the tricks too. |

### C. Small

| # | What | Evidence | Fix |
|---|---|---|---|
| 19 | Clip errors ("Can't read", "Nothing usable") keep the reason in a tooltip. | `13-clips-analysing` | Put the reason on the card's second line. |
| 20 | Recording type is only on right-click. | `menu-clip-type`; `cliplist.py:193` | Make the type label on the card clickable. |
| 21 | Encoding and save folder are in both Settings and Export. | `dlg-settings2`, `dlg-export` | Keep both; label the Settings ones "Default". |
| 22 | Clear my ratings asks to "Forget all 0 of your shot ratings". | `dlg-clear2` | Turn the button off when there is nothing to clear. |
| 23 | A finished replay has no done page: it goes back to FlowFlight and opens the folder. | Code | Reuse the Done page. |
| 24 | On a wide screen, the clip list, Work and Done pages leave most of the window empty. | `43-wide-clips`, `31-done` | Leave for later. |
| 25 | "No music. the montage is silent." has a small letter after the full stop. | `dlg-export` | Goes away with 3. |

## The main jobs

| Job | New pilot | Regular pilot |
|---|---|---|
| Clips to montage | Clear from start to finish; each page has one obvious next step. Trips on 3 and 4. | Fast, since clips are analysed as they are added. Risks losing edits (2). |
| FlowFlight overlay | Stuck at the first page (5). Must find FPVEdit, run Find shots, come back, pick a flight and scroll. | Works, but the buttons are buried (7) and there is no done page (23). |
| AnaHD | Good: says size, price and graphics card before downloading, and can be cancelled. | Opening gives no sign of life (16); later clips are not passed on (code). |
| Rating shots | One key per shot, clear. Different start depending on the button (10). | Fast. |
| Labelling tricks | Twenty keys is a lot, but search and "App is right" help. | Fast. Shows honestly how often the app is right. |

## What works and should stay

- One main button per page, always in the same corner.
- Analysis starts when a clip is added; Cancel keeps what is done.
- Undo for every edit inside Review, coloured key hints, one-key rating and labelling.
- Error states use words, not only colour. Progress shows a percentage, the current step and time left.
- Plain claims: nothing is uploaded, scores are estimates, trick names are not recognised tricks.
- The look: one system across all three modules in both themes. The module colours tell you where you are.

## Everything in the app

**Window.** Home link; module tabs; steps 1 Add clips, 2 Find shots, 3 Review, 4 Export; menu; window buttons. FPVEdit alone has Pilot, theme and Menu buttons instead of tabs.

**Menu.** Light or dark mode; Add clips (Ctrl+O); Add a folder; Remove all clips; Undo (Ctrl+Z); Settings (Ctrl+,); Show the log file; Rate shots (Ctrl+R); Label tricks (Ctrl+L); Show my shot ratings; Pilot: my scores; About; Quit.

| Page | Controls | For |
|---|---|---|
| Home | Three panels with a status line | Pick a module |
| Clips, empty | Add clips, Add a folder, Rate shots, Label tricks, drop anywhere | Start |
| Clips | List (drag to order, right-click for recording type), Add more, Add a folder, Remove selected, Label tricks, Rate shots, Find shots | Choose and order recordings |
| Work | Percent, bar, status, time left, clip list, Cancel | Finding and exporting |
| Review | Montage and Longest lines tabs, player, Play, Full screen, timeline, Clips, Notes, Export | Check the edit |
| Review, overview | Add a shot, Find a missed shot, Add music, up, down, Remove | Change the whole montage |
| Review, one shot | Right name (Yes, No, Other), five stars, Trim start and end by 0.5 s, Loop, Swap, Remove, Previous, Next, Done | Change one shot |
| Review, chooser and finder | List, Cancel, Add or Swap; recording, slider, Play, Mark a shot here | Bring in another shot |
| Done | Open video, Show in folder, Back to review, New montage | Finish |
| Rate shots | 1 to 5, Undo last, Skip, Back | Teach taste |
| Label tricks | 19 trick names, Not a trick, search, App is right, Undo last, Skip, Back | Teach trick names |
| FlowFlight | Tricks or Flights, conditions filter, totals, recap, badges, weekly challenge, chart, order, list | Scores over time |
| FlowFlight, card | Count it anyway, Save replay, Save score clip, Save score card | One flight, and the overlay video |
| AnaHD | Download, Update, Open, Cancel, then AnaHD's own window | Clean analog footage |

**Shortcuts.** Review: Space, F, Esc, Left, Right, M, 1 to 5, Del, double-click for full screen. Rate: 1 to 5, S or Right to skip, Backspace or Ctrl+Z, Esc. Label: 1 to 0 and Q W E R T A P D V X, / to search, Enter or Y for right, S or Right, Backspace or Ctrl+Z, Esc. Mouse Back and Forward.

**Dialogs.** Settings: encoding, timeline colours, scoring, leave out disliked shots and its limit, clear ratings, save folder, clear measurements. Export: folder, name, shape, encoding, music, score overlay, open the folder. Also About, Notes, FFmpeg missing, Something went wrong, Stop and quit, Clear ratings, Replace file.

## The trick branch

`trick-reader-rebuild` changes little in the app window: key 0 in Label tricks becomes "laser flip" instead of "hurricane flip". What pilots will notice comes from the engine: a new overlay panel with a different font (Saira instead of Bungee), new scoring, perches, and new meanings for rodeo, hurricane and makita flips. It branched before the restyle, so the two need merging. Scoring and overlay work in this plan should wait for that merge.

## Could not be checked

- AnaHD running inside okFPV (the page around it was checked, with a stand-in).
- The Windows title bar in light mode when FPVEdit runs alone.
- The dot-matrix names on real Windows. They draw correctly offscreen in both themes.
- Stars and play signs: the offscreen drawing has no symbol font, so they show as boxes there. Not counted as a fault.
- Hover, dragging, focus movement and screen readers.
- A real export and a real AnaHD download. Done, exporting and download pages were set up by hand.
- The licence folder name in About drew in the wrong font offscreen; look at it once on Windows.
