# Make okFPV work as one app

## ELI5

okFPV looks like one app now, but parts of it still behave like three. This plan fixes that in 12 small steps. First come the things that hurt: the window that does not fit, edits that vanish, a false line about sound, and a tab that opens on a black picture. Then FlowFlight gets its own Add flights button, so it works without a trip to FPVEdit. Then the overlay buttons move to where you can see them. Last come the names, messages and small rough edges. The look does not change. No feature is removed except one duplicate menu line, and only if you agree.

## Before → after

| Before | After |
|---|---|
| Bottom of the window is off a 1080p screen at 150% | Every page fits 1280 x 672; FlowFlight scrolls |
| Dropping one clip wipes your edits | It asks first, if you had edited |
| "The montage is silent" | "You will hear the recordings' own sound" |
| Longest lines opens black, button says Pause | It plays |
| FlowFlight tells you to go to another module | Add flights, right there |
| Save replay is at the bottom, sometimes cut off | Save buttons sit under the score |
| Tabs ignore you during an export | They are greyed out, with the reason |
| "Pilot", "FPVEdit" and "FlowFlight" mixed | okFPV is the app, FlowFlight is the module |

## Why it matters

A new pilot who opens FlowFlight today cannot do anything there. A regular pilot can lose twenty minutes of editing with one dropped file. Neither shows up in tests, because every part works alone.

## What caused this work

Three modules, trick labelling and ratings were added one after another. The evaluation in `okfpv-ui-evaluation.md` drew every page and walked the five main jobs. Finding numbers below are from there.

## Big decisions

1. **FlowFlight gets an Add flights button.** Pick: yes. Its flights join the same clip list FPVEdit uses, and are scored as soon as each is analysed. One list is simpler than two, and the clips are ready if you want a montage next.
2. **Losing edits: ask, or keep them?** Pick: ask. Carrying edits over to a new set of clips would be better, but the shots are picked again from scratch, so matching old edits to new shots is guesswork.
3. **Rate shots, Label tricks and Right name.** Pick: keep all three and group the two pages under "Teach the app" in the menu. They ask different things, and each is quick.
4. **Remove "Pilot: my scores" from okFPV's menu.** Pick: yes. The FlowFlight tab does the same thing. It stays in FPVEdit on its own, which has no tabs.
5. **The trick branch.** Pick: leave scoring, trick names and the overlay picture alone here. That branch rewrites them, and touching both would make the merge painful.
6. **Bigger outcome (recommended off):** add a flight once and okFPV scores it, offers the montage and offers cleaning from one page. It would take a new Home built around flights instead of modules, and AnaHD taking and returning files on its own. Worth a separate plan after this one has been used for a while.

## Implementation plan

The pages are sound; the joins between them are not. The one idea is to fix the joins with what is already there: the same clip list, the same analyser, the same scoring call. The new parts are one button, one question box and one shortened label. Nothing gets a new colour, font or style. Two dead ends go away, and one menu line.

Each step is one commit, in this order. Tests run offscreen, and only the affected ones. "Render" means drawing the page again in both themes at 100% and 150% and reading the picture.

**Part 1: what hurts**

1. **Make every page fit 1280 x 672** (finding 1). Put the FlowFlight page in a scroll area. Shorten the Review caption with an ellipsis and keep the full text as its tooltip. When the saved or default window is bigger than the screen, open at the screen's size.
   Files: `pilotpage.py`, `review.py`, `window.py`. Watch for: the caption holds coloured text, so shorten the words before adding the colour; and the flight list needs a set height, or the page and the list fight over the mouse wheel.
   Done when: a test with long file names and seven flights finds no page needing more than 1280 x 628 (the header takes 44), in okFPV; and the 150% renders show every bottom button.
2. **Stop losing edits** (2, 26, 27). One helper, used by add, drop, reorder, remove, recording type, Find shots again, Remove all clips and New montage. It asks only if the montage was edited since it was made or exported. Buttons: "Keep my montage" and "Start again". Keeping it after a drag puts the order back. An edit in either tab counts, and so does added music. Removing the last shot stays in Review, where Undo works. Closing okFPV asks during Find shots too, and a cancelled close is forgotten.
   Files: `window.py`, `model.py`.
   Done when: a test for each of the eight actions shows the edits survive "Keep my montage", an unedited montage is never asked about, Undo brings back the last shot, and closing AnaHD after a cancelled close leaves okFPV open.
3. **Tell the truth about sound** (3, 25). "No music. You will hear the recordings' own sound." If none of the recordings has sound, keep "silent". Fix the small letter in Export.
   Files: `review.py`, `window.py`.
   Done when: tests cover no music with sound, no music without sound, and music that ends early.
4. **Play when the tab changes, and show messages everywhere** (4, 29). Reset the button and caption too, since a tab with no lines has nothing to play. Move the message line above the side panels.
   Files: `review.py`, `window.py`.
   Done when: after switching either way, a test finds the player playing, the button and caption matching it, an empty tab says Play, and a message shows with a shot open.

**Part 2: one app**

5. **Add flights in FlowFlight** (5, 30). A main button when empty, a normal one otherwise, plus drop. Clips go to the shared list; each is scored when its analysis ends, using the existing scoring call. The page stays on FlowFlight, and step 2's question protects an edited montage. The Tricks view follows the filter and new flights. The page shows "Reading 2 of 5" while it works, and names any file it could not read. If scoring is turned off in Settings, the page says so and offers to turn it on.
   Files: `pilotpage.py`, `window.py`.
   Done when: a test adds two made-up flights from an empty FlowFlight and both get scores without Find shots; finding shots afterwards does not add them twice.
6. **Bring the overlay buttons up** (7, 23). Order on the flight card: score, warning, save buttons, then the breakdown. The saved score card picture must not show a gap where the buttons were. A finished replay or score clip shows the Done page with Open video, Show in folder and Back to FlowFlight.
   Files: `pilotpage.py`, `window.py`.
   Done when: a render of a card with a warning shows all its buttons at 150% without scrolling the card, and a test lands on Done after a replay.
7. **Say why things are unavailable while busy** (6). Grey out Home, the tabs and the menu items that cannot run, Add clips included, with "Finish or cancel the export first" as tooltip and, for a drop or a shortcut, as a line on the work page.
   Files: `window.py`, `homepage.py`.
   Done when: a test checks each control during finding and exporting, and that all come back after finish, cancel and failure.
8. **Back, Forward and one way to start** (8, 10, 28). Label tricks joins Back and Forward. Rate shots with no clips behaves the same from button, menu and Ctrl+R: it asks for a folder. Label tricks says how many recordings it added. A folder with none says so, and does not ask again by itself.
   Files: `window.py`, `labelpage.py`.
   Done when: tests cover Back and Forward on Label, all three ways into Rate, and an empty folder asking only once.

**Part 3: words and small things**

9. **Names and menu** (9, 11, 12, 14, 15). okFPV in About, window titles and messages when it is okFPV; FPVEdit when it runs alone. FlowFlight instead of Pilot. "Open the data folder" and "Open the log folder". A "Teach the app" group. Home says "Freestyle 54, Flow 64". Module names beside the tab icons when the window is at least 1280 wide.
   Files: `window.py`, `dialogs.py`, `review.py`, `titlebar.py`.
   Done when: a test reads the menu, About and Settings text for both products and finds no wrong name; renders show the tabs and steps do not touch at 1280.
10. **Plain messages** (13, 19, 20, 22). Notes and clip cards give the reason in one sentence; the FFmpeg text goes to the log only. The recording type on a card can be clicked. Clear my ratings is off when there is nothing to clear.
    Files: `window.py`, `cliplist.py`, `dialogs.py`.
    Done when: a test with an unreadable file finds no path, exit code or `uv sync` in Notes, and finds them in the log.
11. **AnaHD's waiting and failing** (16, 17). A moving bar while it opens. "AnaHD did not open" with Try again when it never appeared; "AnaHD closed" only when it had. Keep what AnaHD printed in the log, so the reason can be found. One line saying a cleaned recording can be added to FPVEdit like any other.
    Files: `anahdpage.py`.
    Done when: tests with the stand-in cover opened then closed, and never opened.
12. **Look at everything once more.** Redraw all pages, read every picture, update the README, changelog and `docs/limitations.md`, and run all the checks.
    Done when: lint, types and tests pass, each finding is marked fixed or left with a reason, and the Settings labels say "Default" (21).

**If something fails:** each step stands alone, so it can be reverted without the others. Steps 5 and 6 depend on 1. If a flight cannot be scored, the page says which and why, and the others still count.

**Left out on purpose:** wide-screen space (24), and the "sped up" warning on real flights (18). The second needs a check with the models on, after the trick branch is in.

### Alternatives

- **Rebuild around flights now.** Closer to the ideal, but it would hold up fixes that take a line or two. See decision 6.
- **Shrink FlowFlight instead of scrolling it.** The chart and list would become too small to read, and more badges would break it again.
- **Keep FlowFlight's flights in their own list.** Safer for the montage, but every recording would be analysed and managed in two places. Step 2 protects the montage anyway.

### Trade-offs

- One more question box, though only for people about to lose edits.
- FlowFlight scrolls on small screens.
- Flights added in FlowFlight also show up in FPVEdit's list.

### What can't be undone

Nothing: every step is an ordinary code change on a branch. Recordings are only read, and saved scores, ratings and trick answers keep their format.

### What's still uncertain

- AnaHD inside okFPV, the light title bar of FPVEdit alone, and the dot-matrix names have not been seen on real Windows. One look at the end settles all three.
- Whether step 5 slows FlowFlight with a whole folder of flights. It uses the same background analysis as FPVEdit, so it should not.
- This branch, the restyle and the trick branch meet in `window.py` and `labelpage.py`. Suggested order: restyle, this, then the trick branch.

## Review record
