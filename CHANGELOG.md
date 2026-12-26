# Changelog

## Unreleased

- **Combo sounds come first.** Home, the FlowFlight page, the export window and the README now lead
  with the sound each linked trick plays, one step higher every time. The export window says when
  music replaces them.
- **Eight combo sounds are built in**, made by the app itself with 8-bit console waves. Your own
  files in the `streak sounds` folder still come first, and Settings can turn the sounds off.
- **A logo for every app.** okFPV, FPVEdit, FlowFlight and AnaHD each have their own, drawn in
  dots like their names, in the header, on the tabs, on the program and in the installer. FPVEdit
  no longer shares okFPV's goggles, and its name is green like its tab.
- **Windows shows the app, not Python.** Task Manager lists okFPV and FPVEdit by name with their
  logo, from source too, and shortcuts, taskbar pins and the open window share one button.
- **okFPV can be installed.** It has its own Windows installer and installs beside FPVEdit, with
  its own ratings, scores and settings. The first time it starts it copies what you already have
  in FPVEdit, whose own files are only read. Montages go to `Videos\okFPV`.
- **Sound stays in step after missing frames.** When a recording has a gap (frames the camera
  never wrote), the picture skipped it but the sound did not, so the sound and trick overlay
  ran late by the gap's length. Both now skip the gap with the picture.
- **Joined recordings and playlists are refused with a reason.** A file made by joining two
  recordings end to end (its clock starts over part way) and a playlist renamed to look like a
  video are no longer read as one recording; the app says what is wrong and leaves them out.
- **Trick overlays work from any folder**, including folders whose names have quotes, brackets,
  commas or semicolons.
- **Label tricks:** an answer given before the trick was watched now says so, and a skipped
  trick comes back later instead of being dropped.
- **okFPV works as one app.** Add flights straight on the FlowFlight page: they are read and
  scored there, and it says which file could not be used. The app is called okFPV and its
  scores page FlowFlight everywhere; FPVEdit on its own keeps its name. The module tabs show
  their names when the window is wide enough, and Home says which score is which.
- **Edits are not lost.** Anything that would start an edited montage again asks first.
  Removing the last shot keeps you in Review, where Undo brings it back. Closing while shots
  are being found asks too.
- **Every page fits a 1080p screen at 150% scaling.**
- **Replays and score clips** have their buttons at the top of the flight's card and finish on
  the Done page, like a montage.
- **Busy means busy.** While shots are found or a video is made, what cannot be used is greyed
  out and says why.
- **Rate shots and Label tricks** are together under Menu > Teach the app. With no clips added,
  both work from a folder; Label tricks says which recordings it added, and a folder without
  any says so. Back and Forward reach Label tricks.
- **Plain reasons.** A clip that cannot be used says why on its card, Notes are single
  sentences, and FFmpeg's own output is only in the log. Click the recording type on a card to
  change it.
- **AnaHD** shows that it is opening, and if it never appears the page says so and offers to try
  again. What it printed is kept in the log.
- Without music, Review and Export now say that the exported video keeps the recordings' own
  sound, and that the preview has none.
- **Remove a flight** from your FlowFlight history, such as a test clip. The recording is not
  deleted, and the flight stays away until you add it to FlowFlight again.
- **Find a missed shot**: click anywhere along the bar to go there, or press Left and Right to
  move 5 s.
- **Controls where you use them.** Timeline colours are chosen beside their legend in Review,
  the save folder only when exporting and the video encoding only in Settings, which is now in
  four groups. The first page only asks for clips; Rate shots and Label tricks are under Menu
  and on the clips page.
- **Clearer words.** Trim buttons say Longer and Shorter, the FlowFlight lists say what they
  choose, and hovering a part of a score explains it. Adding recordings that are already listed
  says so, clearing saved measurements asks first, and the menu turns off what would do nothing.
- Leaving out shots by predicted stars stops at 4: "below 5" left out nearly everything.
- **Each camera's own lens.** Turns were measured as if every camera had the same fisheye
  lens. An action camera's "linear" picture draws its edges far larger than its middle, so in
  a fast turn half of it seemed to disagree with the rest. The app now works out from the
  footage itself how wide the camera sees and how it draws, and measures through that. A
  flight too dark to tell takes the lens of other recordings of the same kind. Two cameras
  whose clocks run apart are lined up along the whole flight.
- **Flying past things is no longer taken for turning.** Low over grass or along a wall, near
  things sweep by as fast as in a flip, and the app read hundreds of degrees a second of roll
  that never happened. It now finds how the camera turned and which way it flew together, and
  tells which way is up from the ground it flies over, where the picture shows little else. It
  also allows for the sensor being read row by row, which made back flips read too long and
  front flips too short.
- **Two answers for one picture.** Over flat ground a picture can be explained in two ways that
  fit equally well, with different turning. The app now keeps both and picks between them over
  the whole recording. Against a gyro log, what was left over in fast flying fell to about 6
  degrees a second from 14, and the worst moments to a fifth.
- **More read from the picture alone.** Without a gyro log the app now sees a perch, tells a
  flip from a power loop by whether the quad's path turned with it, and knows a dive or an
  orbit by which way the quad flew. It also finds how far the camera is tilted up from only a
  few rolls or spins. On a flight with 22 named tricks it now reads 19 without the gyro log.
- **Orbits and figure 8s.** Circling something with the nose kept on it is now named. The app
  works out from how the quad leans whether it slid round sideways (an orbit) or flew round
  nose first (an ordinary banked turn), and from the picture whether one thing stayed in the
  middle while the rest went by. Two orbits, one each way, are a figure 8.
- **Goggles and action camera read together.** When a flight was recorded by both and there is
  no gyro log, the turning comes from whichever camera saw it more clearly at each moment, and
  both help to settle which way was up. One camera often blurs where the other does not. Each
  is also read on its own, and a trick gets the name most of the three readings give it. The
  camera that saw the turn more clearly counts for more, and what one camera alone read from a
  blur is left out.
- **Your answers teach only what they can.** An answer given in Label tricks names similar turns
  later on. Whole flights are now read in true degrees, so answers about turns measured the old
  way no longer rename them; new answers do.
- **Every trick the app can name is in the trick book,** with what it looks like. Fourteen were
  missing, among them the Rubix cube, the Immelmann and the moonwalk.
- **A gyro log that belongs to another flight is refused.** The app used to take the closest fit
  it could find. Finding how an unknown camera's gyro sits is also about 70 times quicker.
- The rules that find shots, crashes and dead space see turning in the scale they were set on,
  now that it is measured in full.
- Closing the window twice, or after its analysis had stopped, no longer ends in an error.
- **The altitude is read from the OSD.** Where the goggles' recording shows it, a split-S or a
  tornado dive has to lose height to be called one.
- **Fast turns are measured in full.** A snapped flip or roll used to read well short of what it
  turned. It is now measured a second time with the picture turned back by the first answer.
  Slow turns read short too, as bare sky, the OSD and the props stay still; those points no
  longer count.
  Recordings are measured again once after this update. Measuring this exactly takes more
  work, so each recording now has several processor cores working on it.
- **A spin that comes back to the same view went all the way round.** The app compares the
  sharpest pictures just before and just after each fast turn. Where both show the same scene,
  it knows how the camera is turned now against before, however blurred the turn itself was.
- **Moonwalks, Vanny rolls, juicy flicks, sick flips and Rubix cubes** are told apart from the
  flips and rolls they are made of, by the pauses in them and by where the quad ended up.
- **Which way is up, without a gyro log.** Recordings with no gyro log now get their "up"
  from many more pictures: four a second through the tricks and one a second between them.
  The gravity model takes every picture for an upright one, so one taken upside down came out
  as its mirror and named the wrong trick. The app now settles all the readings together with
  how the picture turned, and uses them to put right the turns the picture reads short.
- **Inverted yaw spins and quick orbits** are named, a yaw spin thrown at the ground stays a
  yaw spin, and a slow roll over something is a barrel roll or a corkscrew.
- **Loose split-S.** A half roll that stops on its side, or a short pull out, still makes a
  split-S when the quad came out upright and lower.
- **Mouse side buttons.** The Back and Forward buttons on the side of the mouse (and the Back and
  Forward keys) now work in FPVEdit and okFPV. Back does what the page's own back control does:
  Review goes to Clips (first closing an open shot editor, chooser or finder panel), Done to
  Review, Rate and FlowFlight to Clips, and in okFPV the three module tabs to Home. Forward
  redoes the last Back until you go somewhere else. Both do nothing while work is running. Over
  the AnaHD window itself the click goes to AnaHD.
- **Tricks from an action camera's gyro.** When a `.gcsv` gyro log (Gyroflow's format, as a
  RunCam Thumb 2 writes it) sits beside a camera file, every turn is measured from the gyro
  instead of the picture: a full flip reads 360 degrees instead of the 200-280 the picture
  shows, and turns in the dark or in blur are no longer missed. The log is lined up with the
  picture by itself (on two Thumb 2 flights the two matched at 0.92-0.97, offset about 40 ms)
  and the command line says so; a goggle recording paired with that camera file takes the
  same names. The flight itself (arming, crashes, dull stretches) is still found from the
  picture. A tic-toc whose rocks mix in some pitch is now found too.
- **Makita flips are named as what they are.** A makita flip is a yaw spin flown with the quad
  on its side. It used to be named from a roll and a yaw mixed in one turn, which is not
  the trick. Now, with the gravity model, the app reads which way is down just before a
  turn and follows it through: a yaw spin of 270 degrees or more on the quad's side is a
  makita flip. Without the gravity model no turn is called a makita flip.
- **A trippy spin needs the camera looking up.** A trippy spin is a reverse orbit, the
  quad's top to a tree or a pillar, so the camera looks up. Any slow, steady spin about
  the lens used to be called one, so rolls over a field were named trippy spins. Now the
  gravity model reads where the camera looked through the spin (from the picture's
  lines, so indoors works too): up is a trippy spin, clearly down a tornado dive, and
  about level keeps its roll or corkscrew name. Without the gravity model neither name
  is given. Clips with a gyro log get the same reading. Saved combos are scored again.
- **Gyro logs are trusted only where they reach.** Where a camera's gyro log starts late
  or ends early, the turns there are read from the picture as on any clip, instead of
  being scaled up as if the gyro had measured them. A log whose last line was cut off
  (the camera lost power) keeps all its other readings.
- **Unsure turns are not named as position tricks.** A turn the rules could only call a
  plain flip takes the name of the closest dictionary turn, and that is now always a
  turn's name (a back flip, a roll, a laser flip...), never a trick defined by where the
  quad went, such as a huck or a Matty flip. A plain roll stays a roll. A "yes" given to
  a rodeo, hurricane or makita flip before those names changed meaning no longer teaches
  that name; names you picked yourself still do.
- **Combo names match what pilots call them.** A flip and a roll in one turn is now a
  laser flip (it was called a rodeo or hurricane flip). With the gravity model, a turn on
  pitch, roll and yaw at once is a rodeo flip. A hurricane flip (a roll, then a roll with a
  yaw spin) is no longer given to a single turn. The trick descriptions were corrected by
  a pilot against the trick dictionary's clips: taps are with the bottom of the quad, and
  a trippy spin is a reverse orbit.
- **FlowFlight scoring and effects reworked.** Combos now score like a skateboarding game:
  each trick has its own points from the movement it takes, how precise it must be and its
  risk of crashing (a flip 100, a power loop 400, a prop skid 600, a trippy spin with a
  flip in it 740), the same trick again in the flight is worth half as much each time (so
  spamming an easy trick never adds up to a hard one), and the multiplier counts different
  tricks, so variety beats repeating one trick. Everything sits in a panel down one side,
  placed where it covers none of the recording's OSD (found on each recording, so any OSD
  layout works, in vertical clips too): a banner with the streak word (GOOD, GREAT,
  AWESOME, PERFECT, INSANE, UNREAL) that changes as each trick lands, the combo's points and multiplier, and its
  last tricks with what each added; a lone trick says JUST ONE. It looks like an 8-bit
  game, all square pixels and flat colours: trick names slam in big, a bar shows the time
  left to chain the next one, each kind of trick lands with its own burst of sparks, bigger
  with the streak, the picture's edges burn in blocks from PERFECT up (never over the OSD),
  and the tier colours sweep from cyan to gold. The FlowFlight page's scores and bars match.
  A turn too blurred to name is scored as its strongest axis (back or front
  flip, roll or yaw spin) instead of a bare "flip". Flights already scored are scored
  again by the new rules when they load.
- **Analog, HDZero and action-camera recordings.** FPVEdit now tells which kind each recording
  is (analog goggles, HDZero digital goggles or an action camera such as a RunCam Thumb 2) from
  its size, frame rate, the maker named in the file, a `.gcsv` file beside it and its picture,
  and the command line shows it. An action cam is edited by its motion alone, never by an OSD.
  Name the kind yourself with `--source analog|hdzero|action` if it guesses wrong. Recordings
  of any size and rate (540p to 4K, 25 to 120 fps) are accepted, and 4K ones are analysed
  faster: smaller sample frames, a skipped loop filter and, where an NVIDIA GPU can decode the
  file, GPU decoding with a fall back to the CPU (`FPVEDIT_NO_HWDECODE=1` turns it off).
  Analog results are unchanged. Black bars alone no longer mean analog: a clean picture with bars (HDZero in 4:3) is HDZero.
- **Recording type on the clip cards.** Once a clip is analysed its card shows what kind of
  recording it is (Analog, HDZero or Action cam), and hovering the card says why. If it guessed
  wrong, click the type on the card (or right-click the card) and name the kind (the card then reads
  "(set)"); only that clip is analysed again, quickly, since its measurements are kept. Auto
  goes back to what was found.
- **HD on-screen display.** The throttle, arming and disarming are read from recordings whose
  Betaflight display is drawn in the wide 16:9 digital layout (HD goggle recordings at 720p60,
  720p90 or 1080p30), as they are from analog ones. The character size is measured from the
  recording instead of assumed, and text the goggles add themselves (channel, power) no longer
  hides the layout going away. Fixed on analog too: a throttle read from a flight under a
  minute long came out one digit too high (0 read as 1, 49 as 60); it is read again, once
  per recording, with the right digits. Checked on generated HD recordings and two real analog
  ones; not yet on real HD footage.
- **Longest lines in the Edit tab.** A Montage | Longest lines switch above the preview shows
  the same analysis as each recording's longest lines. Each line's panel shows its length, its
  events and how it ended; trim, swap, remove, loop, music and vertical export work as for
  shots, and the file is named `_lines`.
- **Best line on the Pilot page.** The longest line found in your counted flights, as m:ss next
  to your scores, once a longest-lines run has measured one.
- **Longest lines (command line).** `fpvedit --lines a.ts b.mp4` makes one montage of each
  recording's longest unbroken runs of flying: tricks, close passes or fast flying with at
  most 8 s of nothing between them, 10 s or more. A run that ends in a crash is kept up to
  the impact, failed move included. Each recording gives its longest line and any other line
  at least 80% as long (3 at most); every line plays whole, in input order, with sound,
  vertical and music as in a normal montage.
- **A new look, the same as dvsalas.com**, in dark and light: neutral greys, plain labels
  instead of small capitals, condensed headings, and red only for what is live (the playhead
  and running work). Ratings, recordings, scores, warnings and the module colours keep their
  own colours, and the app and module names stay in dot-matrix letters. Moving with the keyboard puts a clear outline around the button you are on.
  The fonts Sofia Sans and Martian Mono (SIL Open Font License) are bundled.
- **Blurred flips are found.** Where the picture smears so badly that motion tracking gives
  up, a turn of 110 degrees in a second now counts as a flip.
- **A clearer review page.** One preview instead of two, a shorter shot title, timeline
  labels that are never cut to dots, and ratings shown from grey to amber instead of red to
  green. The Rate page shows no step as current, and buttons share one shape.
- **Fewer flips left out.** Without a target length, the shots are chosen to show as many
  flips as possible; before, a flip beside a stronger shot could be dropped. On 12 test
  recordings every turn of 180 degrees or more now has a shot (6 of 49 did not).
- **The app has its own taskbar icon** when run from source.
- **Vertical exports are 1080x1920**, the size Reels, Shorts and TikTok expect, instead of
  the recording's own height (404x720 from 720p). The Export window says when a vertical
  montage is longer than 3 minutes.
- **The montage's sound is levelled** to about -14 LUFS with peaks under -1 dBTP, for music
  and for the recordings' own sound, by one overall volume change. Very quiet sound is
  raised by at most 12 dB. Audio is now AAC at 384 kb/s.
- **H.264 follows YouTube's upload recommendation**: High profile, 2 B-frames, a closed
  group of pictures of half the frame rate.
- **Tricks are measured, not guessed.** The motion alone under-counts fast flips in the
  blur (a full flip read 130-380 degrees). With the image tools installed
  (`uv sync --extra ml`), FPVEdit now reads which way is down in the frames just before and
  after each fast turn (GeoCalib) and works out how far the turn really went. A flip that
  came back round is named as one (or a double), on the quad's own axes with the camera's
  up-tilt taken out, and is no longer rated down as "not a full turn". One that did not is
  named by how far it got ("half roll", "3/4 back flip"). Turns gravity cannot see (a flat
  yaw spin, a frame too dark or broken up) keep the old name. About 110 MB of weights
  download on first use; readings are cached.
- **Right name?** The shot panel asks whether the trick's name is right (Yes, No, or pick
  the right one under Other). Your name is shown from then on, and the answers are kept on
  this computer (`my-names.jsonl`) to measure how often the names are right.
- **The throttle is read from the OSD.** FPVEdit finds the throttle reading burned into the
  DVR picture and reads it every 1/12 s, learning the OSD's digits from the flight timer
  (no font needed). Shots get notes like "throttle punch" (cut during a flip, then punched
  out), "throttle off" (a dive) and "high throttle", which the learned taste uses. The
  rating itself is unchanged. Recordings whose throttle is not on screen work as before.
- **Fewer tricks without a shot**: a trick in the first 2 s after take-off now gets a shot
  that starts at the take-off, and a shot whose end would cut through a flip now ends just
  after it instead of being dropped. On 11 test recordings, 249 of 304 found moments get a
  shot instead of 243.
- "No shots found" is said above the clip list instead of in a dialog you have to close.
- **The montage keeps the recordings' sound**, cut exactly with the picture (in sync to
  within a couple of milliseconds across every cut). Music, when added, still replaces it.
- **Find a missed shot**: on the montage page, play any whole recording, and at the moment
  you want press M (or Mark a shot here): a shot is built around it, cut in calm moments
  and out of any turn, and added to the montage.
- **FPVEdit learns from your edits**: when you export, what you did is remembered on this
  computer (shots you removed, kept, added or marked) and teaches the taste, more weakly
  than a star rating. The taste is always learned now; Settings > My ratings only decides
  whether shots predicted low are left out.
- Shots offered to add or swap come in the order of your predicted stars.
- Closing the window while a video plays, or while a frame of a recording is being read, no
  longer ends in a crash.
- A picture that never comes out of a recording is given up after a minute; before, the whole
  recording waited for it.

## 1.1.0 (2026-10-22)

- A new look, the same as dvsalas.com: amber accent, softer dark and warm light
  backgrounds, thin borders, rounded solid buttons and square tool buttons.
- The fonts Space Grotesk and Geist Mono are included (SIL Open Font License), so the app
  looks the same on every computer.
- New screenshots in the README.

## 1.0.1 (2026-10-22)

- Review page: the Music and Timeline colours labels sit on their own line, apart from
  their hints.

## 1.0.0 (2026-10-20)

First public release: a Windows installer with everything included (FFmpeg too).

- **Montage from many recordings**: add `.ts` or `.mp4` DVR recordings and FPVEdit picks
  every distinct flip, roll, spin and close pass, builds 8-15 s shots around them with the
  cuts in calm moments, and plays them in order.
- **Flight cleaning from the OSD**: boot screens, menus, the stats screen, static, time on
  the ground, crashes and repeated re-arming are left out; the moment before a crash stays,
  the impact does not; a short flight between two crashes can be a shot of its own.
- **Desktop app**: clips are analysed as soon as they are added; review the montage, trim,
  remove, reorder, swap or add shots, scan with the playhead, add music, undo.
- **Export**: H.264 MP4 as recorded or vertical 9:16 for phones; NVIDIA GPU encoding when
  available, CPU otherwise; every output is checked frame by frame before it is kept; an
  existing file is never replaced unless you choose to.
- **Ratings**: rate shots 1-5 on the montage page or the Rate shots screen; with
  Settings > My ratings on, later montages leave out shots predicted to be rated low.
- **Fast again**: measurements are saved, so a clip analysed before loads in seconds.
- **Private**: runs offline; nothing is uploaded.
- **Command line**: `fpvedit a.ts b.ts` (also `--trim`, `--vertical`, `--music`, `--length`).
- **Uninstaller**: removes the program and asks before removing your ratings and settings.

Known limitations: [docs/limitations.md](docs/limitations.md). The optional image
model (people, gaps, scenery in the learned ratings) needs a source install with the `ml`
extra; it is not in the installer.
