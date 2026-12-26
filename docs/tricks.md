# Tricks the app can name

FPVEdit names a trick from how the quad turned and where it was pointing while it did. It
follows the quad's attitude through the whole flight, cuts that into single turns, and
looks for the row of tricks that explains the turns best (`trickreader`). Each trick is
written down as its steps: which way it turns and how far, how hard, where the quad points
before and after, and for some whether it loses height. The attitude comes from whatever the
recording has:

- **An action camera's gyro log**, when one sits beside the file. This is exact.
- **The picture**, when there is no log: how the scene turns from frame to frame, and which
  way is up from a gravity model (the `ml` extra). Without that extra, simpler rules look at
  one turn at a time and know fewer names.
- **Both cameras**, when the goggles and an action camera recorded the same flight. A log on
  the camera then names the tricks in the goggles' recording too; without one, each moment is
  read from the camera that saw it more clearly.
- **The altitude on the goggles' screen**, where the OSD shows it.

The names follow a public freestyle trick dictionary of 93 tricks. What each trick is
was checked by a pilot against the dictionary's clips (taps are always with the bottom
of the quad; a trippy spin is a reverse orbit). Each trick was cut
into its own clip and measured with the same signals the app uses. The table below lists
every trick, what makes it different on camera, and the name the app gives it. "Not
named" means the app shows the shot but does not put a trick name on it.

How well it does, measured in December 2026:

- **A pilot's own flights.** On 11 recordings, day and night, a pilot had named 66 tricks and
  marked 21 other moments as no trick. The app names 55 of the 66 as the pilot did (46 of 53
  by day, 9 of 13 at night), and names nothing at 20 of the 21. On another flight, with 22 named tricks and a gyro log, it reads 21
  with the log and 19 from the picture alone.
- **The dictionary's clips.** Of the 64 tricks it is checked on (the ones a turn can show, plus
  position tricks that should get no name) it gets 53 right.
- **Simulated flights.** Of 240 tricks flown by a simulator, with a gyro log, 230 are right, and
  nothing is named during the plain flying between them.

The rules were tuned on the pilot's flights, so expect less on new ones. On three goggle
recordings no rule had been tuned on, the app noticed the flips in 13 of 16 stretches, but got
only 4 of the 9 tricks the pilot had named (an orbit, trippy spins, yaw spins, a back flip and a
roll) right, and it named three failed attempts as if they had worked. What those flights
showed has since been built in, so they now read 7 of 9, but that is no longer a fair test.
Night footage is the weakest. Some tricks cannot be told from turning at all: a skid touches the ground, a gap goes
through something. And pilots do not always agree with themselves: the same moment, filmed by
two cameras, was named a rodeo flip once and a split-S reverse once.

## How each family looks on camera

| Family | What the camera does |
| --- | --- |
| Flip | Turns about its side axis: the horizon sweeps up (back flip) or down (front flip) through the picture. |
| Roll | Turns about its own lens axis: the horizon rotates around the middle of the picture. Because the camera is tilted up, a roll also shows a little yaw the same way. |
| Yaw spin | Turns about the vertical with the horizon level: the world slides sideways. A yaw spin shows a little roll the opposite way. |
| Combo | Two axes at once in one turn: the horizon both sweeps and rotates. |
| Power loop | A slow full pitch turn over or around something, taking two seconds or more, with no fast flip in it. |
| Tic-toc | Quarter turns rocking back and forth on one axis, about one a second. |
| Trippy spin | A reverse orbit: the quad circles a tree or a pillar with its top facing it. The camera looks up and the picture spins steadily about the lens, nothing coming closer. Named only when the gravity model reads the camera looking up (indoors too: it reads the room's lines, not the sky). |
| Tornado dive | The same steady lens spin, but the camera looks clearly down. A spin with the camera about level is a roll or a corkscrew. Without the gravity model neither name is given. |
| Position tricks | Defined by where the quad is (a wall, a ceiling, a perch, a gap), not by a turn. |

## Every trick

| # | Trick | What sets it apart | App name |
| --- | --- | --- | --- |
| 1 | Hover | Holds still in the air | not named |
| 2 | Skating | Slides along just above the ground | not named |
| 3 | Flips | Front and back flip in place | front flip, back flip |
| 4 | Rolls | Roll left and right in place | roll |
| 5 | Flat yaw spin | Full turn about the vertical, level | yaw spin |
| 6 | Regular shove-it | Heads at an object and yaw spins a full turn over it | yaw spin |
| 7 | Switch shove-it | The same, spinning the other way | yaw spin |
| 8 | Dive | Drops straight down a face | not named |
| 9 | Reverse dive | Stops over an object and drops through a hoop below, nose a little up, as if falling backwards | not named |
| 10 | Regular huck | Punches up over an object, upside down above it, finishes the roll coming down; lower than the object before and after | roll |
| 11 | Switch huck | The same, rolling the other way | roll |
| 12 | Stall | Rides up an object to the top of the climb and comes back down the same way, facing the same way | not named |
| 13 | Wacky roll | Pitches up, a full roll, pitches back down | wacky roll, or roll |
| 14 | Disarm roll regular | Roll with the motors cut | roll |
| 15 | Disarm roll switch | The same the other way | roll |
| 16 | Disarm back flip | Back flip with the motors cut | back flip |
| 17 | Disarm front flip | Front flip with the motors cut | front flip |
| 18 | Tornado dive | Rolls steadily while dropping | tornado dive (needs "up"), or roll and corkscrew when the camera is about level |
| 19 | Power loop | Slow full loop over an object | power loop |
| 20 | Sideways power loop | A power loop around an object on the roll stick, the top of the quad facing it all the way round | not named |
| 21 | Split-S | Half roll then half back flip, reversing direction | split-S when it comes out lower, else roll |
| 22 | Look back | Starts a front flip, stops upside down looking back at what it passed, then finishes the flip | look back, or front flip |
| 23 | Flare stop | Pitches up hard to stop | not named |
| 24 | Perch | Lands on top of something | perch (with a gyro log) |
| 25 | Disarm perch | Perch with the motors cut | not named |
| 26 | Gap | Flies through a small opening | roll when it rolls through |
| 27 | Rail slide | Touches a rail and slides along it | not named |
| 28 | Nose up wall tap | Rises and pitches up to slow down, taps the wall gently with the bottom of the quad | not named |
| 29 | Nose down wall tap | Slows, turns its back to the wall nose down, taps it gently with the bottom of the quad | not named (a roll in it is named roll) |
| 30 | Regular wall tap | Turns a little towards a wall it flies along and taps it with the bottom of the quad | not named |
| 31 | Switch wall tap | The same, mirrored | not named |
| 32 | Inverted ceiling tap | Half flips upside down so the bottom of the quad taps a ceiling, then levels out | back flip |
| 33 | Flip ceiling tap | Back flip whose top, upside down, taps a ceiling with the bottom of the quad | back flip |
| 34 | Roll ceiling tap | Roll whose middle, upside down, taps a ceiling with the bottom of the quad | roll |
| 35 | Bonk | A deliberate wall tap, much like a nose up wall tap | not named |
| 36 | Wall ride regular | Flies along a wall on its side | not named |
| 37 | Wall ride switch | The same the other way | not named |
| 38 | Regular fakie wall ride | A wall ride that yaws to travel backwards, then backs away from the wall | not named |
| 39 | Switch fakie wall ride | The same the other way | not named |
| 40 | Wall ride rewind | Rides a wall, then goes back along about the same path facing the same way, like a rewound video | not named |
| 41 | Skimming | Flies low over water or grass | not named |
| 42 | Flippy-floppy | Quick half rolls back and forth | flippy-floppy, or its rolls and flips |
| 43 | Tic-toc | Rocks side to side and really moves across: left, then right of the tree | tic-toc |
| 44 | Rewind | Goes back the way it came still facing the same way, like a rewound video | not named |
| 45 | Regular sideways rewind | Half a U-turn, then flicks back the way it came facing the same way, ending near the start | not named |
| 46 | Switch sideways rewind | The same the other way | not named |
| 47 | Cali slide | A disarmed skid with the quad facing sideways | not named |
| 48 | Skidding | Disarms and slides along the ground | not named |
| 49 | Prop skid | A skid that stays armed, pitching forward to push along | not named |
| 50 | Fakie skid | Skids backwards | not named |
| 51 | Fakie prop skid | Prop skid backwards | not named |
| 52 | Dark slide | A disarmed skid facing backwards, then arms again | yaw spin |
| 53 | Knife edge | Flies on its side | not named |
| 54 | Butter knife | A knife edge with the nose looking up | not named |
| 55 | Knife edge roll | A roll timed so the quad is on its side as it passes through a narrow gap | roll |
| 56 | Knife edge front flip | Knife edge through a gap, then a 360 pitch forward | knife edge front flip, or front flip |
| 57 | Knife edge back flip | Knife edge through a gap, then a 360 pitch backwards | knife edge back flip, or back flip |
| 58 | Regular orbit | Circles a pole or tree that stays in the middle | orbit |
| 59 | Switch orbit | The same the other way | orbit |
| 60 | Matty flip | A front power loop: over the object, pitching forward to reverse back through it | Matty flip, or front flip |
| 61 | Vanny roll | A half yaw to face backwards, then a reverse corkscrew | Vanny roll |
| 62 | Juicy flick | Flicks over an object on pitch until upside down looking back, then a half roll and a half yaw to face forwards | juicy flick, or laser flip when it runs together |
| 63 | Throw back | Climbs nose a little up and throttles to head backwards while levelling out; not a flip | not named |
| 64 | Immelmann | Half loop up then half roll level | Immelmann, or roll |
| 65 | Moonwalk | Back flip that stops upside down travelling backwards a while, then finishes: a stretched power loop | moonwalk |
| 66 | Split-S reverse | Rolls upside down at a hoop, then pitches forward upright with throttle to carry on through it backwards, same height | split-S reverse |
| 67 | Reverse power loop | A power loop played backwards: backwards through the hoop, back over it, and backwards through again | not named |
| 68 | Barrel roll | One turn of a corkscrew: a roll around a line | barrel roll |
| 69 | Corkscrew | Several barrel rolls with throttle, so the rolls are big | corkscrew |
| 70 | Regular rodeo flip | On one forward arc: pitch up 180, yaw 90 left, 360 spin, yaw 90 left, pitch up 180 | rodeo flip |
| 71 | Switch rodeo flip | The same, mirrored | rodeo flip |
| 72 | Sick flip | Flips upside down, rolls upright and on round to upside down again, then finishes the flip | sick flip |
| 73 | Rubix cube | Flips upside down, a full roll there, then finishes the flip | Rubix cube |
| 74 | Regular hurricane flip | Two rolls over an object, the second with a full yaw spin at the same time | hurricane flip, or a laser flip and a yaw spin |
| 75 | Switch hurricane flip | The same the other way | hurricane flip, or a laser flip and a yaw spin |
| 76 | Makita flip regular | Rolls onto its side (perpendicular to the ground), yaw spins there, rolls back | makita flip |
| 77 | Inward makita flip | The same spun the other way | makita flip |
| 78 | Laser flip | A rubix cube done fast, so the flip and roll run together | laser flip |
| 79 | Switch laser flip | The same the other way | laser flip, or corkscrew when its turns come apart |
| 80 | Double flip Matty | A front flip over the object, then a stretched second flip reversing back through it | double flip Matty, or front flip |
| 81 | Roll Matty flip | A roll over the object, then a stretched flip reversing back through it | roll Matty flip, or a roll and a front flip |
| 82 | Regular inverted yaw spin | Upside down, spins about the vertical | inverted yaw spin |
| 83 | Switch inverted yaw spin | The same the other way | inverted yaw spin |
| 84 | Inverted yaw tic-toc | Upside down, rocks back and forth in yaw | not named |
| 85 | Double flip inverted yaw spin | Two flips then an inverted yaw spin | inverted yaw spin |
| 86 | Trippy spin | A reverse orbit: circles a tree with the top of the quad facing it | trippy spin |
| 87 | Trippy spin direction change | A reverse orbit that turns round and goes the other way | trippy spin |
| 88 | Trippy spin front flip | A front flip thrown into a reverse orbit | trippy spin, front flip |
| 89 | Trippy spin back flip | A back flip thrown into a reverse orbit | trippy spin, back flip |
| 90 | Trippy spin regular roll | A full roll thrown into a reverse orbit | trippy spin, roll |
| 91 | Trippy spin switch roll | The same rolling the other way | trippy spin, roll |
| 92 | Trippy spin figure 8 | A reverse orbit flown as a figure 8 round two trees | trippy spin |
| 93 | Trippy spin hurricane flip | Dropped: not a real dictionary trick, by a pilot's call | not named |

## Tricks that need more than turns

- **Yaw spin looking at the ground.** Flown mostly on the roll stick, but the quad turns
  about the vertical and never goes upside down, so it is a yaw spin and not a roll.
- **Tornado dive.** Rolls while it faces the ground and comes down. Where the height is known
  it has to drop.
- **Split-S.** The half roll and half flip must also lose height. Where the quad went counts
  for more than its degrees: a half roll that stops on its side and a short pull still make
  one. A half roll alone does not.
- **Orbit.** The nose goes round at least 270 degrees one way, without a trick in it, while
  the quad slides sideways with its nose towards the middle. A log shows the slide from how
  the quad leans: a banked turn leans into the turn, an orbit towards the nose. The picture
  shows it from what stays in the middle while the rest goes by. An orbit one way and then the
  other is a figure 8. Regular and switch orbits are not told apart.
- **Moonwalk.** A back flip that stays upside down a while, flying backwards, then finishes.
- **Perch** (with a log). The quad sits dead still in the middle of a flight after a soft
  touchdown. A landing with a new take-off soon after reads the same.
- **Huck.** Nothing here sees the object, so a huck is a roll.

## What the camera cannot tell apart

- **Position tricks.** Wall rides, taps, skids, gaps and knife edges are about where the quad
  is, not how it turns. Nothing here sees the wall or the gap, so these stay unnamed.
- **Runs of turns.** A Rubix cube, a sick flip and a laser flip turn the same amount; the
  pauses tell them apart, so one flown half fast can take another's name.
- **A slow turn at the ground.** A yaw spin, a tornado dive, an orbit and a roll can all be
  about one turn with the camera 45 degrees down. A few degrees decide the name, and without a
  gyro log the picture is not that exact.
- **Blur.** A fast turn at night smears the picture, and it then reads short or not at all.
- **Lens width.** How wide the camera sees is worked out from the footage. A recording under
  20 seconds, or one too dark, with no other recording of the same camera to go by, is
  measured through a usual lens; then a much wider one reads every turn shorter, a narrower
  one longer.
- **Trippy spin or tornado dive.** Both need to know which way is up. Without a gyro log or
  the gravity model neither is named.

## Combos and replays

FlowFlight links tricks landed close together into a combo and scores it the way
skateboarding games do. Close passes are not tricks here. A turn that stalls and carries
on the same way (within 0.35 s, or a part turn finished within 0.8 s) counts as one trick,
so a roll the pilot finishes after a pause is one roll.

- **Each trick has its own points**, from three ratings of 0 to 5: the movement the gyro
  has to show (one turn on one axis, a loop, two axes one after the other, two or three
  at once), the precision it takes (open air, lined up on an object, through a gap, held
  on an object, millimetres from the ground) and the risk of crashing (high in the open,
  near an object, touching it, blind to it with the camera at the sky, on the ground with
  the props spinning). Points are 40, plus 60 a movement step, 40 a precision step and 60
  a risk step. So a flip, roll or yaw spin is 100, a barrel roll 200, an Immelmann 320, a
  power loop 400, a laser flip 420, a Matty flip 460, a rodeo flip 540, a prop skid 600,
  a trippy spin 620 and a trippy spin with a flip in it 740. A double is worth twice its
  trick. The ratings for every trick are in `TRICK_FACTORS` in `combo.py`.
- **Repeats are worth half as much each time**, across the whole flight: the same trick
  again adds 50% of its points, then 25%, 12% and so on, in the same combo or a later
  one. So no number of one trick adds up to twice it: 85 back flips are worth under 200,
  less than one Immelmann (320) or laser flip (420). A bailed combo's tricks did not land
  and do not count as done.
- **The multiplier counts different tricks**, up to 10. A combo's points are what its
  tricks added times the multiplier, so one trick on its own is worth just its points, and
  a hard trick, an easy one and a medium one beat the same hard trick three times.
- **The panel** runs down one side of the picture, where it covers none of the
  recording's OSD: the app finds the OSD items on frames from across the recording and
  tries the left and right edges at every height, preferring the middle of the left. The
  flight score takes the clearest corner. Bursts and colour washes are cut round the OSD
  items too. Only when the OSD leaves no clear spot does the panel cover some of it, on
  near-solid glass so the OSD under it does not show through the text. Vertical clips
  cut off the sides; there it keeps clear of the OSD items that are left. A message that
  shows only for a moment ("low battery", "armed") isn't found, so it can be covered.
  A banner in the streak's colour carries the streak word, which climbs as
  each trick lands: GOOD, GREAT (600), AWESOME (1,500), PERFECT (4,000), INSANE (10,000)
  and UNREAL (25,000). Under it, on glass tinted the same colour, are the combo's points
  and multiplier, a bar that empties as the time to chain the next trick (2.5 s) runs out,
  the newest trick, which slams in big, and the three before it with what each added. Until a
  combo has two different tricks there is no banner, and when it ends it says JUST ONE or
  SAME TRICK, in grey.
- **Effects grow with the streak.** Each kind of trick lands with its own burst (an arc
  for flips, a spinning ring for rolls, side streaks for yaw spins, a loop, a tick-tock, a
  spiral for trippy spins and tornado dives, an S for split-Ss), bigger at higher tiers.
  A new tier washes the picture with lines of its colour, and from PERFECT the picture's
  edges burn in blocks of flat colour, like fire in an 8-bit game (made by FFmpeg from moving
  waves on a tiny copy of the frame, never over the OSD), hotter at INSANE and
  UNREAL. The tier colours sweep from cyan through blue, violet and magenta to
  orange and gold, so the streak visibly heats up.
- **It looks like an 8-bit game.** Everything is drawn from square pixels on one grid, two
  of a 720p picture's pixels or three of a 1080p one's to each, in flat colours with a dark
  outline. Nothing is blurred or fades, and things move in steps. The words are in Jersey 10
  (SIL Open Font License); `scripts/pixel_font.py` makes the two font files from it, the
  letters and their outline.

## Teaching the names

The rules above were tuned on a trick dictionary flown by other pilots, and each pilot's
flying, camera tilt and quad turn the same trick a little differently. The RIGHT NAME?
question in Review's shot panel teaches the app your version: each answer is kept with the
turn it was about (`my-names.jsonl` in the app's data folder). When at least two answered
turns are close to a new one (within about a third of its size, left and right counting as
the same) and at least two thirds of them agree, the new turn takes that name: in Review,
the score overlay, replays and the Tricks page, for flights already scored too. One answer
alone changes nothing, and "no" without a name teaches nothing. Roughly two or three
answers per kind of trick are enough.

## The Tricks page

The Tricks button on the FlowFlight page lists every trick the app names, how often it is in the
scored flights, and the best one playing on a loop.

Replays can play a sound as each trick lands, one step higher per trick in the combo,
with the top step repeating. The app ships no sounds: put numbered sound files (`1.wav`,
`2.wav`, ...) in the `streak sounds` folder of the app's data folder
(`%LOCALAPPDATA%\FPVEdit` on Windows). They play over the recording's own sound, not
over music.
