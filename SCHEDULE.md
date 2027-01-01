# Reel schedule

Posting days: **every day** from 2026-10-28, through 2026-12-31 (75 Reels). The first four (2026-10-12 to 10-16) went out on the earlier
Mon, Wed, Thu, Fri, Sun plan; a six-day week (no Wednesdays) ran from 2026-10-17 to 10-27.
Each Reel lives in `lab/2026/<MMDD>.py`, named after its posting date.
2026-10-20 is the account's 400th post, a special Reel outside the category rotation; every
Reel from there on moved one slot later, keeping its category (the rotation continues unbroken).
Nothing was posted on 2026-10-22 and 10-23, so those slots were dropped and every Reel from
there on moved two slots later (scripts and outputs renamed), again keeping its category.
On 2026-10-28 the schedule went daily: every Reel from there on moved to the next free day
in order (scripts and outputs renamed again), keeping its category, and the open slots
were filled to 2026-12-31 continuing the rotation.
Nothing was posted on 2026-11-13, so that slot was dropped and every Reel from there on
moved one day later (scripts and outputs renamed), keeping its category; the last open
slot (Waves & Quantum on 12-31) fell off the end.
On 2026-11-20 a Lean proof of the Riemann hypothesis was announced (still unverified). 2026-11-21
to 11-23 became three special Reels on it, outside the category rotation. Every Reel from there on
moved three days later (scripts and outputs renamed), keeping its category, and the last three
open slots (Pattern Formation, Optics & Billiards, Fourier & Harmonics) fell off the end.
2026-11-24 became a fourth special, on Mathlib itself, outside the category rotation. Every Reel
from there on moved one day later (scripts and outputs renamed), keeping its category, and the
last open slot (Topology & Higher Dimensions) fell off the end.
On 2026-12-03 the scheduled Reel (Pattern Formation, "Why a Cheetah's Tail Ends in Rings") was
deleted. Every Reel from 12-04 on moved one day earlier (scripts and outputs renamed), keeping its
category, and the freed 12-31 slot continues the rotation (Topology & Higher Dimensions).
On 2026-12-04 lattice cryptography was in the news (Anthropic's lattice papers, the NSA's
post-quantum warning), so 12-04 became a special Reel on it, outside the category rotation. Every
Reel from 12-04 on moved one day later (scripts and outputs renamed), keeping its category, and
the last open slot (Topology & Higher Dimensions) fell off the end.
Nothing was posted on 2026-12-05, so that slot was dropped and every Reel from there on moved
one day later (scripts and outputs renamed), keeping its category; the last open slot
(Probability & Randomness on 12-31) fell off the end.
On 2026-12-08 the schedule was extended through 2027-03-31 (Q1 2027), scripts in
`lab/2027/<MMDD>.py`, adding two computing categories from 2027-01-08 (see Categories).
On 2026-12-12 the 12-31 slot became a New Year special (2027 is prime), outside the category
rotation. Every Reel from 12-31 on moved one day later (scripts and outputs renamed), keeping its
category, so the computing slots now start on 2027-01-09, and the last open slot (Topology &
Higher Dimensions on 03-31) fell off the end.
On 2026-12-13 the slot became a special Reel exploring Roman's first deep field (Abell 3128,
released 2026-12-07), outside the category rotation. Every Reel from 12-13 on moved one slot
later (scripts and outputs renamed), keeping its category and skipping the pinned New Year
special on 12-31 (so 12-30's Reel moved to 2027-01-01), and the last open slot (AI & Machine
Learning on 03-31) fell off the end.
On 2026-12-23 the Reels from 12-29 to 02-06 were reviewed. Ten had their picture changed and went
back to `in progress` until their full video is rendered again (12-29, 01-03, 01-13, 01-20, 01-22,
01-25, 01-27, 01-30, 02-03 and 02-06); every Reel in that range got a `COVER_SECONDS`.
The 12-31 soundtrack is chosen (steel pans); it also needs its new video on the posting PC.
On 2026-12-25 the slot became a Christmas special, outside the category rotation. Its Number Theory
Reel (Euclid's Orchard) moved to the next open Number Theory slot, 2027-02-25. Its script keeps the
name `lab/2026/1225.py`, so the finished video in `outputs/20261225/` still matches it.
Nothing was posted on 2026-12-26; Euclid's Orchard went out on 12-27 and The Hidden Walls Inside a
Flow on 12-28. On 2026-12-29 the two Reels that had not been posted (A Triangle Folds Into a Square,
The Last Circle to Break) moved to the front of the queue from 12-29, and every Reel from there on
moved two slots later, keeping its category and skipping the pinned New Year special on 12-31.
2027-02-25's Number Theory slot was open again and moved with the rest (to 02-27), and the last two
open slots (Curves & Differential Geometry, Probability & Randomness) fell off the end. Scripts and
outputs were **not** renamed this time: from here on a finished Reel's script name is its old date,
so always take the path from the Script column.

On 2027-01-01 a new category, 3D Art (see `docs/3D_ART_GUIDE.md`), took every third day from 01-01:
visual-first 3D renders. Every other Reel moved later in order, two after each 3D slot, keeping its
category, script and video; the titled ones now end on 02-28. 3D slots: 30. The 02-15 slot traded
places with 02-14 for a Valentine's heart. The last 30 open slots fell off the end. If a 3D Reel isn't
ready the day before, trade its slot with the next finished Reel, or that day posts nothing.

Status values: `todo` → `pitched` → `in progress` (picture being iterated) → `video ok`
(picture approved) → `music ok` (soundtrack chosen) → `posted`. Fill in the title once the
pitch is picked. If a Reel is made on a different day than it posts, keep the script named
after the posting date.

## Categories

Each slot has a category, and its pitches stay inside that category. The categories rotate
in the fixed order below, so each one comes back every 15 posts (two and a half weeks) and no two
neighbouring posts share one.

**From 2027-01-12 (Q1 2027), every third post is a computing slot**, alternating 16 Machine
Proofs and 17 AI & Machine Learning; the 15 maths categories continue in order in the other
slots (each about every 22 days). Why: the account's four biggest Reels were all "a computer
checked a famous result" with a concrete giant number in the title (The Proof Is 17 Million
Lines Long 77.9k reach, The Riemann Hypothesis in One Picture 37.2k, 193,000 Theorems a
Computer Has Checked 20.7k, The Primes Are Made of Waves 8.9k: 16-21 s average watch, 46-936
shares), while the AI-security question Can AI Break Quantum-Proof Encryption? stayed at 209.
So computing slots pitch a famous problem + what the machine did + a real number (terabytes,
cases, lines, years), as a claim; they may run the specials' longer format (~20-35 s, real
stats and labels). Every fact, number and date on screen must be checked against a primary
source before rendering. News specials still pre-empt a slot (shift the rest as before). To swap a slot's category, trade it with another slot so the
counts stay balanced.

| # | Category | Examples |
|---|---|---|
| 1 | Waves & Quantum | Schrödinger evolution, interference, standing waves, wave packets |
| 2 | Fractals | Julia/Mandelbrot zooms, IFS, Newton fractals, L-systems |
| 3 | Number Theory | primes, modular multiplication circles, Ulam spirals, continued fractions |
| 4 | Fluids & Flow Fields | Navier–Stokes, vortices, advected dye, flow-field particles |
| 5 | Tilings & Geometry | Penrose/aperiodic tilings, Voronoi, packings, polyhedra |
| 6 | Chaos & Attractors | Lorenz/Rössler/Clifford attractors, double pendulums, bifurcations |
| 7 | Graphs & Networks | spanning trees, mazes, shortest paths, force-directed graphs |
| 8 | Complex Analysis | domain colouring, conformal maps, Riemann surfaces, Möbius maps |
| 9 | Cellular Automata | Life, Lenia, elementary rules, sandpiles |
| 10 | Curves & Differential Geometry | spirographs, curvature flow, geodesics, evolutes, envelopes |
| 11 | Probability & Randomness | random walks, Brownian motion, DLA, Galton boards, CLT |
| 12 | Topology & Higher Dimensions | knots, Möbius strips, Hopf fibration, 4D rotations and slices |
| 13 | Pattern Formation | reaction–diffusion (Gray–Scott, Turing), phyllotaxis, flocking |
| 14 | Optics & Billiards | caustics, ray tracing, mathematical billiards, lenses |
| 15 | Fourier & Harmonics | epicycles, Lissajous, harmonographs, Chladni plates |
| 16 | Machine Proofs | famous problems a computer settled: four colour theorem, Kepler/Flyspeck, Boolean Pythagorean triples (200 TB), Schur number 5, Busy Beaver BB(5), Keller's conjecture, the empty hexagon, God's number for the Rubik's cube, Lean/Mathlib |
| 17 | AI & Machine Learning | AI-discovered maths (AlphaEvolve's kissing number and 4x4 matrix product, AlphaTensor, FunSearch cap sets, AlphaProof/AlphaGeometry at the IMO, AlphaDev sorting) and the maths inside AI (gradient descent, grokking's clock arithmetic, attention, embeddings, diffusion) |
| 18 | 3D Art | one lit object doing one impossible-looking thing: mirrors, fractals, blooms, minimal surfaces (idea bank in `docs/3D_ART_GUIDE.md`) |

## October 2026

| Date | Day | Category | Script | Title | Status |
|---|---|---|---|---|---|
| 2026-10-12 | Mon | Waves & Quantum | `lab/2026/1012.py` | Quantum Revival | posted |
| 2026-10-14 | Wed | Fractals | `lab/2026/1014.py` | Flame Metamorphosis | posted |
| 2026-10-15 | Thu | Number Theory | `lab/2026/1015.py` | Prime Spirals | posted |
| 2026-10-16 | Fri | Fluids & Flow Fields | `lab/2026/1016.py` | Joukowski's Wing | posted |
| 2026-10-17 | Sat | Tilings & Geometry | `lab/2026/1017.py` | The Einstein Tile | posted |
| 2026-10-18 | Sun | Chaos & Attractors | `lab/2026/1018.py` | Magnet Fall | posted |
| 2026-10-19 | Mon | Graphs & Networks | `lab/2026/1019.py` | One Way Through | posted |
| 2026-10-20 | Tue | Special: Post #400 | `lab/2026/1020.py` | Made of Code | posted |
| 2026-10-24 | Sat | Complex Analysis | `lab/2026/1024.py` | On the Critical Line | posted |
| 2026-10-25 | Sun | Cellular Automata | `lab/2026/1025.py` | Coral Static | posted |
| 2026-10-26 | Mon | Curves & Differential Geometry | `lab/2026/1026.py` | Jacobi's Star | posted |
| 2026-10-27 | Tue | Probability & Randomness | `lab/2026/1027.py` | Buffon's Needles | posted |
| 2026-10-28 | Wed | Topology & Higher Dimensions | `lab/2026/1028.py` | You Can't Comb a Hairy Ball | posted |
| 2026-10-29 | Thu | Pattern Formation | `lab/2026/1029.py` | Seven Neighbours | posted |
| 2026-10-30 | Fri | Optics & Billiards | `lab/2026/1030.py` | Two Mirrors | posted |
| 2026-10-31 | Sat | Fourier & Harmonics | `lab/2026/1031.py` | Harmony, Drawn | posted |

## November 2026

| Date | Day | Category | Script | Title | Status |
|---|---|---|---|---|---|
| 2026-11-01 | Sun | Waves & Quantum | `lab/2026/1101.py` | The Sound Barrier | posted |
| 2026-11-02 | Mon | Fractals | `lab/2026/1102.py` | The Map of All Julia Sets | posted |
| 2026-11-03 | Tue | Number Theory | `lab/2026/1103.py` | Every Road Leads to 1 | posted |
| 2026-11-04 | Wed | Fluids & Flow Fields | `lab/2026/1104.py` | Clouds That Break Like Waves | posted |
| 2026-11-05 | Thu | Tilings & Geometry | `lab/2026/1105.py` | Five Squares at Every Corner | posted |
| 2026-11-06 | Fri | Chaos & Attractors | `lab/2026/1106.py` | A Million Forecasts | posted |
| 2026-11-07 | Sat | Graphs & Networks | `lab/2026/1107.py` | Exactly One Half | posted |
| 2026-11-08 | Sun | Complex Analysis | `lab/2026/1108.py` | Why Every Equation Has a Root | posted |
| 2026-11-09 | Mon | Cellular Automata | `lab/2026/1109.py` | A Quarter of a Million Grains | posted |
| 2026-11-10 | Tue | Curves & Differential Geometry | `lab/2026/1110.py` | It Always Becomes a Circle | posted |
| 2026-11-11 | Wed | Probability & Randomness | `lab/2026/1111.py` | Where the Bell Curve Comes From | posted |
| 2026-11-12 | Thu | Topology & Higher Dimensions | `lab/2026/1112.py` | Inside Out | posted |
| 2026-11-14 | Sat | Pattern Formation | `lab/2026/1114.py` | Break a Wave, Get a Spiral | posted |
| 2026-11-15 | Sun | Optics & Billiards | `lab/2026/1115.py` | Inside a Raindrop | posted |
| 2026-11-16 | Mon | Fourier & Harmonics | `lab/2026/1116.py` | How a Fourier Transform Hears a Chord | posted |
| 2026-11-17 | Tue | Waves & Quantum | `lab/2026/1117.py` | One Electron at a Time | posted |
| 2026-11-18 | Wed | Fractals | `lab/2026/1118.py` | The Third Root | posted |
| 2026-11-19 | Thu | Number Theory | `lab/2026/1119.py` | The Most Irrational Number | posted |
| 2026-11-20 | Fri | Fluids & Flow Fields | `lab/2026/1120.py` | Un-Stirring Ink | posted |
| 2026-11-21 | Sat | Special: Riemann Hypothesis | `lab/2026/1121.py` | The Proof Is 17 Million Lines Long | posted |
| 2026-11-22 | Sun | Special: Riemann Hypothesis | `lab/2026/1122.py` | The Riemann Hypothesis in One Picture | posted |
| 2026-11-23 | Mon | Special: Riemann Hypothesis | `lab/2026/1123.py` | The Primes Are Made of Waves | posted |
| 2026-11-24 | Tue | Special: Mathlib | `lab/2026/1124.py` | 193,000 Theorems a Computer Has Checked | posted |
| 2026-11-25 | Wed | Tilings & Geometry | `lab/2026/1125.py` | Any Four Sides Tile the Floor | posted |
| 2026-11-26 | Thu | Chaos & Attractors | `lab/2026/1126.py` | The Road to Chaos | posted |
| 2026-11-27 | Fri | Graphs & Networks | `lab/2026/1127.py` | A Graph That Untangles Itself | posted |
| 2026-11-28 | Sat | Complex Analysis | `lab/2026/1128.py` | Lines Into Circles | posted |
| 2026-11-29 | Sun | Cellular Automata | `lab/2026/1129.py` | Chaos From a Single Cell | posted |
| 2026-11-30 | Mon | Curves & Differential Geometry | `lab/2026/1130.py` | Why DNA Coils | posted |

## December 2026

| Date | Day | Category | Script | Title | Status |
|---|---|---|---|---|---|
| 2026-12-01 | Tue | Probability & Randomness | `lab/2026/1201.py` | Random Numbers That Refuse to Touch | posted |
| 2026-12-02 | Wed | Topology & Higher Dimensions | `lab/2026/1202.py` | A 4D Cube Passing Through Our World | posted |
| 2026-12-03 | Thu | Optics & Billiards | `lab/2026/1203.py` | The Room You Can't Light | posted |
| 2026-12-04 | Fri | Special: Lattice Cryptography | `lab/2026/1204.py` | Can AI Break Quantum-Proof Encryption? | posted |
| 2026-12-06 | Sun | Fourier & Harmonics | `lab/2026/1206.py` | The 9% That Never Goes Away | posted |
| 2026-12-07 | Mon | Waves & Quantum | `lab/2026/1207.py` | Why Hydrogen Glows Red | posted |
| 2026-12-08 | Tue | Fractals | `lab/2026/1208.py` | Every Circle Is a Whole Number | posted |
| 2026-12-09 | Wed | Number Theory | `lab/2026/1209.py` | Fermat's Christmas Theorem | posted |
| 2026-12-10 | Thu | Fluids & Flow Fields | `lab/2026/1210.py` | Two Smoke Rings Playing Leapfrog | posted |
| 2026-12-11 | Fri | Tilings & Geometry | `lab/2026/1211.py` | A Cube Through a Cube | posted |
| 2026-12-12 | Sat | Chaos & Attractors | `lab/2026/1212_orion.py` | Orion Always Comes Back | posted |
| 2026-12-13 | Sun | Special: Roman Space Telescope | `lab/2026/1213.py` | 651 Million Pixels of Galaxies | posted |
| 2026-12-14 | Mon | Graphs & Networks | `lab/2026/1214.py` | The Knight's Tour | posted |
| 2026-12-15 | Tue | Complex Analysis | `lab/2026/1215_phone.py` | A Phone Inside Itself | posted |
| 2026-12-16 | Wed | Cellular Automata | `lab/2026/1216.py` | Langton's Ant | posted |
| 2026-12-17 | Thu | Curves & Differential Geometry | `lab/2026/1217.py` | A Square Wheel That Rolls Smoothly | posted |
| 2026-12-18 | Fri | Probability & Randomness | `lab/2026/1218.py` | Three Answers to One Probability Question | posted |
| 2026-12-19 | Sat | Topology & Higher Dimensions | `lab/2026/1219.py` | Cut a Möbius Strip in Half | posted |
| 2026-12-20 | Sun | Pattern Formation | `lab/2026/1220.py` | Spiral Arms Are a Traffic Jam | posted |
| 2026-12-21 | Mon | Optics & Billiards | `lab/2026/1221.py` | The Lines at the Bottom of a Pool | posted |
| 2026-12-22 | Tue | Fourier & Harmonics | `lab/2026/1222.py` | The Pendulum Wave | posted |
| 2026-12-23 | Wed | Waves & Quantum | `lab/2026/1223.py` | Through a Wall It Can't Climb | posted |
| 2026-12-24 | Thu | Fractals | `lab/2026/1224.py` | The Mandelbrot Set Is Hiding Inside Itself | posted |
| 2026-12-25 | Fri | Special: Christmas | `lab/2026/1225_christmas.py` | 12 Ways to Say Merry Christmas, 12 Ideas From Maths | posted |
| 2026-12-27 | Sun | Number Theory | `lab/2026/1225.py` | Euclid's Orchard | posted |
| 2026-12-28 | Mon | Fluids & Flow Fields | `lab/2026/1226.py` | The Hidden Walls Inside a Flow | posted |
| 2026-12-29 | Tue | Tilings & Geometry | `lab/2026/1227.py` | A Triangle Folds Into a Square | posted |
| 2026-12-30 | Wed | Chaos & Attractors | `lab/2026/1228.py` | The Last Circle to Break | posted |
| 2026-12-31 | Thu | Special: New Year | `lab/2026/1231.py` | 2027 Is Prime | posted |

## January 2027

| Date | Day | Category | Script | Title | Status |
|---|---|---|---|---|---|
| 2027-01-01 | Fri | 3D Art | `lab/2027/0101_mirrors.py` | Four Mirror Balls Make a Fractal | music ok |
| 2027-01-02 | Sat | Graphs & Networks | `lab/2026/1229.py` | Six Degrees of Separation | music ok |
| 2027-01-03 | Sun | Complex Analysis | `lab/2026/1230.py` | Why e^(iπ) = −1 | music ok |
| 2027-01-04 | Mon | 3D Art | `lab/2027/0104_bloom.py` | This Sculpture Is Only Spinning | music ok |
| 2027-01-05 | Tue | Cellular Automata | `lab/2027/0101.py` | A Rule That Copies Anything | music ok |
| 2027-01-06 | Wed | Curves & Differential Geometry | `lab/2027/0102.py` | The Star Hidden in an Ellipse | music ok |
| 2027-01-07 | Thu | 3D Art | `lab/2027/0107_stars.py` | There Are Stars Inside This Cube | music ok |
| 2027-01-08 | Fri | Probability & Randomness | `lab/2027/0103.py` | A Drunk Man Always Finds His Way Home | music ok |
| 2027-01-09 | Sat | Topology & Higher Dimensions | `lab/2027/0104.py` | Every Ring Is Linked to Every Other | music ok |
| 2027-01-10 | Sun | 3D Art | `lab/2027/0110_wormhole.py` | Falling Through a Wormhole | music ok |
| 2027-01-11 | Mon | Pattern Formation | `lab/2027/0105.py` | Why No Two Fingerprints Match | music ok |
| 2027-01-12 | Tue | Optics & Billiards | `lab/2027/0106.py` | The Heart in Your Coffee Cup | music ok |
| 2027-01-13 | Wed | 3D Art | `lab/2027/0113_magnet.py` | A Magnet Makes This Liquid Grow Spikes | music ok |
| 2027-01-14 | Thu | Fourier & Harmonics | `lab/2027/0107.py` | You Hear a Note That Isn't There | music ok |
| 2027-01-15 | Fri | Waves & Quantum | `lab/2027/0108.py` | A Rogue Wave Is Just Bad Timing | music ok |
| 2027-01-16 | Sat | 3D Art | `lab/2027/0116_triangle.py` | This Triangle Can't Exist. Here It Is. | music ok |
| 2027-01-17 | Sun | Fractals | `lab/2027/0109.py` | Fold a Strip of Paper, Get a Dragon | music ok |
| 2027-01-18 | Mon | Machine Proofs | `lab/2027/0110.py` | It Stops After 47,176,870 Steps | music ok |
| 2027-01-19 | Tue | 3D Art | `lab/2027/0119_mazes.py` | Two Mazes That Never Meet | music ok |
| 2027-01-20 | Wed | Number Theory | `lab/2027/0111.py` | Every Even Number Is Two Primes (Probably) | music ok |
| 2027-01-21 | Thu | Fluids & Flow Fields | `lab/2027/0112.py` | Every Boat Leaves a 19.47° Wake | music ok |
| 2027-01-22 | Fri | 3D Art | `lab/2027/0122_pins.py` | Nothing Here Moves Sideways | music ok |
| 2027-01-23 | Sat | AI & Machine Learning | `lab/2027/0113.py` | An AI Learned to Add With Five Clocks | music ok |
| 2027-01-24 | Sun | Tilings & Geometry | `lab/2027/0114.py` | You Can't Stack Oranges Better Than This | music ok |
| 2027-01-25 | Mon | 3D Art | `lab/2027/0125_mirrors.py` | One Room, Mirrored Forever | music ok |
| 2027-01-26 | Tue | Chaos & Attractors | `lab/2027/0115.py` | Three Stars Let Go From Rest. One Gets Thrown Out. | music ok |
| 2027-01-27 | Wed | Machine Proofs | `lab/2027/0116.py` | Every Rubik's Cube Is 20 Moves From Solved | music ok |
| 2027-01-28 | Thu | 3D Art | `lab/2027/0128_halls.py` | You Can Fly Inside This Equation | music ok |
| 2027-01-29 | Fri | Graphs & Networks | `lab/2027/0117.py` | A New Road That Makes Traffic Worse | music ok |
| 2027-01-30 | Sat | Complex Analysis | `lab/2027/0118.py` | The Reason This Series Breaks Is Imaginary | music ok |
| 2027-01-31 | Sun | 3D Art | `lab/2027/0131_film.py` | A Soap Film Tied in a Knot | music ok |

## February 2027

| Date | Day | Category | Script | Title | Status |
|---|---|---|---|---|---|
| 2027-02-01 | Mon | AI & Machine Learning | `lab/2027/0119.py` | An AI Found 512 Cards With No SET | music ok |
| 2027-02-02 | Tue | Cellular Automata | `lab/2027/0120.py` | Five Cells, 1,103 Generations of Chaos | music ok |
| 2027-02-03 | Wed | 3D Art | `lab/2027/0203_breathe.py` | This Solid Block Can Breathe | music ok |
| 2027-02-04 | Thu | Curves & Differential Geometry | `lab/2027/0121.py` | The Fastest Way Down Isn't a Straight Line | music ok |
| 2027-02-05 | Fri | Machine Proofs | `lab/2027/0122.py` | The Proof Is 200 Terabytes Long | music ok |
| 2027-02-06 | Sat | 3D Art | `lab/2027/0206_oloid.py` | The Shape That Rolls on Its Whole Skin | music ok |
| 2027-02-07 | Sun | Probability & Randomness | `lab/2027/0123.py` | Two of These 23 People Probably Share a Birthday | music ok |
| 2027-02-08 | Mon | Topology & Higher Dimensions | `lab/2027/0124.py` | This Bottle Has No Inside | music ok |
| 2027-02-09 | Tue | 3D Art | `lab/2027/0209_fourth.py` | This Glass Turns in the Fourth Dimension | in progress |
| 2027-02-10 | Wed | AI & Machine Learning | `lab/2027/0125.py` | An AI Beat a 56-Year-Old Record by One Multiplication | music ok |
| 2027-02-11 | Thu | Pattern Formation | `lab/2027/0126.py` | Why a Snowflake's Six Arms Match | music ok |
| 2027-02-12 | Fri | 3D Art | `lab/2027/0212_blackhole.py` | What a Black Hole Does to Light | in progress |
| 2027-02-13 | Sat | Optics & Billiards | `lab/2027/0127.py` | The Mirror Apollo 11 Left on the Moon | music ok |
| 2027-02-14 | Sun | 3D Art | `lab/2027/0214_heart.py` | The Equation That Draws a Heart | in progress |
| 2027-02-15 | Mon | Machine Proofs | `lab/2027/0128.py` | Four Colours Are Enough for Any Map | music ok |
| 2027-02-16 | Tue | Fourier & Harmonics | `lab/2027/0129.py` | Every Note Draws Its Own Picture | music ok |
| 2027-02-17 | Wed | Waves & Quantum | `lab/2027/0130.py` | Can You Hear the Shape of a Drum? | music ok |
| 2027-02-18 | Thu | 3D Art | `lab/2027/0218_shells.py` | Every Seashell Is One Formula | in progress |
| 2027-02-19 | Fri | AI & Machine Learning | `lab/2027/0131.py` | An AI Solved This Olympiad Problem in 19 Seconds | music ok |
| 2027-02-20 | Sat | Fractals | `lab/2027/0201.py` | This Fern Is Four Lines of Maths | music ok |
| 2027-02-21 | Sun | 3D Art | `lab/2027/0221_lotus.py` | This Glass Hides a Picture in Its Light | in progress |
| 2027-02-22 | Mon | Number Theory | `lab/2027/0202.py` | 1729 Is Not a Dull Number | music ok |
| 2027-02-23 | Tue | Machine Proofs | `lab/2027/0203.py` | A Sudoku Needs 17 Clues: 5,472,730,538 Grids Checked | music ok |
| 2027-02-24 | Wed | 3D Art | `lab/2027/0224_paper.py` | One Pull Folds the Whole Sheet | in progress |
| 2027-02-25 | Thu | Fluids & Flow Fields | `lab/2027/0204.py` | A Vortex Street Only Survives at 0.281 | music ok |
| 2027-02-26 | Fri | Tilings & Geometry | `lab/2027/0205.py` | Every Triangle Hides an Equilateral Triangle | music ok |
| 2027-02-27 | Sat | 3D Art | `lab/2027/0227_pipe.py` | One Pipe Fills This Cube | in progress |
| 2027-02-28 | Sun | AI & Machine Learning | `lab/2027/0206.py` | This AI Image Starts as Pure Noise | music ok |

## March 2027

| Date | Day | Category | Script | Title | Status |
|---|---|---|---|---|---|
| 2027-03-01 | Mon | Chaos & Attractors | `lab/2027/0301.py` |  | todo |
| 2027-03-02 | Tue | 3D Art | `lab/2027/0302_3d.py` |  | todo |
| 2027-03-03 | Wed | Graphs & Networks | `lab/2027/0303.py` |  | todo |
| 2027-03-04 | Thu | Machine Proofs | `lab/2027/0304.py` |  | todo |
| 2027-03-05 | Fri | 3D Art | `lab/2027/0305_3d.py` |  | todo |
| 2027-03-06 | Sat | Complex Analysis | `lab/2027/0306.py` |  | todo |
| 2027-03-07 | Sun | Cellular Automata | `lab/2027/0307.py` |  | todo |
| 2027-03-08 | Mon | 3D Art | `lab/2027/0308_3d.py` |  | todo |
| 2027-03-09 | Tue | AI & Machine Learning | `lab/2027/0309.py` |  | todo |
| 2027-03-10 | Wed | Curves & Differential Geometry | `lab/2027/0310.py` |  | todo |
| 2027-03-11 | Thu | 3D Art | `lab/2027/0311_3d.py` |  | todo |
| 2027-03-12 | Fri | Probability & Randomness | `lab/2027/0312.py` |  | todo |
| 2027-03-13 | Sat | Machine Proofs | `lab/2027/0313.py` |  | todo |
| 2027-03-14 | Sun | 3D Art | `lab/2027/0314_3d.py` |  | todo |
| 2027-03-15 | Mon | Topology & Higher Dimensions | `lab/2027/0315.py` |  | todo |
| 2027-03-16 | Tue | Pattern Formation | `lab/2027/0316.py` |  | todo |
| 2027-03-17 | Wed | 3D Art | `lab/2027/0317_3d.py` |  | todo |
| 2027-03-18 | Thu | AI & Machine Learning | `lab/2027/0318.py` |  | todo |
| 2027-03-19 | Fri | Optics & Billiards | `lab/2027/0319.py` |  | todo |
| 2027-03-20 | Sat | 3D Art | `lab/2027/0320_3d.py` |  | todo |
| 2027-03-21 | Sun | Fourier & Harmonics | `lab/2027/0321.py` |  | todo |
| 2027-03-22 | Mon | Machine Proofs | `lab/2027/0322.py` |  | todo |
| 2027-03-23 | Tue | 3D Art | `lab/2027/0323_3d.py` |  | todo |
| 2027-03-24 | Wed | Waves & Quantum | `lab/2027/0324.py` |  | todo |
| 2027-03-25 | Thu | Fractals | `lab/2027/0325.py` |  | todo |
| 2027-03-26 | Fri | 3D Art | `lab/2027/0326_3d.py` |  | todo |
| 2027-03-27 | Sat | AI & Machine Learning | `lab/2027/0327.py` |  | todo |
| 2027-03-28 | Sun | Number Theory | `lab/2027/0328.py` |  | todo |
| 2027-03-29 | Mon | 3D Art | `lab/2027/0329_3d.py` |  | todo |
| 2027-03-30 | Tue | Fluids & Flow Fields | `lab/2027/0330.py` |  | todo |
| 2027-03-31 | Wed | Machine Proofs | `lab/2027/0331.py` |  | todo |
