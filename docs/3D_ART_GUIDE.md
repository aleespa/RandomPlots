# 3D Art Reels: visual guide

For the **3D Art** slots in `SCHEDULE.md`: Reels made to be looked at, not to explain something.
One solid object, beautifully lit, doing one impossible-looking thing.

This guide covers only what differs from [`AGENT_INSTRUCTIONS.md`](AGENT_INSTRUCTIONS.md).
Format, 60 fps, the render budget, captions, music and verification still come from there.

Claims are marked: **[measured]** on this PC (RTX 5060), **[source]** linked at the end, or
unmarked, which means taste. Break the unmarked ones when the picture is better for it.

---

## 1. What makes one of these

1. **One object.** You could name it in three words: *four mirror balls*, *a sliced cube*.
2. **One visible surprise**, seen, not read. "The cut face is full of stars."
3. **It looks physical.** Real light, real material, real weight. A viewer should wonder for a
   second whether it was filmed.
4. **It survives with no text and no sound.** If it needs a sentence to work, it belongs in one
   of the other categories.

**Beautiful is not enough.** Pretty Reels without a surprise stayed small (*Flame Metamorphosis*
278 reach, *Why DNA Coils* 250). Pictures of something surprising travelled: *Cut a Möbius Strip
in Half* 43,000 reach, *Two Smoke Rings Playing Leapfrog* 100 shares from only 1,482 reach.
Test: can a friend say "look, it ___" and finish the sentence?

**Text:** at most the opening hook. No formulas, counters, labels or panels on screen. The maths
goes in the caption, in two short paragraphs.

---

## 2. Process

Get each step approved or right before paying for the next.

| Step | Output | Question it answers |
|---|---|---|
| 1. Look frame | One finished 1080×1920 still, pitched with the idea | Would I stop scrolling for this? |
| 2. Thumbnail test | The same still at 135×240, and in greyscale | Does the shape read tiny and without colour? |
| 3. Grey clay preview | `RP_FPS=10`, one plain material, final camera | Is the motion good with no lighting to hide behind? |
| 4. Light and material | Preview with the final look | Does it still read when it moves? |
| 5. Finish | Bloom, tone map, dither, full render | Section 8's checklist |

**Pitch with the look frame.** One concept, as usual, plus: the object, the surprise, the light,
the camera path in one line, the engine, and a render time measured from the look frame.

---

## 3. Composition for a phone

- **Fill the frame.** The object takes 70–90% of the width. Crop it on purpose or not at all; a
  sliver cut off at the edge looks like a mistake.
- **Put the point of interest at y ≈ 700–1000**, inside the text-safe band and clear of
  Instagram's caption.
- **Strong silhouette first.** Fill the object with flat white on black. If you can't tell what
  it is, change the angle before touching the light.
- **Three-quarter view by default**: it shows three faces and gives depth. Dead-on views are
  for symmetry (the mirror balls).
- **Big, medium, small.** One dominant form, a few secondary shapes, then fine detail. Detail of
  one size everywhere reads as noise, and compression destroys it.
- **Somewhere to rest.** Leave at least a third of the frame quiet.
- **Long lens for sculpture, wide lens for flying inside.** About 25–45° vertical field of view
  makes an object look solid and expensive; 65–90° makes a space feel huge.

---

## 4. Light

Light does more for the picture than geometry does. Start with this rig and change it with intent.

| Light | Job | Start with |
|---|---|---|
| **Key** | Shape. Large, high, to one side | intensity 1, slightly warm |
| **Fill** | Keeps shadows readable | 0.1–0.2, cool, from the sky or opposite side |
| **Rim** | Cuts the object out of a dark background | narrow, behind and slightly above |
| **Practical** | A light *inside* the picture: a glowing cut, a lamp in a gap | the one saturated colour |

- **On black, the rim light is essential.** A narrow light behind the object works best on
  dark products, glass and polished metal. **[source: Novedge]**
- **Chrome and glass have no look of their own: you are lighting what they reflect.** Add
  large bright cards for reflection bands, and *black* cards hidden from the camera to define the
  edges. Otherwise chrome is a grey smudge. **[source: Novedge]**
- **Ambient occlusion darkens the fill, never the key.** **[source: Quilez, lighting]** Crevices
  do tend to be darker in soft light, and people use that as a rule of thumb for depth, though
  not an infallible one. **[source: Hibbard]**
- **Make the lights brighter, not the materials.** Keep diffuse colours near 0.2.
  **[source: Quilez, lighting]**
- **Tint the shadow edge** instead of leaving it grey: `shadow ** (1.0, 1.2, 1.5)` per RGB
  channel gives warm edges. **[source: Quilez, lighting]**
- **Soft shadows are nearly free when ray marching**: keep the smallest `k * h / t` along the
  shadow ray; k = 8 is soft, 128 is hard. **[source: Quilez, shadows]**
- **Highlights must sit where the shading says they should.** Misaligned ones stop looking like
  gloss, while correct moving ones help people read the shape. **[source: Adams; Norman]**
- **Haze gives scale.** `1 - exp(-distance * b)`, slightly brighter towards the light.
  **[source: Quilez, fog]** Use it when flying through a space, rarely on a single object.

**Four moods to rotate through**
- *Gallery*: soft key, dark navy room, ivory or stone object.
- *Neon chrome*: three coloured lights, everything else black.
- *Lit from within*: dark shell, warm core leaking out of the holes.
- *Deep water*: one light from above, haze, glass and caustics.

---

## 5. Material

One hero material per Reel; a second only as an accent.

| Material | What sells it | Suits |
|---|---|---|
| **Chrome** | Sharp reflections of coloured cards | spheres, liquid shapes |
| **Dark glass** | Bright rim, dark centre, refraction | nested or 4D shapes |
| **Soap film** | Thickness-driven colour bands, nearly clear face-on | minimal surfaces, knots |
| **Porcelain / petals** | Soft shading, light through thin edges, gilded rim | blooms, shells |
| **Stone / plaster** | Shadows and occlusion only, no gloss | fractals, anything detailed |
| **Black liquid** | Tiny sharp highlights on black | ferrofluid, waves |
| **Glowing cut** | Emission on one face only | slices and cross-sections |

- **Sharp highlight = glossy, blurred highlight = matte.** Blurring reflections lowers the gloss
  people perceive. **[source: PMC7101081]**
- **People read shape well from pure mirror reflections**, so full chrome is safe.
  **[source: Fleming]**
- **Detailed shape, quiet material. Simple shape, rich material.** Never both busy: a chrome
  Menger sponge is noise.
- **Brighten edges seen at a glancing angle** (Fresnel). It is the cheapest realism there is.
- **Real iridescence** depends on film thickness and viewing angle; a rainbow pasted over the
  surface looks fake. Precompute the colours as a small texture. **[source: Belcour & Barla]**

---

## 6. Colour and finish

- **One dominant dark, one main hue, one small accent.** Saturation belongs to the smallest area.
- **Warm light, cool shadow**, or the reverse. Not both neutral.
- **Never pure black behind the object.** Use a deep navy, plum or green, slightly lighter behind
  the subject.
- **Procedural palettes:** `a + b * cos(2π (c * t + d))` per channel. Whole-number `c` loops
  seamlessly. **[source: Quilez, palettes]**
- **Do all lighting in linear light**; apply gamma once, at the very end.

**Tone mapping: use Khronos Neutral, not the short ACES curve.** ACES applied per channel shifted
our colours; Neutral kept the hue exactly. **[measured]** A 3D look that is meant to be
colour-true should not lose its palette in the last step.

| Light, at 1.5× | Hue intended | ACES | Neutral |
|---|---|---|---|
| Amber | 24° | 46° (yellow) | 24° |
| Magenta | 343° | 321° (pink-purple) | 343° |
| Blue | 220° | 197° (cyan) | 220° |

**Always dither.** Dark gradients have only a handful of 8-bit levels, and Instagram's
re-compression makes the bands worse. One level of noise before rounding cut the local error from
0.24 to 0.012 levels on a dark background. **[measured]** Keep it to one level: heavy grain costs
bitrate and softens the upload.

```python
def finish(linear, seed):
    """Linear RGB (H, W, 3) tensor -> 0..255: Khronos PBR Neutral, gamma, one-level dither."""
    start, desaturation = 0.76, 0.15
    low = linear.amin(-1, keepdim=True)
    c = linear - torch.where(low < 0.08, low - 6.25 * low * low, 0.04)
    peak = c.amax(-1, keepdim=True)
    d = 1 - start
    new = 1 - d * d / (peak + d - start)
    grey = 1 - 1 / (desaturation * (peak - new) + 1)
    hot = c * new / peak.clamp_min(1e-6) * (1 - grey) + new * grey
    c = torch.where(peak < start, c, hot).clamp(0, 1) ** (1 / 2.2) * 255
    rng = torch.Generator(c.device).manual_seed(seed)  # seed with the frame number
    noise = torch.rand(2, *c.shape[:2], 1, generator=rng, device=c.device)
    return (c + 0.5 + noise[0] - noise[1]).clamp(0, 255)  # render_frames truncates
```

**Bloom** comes before tone mapping, from pixels above ~0.8 only: one tight blur and one wide
one. If the glow is the first thing you notice, halve it. A lit object should not wear a halo.

---

## 7. Motion and camera

- **Moving on frame 0, surprise by 5 s.** As in the main guide.
- **One main motion at a time.** Object turns *or* camera travels *or* shape changes. Overlap
  them only during hand-overs.
- **Move the camera, don't zoom.** Travelling changes the perspective; changing the lens only
  magnifies. **[source: WKU]** Near things sliding past far ones is what gives depth. (Endless
  fractal zooms are the exception.)
- **Slow orbit, 20–60° over the Reel,** beats a full spin, except in loops.
- **Ease everything**, and let the camera settle a little after the object. Never stop dead.
- **Let highlights travel.** A light sweeping over a still object is enough motion for 3 s.
- **Give it weight.** Big things move slowly.

**A shape that works (15 s, one-shot):**

| Time | What happens |
|---|---|
| 0–1 s | Object already large and already moving |
| 1–5 s | The surprise happens |
| 5–11 s | Go closer: travel into it, reveal the second level of detail |
| 11–14 s | Pull back to see all of it, changed |
| 14–15 s | Rest |

**Strobe tricks** (the golden bloom): real versions work by one flash per 137.5° turn.
**[source: Stanford]** The video's frames are our strobe, so:
- Define the spin per second (137.5° × 60), not per frame.
- Check every second frame too, in case playback drops to 30 fps: two steps still line up.
- No motion blur, or the illusion dies.

**Sound: always ambient.** Sustained chords, drones and slow swells; nothing struck, plucked or
on a beat. Let one visual quantity open the sound (depth, size, light) and another add a faint
shimmer (speed). Use
`common.music.ambient_loop` (example: `lab/2027/0107_stars.py`). Vary the bed between
Reels: synth pad, choir, strings.

---

## 8. Checklist before showing it

- [ ] Reads at 135×240 and in greyscale
- [ ] The surprise is visible with sound off and text hidden
- [ ] Nothing important outside the safe area; no accidental crops
- [ ] Clear rim or background contrast all the way round the silhouette
- [ ] No large flat burnt-out area; only small highlights reach white
- [ ] No rings in the dark background (brighten a frame ×4 to check)
- [ ] No shimmer: step through ten frames at the smallest detail
- [ ] No gaps, floating parts or light leaking through solids
- [ ] Colours match the palette you chose, after tone mapping
- [ ] Differs from the last two 3D Reels in material, palette *and* mood

**Mistakes already made on the first concept frames**
- *Mirror balls:* camera too close, so nobody could tell they were balls. Show the object first,
  then dive.
- *Bloom:* red halo too strong, a hole at the centre, moiré on the lower petals from too few
  sample points.
- *Sliced cube:* the glowing face was one flat gold. Emission needs a gradient too.

---

## 9. Engines and cost

| Technique | Use for | Engine | Cost per frame |
|---|---|---|---|
| **Direct ray tracing** | Spheres, planes, mirrors | **Warp** | 40-360 ms, 6 samples in 64-bit, slowest deep in the fractal **[measured]** |
| **Ray marching a distance field** | Fractals, smooth blends, minimal surfaces, slices | **Warp** | 15-35 ms, 5 samples, shadow and occlusion **[measured]** |
| **Dense points + depth buffer** | Parametric surfaces, petals | torch | 127 ms for 18.5 M points **[measured]** |
| **Triangle mesh + ray queries** | Petals, knots, imported or exact shapes | Warp `wp.Mesh` | 130-220 ms, 12 samples with a soft shadow, 0.7 M triangles **[measured]** |

**Don't ray march in plain PyTorch.** The sliced cube took about 4 s a frame, against 5 ms for
a plain version in Warp, because each ray needs its own loop. **[measured, the PyTorch figure while other renders ran]**

**Warp** (`warp-lang`) is a project dependency since the first 3D Reel; `lab/2027/0101_mirrors.py`
is a full example. It needs Python 3.11+ and an R580 or newer NVIDIA driver.
**[source: Warp docs]** It shares GPU memory with torch without copying, so `common.gpu.blur` and `finish` work on its output:

```python
import torch
import warp as wp


@wp.func
def sdf(p: wp.vec3):
    return wp.length(p) - 1.0


@wp.kernel
def shade(out: wp.array2d(dtype=wp.vec3), eye_z: float):
    y, x = wp.tid()
    d = wp.normalize(wp.vec3(float(x) - 540.0, 960.0 - float(y), -2400.0))
    t = float(0.0)  # float(...) makes it mutable inside the loop
    for _ in range(128):
        h = sdf(wp.vec3(0.0, 0.0, eye_z) + t * d)
        if h < 0.0005 or t > 20.0:
            break
        t = t + h
    if t < 20.0:
        n = wp.normalize(wp.vec3(0.0, 0.0, eye_z) + t * d)
        out[y, x] = wp.vec3(0.2, 0.3, 0.6) * wp.max(n[1], 0.05)


wp.init()  # needed before from_torch; in a script, call it inside generate()
image = torch.zeros(1920, 1080, 3, device="cuda")
wp.launch(shade, dim=(1920, 1080), inputs=[wp.from_torch(image, dtype=wp.vec3), 6.0], device="cuda")
wp.synchronize()  # before torch reads `image`
```

- **Blending two shapes:** use a polynomial smooth minimum, not `min`, or a crease shows where
  they meet. **[source: Quilez, smooth minimum]**
- **Bake what doesn't change.** If the object is rigid, compute its occlusion once and turn the
  camera and lights around it instead (the bloom: 1.5 s once, then none).
- **Spend samples on edges and highlights**, 4 per pixel; look for shimmer in motion, not stills.
- **Close holes smaller than ~3 pixels smoothly** in a fractal's distance field (`sponge` in
  `lab/2027/0107_stars.py`), and it never flickers.
- **Check close-ups at full size.** Grainy shadows and parts cutting into each other don't show in a
  preview sheet; both got as far as a full render of the bloom.
- **Use `common.gpu.develop`** as the last step: it is the `finish` function above.
- **Deep zooms:** 32-bit floats show blocks after roughly ×10,000. Re-centre the scene or
  switch to 64-bit (the mirror balls go ×10,000,000 that way).
- **Fast camera moves show stepped blur.** Spread the samples over 0.3 of a frame, not half, and
  slow the move until the steps disappear.

---

## 10. Idea bank

Titles are working titles. Cross one out here when it is scheduled.

| Idea | The surprise | Material and light | Engine |
|---|---|---|---|
| **Four Mirror Balls Make a Fractal** | Plain balls hide endless detail in the gap between them **[source: Sweet, Ott, Yorke]** | Chrome, three coloured lights | Ray tracing |
| **This Sculpture Is Only Spinning** | A solid object seems to pour outward for ever | Petals, warm to violet, gilded rims | Points |
| **There Are Stars Inside This Cube** | One diagonal cut reveals stars within stars | Stone, glowing cut | Marching |
| **Through a Wormhole** | A glass-like sphere turns out to be another sky | Two star fields, no other light | Ray tracing in curved space |
| **Magnet Flower** | Flat liquid stands up into a crown of spikes | Black liquid, two strip lights | Marching |
| **Two Mazes That Never Meet** | One smooth wall splits space into two endless tunnels | Soap film, haze | Marching |
| **A Room of Mirrors** | A single room becomes endless curved space | Dark glass, glowing edges | Marching in hyperbolic space |
| **Soap Film on a Knot** | One film, one edge, and the edge is a knot | Soap film | Mesh |
| **Liquid Heart** (14 February) | Drops merge into a perfect heart | Red chrome | Marching |
| **Cathedral in an Equation** | A round fractal has halls you can fly through | Stone, lit from within, haze | Marching |
| **A Shape From the Fourth Dimension** | Glass that melts and re-forms while only turning | Dark glass | Marching |
| **Ten Thousand Needles** | Pins that only slide up and down add up to a wave that travels | Brass, one low light | Ray tracing |

**Finding new ones.** Take one from each line and look for the odd pairing:
- *Do:* slice, flood, unfold, reflect, melt, stack, spin, invert, shatter and rebuild
- *To:* a fractal, a knot, a minimal surface, a polyhedron, a 4D solid, a lattice, a seed pattern
- *As if made of:* chrome, soap film, porcelain, black liquid, brass, ice, light

**Artists worth studying:** John Edmark (strobe sculptures), Bathsheba Grossman (metal
mathematical forms), Henry Segerman (3D-printed maths and curved spaces), Inigo Quilez (whole
scenes from distance fields). Learn how they light and frame; don't copy a piece. If an idea is
clearly someone's, as the bloom is Edmark's, credit them in the caption.

---

## Sources

- Quilez: [lighting](https://iquilezles.org/articles/outdoorslighting/),
  [soft shadows](https://iquilezles.org/articles/rmshadows/),
  [fog](https://iquilezles.org/articles/fog/),
  [palettes](https://iquilezles.org/articles/palettes/),
  [smooth minimum](https://iquilezles.org/articles/smin)
- Novedge, [product lighting workflow](https://novedge.com/blogs/design-news/cinema-4d-tip-cinema-4d-product-visualization-lighting-workflow)
- Model Viewer, [tone mapping compared](https://modelviewer.dev/examples/tone-mapping)
- Belcour & Barla 2017, [iridescence](https://belcour.github.io/blog/research/publication/2017/05/01/brdf-thin-film.html)
- Perception (the first three read as search summaries only):
  [Adams & Elder 2014](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4014396/),
  [Norman, Todd & Orban 2004](https://www.asc.ohio-state.edu/todd.44/date/Norman,%20Todd%20&%20Orban,%202004.pdf),
  [Fleming & Torralba 2004](https://persci.mit.edu/pub_pdfs/Fleming_jov-4-9-10.pdf),
  [gloss and roughness](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7101081/),
  [Hibbard et al., shading and depth](https://pmc.ncbi.nlm.nih.gov/articles/PMC9929495)
- WKU, [camera notes](https://people.wku.edu/joon.sung/edu/anim/3d/camera/camera.htm)
- Stanford Arts, [Blooming Fibonacci](https://arts.stanford.edu/blooming-fibonacci/)
- Sweet, Ott & Yorke, [Topology in chaotic scattering](https://www.nature.com/articles/20577.pdf), *Nature* 1999
- Warp: [installation](https://nvidia.github.io/warp/stable/user_guide/installation.html),
  [sharing memory with torch](https://nvidia.github.io/warp/stable/user_guide/interoperability.html)
- Reach and shares: `tools.reel_stats`, 2026-12-30
