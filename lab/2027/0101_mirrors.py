"""
Four Mirror Balls Make a Fractal

Stack four mirror balls so that each one touches the other three, and shine a coloured
light into the gaps. The balls are perfectly plain. The reflections between them are a
fractal that never ends.

A ray of light that slips in through a gap bounces from ball to ball before it finds a
way out. Aim it a hair to the left and it may leave through a different gap, in a
different colour. Between any two colours there is always more of the others, however far
you zoom in: this picture goes ten million times deeper and never runs out.

Physicists built this in the laboratory with real mirror balls in 1999 (Sweet, Ott and
Yorke). You can try it with four shiny Christmas baubles.

Listen: an ambient chord that opens up as the camera goes deeper, with a faint shimmer
that follows its speed.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#fractal #chaostheory #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import torch
import warp as wp
from loguru import logger

from common import audio
from common.gpu import blur, gaussian_kernel, wide_blur
from common.image_processing import ImageProcessingSettings
from common.music import Scale
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames, smoothstep

HOOK = "Four mirror balls\nmake a fractal"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds; ends on the view it starts from
COVER_SECONDS = 2.2  # balls and fractal both in view
FRAME_COUNT = frame_count(DURATION)

# --- Scene ------------------------------------------------------------------------
# Unit balls whose centres are the corners of a regular tetrahedron of edge 2.
_S = 1 / math.sqrt(2)
CENTRES = np.array([[1, 0, -_S], [-1, 0, -_S], [0, 1, _S], [0, -1, _S]], np.float64)
SAMPLES = 6  # rays per pixel, spread over the pixel and over the frame's exposure
EXPOSURE = 0.3  # of a frame: motion blur along the zoom
# Order in which the target ray visits the balls (3 is the back one): it is trapped for ever.
ITINERARY = (3, 0, 1, 2)

# Linear RGB of the light behind each of the three far gaps.
LIGHTS = np.array([[1.0, 0.05, 0.30], [0.03, 0.33, 1.0], [1.0, 0.40, 0.04]])

# --- Camera -----------------------------------------------------------------------
FAR, NEAR = 9.0, 1.7  # distance of the eye from the middle of the balls
LENS_FAR, LENS_NEAR = 0.44, 0.62  # tan(half the vertical field of view)
DECADES = 7.0  # powers of ten of zoom after the camera has arrived
DIVE = (0.0, 3.5)  # seconds: the camera travels up to the gap
ZOOM = (1.8, 9.2)  # seconds: the zoom
UNZOOM = (9.2, 14.0)  # seconds: out of the fractal
LEAVE = (11.8, 14.9)  # seconds: back to the first viewpoint
ROLL = 0.9  # radians turned on the way down

# --- Sound ------------------------------------------------------------------------
# Ambient only: nothing is struck. tag: (scale, root MIDI, chord bed, shimmer bed)
SOUNDS = {
    "deep": ("lydian", 50, "pad", "pad"),
    "voices": ("minor", 52, "choir", "choir"),
    "aurora": ("major", 48, "strings", "choir"),
}
SOUND = "deep"
# (start, length in seconds, chord as scale degrees): far away, falling in, coming out
CHORDS = (
    (12.6, 5.2, (0, 4, 8, 9)),
    (2.8, 5.0, (-2, 2, 4, 8)),
    (7.8, 4.8, (-4, 1, 4, 7)),
)

MAX_BOUNCES = wp.constant(44)
vec3 = wp.vec3d
real = wp.float64


@wp.struct
class View:
    eye: vec3
    forward: vec3
    right: vec3
    up: vec3
    lens: real
    lens_next: real  # the lens at the end of the exposure
    phase: real  # 0..2 pi over the video: drives the lights


@wp.func
def bounce(o: vec3, d: vec3, centres: wp.array(dtype=vec3)):
    """Distance along the ray to the nearest ball and its index, or (-1, -1)."""
    best = real(1e30)
    index = -1
    for i in range(4):
        oc = o - centres[i]
        b = wp.dot(oc, d)
        q = b * b - wp.dot(oc, oc) + real(1.0)
        if q > real(0.0):
            t = -b - wp.sqrt(q)
            if t > real(1e-9) and t < best:
                best = t
                index = i
    if index < 0:
        best = real(-1.0)
    return best, index


@wp.func
def step(x: float, edge: float, sharp: float):
    return 1.0 / (1.0 + wp.exp(-(x - edge) * sharp))


@wp.func
def room(
    d: wp.vec3,
    lamps: wp.array(dtype=wp.vec3),
    colours: wp.array(dtype=wp.vec3),
    key: wp.vec3,
    strip: wp.vec3,
    direct: int,
):
    """Light arriving from direction d: three coloured lamps, a white key, a soft strip."""
    out = wp.vec3(0.004, 0.005, 0.013)
    for i in range(3):
        a = wp.dot(d, lamps[i])
        side = wp.dot(
            d, lamps[(i + 1) % 3]
        )  # shades the lamp from one side to the other
        card = step(a, 0.84, 45.0) * (0.75 - 0.75 * side)
        core = step(a, 0.982, 260.0)
        halo = 0.05 * wp.max(a, 0.0) * wp.max(a, 0.0)
        if direct == 1:  # seen past the balls: only a hint of the lamps
            out = out + colours[i] * halo * 0.8
        else:
            out = (
                out
                + colours[i] * (1.5 * card + halo)
                + wp.vec3(1.0, 0.9, 0.8) * core * 0.7
            )
    if direct == 0:
        out = out + wp.vec3(1.0, 0.96, 0.9) * 5.0 * step(wp.dot(d, key), 0.988, 700.0)
        band = wp.abs(wp.dot(d, strip))
        front = step(wp.dot(d, key), 0.25, 14.0)
        out = (
            out
            + wp.vec3(0.45, 0.6, 1.0) * 0.08 * (1.0 - step(band, 0.16, 26.0)) * front
        )
    return out


@wp.kernel
def shade(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    centres: wp.array(dtype=vec3),
    lamps: wp.array(dtype=wp.vec3),
    colours: wp.array(dtype=wp.vec3),
    offsets: wp.array(dtype=wp.vec3),
    key: wp.vec3,
    strip: wp.vec3,
    samples: int,
):
    y, x = wp.tid()
    half = real(0.5) * real(image.shape[0])
    total = wp.vec3(0.0, 0.0, 0.0)
    for s in range(samples):
        j = offsets[s]
        k = view.lens * wp.pow(view.lens_next / view.lens, real(j[2])) / half
        px = (real(x) + real(j[0]) - real(0.5) * real(image.shape[1])) * k
        py = (half - real(y) - real(j[1])) * k
        o = view.eye
        d = wp.normalize(view.forward + px * view.right + py * view.up)
        light = float(1.0)
        hits = int(0)
        for _ in range(MAX_BOUNCES):
            t, i = bounce(o, d, centres)
            if i < 0:
                break
            o = o + t * d
            n = wp.normalize(o - centres[i])
            c = wp.dot(d, n)
            d = wp.normalize(d - real(2.0) * c * n)
            f = 1.0 + float(c)
            light = light * (0.965 + 0.035 * f * f * f * f * f)
            hits = hits + 1
        direct = 0
        if hits == 0:
            direct = 1
        e = wp.vec3(float(d[0]), float(d[1]), float(d[2]))
        # clamp each sample: a lone bright ray would sparkle from frame to frame
        c3 = room(e, lamps, colours, key, strip, direct) * light
        total = total + wp.min(c3, wp.vec3(3.0, 3.0, 3.0))
    image[y, x] = total / float(samples)


def unit(v):
    return v / np.linalg.norm(v)


def visits(origin, directions, count):
    """The first `count` balls hit by each ray (-1 after it escapes), float64 NumPy."""
    o = np.broadcast_to(origin, directions.shape).copy()
    d = directions.copy()
    out = np.full((len(d), count), -1)
    alive = np.ones(len(d), bool)
    for k in range(count):
        oc = o[:, None] - CENTRES[None]
        b = np.einsum("nij,nj->ni", oc, d)
        q = b * b - np.einsum("nij,nij->ni", oc, oc) + 1
        t = np.where(q > 0, -b - np.sqrt(np.maximum(q, 0)), np.inf)
        t = np.where(t > 1e-9, t, np.inf)
        i = t.argmin(1)
        tm = t[np.arange(len(t)), i]
        alive &= np.isfinite(tm)
        if not alive.any():
            break
        out[alive, k] = i[alive]
        o[alive] += tm[alive, None] * d[alive]
        n = o[alive] - CENTRES[i[alive]]
        d[alive] -= 2 * np.einsum("ij,ij->i", d[alive], n)[:, None] * n
        d[alive] /= np.linalg.norm(d[alive], axis=1, keepdims=True)
    return out


def trapped_direction(eye, right, up, forward, itinerary, digits=13):
    """
    Direction from `eye` of the ray that visits the balls in the order `itinerary`,
    repeated for ever. Each round samples a window, keeps the rays that follow the order
    longest and shrinks the window around them.
    """
    side = 161
    g = np.linspace(-1, 1, side)
    gx, gy = [a.ravel() for a in np.meshgrid(g, g)]
    cx = cy = 0.0
    width = 0.5
    order = np.array([itinerary[k % len(itinerary)] for k in range(40)])
    while width > 10.0**-digits:
        x, y = cx + width * gx, cy + width * gy
        d = forward + x[:, None] * right + y[:, None] * up
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        same = np.cumprod(visits(eye, d, 40) == order, axis=1).sum(1)
        best = same == same.max()
        cx, cy = x[best].mean(), y[best].mean()
        spread = max(np.ptp(x[best]), np.ptp(y[best]))
        width = min(0.5 * width, max(spread, 4 * width / side))
    return unit(forward + cx * right + cy * up), int(same.max())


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
    rng = torch.Generator(c.device).manual_seed(seed)
    noise = torch.rand(2, *c.shape[:2], 1, generator=rng, device=c.device)
    return (c + 0.5 + noise[0] - noise[1]).clamp(0, 255)


def soundtrack(scene, sound, rng):
    """
    Ambient loop with no struck notes. A root-and-fifth drone never stops; three wide
    chords melt into each other (outside the balls, falling in, coming out). The depth of
    the zoom opens the chords' lowpass from dark to bright, and a high shimmer swells with
    the camera's speed. A long room ties it together.
    """
    mode, root, chords_on, shimmer_on = sound
    scale = Scale(root, mode)
    beds = {
        "pad": lambda hz, *a, **k: audio.pad(hz, *a, brightness=0.3, **k),
        "choir": lambda hz, *a, **k: audio.choir(hz, *a, vowel="u", **k),
        "strings": audio.strings,
    }
    t = np.arange(round(DURATION * audio.SAMPLE_RATE)) / audio.SAMPLE_RATE
    grid = np.linspace(0, DURATION, 3001)
    depth = np.array([scene.path(x)[1] for x in grid]) / DECADES
    speed = np.abs(np.gradient(np.log([scene.lens(x) for x in grid])))
    speed = np.interp(t, grid, speed / speed.max())[:, None]
    depth = np.interp(t, grid, depth)[:, None]

    def held(hz, velocity, bed):
        """A note with no beginning or end: two halves of the loop, cross-faded."""
        layer = audio.silence(DURATION)
        for start in (0.0, DURATION / 2):
            note = bed(hz, DURATION / 2, velocity, attack=2.8, release=2.8)
            audio.add(layer, note, start)
        return layer

    drone = held(scale.hz(0, octave=-1), 0.34, beds["pad"])
    drone += held(scale.hz(4, octave=-1), 0.20, beds["pad"])
    track = audio.lowpass(drone, 420.0)

    wash = audio.silence(DURATION)
    for start, length, degrees in CHORDS:
        for degree in degrees:
            note = beds[chords_on](
                scale.hz(degree), length, 0.24, attack=2.4, release=3.4
            )
            audio.add(wash, note, start)
    track += audio.lowpass(wash, 650.0) * (1 - 0.8 * depth)
    track += audio.lowpass(wash, 2600.0) * 0.8 * depth

    shimmer = held(scale.hz(4, octave=1), 0.16, beds[shimmer_on])
    shimmer += held(scale.hz(8, octave=1), 0.12, beds[shimmer_on])
    track += audio.highpass(shimmer, 350.0) * speed * 0.8
    return audio.master(audio.reverb(track, rng, rt60=5.5, wet=0.5, tone=3800.0))


def ease(seconds, span):
    return float(smoothstep((seconds - span[0]) / (span[1] - span[0])))


class Scene:
    """The camera path and the lights as functions of time, and one frame of the picture."""

    def __init__(self, itinerary=ITINERARY):
        wp.init()
        self.device = "cuda" if wp.is_cuda_available() else "cpu"
        axis = unit(-CENTRES[3])  # look in through the gap opposite ball 3
        self.up0 = unit(CENTRES[0] - CENTRES[0] @ axis * axis)
        self.axis = axis
        right = np.cross(-axis, self.up0)
        near = axis * NEAR
        # The trapped ray through the near viewpoint. The camera slides along this very
        # ray, so it stays the centre of the zoom from everywhere on the path.
        self.target, length = trapped_direction(near, right, self.up0, -axis, itinerary)
        logger.info(f"target ray follows the itinerary for {length} bounces")
        self.near = near
        self.centres = wp.array(CENTRES, dtype=vec3, device=self.device)
        self.colours = wp.array(LIGHTS, dtype=wp.vec3, device=self.device)
        k = np.arange(SAMPLES)
        offsets = np.stack(
            [
                (k + 0.5) / SAMPLES,
                (k * 0.61803 + 0.3) % 1,
                (k * 0.41421 + 0.1) % 1 * EXPOSURE,
            ],
            1,
        )
        self.offsets = wp.array(offsets, dtype=wp.vec3, device=self.device)
        self.torch_device = torch.device(self.device)
        self.image = torch.zeros(HEIGHT, WIDTH, 3, device=self.torch_device)
        self.warp_image = wp.from_torch(self.image, dtype=wp.vec3)
        self.tight = gaussian_kernel(5.0, self.torch_device)

    def path(self, seconds):
        """(travel 0..1, zoom in decades) at a time."""
        travel = ease(seconds, DIVE) - ease(seconds, LEAVE)
        depth = DECADES * (ease(seconds, ZOOM) - ease(seconds, UNZOOM))
        return travel, depth

    def lens(self, seconds):
        travel, depth = self.path(seconds)
        return (LENS_FAR + (LENS_NEAR - LENS_FAR) * travel) * 10.0**-depth

    def view(self, seconds):
        travel, depth = self.path(seconds)
        distance = FAR * (NEAR / FAR) ** travel
        eye = self.near - (distance - NEAR) * self.target
        # Look at the middle of the balls from afar, at the target once close; the offset
        # shrinks with the zoom, so the target never leaves the frame.
        aim = unit(-eye)
        offset = (1 - float(smoothstep(travel * 1.4))) * 10.0**-depth
        forward = unit(self.target + (aim - self.target) * offset)
        roll = ROLL * (travel + depth) / (1 + DECADES)
        right = unit(np.cross(forward, self.up0))
        up = np.cross(right, forward)
        v = View()
        v.eye = vec3(*eye)
        v.forward = vec3(*forward)
        v.right = vec3(*(math.cos(roll) * right + math.sin(roll) * up))
        v.up = vec3(*(math.cos(roll) * up - math.sin(roll) * right))
        v.lens = self.lens(seconds)
        v.lens_next = self.lens(min(seconds + 1 / 60, DURATION))
        return v

    def render(self, seconds, seed=0):
        a = 2 * math.pi * seconds / DURATION
        side = np.cross(self.axis, self.up0)
        lamps = []
        for i in range(3):  # each lamp circles slowly, one turn per video
            l = unit(-CENTRES[i])
            u = unit(np.cross(l, self.axis))
            w = np.cross(l, u)
            b = a + 2 * math.pi * i / 3
            lamps.append(unit(l + 0.20 * (math.cos(b) * u + math.sin(b) * w)))
        key = unit(
            self.axis
            + (0.9 + 0.25 * math.sin(a)) * self.up0
            + (0.5 * math.cos(a)) * side
        )
        strip = unit(side * math.cos(0.5 + 0.3 * math.sin(a)) + self.up0 * 0.5)
        wp.launch(
            shade,
            dim=(HEIGHT, WIDTH),
            inputs=[
                self.warp_image,
                self.view(seconds),
                self.centres,
                wp.array(np.array(lamps), dtype=wp.vec3, device=self.device),
                self.colours,
                self.offsets,
                wp.vec3(*key),
                wp.vec3(*strip),
                SAMPLES,
            ],
            device=self.device,
        )
        wp.synchronize()
        image = self.image
        hot = (image - 0.85).clamp(0, 3)
        image = image + 0.16 * blur(hot, self.tight) + 0.14 * wide_blur(hot, 48, 8)
        return finish(image, seed)


def generate(settings: ImageProcessingSettings = None):
    """
    Chaotic scattering of light by four mutually tangent mirror spheres. The set of view
    directions leaving through each of the four gaps has a Wada boundary: every boundary
    point touches all of them.

    Every pixel traces SAMPLES float64 rays through up to MAX_BOUNCES exact sphere reflections in a
    Warp kernel; the escaped direction looks up a procedural room (one coloured lamp behind
    each far gap, a white key and a soft strip light). The camera slides along a trapped ray,
    one that visits the balls in the order ITINERARY for ever, found by nested search, so the
    zoom (DECADES powers of ten) keeps finding detail. It then comes back to where it
    started, and the lights make one whole turn, so the video loops.
    """
    settings = settings or ImageProcessingSettings(1)
    scene = Scene()

    def render(frame):
        return scene.render(frame * DURATION / FRAME_COUNT, seed=frame)

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        parallel=False,
        rgb=True,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    sound = SOUNDS.get(getattr(settings, "audio_tag", ""), SOUNDS[SOUND])
    track = soundtrack(scene, sound, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
