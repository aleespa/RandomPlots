"""
This Sculpture Is Only Spinning

Nothing here grows. This is one solid flower, turning on the spot. The petals that seem to
pour out of its heart for ever are an optical illusion made of spin and timing.

Each petal is placed 137.5° round from the one before, the golden angle that sunflowers use
to pack their seeds. Turn the flower by exactly that angle between one video frame and the
next, and every petal lands where its slightly smaller neighbour just was. Your eye joins
the dots and sees a bloom that never stops opening. Halfway through only the timing
changes, and the flower seems to swallow itself.

The idea comes from the artist John Edmark, who 3D-prints sculptures like this and spins
them under a strobe light.

Listen: a slow ambient chord that swells as the flower starts to pour.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#goldenangle #opticalillusion #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import torch
import warp as wp

from common.gpu import blur, develop, gaussian_kernel, wide_blur
from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames, smoothstep

HOOK = "This sculpture\nis only spinning"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 6.0
FRAME_COUNT = frame_count(DURATION)

# --- The flower -------------------------------------------------------------------
PETALS = 430
ALONG, ACROSS = 40, 25  # mesh points on one petal
GOLDEN = math.pi * (3 - math.sqrt(5))  # 137.5 degrees in radians
# Linear RGB from the heart to the rim, and the gilded edge.
HEART, MIDDLE, RIM = (0.90, 0.50, 0.13), (0.62, 0.055, 0.05), (0.075, 0.010, 0.085)
GOLD = (1.0, 0.62, 0.22)

# --- The spin (seconds) -----------------------------------------------------------
STROBE = 60.0  # flashes per second: one per video frame
SPIN_UP = (
    0.5,
    2.9,
)  # from a slow turn to 360 - 137.5 degrees per flash, smeared by speed
TURN_BACK = 8.9  # from here one flash per 137.5 degrees: the flow runs inwards
SPIN_DOWN = (12.3, 14.7)
SLOW = 0.9  # radians per second, roughly; tuned so that the loop closes

SAMPLES, SMEAR_SAMPLES = 12, 56  # rays per pixel when sharp, and while it is a blur


# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {
    "petals": ("major", 53, "pad", "choir"),
    "breath": ("dorian", 50, "choir", "pad"),
    "silk": ("mixolydian", 48, "strings", "choir"),
}
SOUND = "petals"
# (start, length in seconds, scale degrees): turning, pouring out, swallowing itself
CHORDS = (
    (12.2, 4.6, (0, 4, 7, 9)),
    (2.4, 5.6, (-3, 2, 4, 8)),
    (8.4, 3.6, (-2, 1, 5, 7)),
)


@wp.struct
class Look:
    eye: wp.vec3
    forward: wp.vec3
    right: wp.vec3
    up: wp.vec3
    lens: float
    angle: float  # of the flower at the start of the exposure
    sweep: float  # how far it turns during the exposure
    key: wp.vec3
    rim: wp.vec3


@wp.func
def turn(v: wp.vec3, a: float):
    c = wp.cos(a)
    s = wp.sin(a)
    return wp.vec3(c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


@wp.kernel
def occlusion(
    mesh: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    directions: wp.array(dtype=wp.vec3),
    out: wp.array2d(dtype=float),
):
    """Share of the sky seen from each side of every mesh point."""
    i = wp.tid()
    for side in range(2):
        n = normals[i] * (1.0 - 2.0 * float(side))
        seen = float(0.0)
        total = float(0.0)
        for j in range(directions.shape[0]):
            c = wp.dot(n, directions[j])
            if c > 0.0:
                total += c
                if not wp.mesh_query_ray(
                    mesh, points[i] + 0.006 * n, directions[j], 1.2
                ).result:
                    seen += c
        out[i, side] = seen / wp.max(total, 1e-6)


@wp.kernel
def shade(
    image: wp.array2d(dtype=wp.vec3),
    mesh: wp.uint64,
    normals: wp.array(dtype=wp.vec3),
    colours: wp.array(dtype=wp.vec3),
    gilt: wp.array(dtype=float),
    sky: wp.array2d(dtype=float),
    look: Look,
    samples: int,
    seed: int,
):
    y, x = wp.tid()
    half = 0.5 * float(image.shape[0])
    total = wp.vec3(0.0, 0.0, 0.0)
    m = wp.mesh_get(mesh)
    rng = wp.rand_init(seed, y * image.shape[1] + x)
    shift = wp.randf(rng)
    lamp_u = wp.normalize(wp.cross(look.key, wp.vec3(0.0, 0.0, 1.0)))
    lamp_v = wp.cross(look.key, lamp_u)
    for s in range(samples):
        u = (float(s) + 0.5) / float(samples)
        v = u * 1.6180340 * float(samples) + 0.37
        v = v - wp.floor(v)
        when = u + shift / float(samples)
        px = (float(x) + u - 0.5 * float(image.shape[1])) / half * look.lens
        py = (half - float(y) - v) / half * look.lens
        d = wp.normalize(look.forward + px * look.right + py * look.up)
        a = look.angle + look.sweep * when
        q = wp.mesh_query_ray(mesh, turn(look.eye, -a), turn(d, -a), 30.0)
        if not q.result:
            # a dark room, a little lighter behind the flower
            r2 = px * px * 2.2 + (py + 0.02) * (py + 0.02)
            total += wp.vec3(0.020, 0.030, 0.060) * (0.25 + wp.exp(-7.0 * r2))
            continue
        i0 = m.indices[3 * q.face]
        i1 = m.indices[3 * q.face + 1]
        i2 = m.indices[3 * q.face + 2]
        w = 1.0 - q.u - q.v
        n = wp.normalize(q.u * normals[i0] + q.v * normals[i1] + w * normals[i2])
        colour = q.u * colours[i0] + q.v * colours[i1] + w * colours[i2]
        edge = q.u * gilt[i0] + q.v * gilt[i1] + w * gilt[i2]
        side = 0
        n = turn(n, a)
        if wp.dot(n, d) > 0.0:
            n = -n
            side = 1
        open_ = q.u * sky[i0, side] + q.v * sky[i1, side] + w * sky[i2, side]
        p = turn(look.eye, -a) + q.t * turn(d, -a)
        local_n = turn(n, -a)

        # key: a large soft lamp, one shadow ray per sample towards a different part of it
        ring = 0.085 * wp.sqrt((float(s) + 0.5) / float(samples))
        around = 2.3999632 * float(s) + 6.2831853 * shift
        key = wp.normalize(
            look.key + ring * (wp.cos(around) * lamp_u + wp.sin(around) * lamp_v)
        )
        facing = wp.dot(n, key)
        lit = 1.0
        origin = p + 0.004 * local_n * wp.sign(facing)
        if wp.mesh_query_ray(mesh, origin, turn(key, -a), 6.0).result:
            lit = 0.0
        through = 0.42 * wp.max(-facing, 0.0)  # light soaking through a petal
        back = wp.max(wp.dot(n, look.rim), 0.0)
        glance = 1.0 - wp.max(-wp.dot(n, d), 0.0)
        glance = glance * glance * glance * glance
        h = wp.normalize(key - d)
        shine = wp.pow(wp.max(wp.dot(n, h), 0.0), 70.0)
        h2 = wp.normalize(look.rim - d)
        shine2 = wp.pow(wp.max(wp.dot(n, h2), 0.0), 40.0)

        warm = wp.vec3(1.0, 0.93, 0.84)
        cool = wp.vec3(0.45, 0.62, 1.0)
        light = warm * (2.5 * lit * (wp.max(facing, 0.0) + through))
        light += cool * (open_ * (0.34 + 0.22 * n[2]) + 1.1 * back * open_)
        light += wp.vec3(1.0, 0.55, 0.35) * 0.16 * open_  # petals lighting each other
        c = wp.cw_mul(colour, light)
        c += warm * 0.30 * shine * lit + cool * (
            0.20 * glance * open_ + 0.25 * shine2 * open_
        )
        metal = warm * (2.4 * shine * lit + 1.1 * lit * wp.abs(facing)) + cool * (
            0.5 * open_ * glance + 1.2 * shine2 * open_
        )
        metal += warm * 0.22 * open_
        if edge < 0.0:  # the matt core
            c = wp.cw_mul(colour, light)
            edge = 0.0
        c = c * (1.0 - edge) + wp.cw_mul(wp.vec3(1.0, 0.62, 0.22), metal) * edge
        total += wp.min(c, wp.vec3(4.0, 4.0, 4.0))
    image[y, x] = total / float(samples)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def flower():
    """Points, normals, colours, gilding and triangles of the whole solid."""
    n = np.arange(PETALS)
    s = ((n + 0.6) / PETALS) ** 0.58  # 0 at the heart, 1 at the rim
    v = np.linspace(0, 1, ALONG)[None, :, None]
    u = np.linspace(-1, 1, ACROSS)[None, None, :]
    at = lambda a: a[:, None, None]
    size = at(0.22 + 0.62 * s)
    tilt = at(1.72 * s)  # of the dome itself at the foot of the petal
    width = 0.66 * np.sin(np.pi * v**0.66).clip(0) ** 0.75 * (1 - 0.18 * v)
    across = size * u * width
    bend = tilt * 0.63 + (0.10 + 0.25 * at(s)) * (
        v - 0.25
    )  # stands out and curls a little
    # Each petal wraps its dome: a tighter cup would cut into the neighbours.
    foot = at(1.46 * np.sin(1.72 * s))
    cup = 1.1 * across**2 / (2 * (foot + 0.13))
    cup = cup + 0.006 * size * np.cos(14 * u) * np.sin(np.pi * v)  # veins
    out = size * v * np.sin(bend) - cup * np.cos(bend)
    rise = size * v * np.cos(bend) + cup * np.sin(bend)
    r = foot + out - 0.06
    z = at(1.12 * np.cos(1.72 * s)) + rise - 0.55
    a = at(n * GOLDEN)
    points = np.stack(
        np.broadcast_arrays(
            r * np.cos(a) - across * np.sin(a), r * np.sin(a) + across * np.cos(a), z
        ),
        -1,
    )
    normals = unit(
        np.cross(np.gradient(points, axis=2), np.gradient(points, axis=1)) + 1e-12
    )
    ramp = np.array([HEART, MIDDLE, RIM])
    shade_ = np.stack(
        [np.interp(s, (0.05, 0.52, 1.0), ramp[:, c]) for c in range(3)], -1
    )
    depth = 0.42 + 0.58 * v[..., None]  # deeper colour at the foot of a petal
    colours = np.broadcast_to(shade_[:, None, None] * depth, points.shape)
    gilt = smoothstep((np.abs(u) - 0.86) / 0.08) * smoothstep((v - 0.25) / 0.3)
    gilt = np.maximum(gilt, smoothstep((v - 0.955) / 0.03))
    gilt = np.broadcast_to(gilt, points.shape[:3])
    g = np.arange(ALONG * ACROSS).reshape(ALONG, ACROSS)
    quad = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -1).reshape(-1, 4)
    faces = quad[:, [0, 1, 2, 0, 2, 3]].reshape(-1)
    faces = (faces[None] + (n * ALONG * ACROSS)[:, None]).reshape(-1)
    # A dark solid core just under the petals' feet, so nothing shows through.
    lat, lon = np.meshgrid(
        np.linspace(0, np.pi, 40), np.linspace(0, 2 * np.pi, 121), indexing="ij"
    )
    way = np.stack(
        [np.sin(lat) * np.cos(lon), np.sin(lat) * np.sin(lon), np.cos(lat)], -1
    )
    radii = np.array([1.38, 1.38, 1.04])
    core = way * radii - [0, 0, 0.55]
    g = np.arange(lat.size).reshape(lat.shape)
    quad = np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], -1).reshape(-1, 4)
    core_faces = quad[:, [0, 1, 2, 0, 2, 3]].reshape(-1) + points.size // 3
    join = lambda a, b: np.concatenate([a.reshape(-1, 3), b.reshape(-1, 3)])
    return (
        join(points, core),
        join(normals, unit(way / radii)),
        join(colours, np.broadcast_to([0.10, 0.012, 0.02], core.shape)),
        np.concatenate([gilt.ravel(), np.full(lat.size, -1.0)]),
        np.concatenate([faces, core_faces]),
    )


class Spin:
    """The flower's angle and the length of the exposure as functions of time."""

    def __init__(self):
        self.fast = (2 * math.pi - GOLDEN) * STROBE  # petals creep outwards
        up, down = SPIN_UP[1] - SPIN_UP[0], SPIN_DOWN[1] - SPIN_DOWN[0]
        # Time spent at the slow speed, then the slow speed that makes a whole number of turns.
        slow_time = SPIN_UP[0] + up * 0.8 + down * 0.8 + DURATION - SPIN_DOWN[1]
        rest = self.angle(DURATION, slow=0.0)
        turns = round((rest + SLOW * slow_time) / (2 * math.pi))
        self.slow = (2 * math.pi * turns - rest) / slow_time

    def angle(self, t, slow=None):
        slow = self.slow if slow is None else slow
        up, down = SPIN_UP[1] - SPIN_UP[0], SPIN_DOWN[1] - SPIN_DOWN[0]
        total = slow * min(t, SPIN_UP[0])
        x = np.clip((t - SPIN_UP[0]) / up, 0, 1)
        total += up * (slow * (x - x**5 / 5) + self.fast * x**5 / 5)
        back = 2 * math.pi * STROBE - self.fast
        total += self.fast * np.clip(t - SPIN_UP[1], 0, TURN_BACK - SPIN_UP[1])
        total += back * np.clip(t - TURN_BACK, 0, SPIN_DOWN[0] - TURN_BACK)
        x = np.clip((t - SPIN_DOWN[0]) / down, 0, 1)
        gone = 1 - (1 - x) ** 5
        total += down * (slow * (x - gone / 5) + self.fast * gone / 5)
        return float(total + slow * max(t - SPIN_DOWN[1], 0))

    def sweep(self, t):
        """Radians turned while the shutter is open: long in daylight, a flash under the strobe."""
        flash = smoothstep((t - SPIN_UP[1]) / 0.30) * smoothstep(
            (SPIN_DOWN[0] - t) / 0.30
        )
        speed = (self.angle(t + 0.002) - self.angle(t)) / 0.002
        if SPIN_UP[1] <= t <= SPIN_DOWN[0]:
            speed = self.fast
        return speed / 60 * 0.8 * 10.0 ** (-4.5 * float(flash))


def bump(t, a, b, c, d):
    """0 before a, 1 from b to c, 0 after d, eased."""
    return float(smoothstep((t - a) / (b - a)) * (1 - smoothstep((t - c) / (d - c))))


class Scene:
    def __init__(self):
        wp.init()
        self.device = "cuda" if wp.is_cuda_available() else "cpu"
        points, normals, colours, gilt, faces = flower()
        on = lambda a, dtype: wp.array(a, dtype=dtype, device=self.device)
        self.points = on(points.astype(np.float32), wp.vec3)
        self.mesh = wp.Mesh(
            points=self.points, indices=on(faces.astype(np.int32), wp.int32)
        )
        self.normals = on(normals.astype(np.float32), wp.vec3)
        self.colours = on(colours.astype(np.float32), wp.vec3)
        self.gilt = on(gilt.astype(np.float32), float)
        # The flower is rigid, so how much sky each point sees is worked out once.
        k = np.arange(96) + 0.5
        z = 1 - 2 * k / 96
        ring = np.sqrt(1 - z * z)
        sphere = np.stack([ring * np.cos(k * GOLDEN), ring * np.sin(k * GOLDEN), z], 1)
        self.sky = wp.zeros((len(points), 2), dtype=float, device=self.device)
        wp.launch(
            occlusion,
            dim=len(points),
            inputs=[
                self.mesh.id,
                self.points,
                self.normals,
                on(sphere, wp.vec3),
                self.sky,
            ],
            device=self.device,
        )
        self.spin = Spin()
        where = torch.device(self.device)
        self.image = torch.zeros(HEIGHT, WIDTH, 3, device=where)
        self.warp_image = wp.from_torch(self.image, dtype=wp.vec3)
        self.tight = gaussian_kernel(5.0, where)

    def look(self, t):
        over = bump(t, 3.0, 7.2, 8.6, 12.4)  # rise to look straight down into the heart
        near = bump(t, 4.6, 8.4, 9.4, 12.8)
        height = math.radians(40 + 38 * over)
        drift = 0.35 * math.sin(2 * math.pi * t / DURATION)
        distance = 8.3 - 3.3 * near
        eye = distance * np.array(
            [
                math.cos(height) * math.sin(drift),
                -math.cos(height) * math.cos(drift),
                math.sin(height),
            ]
        )
        target = np.array([0.0, 0.0, -0.05 + 0.35 * near])
        forward = unit(target - eye)
        right = unit(np.cross(forward, [0.0, 0.0, 1.0]))
        look = Look()
        look.eye = wp.vec3(*eye)
        look.forward = wp.vec3(*forward)
        look.right = wp.vec3(*right)
        look.up = wp.vec3(*np.cross(right, forward))
        look.lens = 0.50
        look.angle = self.spin.angle(t) % (2 * math.pi)
        look.sweep = self.spin.sweep(t)
        swing = 0.5 * math.sin(2 * math.pi * t / DURATION)
        look.key = wp.vec3(*unit(np.array([-0.75 + swing, -0.55, 0.95])))
        look.rim = wp.vec3(*unit(np.array([0.8, 0.9, 0.35])))
        return look

    def render(self, t, seed=0):
        look = self.look(t)
        samples = SAMPLES + int((SMEAR_SAMPLES - SAMPLES) * min(1.0, look.sweep / 0.5))
        wp.launch(
            shade,
            dim=(HEIGHT, WIDTH),
            inputs=[
                self.warp_image,
                self.mesh.id,
                self.normals,
                self.colours,
                self.gilt,
                self.sky,
                look,
                samples,
                seed,
            ],
            device=self.device,
        )
        wp.synchronize()
        hot = (self.image - 0.9).clamp(0, 3)
        image = self.image + 0.10 * blur(hot, self.tight) + 0.05 * wide_blur(hot, 48, 8)
        return develop(image, seed)


def soundtrack(spin, sound, rng):
    """
    Ambient loop: the chords open up while the strobe is on and the petals pour, change when
    the flow turns round, and a high shimmer rises and falls with the blur of the spin.
    """
    mode, root, bed, air = sound
    strobe = lambda t: bump(t, 2.7, 4.2, 10.6, 12.6)
    blurred = lambda t: bump(t, 0.9, 2.8, 3.0, 5.0) + bump(t, 10.8, 12.3, 12.6, 14.6)
    return ambient_loop(
        DURATION,
        Scale(root, mode),
        CHORDS,
        rng,
        bright=strobe,
        shimmer=lambda t: 0.25 * strobe(t) + 0.75 * blurred(t),
        bed=bed,
        air=air,
    )


def generate(settings: ImageProcessingSettings = None):
    """
    A rigid phyllotaxis: petal n sits at n times the golden angle on a dome, its size, lean
    and height growing smoothly with n. Turned back by one golden angle per frame (or on by
    360 degrees minus that, which looks the same), petal n + 1 lands where petal n was, so
    the eye sees every petal creep outwards; turned on by the golden angle, inwards. The flower's angle is a closed form of time (`Spin`): a slow turn, a
    spin-up smeared by its own speed, the two strobed stretches and a spin-down that closes
    the loop on a whole number of turns.

    The flower is one triangle mesh, ray traced in a Warp kernel (wp.Mesh) with a soft
    shadow ray per sample; the sky visibility of each point is baked once, since the solid
    never changes. Smeared frames use more samples.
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
    sound = SOUNDS.get(settings.audio_tag, SOUNDS[SOUND])
    track = soundtrack(scene.spin, sound, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
