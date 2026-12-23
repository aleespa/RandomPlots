import os
import re
import shutil
import subprocess
from pathlib import Path

from loguru import logger


# PNG frames are full-range sRGB. Say how they become YUV, and label the file with it:
# left alone, ffmpeg uses the SD matrix (BT.601) and writes no tags, and players that
# assume the HD one (BT.709) for a 1080p video show shifted colours.
BT709_FILTER = (
    "scale=in_range=pc:out_range=tv:out_color_matrix=bt709"
    ":flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p"
)
BT709_TAGS = [
    "-colorspace", "bt709",
    "-color_primaries", "bt709",
    "-color_trc", "bt709",
    "-color_range", "tv",
]  # fmt: skip


def run_ffmpeg(command, what):
    """Run an ffmpeg command; raise with the end of its log if it fails."""
    result = subprocess.run(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to {what}:\n{result.stderr[-2000:]}")


def numbered_frames(image_folder: Path):
    """
    The PNGs of a frames folder, sorted. Raises if there are none, or if a number is
    missing: ffmpeg stops at the first gap, which would silently cut the video short.
    """
    images = sorted(
        img for img in os.listdir(image_folder) if img.lower().endswith(".png")
    )
    if not images:
        raise FileNotFoundError(f"No PNG frames in {image_folder}")
    matches = (re.fullmatch(r"frame(\d+)\.png", img) for img in images)
    numbers = sorted(int(m[1]) for m in matches if m)
    if numbers and numbers[-1] - numbers[0] + 1 != len(numbers):
        gap = next(n + 1 for n, m in zip(numbers, numbers[1:]) if m != n + 1)
        raise FileNotFoundError(f"frame{gap:04d}.png is missing from {image_folder}")
    return images


def has_nvidia_gpu():
    """
    Check if an NVIDIA GPU is available by looking for 'nvidia-smi' executable.
    """
    return shutil.which("nvidia-smi") is not None

def images_to_video(image_folder: Path, video_name, fps, crf: int = 0):
    """
    Convert a folder of images into an MP4 video using FFmpeg.

    Parameters:
    - image_folder: Folder containing image frames.
    - video_name: Name of the output video file (including .mp4 extension).
    - fps: Frames per second for the output video.
    - crf: 0 (default) encodes lossless -- large files, meant for archival
      masters. Any value > 0 switches to constant-quality encoding at that
      quality level (lower = better/bigger; ~18-23 is visually near-lossless
      but a fraction of the size -- appropriate for uploading to Instagram,
      which recompresses on ingest anyway).
    """
    # Choose codec depending on GPU availability
    if has_nvidia_gpu():
        codec = 'h264_nvenc'
        if crf == 0:
            logger.info("NVIDIA GPU detected — using h264_nvenc lossless.")
            codec_options = ['-qp', '0', '-preset', 'slow']
        else:
            logger.info(f"NVIDIA GPU detected — using h264_nvenc, cq={crf}.")
            codec_options = ['-rc', 'vbr', '-cq', str(crf), '-b:v', '0', '-preset', 'p5']
    else:
        codec = 'libx264'
        if crf == 0:
            logger.warning("No NVIDIA GPU found — using CPU (libx264 lossless).")
            codec_options = ['-crf', '0', '-preset', 'veryslow']
        else:
            logger.warning(f"No NVIDIA GPU found — using CPU (libx264, crf={crf}).")
            codec_options = ['-crf', str(crf), '-preset', 'medium']

    # Sort images
    images = numbered_frames(image_folder)

    first_img_name = images[0]
    name_parts = os.path.splitext(first_img_name)
    if not any(c.isdigit() for c in name_parts[0]):
        logger.warning(
            "Warning: Your images do not contain numbers in their names. "
            "FFmpeg expects numbered patterns (e.g., frame_0001.png)."
        )

    # Output paths
    output_folder = image_folder.parent
    output_path = output_folder / video_name
    encoding = output_path.with_name(output_path.stem + '.encoding.mp4')

    images_path = image_folder / 'frame%04d.png'

    ffmpeg_cmd = [
        'ffmpeg',
        '-y',
        '-framerate', str(fps),
        '-i', images_path.absolute().__str__(),
        '-c:v', codec,
        *codec_options,
        '-vf', BT709_FILTER,   # yuv420p: the H.264 format every player supports
        *BT709_TAGS,
        '-movflags', '+faststart',
        encoding.absolute().__str__(),
    ]
    # Under its own name only once complete: a stopped encode never looks like a video.
    run_ffmpeg(ffmpeg_cmd, f"encode {output_path.name}")
    os.replace(encoding, output_path)
    logger.success(f"Video saved to {output_path}")


def images_to_hdr_video(
    image_folder: Path,
    video_name: str,
    fps: int,
    width: int = 1080,
    height: int = 1920,
    bitrate: str = "24M",
):
    """Encode numbered PNG frames as an Instagram-oriented HLG HDR10 video.

    The PNG frames are assumed to be sRGB/BT.709 artwork. FFmpeg converts them
    to BT.2020 HLG, then encodes 10-bit 4:2:0 HEVC. This produces a valid HDR
    delivery file; genuine additional highlight latitude requires an HDR-aware
    renderer upstream of this function.
    """
    numbered_frames(image_folder)
    output_path = image_folder.parent / video_name
    images_path = image_folder / "frame%04d.png"

    # zscale performs the colour conversion from BT.709/sRGB to BT.2020 HLG.
    # The explicit format conversion guarantees a 10-bit HEVC-compatible input.
    vf = (
        f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=disable,"
        "zscale=matrixin=bt709:primariesin=bt709:transferin=bt709:"
        "matrix=bt2020nc:primaries=bt2020:transfer=arib-std-b67:npl=1000:range=limited,"
        "format=yuv420p10le"
    )
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        images_path.absolute().__str__(),
        "-vf",
        vf,
        "-c:v",
        "libx265",
        "-preset",
        "medium",
        "-b:v",
        bitrate,
        "-maxrate",
        bitrate,
        "-bufsize",
        "48M",
        "-pix_fmt",
        "yuv420p10le",
        "-profile:v",
        "main10",
        "-tag:v",
        "hvc1",
        "-color_primaries",
        "bt2020",
        "-colorspace",
        "bt2020nc",
        "-color_trc",
        "arib-std-b67",
        "-color_range",
        "tv",
        "-movflags",
        "+faststart",
        output_path.absolute().__str__(),
    ]
    run_ffmpeg(ffmpeg_cmd, f"encode {output_path.name}")
    logger.success(f"HDR video saved to {output_path}")

def add_audio_to_video(
    video_path: Path, audio_path: Path, output_path: Path = None, bitrate: str = "256k",
    copy: bool = False,
):
    """
    Mux a WAV soundtrack into an MP4 (video stream copied), writing
    `output_path`, or replacing `video_path` in place when that is None. With
    `copy=True`, `audio_path` is a finished video whose AAC track is copied as is.
    """
    output_path = output_path or video_path
    muxed = output_path.with_name(output_path.stem + ".muxing.mp4")
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video_path.absolute()),
        "-i", str(audio_path.absolute()),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        *(["-c:a", "copy"] if copy else ["-c:a", "aac", "-b:a", bitrate]),
        "-shortest",
        "-movflags", "+faststart",
        str(muxed.absolute()),
    ]
    run_ffmpeg(ffmpeg_cmd, f"add the soundtrack to {output_path.name}")
    os.replace(muxed, output_path)
    logger.success(f"Soundtrack added: {output_path}")


def clear_folder(folder_path):
    # List all files and directories inside the folder
    for file_name in os.listdir(folder_path):
        # Construct the full path for each file/directory
        file_path = os.path.join(folder_path, file_name)

        # Check if it's a file
        if os.path.isfile(file_path):
            # If it's a file, delete it
            os.remove(file_path)
        elif os.path.isdir(file_path):
            # If it's a directory, call the function recursively to clear it
            clear_folder(file_path)
            # After clearing the subdirectory, remove the directory itself
            os.rmdir(file_path)


def create_directory(directory_path):
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
