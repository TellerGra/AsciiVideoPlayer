#!/usr/bin/env python3
import os
import sys
import time
import shutil
import subprocess
import select
import termios
import tty

from PIL import Image
import numpy as np

# ASCII ramp (dark -> light)
ASCII_RAMP = np.array(list(" .'`^\",:;Il!i~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"))

# Ordered dithering matrix (Bayer 4x4) for nicer ASCII gradients
BAYER4 = (1.0 / 17.0) * np.array([
    [0,  8,  2, 10],
    [12, 4, 14,  6],
    [3, 11,  1,  9],
    [15, 7, 13,  5],
], dtype=np.float32)


# ---------------------------
# Terminal / ANSI helpers
# ---------------------------

def get_term_size():
    sz = shutil.get_terminal_size(fallback=(80, 24))
    return sz.columns, sz.lines


def is_tty():
    return sys.stdout.isatty()


def supports_ansi():
    term = os.environ.get("TERM", "")
    return is_tty() and term and term.lower() != "dumb"


def supports_truecolor():
    colorterm = os.environ.get("COLORTERM", "").lower()
    if "truecolor" in colorterm or "24bit" in colorterm:
        return True
    term = os.environ.get("TERM", "").lower()
    return "truecolor" in term


def supports_256color():
    term = os.environ.get("TERM", "").lower()
    return "256color" in term


def set_raw_mode():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    tty.setraw(fd)
    return old


def restore_mode(old):
    termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old)


def read_key_nonblock():
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.read(1)
    return None


def read_key_sequence_nonblock():
    """Handles arrows in raw mode (ESC [ A/B/C/D)."""
    if not (is_tty() and sys.stdin.isatty()):
        return None

    if not select.select([sys.stdin], [], [], 0)[0]:
        return None

    c = sys.stdin.read(1)
    if c != "\x1b":
        return c

    # Try to read an escape sequence without blocking
    if select.select([sys.stdin], [], [], 0)[0]:
        c2 = sys.stdin.read(1)
        if c2 == "[" and select.select([sys.stdin], [], [], 0)[0]:
            c3 = sys.stdin.read(1)
            return ("\x1b[" + c3)  # e.g. ESC[A
        return c + c2
    return c


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


# ---------------------------
# Color helpers
# ---------------------------

def ansi_fg_true(r, g, b):
    return f"\x1b[38;2;{r};{g};{b}m"


def ansi_bg_true(r, g, b):
    return f"\x1b[48;2;{r};{g};{b}m"


def rgb_to_xterm256(r, g, b):
    if r == g == b:
        if r < 8:
            return 16
        if r > 248:
            return 231
        return 232 + (r - 8) // 10

    def to_6(v):
        return int(round(v / 255.0 * 5))

    rc, gc, bc = to_6(r), to_6(g), to_6(b)
    return 16 + 36 * rc + 6 * gc + bc


def ansi_fg_256(r, g, b):
    return f"\x1b[38;5;{rgb_to_xterm256(r, g, b)}m"


def ansi_bg_256(r, g, b):
    return f"\x1b[48;5;{rgb_to_xterm256(r, g, b)}m"


# ---------------------------
# Image processing options
# ---------------------------

def apply_adjustments(rgb_arr, brightness=1.0, contrast=1.0, saturation=1.0, gamma=1.0, invert=False):
    """
    rgb_arr: uint8 HxWx3
    brightness: multiplier (1.0 = unchanged)
    contrast:   multiplier around midpoint (1.0 = unchanged)
    saturation: 0 = grayscale, 1 = unchanged, >1 more color
    gamma:      >1 darkens midtones slightly, <1 brightens (standard pow)
    invert:     invert colors
    """
    arr = rgb_arr.astype(np.float32) / 255.0

    if invert:
        arr = 1.0 - arr

    # brightness
    arr *= brightness

    # contrast (around 0.5)
    arr = (arr - 0.5) * contrast + 0.5

    # saturation
    if saturation != 1.0:
        lum = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2])[..., None]
        arr = lum + (arr - lum) * saturation

    # gamma
    if gamma > 0 and gamma != 1.0:
        arr = np.clip(arr, 0.0, 1.0)
        arr = np.power(arr, gamma)

    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255.0).astype(np.uint8)


# ---------------------------
# Rendering
# ---------------------------

def frame_to_ascii(rgb_arr, out_w, out_h, dither=True):
    img = Image.fromarray(rgb_arr, "RGB").resize((out_w, out_h), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)

    gray = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]) / 255.0

    if dither:
        h, w = gray.shape
        tile = np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]
        gray = np.clip(gray + (tile - 0.5) * 0.08, 0.0, 1.0)

    idx = (gray * (len(ASCII_RAMP) - 1)).astype(np.int32)
    chars = ASCII_RAMP[idx]
    lines = ["".join(row) for row in chars]
    return "\n".join(line + line for line in lines)  # double width for aspect ratio


def frame_to_halfblocks(rgb_arr, out_w, out_h_cells, color_mode):
    target_h = out_h_cells * 2
    img = Image.fromarray(rgb_arr, "RGB").resize((out_w, target_h), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)

    top = arr[0::2, :, :]
    bot = arr[1::2, :, :]

    reset = "\x1b[0m"
    use_true = (color_mode == "truecolor")
    use_256 = (color_mode == "256")

    lines = []
    for y in range(out_h_cells):
        row_parts = []
        last_seq = None
        for x in range(out_w):
            tr, tg, tb = top[y, x]
            br, bg, bb = bot[y, x]

            if use_true:
                seq = ansi_fg_true(tr, tg, tb) + ansi_bg_true(br, bg, bb)
            elif use_256:
                seq = ansi_fg_256(tr, tg, tb) + ansi_bg_256(br, bg, bb)
            else:
                lum = (0.2126 * tr + 0.7152 * tg + 0.0722 * tb) / 255.0
                ch = ASCII_RAMP[int(lum * (len(ASCII_RAMP) - 1))]
                row_parts.append(ch + ch)
                continue

            if seq != last_seq:
                row_parts.append(seq)
                last_seq = seq

            row_parts.append("▀▀")

        if use_true or use_256:
            row_parts.append(reset)
        lines.append("".join(row_parts))

    return "\n".join(lines)


def draw_status_line(text):
    # Clear line + home to bottom-ish line isn't tracked; simplest is append line after frame.
    # Keep it short to avoid wrap.
    return "\x1b[0m\n" + text[:300]


# ---------------------------
# Media I/O
# ---------------------------

def is_image_file(path):
    ext = os.path.splitext(path.lower())[1]
    return ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff"]


def probe_video(path):
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,duration",
            "-of", "default=noprint_wrappers=1:nokey=1", path
        ],
        capture_output=True, text=True
    )
    if probe.returncode != 0:
        raise RuntimeError("ffprobe failed. Is ffmpeg installed?")

    lines = [l.strip() for l in probe.stdout.splitlines() if l.strip()]
    if len(lines) < 3:
        raise RuntimeError("Could not read video metadata.")
    w, h = int(lines[0]), int(lines[1])
    fr = lines[2]
    dur = float(lines[3]) if len(lines) >= 4 and lines[3] != "N/A" else None

    if "/" in fr:
        a, b = fr.split("/")
        fps = float(a) / float(b)
    else:
        fps = float(fr)
    return w, h, fps, dur


def probe_screen_mac(screen_index="1"):
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-f", "avfoundation",
            "-framerate", "30",
            "-i", f"{screen_index}:none",
            "-show_entries", "stream=width,height,r_frame_rate",
            "-of", "default=noprint_wrappers=1:nokey=1"
        ],
        capture_output=True,
        text=True
    )

    if probe.returncode != 0:
        raise RuntimeError(
            "Could not probe screen capture. Make sure ffmpeg supports avfoundation, and grant "
            "Screen Recording permission to Terminal/iTerm in macOS settings."
        )

    lines = [l.strip() for l in probe.stdout.splitlines() if l.strip()]
    if len(lines) < 3:
        raise RuntimeError("Could not read screen capture dimensions from ffprobe.")

    w, h = int(lines[0]), int(lines[1])
    fr = lines[2]
    if "/" in fr:
        a, b = fr.split("/")
        fps = float(a) / float(b)
    else:
        fps = float(fr)
    return w, h, fps


# ---------------------------
# Arguments
# ---------------------------

def print_usage():
    print("Usage:")
    print("  python3 ascii_video.py <video-or-image> [options]")
    print("  python3 ascii_video.py --screen [options]")
    print("")
    print("General options:")
    print("  --color=auto|off|truecolor|256        Color output mode")
    print("  --renderer=auto|ascii|blocks          Renderer type")
    print("  --no-dither                           Disable ASCII dithering")
    print("  --screen                              Live screen capture (macOS)")
    print("  --screen-index=N                      AVFoundation screen index (default 1)")
    print("  --fps=N                               Capture/render target fps (default 20 in screen mode)")
    print("")
    print("New video/image options:")
    print("  --speed=X                             Playback speed multiplier (video, default 1.0)")
    print("  --start=SECONDS                       Start time for video (e.g. 12.5)")
    print("  --loop                                Loop video playback")
    print("  --scale=FLOAT                         Global output size scale (default 1.0)")
    print("  --width=COLS                          Force output width in terminal cells (pre-double-width logic)")
    print("  --height=ROWS                         Force output height in terminal rows")
    print("  --brightness=X                        Brightness multiplier (default 1.0)")
    print("  --contrast=X                          Contrast multiplier (default 1.0)")
    print("  --saturation=X                        Saturation multiplier (default 1.0)")
    print("  --gamma=X                             Gamma curve (default 1.0)")
    print("  --invert                              Invert colors")
    print("  --hud=on|off                          Show status HUD (default on)")
    print("")
    print("Keyboard controls (video/screen):")
    print("  q quit | space pause | h HUD toggle | d dithering toggle")
    print("  c cycle color mode | m cycle renderer")
    print("  + / - scale up/down")
    print("  [ / ] fps down/up")
    print("  i invert toggle")
    print("  Arrow Left/Right seek -5s/+5s (video files only)")
    print("  Arrow Up/Down seek -15s/+15s (video files only)")


def parse_args(argv):
    path = None
    color = "auto"
    renderer = "auto"
    dither = True

    # live screen mode
    live_screen = False
    screen_index = "1"
    capture_fps = 20

    # new options
    speed = 1.0
    start_time = 0.0
    loop = False
    scale = 1.0
    forced_width = None
    forced_height = None
    brightness = 1.0
    contrast = 1.0
    saturation = 1.0
    gamma = 1.0
    invert = False
    hud = True

    for a in argv[1:]:
        if a.startswith("--color="):
            color = a.split("=", 1)[1].strip().lower()
        elif a.startswith("--renderer="):
            renderer = a.split("=", 1)[1].strip().lower()
        elif a == "--no-dither":
            dither = False
        elif a == "--screen":
            live_screen = True
        elif a.startswith("--screen-index="):
            screen_index = a.split("=", 1)[1].strip()
        elif a.startswith("--fps="):
            capture_fps = int(a.split("=", 1)[1].strip())
        elif a.startswith("--speed="):
            speed = float(a.split("=", 1)[1].strip())
        elif a.startswith("--start="):
            start_time = float(a.split("=", 1)[1].strip())
        elif a == "--loop":
            loop = True
        elif a.startswith("--scale="):
            scale = float(a.split("=", 1)[1].strip())
        elif a.startswith("--width="):
            forced_width = int(a.split("=", 1)[1].strip())
        elif a.startswith("--height="):
            forced_height = int(a.split("=", 1)[1].strip())
        elif a.startswith("--brightness="):
            brightness = float(a.split("=", 1)[1].strip())
        elif a.startswith("--contrast="):
            contrast = float(a.split("=", 1)[1].strip())
        elif a.startswith("--saturation="):
            saturation = float(a.split("=", 1)[1].strip())
        elif a.startswith("--gamma="):
            gamma = float(a.split("=", 1)[1].strip())
        elif a == "--invert":
            invert = True
        elif a.startswith("--hud="):
            hud = a.split("=", 1)[1].strip().lower() != "off"
        elif a in ("-h", "--help"):
            print_usage()
            sys.exit(0)
        elif not a.startswith("--") and path is None:
            path = a

    if not path and not live_screen:
        print_usage()
        sys.exit(1)

    if color not in ("auto", "off", "truecolor", "256"):
        print("Invalid --color")
        sys.exit(1)
    if renderer not in ("auto", "ascii", "blocks"):
        print("Invalid --renderer")
        sys.exit(1)

    if capture_fps <= 0:
        print("--fps must be > 0")
        sys.exit(1)
    if speed <= 0:
        print("--speed must be > 0")
        sys.exit(1)
    if scale <= 0:
        print("--scale must be > 0")
        sys.exit(1)
    if forced_width is not None and forced_width <= 0:
        print("--width must be > 0")
        sys.exit(1)
    if forced_height is not None and forced_height <= 0:
        print("--height must be > 0")
        sys.exit(1)
    if gamma <= 0:
        print("--gamma must be > 0")
        sys.exit(1)

    return {
        "path": path,
        "color_req": color,
        "renderer_req": renderer,
        "dither": dither,
        "live_screen": live_screen,
        "screen_index": screen_index,
        "capture_fps": capture_fps,
        "speed": speed,
        "start_time": max(0.0, start_time),
        "loop": loop,
        "scale": scale,
        "forced_width": forced_width,
        "forced_height": forced_height,
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "gamma": gamma,
        "invert": invert,
        "hud": hud,
    }


def choose_color_mode(requested):
    if not supports_ansi():
        return "off"
    if requested == "off":
        return "off"
    if requested == "truecolor":
        return "truecolor" if supports_truecolor() else ("256" if supports_256color() else "off")
    if requested == "256":
        return "256" if supports_256color() else ("truecolor" if supports_truecolor() else "off")

    if supports_truecolor():
        return "truecolor"
    if supports_256color():
        return "256"
    return "off"


def choose_renderer(requested, color_mode):
    if not supports_ansi():
        return "ascii"
    if requested == "ascii":
        return "ascii"
    if requested == "blocks":
        return "blocks"
    return "blocks" if color_mode != "off" else "ascii"


# ---------------------------
# Cleanup helpers
# ---------------------------

def cleanup_terminal(ansi, old_mode):
    if ansi:
        try:
            sys.stdout.write("\x1b[0m\x1b[?25h\n")
            sys.stdout.flush()
        except Exception:
            pass
    if old_mode is not None:
        try:
            restore_mode(old_mode)
        except Exception:
            pass


def cleanup_process(proc):
    if proc is None:
        return
    try:
        if proc.stdout:
            proc.stdout.close()
    except Exception:
        pass
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
    except Exception:
        pass


# ---------------------------
# Stream openers
# ---------------------------

def open_video_stream(path, start_time=0.0):
    cmd = ["ffmpeg", "-loglevel", "error"]
    if start_time > 0:
        cmd += ["-ss", str(start_time)]
    cmd += ["-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=10**7
    )


def open_screen_stream(screen_index, fps):
    cmd = [
        "ffmpeg",
        "-f", "avfoundation",
        "-framerate", str(int(fps)),
        "-i", f"{screen_index}:none",
        "-pix_fmt", "rgb24",
        "-f", "rawvideo",
        "-loglevel", "error",
        "-"
    ]
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=10**7
    )


# ---------------------------
# Main render loop (shared)
# ---------------------------

def render_stream(
    proc,
    src_w,
    src_h,
    fps,
    renderer,
    color_mode,
    opts,
    source_kind="video",
    source_path=None,
    video_duration=None
):
    """
    source_kind: "video" or "screen"
    """
    frame_bytes = src_w * src_h * 3
    old_mode = None

    paused = False
    dither = opts["dither"]
    hud = opts["hud"]
    invert = opts["invert"]
    brightness = opts["brightness"]
    contrast = opts["contrast"]
    saturation = opts["saturation"]
    gamma = opts["gamma"]
    scale = opts["scale"]
    speed = opts["speed"]
    target_fps = float(fps)

    # for video seeking/looping
    current_pos_seconds = float(opts["start_time"]) if source_kind == "video" else 0.0

    if is_tty() and sys.stdin.isatty():
        old_mode = set_raw_mode()

    ansi = supports_ansi()
    if ansi:
        sys.stdout.write("\x1b[2J\x1b[H\x1b[?25l")
        sys.stdout.flush()

    term_w, term_h = get_term_size()

    def calc_output_dims():
        tw, th = get_term_size()
        # reserve 1 line for HUD if enabled
        avail_h = max(5, th - (1 if hud else 0))

        if opts["forced_width"] is not None:
            ow = max(4, int(opts["forced_width"] * scale))
        else:
            ow = max(10, int((tw // 2) * scale))

        if opts["forced_height"] is not None:
            oh = max(4, int(opts["forced_height"] * scale))
        else:
            oh = max(4, int(avail_h * scale))

        return tw, th, ow, oh

    term_w, term_h, out_w, out_h = calc_output_dims()

    try:
        next_t = time.perf_counter()

        while True:
            # Input
            key = read_key_sequence_nonblock() if (is_tty() and sys.stdin.isatty()) else None
            if key:
                if key == "q":
                    break
                elif key == " ":
                    paused = not paused
                elif key in ("h", "H"):
                    hud = not hud
                    term_w, term_h, out_w, out_h = calc_output_dims()
                    if ansi:
                        sys.stdout.write("\x1b[2J\x1b[H")
                        sys.stdout.flush()
                elif key in ("d", "D"):
                    dither = not dither
                elif key in ("i", "I"):
                    invert = not invert
                elif key == "+" or key == "=":
                    scale = clamp(scale + 0.1, 0.2, 5.0)
                    term_w, term_h, out_w, out_h = calc_output_dims()
                elif key == "-":
                    scale = clamp(scale - 0.1, 0.2, 5.0)
                    term_w, term_h, out_w, out_h = calc_output_dims()
                elif key == "[":
                    target_fps = clamp(target_fps - 2.0, 1.0, 240.0)
                elif key == "]":
                    target_fps = clamp(target_fps + 2.0, 1.0, 240.0)
                elif key in ("m", "M"):
                    renderer = "ascii" if renderer == "blocks" else "blocks"
                elif key in ("c", "C"):
                    # cycle color mode
                    if color_mode == "off":
                        color_mode = "256"
                    elif color_mode == "256":
                        color_mode = "truecolor"
                    else:
                        color_mode = "off"

                # Video-only seek controls
                elif source_kind == "video" and key in ("\x1b[D", "\x1b[C", "\x1b[A", "\x1b[B"):  # arrows
                    if key == "\x1b[D":
                        delta = -5.0
                    elif key == "\x1b[C":
                        delta = 5.0
                    elif key == "\x1b[A":
                        delta = 15.0
                    else:
                        delta = -15.0

                    current_pos_seconds = max(0.0, current_pos_seconds + delta)
                    cleanup_process(proc)
                    try:
                        proc = open_video_stream(source_path, start_time=current_pos_seconds)
                    except Exception:
                        break
                    next_t = time.perf_counter()
                    if ansi:
                        sys.stdout.write("\x1b[2J\x1b[H")
                        sys.stdout.flush()
                    continue

            # terminal resize
            tw, th = get_term_size()
            if tw != term_w or th != term_h:
                term_w, term_h, out_w, out_h = calc_output_dims()
                if ansi:
                    sys.stdout.write("\x1b[2J\x1b[H")
                    sys.stdout.flush()

            if paused:
                time.sleep(0.02)
                continue

            raw = proc.stdout.read(frame_bytes)
            if not raw or len(raw) < frame_bytes:
                if source_kind == "video" and opts["loop"]:
                    current_pos_seconds = 0.0
                    cleanup_process(proc)
                    try:
                        proc = open_video_stream(source_path, start_time=current_pos_seconds)
                    except Exception:
                        break
                    next_t = time.perf_counter()
                    continue
                break

            arr = np.frombuffer(raw, dtype=np.uint8).reshape((src_h, src_w, 3))
            arr = apply_adjustments(
                arr,
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                gamma=gamma,
                invert=invert
            )

            # render
            if renderer == "blocks":
                out_h_cells = max(4, out_h)
                frame = frame_to_halfblocks(arr, max(4, out_w), out_h_cells, color_mode)
            else:
                frame = frame_to_ascii(arr, max(4, out_w), max(4, out_h), dither=dither)

            # draw
            if ansi:
                sys.stdout.write("\x1b[H" + frame)
                if hud:
                    if source_kind == "video":
                        # Approximate playback time by frame pacing
                        # (good enough for HUD; seek resets current_pos_seconds)
                        status = (
                            f"[q quit] [{'PAUSED' if paused else 'PLAY'}] "
                            f"rend={renderer} color={color_mode} fps={target_fps:.0f} speed={speed:.2f} "
                            f"scale={scale:.2f} dither={'on' if dither else 'off'} "
                            f"bri={brightness:.2f} con={contrast:.2f} sat={saturation:.2f} gam={gamma:.2f} inv={'on' if invert else 'off'} "
                            f"t={current_pos_seconds:0.1f}s"
                        )
                        if video_duration:
                            status += f"/{video_duration:0.1f}s"
                    else:
                        status = (
                            f"[q quit] [{'PAUSED' if paused else 'LIVE'}] "
                            f"rend={renderer} color={color_mode} fps={target_fps:.0f} "
                            f"scale={scale:.2f} dither={'on' if dither else 'off'} "
                            f"bri={brightness:.2f} con={contrast:.2f} sat={saturation:.2f} gam={gamma:.2f} inv={'on' if invert else 'off'}"
                        )
                    sys.stdout.write(draw_status_line(status))
            else:
                sys.stdout.write(frame + "\n")
            sys.stdout.flush()

            # timing / pacing
            effective_fps = max(1.0, target_fps * speed)
            frame_time = 1.0 / effective_fps

            # update video time estimate
            if source_kind == "video":
                current_pos_seconds += (1.0 / max(1e-9, fps)) * speed

            now = time.perf_counter()
            next_t += frame_time
            sleep_for = next_t - now
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                next_t = now

    finally:
        cleanup_terminal(ansi, old_mode)
        cleanup_process(proc)


# ---------------------------
# Main
# ---------------------------

def main():
    opts = parse_args(sys.argv)

    path = opts["path"]
    live_screen = opts["live_screen"]

    if not live_screen and not os.path.exists(path):
        print(f"File not found: {path}")
        sys.exit(1)

    color_mode = choose_color_mode(opts["color_req"])
    renderer = choose_renderer(opts["renderer_req"], color_mode)

    if not supports_ansi():
        color_mode = "off"
        renderer = "ascii"

    # --- Live screen ---
    if live_screen:
        try:
            w, h, detected_fps = probe_screen_mac(opts["screen_index"])
            fps = float(opts["capture_fps"] or detected_fps)
            proc = open_screen_stream(opts["screen_index"], fps)
        except FileNotFoundError:
            print("ffmpeg not found. Install ffmpeg first.")
            sys.exit(1)
        except Exception as e:
            print(str(e))
            sys.exit(1)

        render_stream(
            proc=proc,
            src_w=w,
            src_h=h,
            fps=fps,
            renderer=renderer,
            color_mode=color_mode,
            opts=opts,
            source_kind="screen"
        )
        return

    # --- Image ---
    if is_image_file(path):
        term_w, term_h = get_term_size()
        if opts["hud"]:
            term_h = max(5, term_h - 1)

        scale = opts["scale"]
        if opts["forced_width"] is not None:
            out_w = max(4, int(opts["forced_width"] * scale))
        else:
            out_w = max(10, int((term_w // 2) * scale))

        if opts["forced_height"] is not None:
            out_h = max(4, int(opts["forced_height"] * scale))
        else:
            out_h = max(4, int(term_h * scale))

        if supports_ansi():
            sys.stdout.write("\x1b[2J\x1b[H\x1b[?25l")
            sys.stdout.flush()

        try:
            arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
            arr = apply_adjustments(
                arr,
                brightness=opts["brightness"],
                contrast=opts["contrast"],
                saturation=opts["saturation"],
                gamma=opts["gamma"],
                invert=opts["invert"]
            )

            if renderer == "blocks":
                frame = frame_to_halfblocks(arr, out_w, out_h, color_mode)
            else:
                frame = frame_to_ascii(arr, out_w, out_h, dither=opts["dither"])

            if supports_ansi():
                sys.stdout.write("\x1b[H" + frame)
                if opts["hud"]:
                    sys.stdout.write(draw_status_line(
                        f"[image] rend={renderer} color={color_mode} scale={opts['scale']:.2f} "
                        f"bri={opts['brightness']:.2f} con={opts['contrast']:.2f} "
                        f"sat={opts['saturation']:.2f} gam={opts['gamma']:.2f} inv={'on' if opts['invert'] else 'off'}"
                    ))
                sys.stdout.write("\x1b[0m\n")
            else:
                sys.stdout.write(frame + "\n")
            sys.stdout.flush()
        finally:
            if supports_ansi():
                sys.stdout.write("\x1b[0m\x1b[?25h")
                sys.stdout.flush()
        return

    # --- Video ---
    try:
        w, h, src_fps, duration = probe_video(path)
    except Exception as e:
        print(str(e))
        sys.exit(1)

    try:
        proc = open_video_stream(path, start_time=opts["start_time"])
    except FileNotFoundError:
        print("ffmpeg not found. Install ffmpeg first.")
        sys.exit(1)

    render_stream(
        proc=proc,
        src_w=w,
        src_h=h,
        fps=src_fps,
        renderer=renderer,
        color_mode=color_mode,
        opts=opts,
        source_kind="video",
        source_path=path,
        video_duration=duration
    )


if __name__ == "__main__":
    main()
