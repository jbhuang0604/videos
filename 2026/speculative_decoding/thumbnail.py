"""YouTube thumbnail for `How LLMs Get Faster Without Changing Their Answers`.

    GUESS
         Set  your  heart  a  flame        (teal solid + orange dashed)
               ✓    ✓     ✓  ✗             (verdicts under draft tokens)
                    CHECK                  (centred between 2nd & 3rd yes)
    Top-right: ⏱ + 3× faster

Render:

    /opt/anaconda3/bin/manim -s -r 1920,1080 --disable_caching thumbnail.py Thumbnail
"""

import os

import numpy as np
from manim import *
from manim.utils.color import color_to_rgb

IMAGES_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "common_images")
)

PX_PER_UNIT = 1920 / config.frame_width
BROWSE_SCALE = 320 / 1920

STAMP_KEEP_CLEAR_W = 0.13
STAMP_KEEP_CLEAR_H = 0.11
READ_FLOOR_PX = 11.0


# ── Type (constants only — no runtime glyph scaling) ──────────────────────────
FS_LABEL = 144            # GUESS and CHECK share this exactly
# Sized so the token tape spans TAPE_WIDTH_FRAC of the frame (WORDS-dependent).
FS_DRAFT = 129            # box sizing for the token tape (\textsf bold)
FS_DRAFT_TEXT = 129       # visible glyphs match box sizing
FS_SPEEDUP = 96           # "3× faster" badge
SPEEDUP_FONT = "Helvetica"
TAPE_WIDTH_FRAC = 0.95    # token tape / frame_width target


# ── Content ───────────────────────────────────────────────────────────────────
# First token is committed (teal solid); the rest are the draft (orange dashed).
WORDS = ("Set", "your", "heart", "a", "flame")
N_SOLID = 1
VERDICTS = ("accept", "accept", "accept", "reject")  # under draft tokens only


# ── Geometry ──────────────────────────────────────────────────────────────────
FRAME_PAD = 0.30
TOP_BUFF = 0.28
BOTTOM_BUFF = 0.70      # CHECK to-edge buff (clear YouTube duration stamp)

GUESS_DRAFT_GAP = 0.28    # GUESS bottom → draft tokens
DRAFT_ICON_GAP = 0.18     # draft → yes/no icons (no down-arrows)
ICON_CHECK_GAP = 0.26      # yes/no icons → CHECK

TOKEN_H = 1.48               # token box height
DRAFT_TOKEN_BUFF = 0.20      # gap between tape boxes
TOKEN_PAD_X = 0.14           # left/right inset
TOKEN_STROKE = 7             # draft / solid outline weight
TOKEN_CORNER = 0.14
TOKEN_FILL = 0.2
SET_FILL = 0.40              # committed "Set" reads more solid
DRAFT_FILL = 0.2             # draft box fill only (stroke + text stay opaque)
NUM_DASHES = 28
DASH_RATIO = 0.50

PREFIX_COLOR = TEAL          # committed "Set"
DRAFT_COLOR = ORANGE         # same orange as GUESS

ICON_HEIGHT = 1.20
CORNER_ICON = "speed.png"
CORNER_HEIGHT = 2.15           # core stopwatch — large corner hero
CORNER_PAD = 0.22              # top/right inset (clearance floor is 0.20)
CORNER_NUDGE_UP = 0.3          # lift above the prefix top-align (was 0.5; −0.2)
SPEEDUP_GAP = 0.14             # badge left of the stopwatch
SPEEDUP_NUDGE_UP = 0.18        # lift badge above the stopwatch midline
SPEEDUP_COLOR = BLACK          # bold type on yellow pill
SPEEDUP_BG = "#FFFF00"         # pure yellow
SPEEDUP_PAD_X = 0.20
SPEEDUP_PAD_Y = 0.10
SPEEDUP_CORNER = 0.10
GHOST_HEIGHT = 1.60            # trail copies stay smaller than the core
# Fast-motion trail: dense fading icon ghosts + light supporting streaks.
TRAIL_GHOSTS = 12
TRAIL_STEP = 0.20              # LEFT shift per ghost → long dense pack
TRAIL_DROP = 0.0               # straight horizontal trail (no curve)
TRAIL_STRETCH = 0.05           # light horizontal smear (keep readable)
# Dimmer ghosts so the sharp core stays salient; slow falloff over a long trail.
TRAIL_GHOST_OPACITY = (
    0.30, 0.26, 0.22, 0.18, 0.15, 0.12, 0.09, 0.07, 0.05, 0.035, 0.022, 0.012,
)
# (y_offset, length, tip_h, tail_h, tip_opacity, color, angle_deg)
TRAIL_STREAKS = (
    (0.38, 2.50, 0.10, 0.015, 0.45, ORANGE, 0.0),
    (-0.02, 2.80, 0.12, 0.015, 0.35, "#FF6B6B", 0.0),
    (-0.40, 2.30, 0.08, 0.012, 0.25, WHITE, 0.0),
)


def make_label(text, color, font_size=FS_LABEL):
    """GUESS / CHECK — identical bold Tex face and size."""
    return Tex(rf"\textbf{{{text}}}", font_size=font_size, color=color)


def _motion_streak_image(length, tip_h, tail_h, color, tip_opacity=0.9):
    """Comet streak: thick+opaque at the tip (right), thin+faded at the left."""
    w_px = max(24, int(length * PX_PER_UNIT))
    h_max = max(tip_h, tail_h)
    h_px = max(8, int(h_max * PX_PER_UNIT))
    rgb = np.asarray(color_to_rgb(color), dtype=float)

    xs = np.linspace(0.0, 1.0, w_px)  # 0 = tail (left), 1 = tip (right)
    ys = np.linspace(-1.0, 1.0, h_px).reshape(-1, 1)
    half = (tail_h + (tip_h - tail_h) * xs) / (2.0 * h_max)
    half = np.maximum(half, 1e-3)
    # Soft vertical falloff inside the tapered band.
    vert = np.clip(1.0 - np.abs(ys) / half, 0.0, 1.0) ** 1.35
    # Alpha ramps hard toward the tip so the trail reads as speed, not fog.
    alpha = (xs ** 1.55) * tip_opacity
    alpha = alpha.reshape(1, -1) * vert

    rgba = np.zeros((h_px, w_px, 4), dtype=np.uint8)
    rgba[..., 0] = int(np.clip(rgb[0], 0, 1) * 255)
    rgba[..., 1] = int(np.clip(rgb[1], 0, 1) * 255)
    rgba[..., 2] = int(np.clip(rgb[2], 0, 1) * 255)
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)

    streak = ImageMobject(rgba)
    streak.stretch_to_fit_width(length)
    streak.stretch_to_fit_height(h_max)
    return streak


def word_token(
    word,
    *,
    dashed,
    color,
    font_size=FS_DRAFT,
    text_font_size=None,
    height=TOKEN_H,
    pad_x=TOKEN_PAD_X,
    stroke=TOKEN_STROKE,
    corner=TOKEN_CORNER,
    fill=TOKEN_FILL,
):
    """Natural-width box; bold sans glyph left-aligned at ``pad_x``.

    ``text_font_size`` (default: ``font_size``) sets the visible word only, so
    draft boxes can keep their layout while the type inside shrinks.

    Glyph + invisible ``bAgy`` strut share one LaTeX baseline (same pattern as
    ``token_box`` in the video). Centering the run in the box puts every word
    on one line — "your" (descender) level with "Set" / "flame".
    """
    text_fs = font_size if text_font_size is None else text_font_size
    # \textsf = sans; two-arg Tex → shared baseline between glyph and strut.
    run = Tex(
        r"\textbf{\textsf{" + word + r"}}",
        r"\textbf{\textsf{bAgy}}",
        font_size=text_fs,
        color=WHITE,
    )
    glyph, strut = run[0], run[1]
    strut.set_opacity(0)
    strut.shift(RIGHT * (glyph.get_center()[0] - strut.get_center()[0]))

    # Box hugs the visible glyph; word is left-aligned at pad_x inside.
    width = glyph.width + 2 * pad_x
    body = RoundedRectangle(
        width=width,
        height=height,
        corner_radius=corner,
        color=color,
        stroke_width=stroke,
    )
    body.set_fill(color, opacity=fill)
    if dashed:
        body.set_stroke(width=0)
        outline = DashedVMobject(
            RoundedRectangle(
                width=width,
                height=height,
                corner_radius=corner,
                color=color,
                stroke_width=stroke,
            ).set_fill(opacity=0),
            num_dashes=NUM_DASHES,
            dashed_ratio=DASH_RATIO,
            color=color,
        )
        outline.move_to(body)
        box = VGroup(body, outline)
    else:
        box = body

    # Centre the common extent → shared baseline; then left-align the glyph.
    run.move_to(body)
    run.shift(RIGHT * ((body.get_left()[0] + pad_x) - glyph.get_left()[0]))
    # Collapse the strut so token.width == box width (natural word length).
    strut.stretch_to_fit_width(1e-3).move_to(glyph.get_center())
    return VGroup(box, run)


def _token_body(tok):
    """The RoundedRectangle that defines the token's visible box."""
    box = tok[0]
    return box[0] if box.submobjects else box


def make_row(
    words,
    *,
    dashed,
    color,
    gap=DRAFT_TOKEN_BUFF,
    font_size=FS_DRAFT,
    text_font_size=None,
    height=TOKEN_H,
    pad_x=TOKEN_PAD_X,
    stroke=TOKEN_STROKE,
    corner=TOKEN_CORNER,
    fill=TOKEN_FILL,
):
    row = VGroup(*[
        word_token(
            w,
            dashed=dashed,
            color=color,
            font_size=font_size,
            text_font_size=text_font_size,
            height=height,
            pad_x=pad_x,
            stroke=stroke,
            corner=corner,
            fill=fill,
        )
        for w in words
    ])
    row.arrange(RIGHT, buff=gap)
    # arrange() centres on the full VGroup (box + glyph). Glyph metrics differ
    # per word, so snap every visible box onto one shared horizontal midline.
    y = _token_body(row[0]).get_center()[1]
    for tok in row:
        tok.shift(UP * (y - _token_body(tok).get_center()[1]))
    return row


def verdict_icon(name):
    icon = ImageMobject(os.path.join(IMAGES_DIR, f"{name}.png"))
    icon.height = ICON_HEIGHT
    return icon


def make_speedup_badge():
    """Bold sans '3x faster' on a solid yellow pill."""
    label = Text(
        "3× faster",
        font=SPEEDUP_FONT,
        font_size=FS_SPEEDUP,
        color=SPEEDUP_COLOR,
        weight=BOLD,
    )
    bg = RoundedRectangle(
        width=label.width + 2 * SPEEDUP_PAD_X,
        height=label.height + 2 * SPEEDUP_PAD_Y,
        corner_radius=SPEEDUP_CORNER,
        stroke_width=0,
        color=SPEEDUP_BG,
    )
    bg.set_fill(SPEEDUP_BG, opacity=1.0)
    label.move_to(bg)
    return VGroup(bg, label)


def make_corner_icon():
    """Speed mark with fading ghost copies + light tapered streaks.

    Straight horizontal trail left of the core. Align placement on
    ``bundle.icon`` (sharp, rightmost), not the whole Group.
    """
    path = os.path.join(IMAGES_DIR, CORNER_ICON)
    icon = ImageMobject(path)
    icon.height = CORNER_HEIGHT

    ghosts = Group()
    for i, opacity in enumerate(TRAIL_GHOST_OPACITY, start=1):
        ghost = ImageMobject(path)
        ghost.height = GHOST_HEIGHT * (1.0 - 0.025 * i)
        ghost.stretch(1.0 + TRAIL_STRETCH * i, 0)
        ghost.set_opacity(opacity)
        ghost.move_to(icon.get_center())
        ghost.shift(
            LEFT * (0.22 + TRAIL_STEP * i) + DOWN * (TRAIL_DROP * i)
        )
        ghosts.add(ghost)

    tip_x = icon.get_left()[0] + 0.05
    cy = icon.get_center()[1]
    streaks = Group()
    for y_off, length, tip_h, tail_h, tip_op, color, angle in TRAIL_STREAKS:
        streak = _motion_streak_image(length, tip_h, tail_h, color, tip_op)
        streak.move_to([tip_x - length / 2, cy + y_off, 0])
        if abs(angle) > 1e-3:
            streak.rotate(angle * DEGREES, about_point=[tip_x, cy + y_off, 0])
        streaks.add(streak)

    # Ghosts → streaks → sharp core on top.
    bundle = Group(ghosts, streaks, icon)
    bundle.icon = icon
    return bundle


def make_tape():
    """Committed teal 'Set' + orange dashed draft tokens, one shared height."""
    tokens = VGroup()
    for i, word in enumerate(WORDS):
        solid = i < N_SOLID
        tokens.add(
            word_token(
                word,
                dashed=not solid,
                color=PREFIX_COLOR if solid else DRAFT_COLOR,
                font_size=FS_DRAFT,
                text_font_size=FS_DRAFT_TEXT,
                height=TOKEN_H,
                fill=SET_FILL if solid else DRAFT_FILL,
            )
        )
    tokens.arrange(RIGHT, buff=DRAFT_TOKEN_BUFF)
    y = _token_body(tokens[0]).get_center()[1]
    for tok in tokens:
        tok.shift(UP * (y - _token_body(tok).get_center()[1]))
    return tokens


def build_thumbnail():
    fw = config.frame_width
    fh = config.frame_height
    left_edge = -fw / 2 + FRAME_PAD
    right_edge = fw / 2 - FRAME_PAD

    guess = make_label("GUESS", ORANGE)
    check = make_label("CHECK", GREEN)

    # Top-right speed mark.
    corner = make_corner_icon()
    corner.shift(
        [
            right_edge - corner.icon.get_right()[0],
            fh / 2 - TOP_BUFF - corner.icon.get_top()[1] + CORNER_NUDGE_UP,
            0,
        ]
    )
    speedup = make_speedup_badge()
    speedup.set_x(0)
    speedup.set_y(corner.icon.get_center()[1] + SPEEDUP_NUDGE_UP)

    # Tape: Set (teal solid) + your heart a flame (orange dashed; last rejected).
    tokens = make_tape()
    assert tokens.width < right_edge - left_edge, (
        f"token tape {tokens.width:.2f} exceeds padded frame "
        f"{right_edge - left_edge:.2f} at FS_DRAFT={FS_DRAFT}"
    )
    tape_frac = tokens.width / fw
    assert abs(tape_frac - TAPE_WIDTH_FRAC) < 0.01, (
        f"token tape fills {tape_frac:.3f} of frame, "
        f"need ~{TAPE_WIDTH_FRAC:.2f} — retune FS_DRAFT (now {FS_DRAFT})"
    )
    draft_tokens = VGroup(*tokens[N_SOLID:])
    yes_icons = Group(*[verdict_icon(v) for v in VERDICTS])

    # ── CHECK on the floor, then tape / GUESS stacked above it ──────────────
    # x finalized after icons land (midpoint of 2nd & 3rd yes).
    check.set_y(-fh / 2 + BOTTOM_BUFF + check.height / 2)

    tokens.set_x(0)
    # Seat icons just above CHECK, then hang the tape above them.
    for tok, icon in zip(draft_tokens, yes_icons):
        icon.move_to([tok.get_center()[0], 0, 0])
    yes_icons.next_to(check, UP, buff=ICON_CHECK_GAP)
    for tok, icon in zip(draft_tokens, yes_icons):
        icon.set_x(tok.get_center()[0])

    tokens.next_to(yes_icons, UP, buff=DRAFT_ICON_GAP)
    tokens.set_x(0)

    # Keep the tape under the speed badge (shrink the icon gap if needed).
    # Badge rides beside the clock, so the tape clears the icon/badge bottoms.
    cluster_bottom = min(speedup.get_bottom()[1], corner.icon.get_bottom()[1])
    max_token_top = cluster_bottom - guess.height - GUESS_DRAFT_GAP - 0.12
    if tokens.get_top()[1] > max_token_top:
        tokens.shift(DOWN * (tokens.get_top()[1] - max_token_top))
        tokens.set_x(0)
        yes_icons.next_to(tokens, DOWN, buff=DRAFT_ICON_GAP)
        for tok, icon in zip(draft_tokens, yes_icons):
            icon.set_x(tok.get_center()[0])
        # Prefer keeping icons above CHECK if the band got tight.
        if yes_icons.get_bottom()[1] < check.get_top()[1] + ICON_CHECK_GAP:
            yes_icons.next_to(check, UP, buff=ICON_CHECK_GAP)
            for tok, icon in zip(draft_tokens, yes_icons):
                icon.set_x(tok.get_center()[0])
            tokens.next_to(yes_icons, UP, buff=DRAFT_ICON_GAP)
            tokens.set_x(0)

    # CHECK sits under the gap between the 2nd and 3rd yes icons.
    for tok, icon in zip(draft_tokens, yes_icons):
        icon.set_x(tok.get_center()[0])
    check.set_x(
        0.5 * (yes_icons[1].get_center()[0] + yes_icons[2].get_center()[0])
    )

    # GUESS sits above the draft band; right edge at the draft start.
    guess.move_to([0, 0, 0])
    guess.shift(
        [
            draft_tokens.get_left()[0] - guess.get_right()[0],
            (tokens.get_top()[1] + GUESS_DRAFT_GAP) - guess.get_bottom()[1],
            0,
        ]
    )
    if guess.get_left()[0] < left_edge:
        guess.shift(RIGHT * (left_edge - guess.get_left()[0]))

    return dict(
        guess=guess,
        check=check,
        corner=corner,
        speedup=speedup,
        tokens=tokens,
        draft=tokens,
        draft_tokens=draft_tokens,
        yes_icons=yes_icons,
    )


def browse_px(units):
    return units * PX_PER_UNIT * BROWSE_SCALE


def _gaps(parts):
    guess, check = parts["guess"], parts["check"]
    tokens = parts["tokens"]
    draft = parts["draft_tokens"]
    yes = parts["yes_icons"]
    return {
        "corner -> frame right": (
            config.frame_width / 2 - parts["corner"].icon.get_right()[0]
        ),
        "corner -> frame top": (
            config.frame_height / 2 - parts["corner"].icon.get_top()[1]
        ),
        "speedup x (abs)": abs(parts["speedup"].get_center()[0]),
        "speedup -> frame top": (
            config.frame_height / 2 - parts["speedup"].get_top()[1]
        ),
        "speedup -> corner": (
            parts["corner"].icon.get_left()[0] - parts["speedup"].get_right()[0]
        ),
        "guess -> frame left": guess.get_left()[0] + config.frame_width / 2,
        "guess -> frame top": config.frame_height / 2 - guess.get_top()[1],
        "tokens -> frame left": tokens.get_left()[0] + config.frame_width / 2,
        "tokens -> frame right": config.frame_width / 2 - tokens.get_right()[0],
        "check -> frame bottom": check.get_bottom()[1] + config.frame_height / 2,
        "check <-> yes 2/3 mid": abs(
            check.get_center()[0]
            - 0.5 * (yes[1].get_center()[0] + yes[2].get_center()[0])
        ),
        "yes -> frame right": config.frame_width / 2 - yes.get_right()[0],
        "guess -> draft": guess.get_bottom()[1] - draft.get_top()[1],
        "draft -> yes (min)": min(
            tok.get_bottom()[1] - icon.get_top()[1]
            for tok, icon in zip(draft, yes)
        ),
        "yes -> check": yes.get_bottom()[1] - check.get_top()[1],
    }


def _check_stamp_clear(mobjects):
    stamp_left = config.frame_width / 2 - STAMP_KEEP_CLEAR_W * config.frame_width
    stamp_top = -config.frame_height / 2 + STAMP_KEEP_CLEAR_H * config.frame_height
    for mobject in mobjects:
        overlaps = (
            mobject.get_right()[0] > stamp_left
            and mobject.get_bottom()[1] < stamp_top
        )
        assert not overlaps, (
            f"Thumbnail: content reaches into the bottom-right corner "
            f"(x>{stamp_left:.2f}, y<{stamp_top:.2f}) where YouTube burns in "
            f"the duration stamp"
        )


def check_thumbnail(parts):
    for name, value in _gaps(parts).items():
        if name in ("check <-> yes 2/3 mid", "speedup x (abs)"):
            assert value <= 0.05 + 1e-6, (
                f"Thumbnail: '{name}' offset {value:.3f}, needs centred"
            )
            continue
        if name == "corner -> frame top":
            # Speed mark may sit slightly above the frame after CORNER_NUDGE_UP.
            floor = -CORNER_NUDGE_UP
        elif "frame top" in name or "frame bottom" in name:
            floor = 0.20
        elif "frame" in name:
            floor = FRAME_PAD - 0.05
        elif "draft -> yes" in name:
            floor = 0.14
        elif "yes -> check" in name:
            floor = 0.20
        elif "guess -> draft" in name:
            floor = 0.18
        elif "speedup -> corner" in name:
            # Badge is centred (x=0); only require it clear the clock.
            floor = 0.08
        else:
            floor = 0.10
        assert value >= floor - 1e-6, (
            f"Thumbnail: '{name}' is {value:.3f} units "
            f"({value * PX_PER_UNIT:.0f} px), needs >= {floor:.2f}"
        )

    for icon in parts["yes_icons"]:
        px = browse_px(icon.height)
        assert px > READ_FLOOR_PX, (
            f"Thumbnail: verdict icon {px:.1f} px @320 under floor "
            f"{READ_FLOOR_PX:.0f} — raise ICON_HEIGHT"
        )

    speedup_px = browse_px(parts["speedup"].height)
    assert speedup_px > READ_FLOOR_PX, (
        f"Thumbnail: speedup label {speedup_px:.1f} px @320 under floor "
        f"{READ_FLOOR_PX:.0f} — raise FS_SPEEDUP"
    )

    assert len(parts["draft_tokens"]) == len(VERDICTS)
    _check_stamp_clear([parts["check"], parts["yes_icons"]])


class Thumbnail(Scene):
    """Four-row speculative-decoding thumbnail."""

    def construct(self):
        parts = build_thumbnail()
        check_thumbnail(parts)
        self.add(
            parts["corner"],
            parts["speedup"],
            parts["guess"],
            parts["tokens"],
            parts["yes_icons"],
            parts["check"],
        )


if __name__ == "__main__":
    print(
        f"frame {config.frame_width:.3f} x {config.frame_height:.3f} units, "
        f"{PX_PER_UNIT:.1f} px/unit\n"
    )
    parts = build_thumbnail()
    print("Thumbnail clearances")
    for name, value in _gaps(parts).items():
        print(
            f"  {name:<28} {value:>7.3f} u  "
            f"{value * PX_PER_UNIT * BROWSE_SCALE:>5.1f} px @320"
        )
    check_thumbnail(parts)
    print("  -> Thumbnail OK")
