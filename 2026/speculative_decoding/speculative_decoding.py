"""Speculative decoding — Manim scenes for the Multimodal Foundation Models series.

Scene order: Act0Autoregressive → Act1RejectionSampling → Act2DraftTree →
Act3Medusa → Act4MTPandEagle → Act5DFlash → Act6Outro. Each act reconstructs
the previous ending frame at the top of `construct()` so cuts are seamless.
"""

# ruff: noqa: E402, F403, F405
# pyright: reportMissingImports=false, reportUndefinedVariable=false
# pyright: reportWildcardImportFromLibrary=false, reportArgumentType=false

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from manim import *  # noqa: E402
from tools import SectionScene, rounded_elbow  # noqa: E402

# Long scenes exceed manim's default 100-file partial-movie cache, and the
# purged files are silently dropped from the concatenated video.
config.max_files_cached = 1000

# Icon assets live in the shared series folder one level up from this project
# (same depth as `tools`); resolve relative to this file so it stays portable.
IMAGES_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "common_images")
)

FRONT_MASK_Z_INDEX = 100


# ════════════════════════════════════════════════════════════════════
# Shared vocabulary
# ════════════════════════════════════════════════════════════════════


def prose(s, font_size=32, color=WHITE):
    """House-style text: MathTex wrapping ``\\text{...}``, never ``Text``."""
    return MathTex(r"\text{" + s + r"}", font_size=font_size, color=color)


def token_box(
    glyph_tex, color=WHITE, width=0.8, height=0.55, font_size=30, fit_text=True
):
    """One token on the output tape: a rounded box plus a baseline-aligned word."""
    box = Rectangle(width=width, height=height, color=color, stroke_width=2.5)
    box.set_fill(color, opacity=0.15)
    # The word is typeset beside an invisible strut in the SAME LaTeX run, so
    # every token ends up with the same vertical extent and therefore the same
    # baseline once centered — "quick" (descender) sits level with "The".
    # \vphantom cannot do this job: it draws nothing, so manim's bounding box,
    # which is built from the SVG paths, never sees it.
    run = MathTex(
        r"\text{" + glyph_tex + r"}", r"\text{bAgy}", font_size=font_size, color=WHITE
    )
    glyph, strut = run[0], run[1]
    strut.set_opacity(0)
    if fit_text and glyph.width > width - 0.14:
        run.scale((width - 0.14) / glyph.width)
    # Park the strut on the glyph so it only contributes height. Left beside
    # the word it inflates the VGroup's width, and move_to then parks the
    # visible box left of the column — a different offset per word, so an
    # output token no longer sits on the same x as its input.
    strut.shift(RIGHT * (glyph.get_center()[0] - strut.get_center()[0]))
    run.move_to(box)  # common extent -> common baseline
    run.shift(RIGHT * (box.get_center()[0] - glyph.get_center()[0]))
    return VGroup(box, run)


def prob_bars(n=6, bw=0.11, gap=0.045, tall=0.68, color=ORANGE, raw=None):
    """A few bars = the model's next-token distribution (sparse: most of the
    mass sits on a couple of tokens, the rest are near zero). Pass `raw` to
    reuse an existing bar-height pattern (e.g. to match another prob)."""
    if raw is None:
        raw_heights = np.random.uniform(0.0, 1.0, n) ** 3
    else:
        raw_heights = np.asarray(raw, dtype=float)
    heights = 0.07 + (raw_heights / raw_heights.max()) * (tall - 0.07)
    bars = VGroup()
    for h in heights:
        bar = RoundedRectangle(
            width=bw, height=h, corner_radius=0.035, color=color, stroke_width=0
        )
        bar.set_fill(color, opacity=0.55)
        bars.add(bar)
    bars.arrange(RIGHT, buff=gap, aligned_edge=DOWN)
    baseline = Line(
        bars.get_corner(DL) + 0.06 * LEFT,
        bars.get_corner(DR) + 0.06 * RIGHT,
        stroke_width=2.5,
        color=GREY_B,
    )
    return VGroup(bars, baseline)


def die_face(pips, size=0.55, color=WHITE):
    """A pseudo-3D die (isometric cube) with `pips` dots on the lit front
    face — used for the sampling roll."""
    o = size * 0.26  # pip offset from center
    r = size * 0.085  # pip radius
    layouts = {
        1: [(0, 0)],
        2: [(-o, o), (o, -o)],
        3: [(-o, o), (0, 0), (o, -o)],
        4: [(-o, o), (o, o), (-o, -o), (o, -o)],
        5: [(-o, o), (o, o), (0, 0), (-o, -o), (o, -o)],
        6: [(-o, o), (o, o), (-o, 0), (o, 0), (-o, -o), (o, -o)],
    }
    h = size / 2
    d = size * 0.34  # cube depth
    v = np.array(
        [
            d * np.cos(PI * 32 / 180),  # up-right depth vector
            d * np.sin(PI * 32 / 180),
            0,
        ]
    )
    bl = np.array([-h, -h, 0])
    br = np.array([h, -h, 0])
    tr = np.array([h, h, 0])
    tl = np.array([-h, h, 0])

    front = Polygon(bl, br, tr, tl, color=color, stroke_width=2.5)
    front.set_fill("#1c1c24", opacity=1.0)
    top = Polygon(tl, tr, tr + v, tl + v, color=color, stroke_width=2.5)
    top.set_fill("#3a3a46", opacity=1.0)  # lit
    side = Polygon(br, tr, tr + v, br + v, color=color, stroke_width=2.5)
    side.set_fill("#101014", opacity=1.0)  # shadowed

    dots = VGroup(
        *[
            Dot(point=np.array([dx, dy, 0.0]), radius=r, color=color)
            for dx, dy in layouts[pips]
        ]
    )
    die = VGroup(side, top, front, dots)
    die.shift(-v / 2)  # recenter for the depth
    return die


ARROW_KW = dict(buff=0.06, stroke_width=3, max_tip_length_to_length_ratio=0.15)
# Shared GrowArrow / Arrow kwargs: short tips, tight buff.


def model_glyph(color=BLUE, width=1.7, height=3.0, n_layers=4):
    """Rounded body with horizontal layer lines — the model block."""
    body = RoundedRectangle(
        width=width, height=height, corner_radius=0.14, color=color, stroke_width=3
    )
    body.set_fill(color, opacity=0.12)
    layer_lines = VGroup()
    for i in range(1, n_layers):
        y = -height / 2 + i * height / n_layers
        layer_lines.add(
            Line(
                [-width / 2 + 0.15, y, 0],
                [width / 2 - 0.15, y, 0],
                color=color,
                stroke_width=1.5,
                stroke_opacity=0.6,
            )
        )
    return VGroup(body, layer_lines)


def build_specinfer_tree(center=ORIGIN):
    """The compact SpecInfer draft tree used for the Act 2 → Act 3 handoff."""
    tok_w = 1.0
    pitch = (1.0 + 0.4) * 1.10
    row_gap = 1.0 * 0.96

    def edge_between(a, b):
        start = a[0].get_right()
        end = b[0].get_left()
        mx = 0.5 * (start[0] + end[0])
        edge = VMobject()
        edge.set_stroke(WHITE, 2.5)
        edge.set_fill(opacity=0)
        edge.set_points_as_corners(
            [
                start,
                np.array([mx, start[1], 0.0]),
                np.array([mx, end[1], 0.0]),
                end,
            ]
        )
        return edge

    specs = [
        ("fox", TEAL, np.array([0.0, 0.0, 0.0])),
        ("runs", PURPLE, np.array([pitch, row_gap, 0.0])),
        ("into", PURPLE, np.array([2 * pitch, row_gap, 0.0])),
        ("jumps", PURPLE, np.array([pitch, 0.0, 0.0])),
        ("past", PURPLE, np.array([2 * pitch, 0.0, 0.0])),
        ("over", PURPLE, np.array([2 * pitch, -row_gap, 0.0])),
        ("the", PURPLE, np.array([3 * pitch, -row_gap, 0.0])),
        ("lazy", PURPLE, np.array([4 * pitch, -row_gap, 0.0])),
        ("bear", PURPLE, np.array([5 * pitch, -row_gap, 0.0])),
    ]
    tokens = {}
    ordered_tokens = []
    for word, color, pos in specs:
        tok = token_box(word, color, width=tok_w).move_to(pos)
        tokens[word] = tok
        ordered_tokens.append(tok)

    edge_pairs = [
        ("fox", "runs"),
        ("runs", "into"),
        ("fox", "jumps"),
        ("fox", "jumps"),
        ("jumps", "past"),
        ("jumps", "over"),
        ("over", "the"),
        ("the", "lazy"),
        ("lazy", "bear"),
    ]
    edges = [edge_between(tokens[a], tokens[b]) for a, b in edge_pairs]
    tree = VGroup(*ordered_tokens, *edges)
    tree.move_to(center)
    return tree


SPECINFER_HANDOFF_Y = 2.0


def specinfer_handoff_tree():
    """Act 2's closing tree, parked on the right edge for Act 3 to pick up."""
    tree = build_specinfer_tree(center=np.array([0.0, SPECINFER_HANDOFF_Y, 0.0]))
    tree.to_edge(RIGHT, buff=0.5)
    return tree


def forward_pass_flash(glyph, color=YELLOW, time_width=0.45, stroke_width=6):
    """One bright sweep around the model body = one full forward pass."""
    outline = glyph[0].copy().set_fill(opacity=0).set_stroke(color, width=stroke_width)
    return ShowPassingFlash(outline, time_width=time_width)


def trail_arrow(
    start,
    end,
    angle=PI / 2,
    color=YELLOW,
    stroke_width=6,
    tip_scale=0.13,
    z_index=4,
    travel_portion=0.68,
    head_hide_until=0.06,
    tip_fade_portion=0.08,
):
    """A curved moving trail whose tail collapses only after the head lands."""
    path = ArcBetweenPoints(start, end, angle=angle)
    path.set_stroke(color, width=stroke_width)
    path.set_fill(opacity=0)
    path.set_z_index(z_index)

    trail = path.copy()
    tip_base = Triangle(color=color, stroke_width=0, fill_opacity=1).scale(tip_scale)
    tip = tip_base.copy().set_z_index(z_index + 1)
    tip.set_opacity(0)
    anim_group = VGroup(trail, tip)

    def updater(mob, alpha):
        trail_part, tip_part = mob
        collapse_end = 1.0 - tip_fade_portion
        if alpha <= travel_portion:
            head = alpha / travel_portion
            tail = 0.0
        elif alpha <= collapse_end:
            head = 1.0
            tail = (alpha - travel_portion) / (collapse_end - travel_portion)
        else:
            head = 1.0
            tail = 1.0
        trail_part.pointwise_become_partial(path, tail, head)

        if head < head_hide_until:
            tip_part.set_opacity(0)
            return

        eps = 1e-3
        point = path.point_from_proportion(head)
        prev = path.point_from_proportion(max(0.0, head - eps))
        tip_angle = angle_of_vector(point - prev)
        tip_part.become(
            tip_base.copy()
            .rotate(tip_angle - PI / 2)
            .move_to(point)
            .set_z_index(z_index + 1)
        )
        if alpha > collapse_end:
            tip_part.set_opacity(
                max(0.0, 1.0 - (alpha - collapse_end) / tip_fade_portion)
            )

    return UpdateFromAlphaFunc(anim_group, updater)


def cite(s, font_size=22):
    """Paper/source tag, always parked in the lower-left corner."""
    citation = MathTex(r"\text{" + s + r"}", font_size=font_size, color=GREY_B)
    citation.to_corner(DL, buff=0.25)
    return citation


# ── Act 0's closing distributions: what the target (p) and the draft (q)
#    predict after "... jumps over the ___". Pinned (not random) so the closing
#    frame is reproducible by whatever scene picks it up. ──
TARGET_P = [0.06, 0.05, 0.42, 0.05, 0.32, 0.10]  # target: peaks "lazy"
DRAFT_Q = [0.05, 0.04, 0.20, 0.06, 0.55, 0.10]  # draft: peaks "sleepy"

# Pinned Act 3 bar heights so the Act3→Act4 cut is deterministic.
ACT3_LEFT_PROBS = [
    [0.06, 0.05, 0.42, 0.05, 0.32, 0.10],
    [0.10, 0.18, 0.36, 0.08, 0.20, 0.08],
    [0.05, 0.12, 0.28, 0.14, 0.30, 0.11],
]
ACT3_MTP_PROBS = [
    [0.10, 0.32, 0.72, 0.16, 0.40, 0.12],
    [0.18, 0.55, 0.28, 0.12, 0.42, 0.08],
    [0.12, 0.25, 0.46, 0.18, 0.78, 0.16],
]

PAIR_BUFF = 0.8  # vertical gap between the two probs (pre-scale)
PAIR_SCALE = 3  # how much the stacked pair is blown up

# ── Act 1 works a deliberately tiny example: four candidate words. The draft
#    over-spends on "cat", under-spends on "dog"; the other two are exact. ──
WORDS = ["cat", "dog", "bear", "cow"]
P4 = [0.40, 0.30, 0.20, 0.10]  # what the target wants
Q4 = [0.50, 0.20, 0.10, 0.20]  # what the draft proposes


def target_the_prob():
    """The target's distribution above "the" — as built in Act 0."""
    return prob_bars(raw=TARGET_P).scale(0.75)


def draft_the_prob():
    """The draft's distribution above "the" — as built in Act 0."""
    return prob_bars(tall=0.32, bw=0.08, gap=0.03, color=PURPLE, raw=DRAFT_Q)


def the_prob_pair():
    """Act 0's closing state: target prob above, draft prob below."""
    pair = VGroup(target_the_prob(), draft_the_prob())
    pair.arrange(DOWN, buff=PAIR_BUFF).move_to(ORIGIN)
    pair.scale(PAIR_SCALE)
    return pair


# Act 1 geometry: the two distributions stay two separate upright bar charts,
# one above the other, sharing the same class columns and the same scale so the
# bars can be read against each other. Values sit on top of the bars, class
# names under the lower chart; the equations live in the right half.
CLASS_X = [-2.7, -0.9, 0.9, 2.7]  # centered: the charts stay put
BAR_W = 0.72
BAR_UNIT = 3.0  # screen units per unit of probability (both charts)
TGT_BASE_Y = 1.3  # baseline of the target's chart
DRF_BASE_Y = -2.7  # baseline of the draft's chart


def _slab(cx, base_y, lo, hi, color, opacity):
    """A bar segment from probability `lo` to `hi` above a chart's baseline."""
    if (hi - lo) < 1e-6:
        return None
    r = Rectangle(width=BAR_W, height=(hi - lo) * BAR_UNIT, color=color, stroke_width=0)
    r.set_fill(color, opacity=opacity)
    r.move_to(np.array([cx, base_y + (lo + hi) / 2 * BAR_UNIT, 0.0]))
    return r


def target_bar(p, x):
    """One bar of the target's chart: the probability budget for that class."""
    return _slab(x, TGT_BASE_Y, 0.0, p, ORANGE, 0.7)


def draft_pieces(p, q, x):
    """One bar of the draft's chart, split so each piece can be animated:

    keep — up to min(p, q): the overlap the draft may keep
    over — its excess above p, poured back out by rejections   (or None)
    miss — the shortfall from q up to p, topped up later       (or None)
    """
    keep = _slab(x, DRF_BASE_Y, 0.0, min(p, q), PURPLE, 0.8)
    over = _slab(x, DRF_BASE_Y, p, q, PURPLE, 0.8)
    miss = _slab(x, DRF_BASE_Y, q, p, GREEN, 1.0)
    return keep, over, miss


def chart_axis(base_y):
    """Shared x-axis for an Act 1 probability chart at baseline `base_y`."""
    return Line(
        np.array([CLASS_X[0] - 0.75, base_y, 0.0]),
        np.array([CLASS_X[-1] + 0.75, base_y, 0.0]),
        color=GREY_B,
        stroke_width=2.5,
    )


def level_marker(p, x, base_y, dashed=True):
    """The target's level for one class, drawn across a bar of either chart."""
    y = base_y + p * BAR_UNIT
    a = np.array([x - BAR_W / 2 - 0.1, y, 0.0])
    b = np.array([x + BAR_W / 2 + 0.1, y, 0.0])
    if dashed:
        return DashedLine(a, b, color=ORANGE, stroke_width=2.5, dash_length=0.09)
    return Line(a, b, color=ORANGE, stroke_width=2.5)


def four_bars(probs, color, unit, bw, gap, radius=0.035):
    """The four-class distribution as its own upright chart, in the bar
    proportions Act 0 used — the bridge out of Act 0's six-bar probs."""
    bars = VGroup()
    for pv in probs:
        bar = RoundedRectangle(
            width=bw,
            height=pv * unit,
            corner_radius=radius,
            color=color,
            stroke_width=0,
        )
        bar.set_fill(color, opacity=0.55)
        bars.add(bar)
    bars.arrange(RIGHT, buff=gap, aligned_edge=DOWN)
    baseline = Line(
        bars.get_corner(DL) + 0.06 * LEFT,
        bars.get_corner(DR) + 0.06 * RIGHT,
        stroke_width=2.5,
        color=GREY_B,
    )
    return VGroup(bars, baseline)


# ════════════════════════════════════════════════════════════════════
# ACT 0 — AUTOREGRESSIVE DECODING
# ════════════════════════════════════════════════════════════════════


class Act0Autoregressive(SectionScene):
    """Hook: autoregressive decoding is one expensive target forward pass per token."""

    def construct(self):
        # Phase 1: build the token columns and the shared target-model backbone.
        # ── Column layout: each generated token gets its own column, and
        #    every column's up-arrows run *through* a full-width model. ──
        words = ["The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog"]
        # the draft model guesses "sleepy" where the target says "lazy"
        draft_words = [
            "The",
            "quick",
            "brown",
            "fox",
            "jumps",
            "over",
            "the",
            "sleepy",
            "dog",
        ]
        n_tokens = len(words)
        column_xs = np.linspace(-5.2, 5.2, n_tokens)  # wide horizontal spacing
        # input tokens (TEAL), 0.5 off the bottom edge
        y_token = -3.225

        # ── A stack of very wide rectangles = transformer blocks ─────
        #    Spans the full column span; 4th block is a vdots ("many layers").
        block_w, block_h = 12.0, 0.56
        block_gap = 0.16
        rows = ["block", "block", "vdots", "block"]

        blocks = VGroup()
        transformer_blocks = VGroup()
        for kind in rows:
            if kind == "vdots":
                item = MathTex(r"\vdots", font_size=40, color=BLUE)
                item.set_height(block_h * 0.9)
            else:
                rect = RoundedRectangle(
                    width=block_w,
                    height=block_h,
                    corner_radius=0.08,
                    color=BLUE,
                    stroke_width=2.5,
                )
                rect.set_fill(BLUE, opacity=0.12)
                label = prose("Transformer block", font_size=32, color=WHITE)
                label.move_to(rect)
                item = VGroup(rect, label)
                transformer_blocks.add(item)
            blocks.add(item)
        blocks.arrange(UP, buff=block_gap)
        blocks.move_to(np.array([0, -0.7, 0.0]))

        blocks.set_z_index(1)
        model_top = blocks.get_top()[1]
        model_bot = blocks.get_bottom()[1]

        self.play(
            LaggedStart(*[FadeIn(b, shift=0.2 * UP) for b in blocks], lag_ratio=0.12)
        )
        self.wait(0.5)

        # A probe distribution to fix the vertical placement of every prob.
        prob_ref = prob_bars()
        y_prob = model_top + 0.42 + prob_ref.height / 2
        y_sampled = y_prob + prob_ref.height / 2 + 0.45  # sampled-token row

        def input_arrow(x):
            return Arrow(
                np.array([x, y_token + 0.30, 0.0]),
                np.array([x, model_bot - 0.02, 0.0]),
                color=WHITE,
                **ARROW_KW,
            )

        def output_arrow(x):
            return Arrow(
                np.array([x, model_top + 0.02, 0.0]),
                np.array([x, y_prob - prob_ref.height / 2 - 0.04, 0.0]),
                color=WHITE,
                **ARROW_KW,
            )

        # Seed token: write "The" (TEAL) at the first column.
        seed = token_box(words[0], TEAL, width=1.05)
        seed.move_to([column_xs[0], y_token, 0])
        self.play(Write(seed[1]), FadeIn(seed[0]))
        self.wait(0.5)

        inputs = [seed]
        input_arrows, output_arrows, probs, sampleds = [], [], [], []

        for i in range(n_tokens - 1):
            x = column_xs[i]

            # 1) up-arrow feeding this token into the model
            input_arr = input_arrow(x)
            self.play(GrowArrow(input_arr))
            self.wait(0.5)

            input_arrows.append(input_arr)

            # 2) one forward pass — brighten the stack layer by layer
            self.play(
                LaggedStart(
                    *[
                        Indicate(block[0], color=YELLOW, scale_factor=1.03)
                        for block in transformer_blocks
                    ],
                    lag_ratio=0.2,
                ),
            )
            self.wait(0.5)

            # 3) up-arrow out of the model, then this token's prob (ORANGE)
            output_arr = output_arrow(x)
            self.play(GrowArrow(output_arr))
            self.wait(0.5)

            output_arrows.append(output_arr)
            prob = prob_bars().move_to(np.array([x, y_prob, 0.0]))
            self.play(FadeIn(prob, shift=0.12 * UP))
            self.wait(0.5)

            probs.append(prob)

            # 4) the sampled output token fades in (shifting up), then a copy
            #    becomes the next input in the sentence tape.
            sampled = token_box(words[i + 1], ORANGE, width=1.05)
            sampled.move_to(np.array([x, y_sampled, 0.0]))
            self.play(FadeIn(sampled, shift=0.3 * UP))
            self.wait(0.5)

            sampleds.append(sampled)
            next_input = token_box(words[i + 1], TEAL, width=1.05).move_to(
                [column_xs[i + 1], y_token, 0]
            )
            self.play(TransformFromCopy(sampled, next_input))
            self.wait(0.5)

            inputs.append(next_input)

        # ── Title, then a snail: fade in top-right, crawl right, fade out ──
        title = prose("Autoregressive decoding", font_size=44)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title))
        self.wait(0.5)

        snail = ImageMobject(os.path.join(IMAGES_DIR, "snail.png"))
        snail.height = 1.5
        snail.to_edge(UP, buff=0.5).to_edge(RIGHT, buff=1.0)
        self.play(FadeIn(snail))
        self.wait(0.5)

        self.play(snail.animate.to_corner(UR, buff=0.5))
        self.wait(0.5)

        self.play(FadeOut(snail), FadeOut(title))
        self.wait(0.5)

        # ── Clear the output side; keep the input tape (drop only "dog") ──
        self.play(
            *[FadeOut(m) for m in sampleds],  # all output tokens
            *[FadeOut(m) for m in probs],  # all output prob
            *[FadeOut(m) for m in output_arrows],  # up-arrows to prob
            FadeOut(inputs[-1]),  # only the last ("dog") input
            *[FadeOut(m) for m in input_arrows],  # up-arrows into first block
        )
        self.wait(0.5)

        # ── Parallel pass: every remaining input is processed at once ──
        parallel_in_arrows = [input_arrow(column_xs[i]) for i in range(n_tokens - 1)]
        self.play(*[GrowArrow(a) for a in parallel_in_arrows])
        self.wait(0.5)

        self.play(
            LaggedStart(
                *[
                    Indicate(block[0], color=YELLOW, scale_factor=1.03)
                    for block in transformer_blocks
                ],
                lag_ratio=0.2,
            ),
        )
        self.wait(0.5)

        parallel_out_arrows = [output_arrow(column_xs[i]) for i in range(n_tokens - 1)]
        self.play(*[GrowArrow(a) for a in parallel_out_arrows])
        self.wait(0.5)

        # reuse the exact distributions from the autoregressive pass
        parallel_probs = [probs[i].copy().move_to([column_xs[i], y_prob, 0]) for i in range(n_tokens - 1)]
        self.play(*[FadeIn(p, shift=0.12 * UP) for p in parallel_probs])
        self.wait(0.5)

        # ── Title + a speed icon: the parallel prefill is fast ──
        prefill_title = prose("Parallel prefill", font_size=44)
        prefill_title.to_edge(UP, buff=0.5)
        self.play(Write(prefill_title))
        self.wait(0.5)

        # mirrors the snail beat, but the dash is quick: fade in a bit left of
        # the corner, then zoom right and settle at the edge.
        speed = ImageMobject(os.path.join(IMAGES_DIR, "speed.png"))
        speed.height = 1.5
        speed.to_corner(UR, buff=0.5).shift(2.2 * LEFT)
        self.play(FadeIn(speed))
        self.wait(0.5)

        self.play(speed.animate.to_corner(UR, buff=0.5))
        self.wait(0.5)

        # ── Fade the labels, then collapse the whole diagram upward ──
        self.play(FadeOut(prefill_title), FadeOut(speed))
        self.wait(0.5)

        scene_group = VGroup(
            blocks,  # transformer blocks
            *inputs[:-1],  # input tokens (dog already gone)
            *parallel_in_arrows,  # up-arrows into the first block
            *parallel_out_arrows,  # up-arrows to the probs
            *parallel_probs,  # prob distributions
        )
        self.play(scene_group.animate.scale(0.75).to_edge(UP, buff=0.2))
        self.wait(0.5)

        # ── Fade out the "jumps over the lazy" columns (indices 4–7) ──
        drop = range(4, 8)
        self.play(
            *[FadeOut(inputs[i]) for i in drop],  # input tokens
            *[FadeOut(parallel_probs[i]) for i in drop],  # output probs
            *[FadeOut(parallel_in_arrows[i]) for i in drop],  # up-arrows in
            *[FadeOut(parallel_out_arrows[i]) for i in drop],  # up-arrows to prob
        )
        self.wait(0.5)

        # ── Copy the first four input tokens down to the bottom edge ──
        source_tokens = [inputs[i] for i in range(4)]
        copied_tokens = VGroup(*[t.copy() for t in source_tokens])
        copied_tokens.to_edge(DOWN, buff=0.2)
        self.play(*[TransformFromCopy(s, d) for s, d in zip(source_tokens, copied_tokens)])
        self.wait(0.5)

        # ── A GOLD draft model above the bottom tokens ──
        token_scale = copied_tokens[0].height / 0.55  # match the scaled token size
        x0 = copied_tokens[0].get_center()[0]
        column_pitch = copied_tokens[1].get_center()[0] - copied_tokens[0].get_center()[0]
        y_in = copied_tokens[0].get_center()[1]
        tok_h = copied_tokens[0].height

        def col_x(c):
            return x0 + c * column_pitch

        n_cols = 8
        # draft blocks match the target model's (scaled) block size
        draft_block_h = block_h * 0.75
        draft_block_w = block_w * 0.75
        draft_blocks = VGroup()
        draft_layers = VGroup()
        for kind in ["block", "vdots", "block"]:
            if kind == "vdots":
                item = MathTex(r"\vdots", color=GREEN)
                item.set_height(draft_block_h * 0.9)
            else:
                rect = RoundedRectangle(
                    width=draft_block_w,
                    height=draft_block_h,
                    corner_radius=0.06,
                    color=GREEN,
                    stroke_width=2,
                )
                rect.set_fill(GREEN, opacity=0.12)
                lbl = prose("Transformer block", font_size=24, color=WHITE)
                lbl.move_to(rect)
                item = VGroup(rect, lbl)
                draft_layers.add(item)
            draft_blocks.add(item)
        draft_blocks.arrange(UP, buff=block_gap * 0.75)
        draft_blocks.set_x(0)  # align with the target above
        draft_blocks.shift(UP * (y_in + tok_h / 2 + 0.18 - draft_blocks.get_bottom()[1]))
        draft_model_top = draft_blocks.get_top()[1]
        draft_model_bot = draft_blocks.get_bottom()[1]

        self.play(
            LaggedStart(*[FadeIn(b, shift=0.15 * UP) for b in draft_blocks], lag_ratio=0.2)
        )
        self.wait(0.5)

        # geometry for the draft distributions / arrows
        draft_prob_ref = prob_bars(tall=0.28, bw=0.08, gap=0.03)
        draft_prob_h = draft_prob_ref.height
        y_draft_prob = draft_model_top + 0.2 + draft_prob_h / 2
        y_draft_sampled = y_draft_prob + draft_prob_h / 2 + 0.34

        def draft_input_arrow(x):
            return Arrow(
                np.array([x, y_in + tok_h / 2 + 0.02, 0.0]),
                np.array([x, draft_model_bot - 0.02, 0.0]),
                color=WHITE,
                **ARROW_KW,
            )

        def draft_output_arrow(x):
            return Arrow(
                np.array([x, draft_model_top + 0.02, 0.0]),
                np.array([x, y_draft_prob - draft_prob_h / 2 - 0.04, 0.0]),
                color=WHITE,
                **ARROW_KW,
            )

        # ── Autoregressive drafting: one new token per forward pass ──
        draft_out = []
        # cols 4..8 = "jumps over the sleepy dog"
        for i in range(3, n_cols):
            x = col_x(i)
            word_next = draft_words[i + 1]

            input_arr = draft_input_arrow(x)
            self.play(GrowArrow(input_arr))
            self.wait(0.5)

            self.play(
                LaggedStart(
                    *[
                        Indicate(b[0], color=YELLOW, scale_factor=1.05)
                        for b in draft_layers
                    ],
                    lag_ratio=0.25,
                )
            )
            self.wait(0.5)

            output_arr = draft_output_arrow(x)
            self.play(GrowArrow(output_arr))
            self.wait(0.5)

            if i == 3:  # "jumps" — mirror the target's 4th distribution
                raw = [b.height for b in parallel_probs[3][0]]
                pr = prob_bars(tall=0.32, bw=0.08, gap=0.03, color=PURPLE, raw=raw)
                pr.move_to(np.array([x, y_draft_prob, 0.0]))
            elif i == 6:  # "the" — the pinned q the next scene picks up
                pr = draft_the_prob().move_to(np.array([x, y_draft_prob, 0.0]))
            else:
                pr = prob_bars(tall=0.32, bw=0.08, gap=0.03, color=PURPLE)
                pr.move_to(np.array([x, y_draft_prob, 0.0]))
            self.play(FadeIn(pr, shift=0.1 * UP))
            self.wait(0.5)

            if i == 6:  # draft's output prob above "the"
                q_the_prob = pr

            sm = token_box(word_next, PURPLE, width=1.05).scale(token_scale)
            sm.move_to(np.array([x, y_draft_sampled, 0.0]))
            self.play(FadeIn(sm, shift=0.3 * UP))
            self.wait(0.5)

            draft_out.append(sm)

            # copy down into the draft tape — except the last ("dog")
            if i < n_cols - 1:
                next_draft_input = token_box(word_next, TEAL, width=1.05).scale(token_scale)
                next_draft_input.move_to(np.array([col_x(i + 1), y_in, 0.0]))
                self.play(TransformFromCopy(sm, next_draft_input))
                self.wait(0.5)

        # ── Draft outputs become the TARGET model's input tokens ──
        #    vertically aligned to the target input row, distributed across
        #    the target's columns 4..7.
        tstep = inputs[1].get_center()[0] - inputs[0].get_center()[0]
        tx0 = inputs[0].get_center()[0]
        ty = inputs[0].get_center()[1]
        tgt_cols = [4, 5, 6, 7, 8]  # jumps over the sleepy dog
        tgt_inputs = [
            token_box(draft_words[c], PURPLE, width=1.05)
            .scale(0.75)
            .move_to(np.array([tx0 + c * tstep, ty, 0.0]))
            for c in tgt_cols
        ]
        self.play(*[TransformFromCopy(sm, ni) for sm, ni in zip(draft_out, tgt_inputs)])
        self.wait(0.5)

        # ── Target verifies all drafted tokens in one parallel pass ──
        tgt_in = [parallel_in_arrows[0].copy().set_x(tx0 + c * tstep) for c in tgt_cols]
        self.play(*[GrowArrow(a) for a in tgt_in])
        self.wait(0.5)

        self.play(
            LaggedStart(
                *[
                    Indicate(b[0], color=YELLOW, scale_factor=1.03)
                    for b in transformer_blocks
                ],
                lag_ratio=0.2,
            )
        )
        self.wait(0.5)

        tgt_out = [parallel_out_arrows[0].copy().set_x(tx0 + c * tstep) for c in tgt_cols]
        self.play(*[GrowArrow(a) for a in tgt_out])
        self.wait(0.5)

        tprob_y = parallel_probs[0].get_center()[1]
        tgt_probs = [
            (target_the_prob() if c == 6 else prob_bars().scale(0.75)).move_to(
                np.array([tx0 + c * tstep, tprob_y, 0.0])
            )
            for c in tgt_cols
        ]
        self.play(*[FadeIn(p, shift=0.12 * UP) for p in tgt_probs])
        self.wait(0.5)

        # ── Verdicts: 3 accepts then 2 rejects, on each verify arrow ──
        verdicts = ["accept", "accept", "accept", "reject", "reject"]
        verdict_icons = []
        for arrow, v in zip(tgt_in, verdicts):
            icon = ImageMobject(os.path.join(IMAGES_DIR, f"{v}.png"))
            icon.height = 0.5
            icon.move_to(arrow.get_center()).shift(RIGHT * 0.3)
            self.play(FadeIn(icon, scale=0.6))
            self.wait(0.5)

            verdict_icons.append(icon)

        # ── Discard the rejected columns (sleepy, dog) ──
        rej = [3, 4]
        self.play(
            *[FadeOut(tgt_inputs[k]) for k in rej],  # input tokens
            *[FadeOut(tgt_in[k]) for k in rej],  # up-arrows into model
            *[FadeOut(tgt_out[k]) for k in rej],  # up-arrows to prob
            *[FadeOut(tgt_probs[k]) for k in rej],  # last two probs
            *[FadeOut(verdict_icons[k]) for k in rej],  # reject icons
        )
        self.wait(0.5)

        # ── The prob above "the" gives the corrected token: "lazy" ──
        self.play(Circumscribe(tgt_probs[2], color=YELLOW))
        self.wait(0.5)

        lazy_arrow = parallel_in_arrows[0].copy().set_x(tx0 + 7 * tstep)
        lazy_tok = token_box("lazy", PURPLE, width=1.05).scale(0.75)
        lazy_tok.move_to(np.array([tx0 + 7 * tstep, ty, 0.0]))

        # 1) the die (sampling) appears first
        die = ImageMobject(os.path.join(IMAGES_DIR, "dice.png"))
        die.height = 0.5
        die.move_to(lazy_arrow.get_center()).shift(RIGHT * 0.4)
        self.play(FadeIn(die))
        self.wait(0.5)

        # 2) then the corrected "lazy" token
        self.play(FadeIn(lazy_tok, shift=0.3 * UP))
        self.wait(0.5)

        # 3) then the up-arrow feeding it into the target
        self.play(GrowArrow(lazy_arrow))
        self.wait(0.5)

        # ── generation continues … ──
        cdots = MathTex(r"\cdots", color=WHITE).scale(0.75)
        cdots.next_to(lazy_tok, RIGHT, buff=0.3)
        self.play(Write(cdots))
        self.wait(0.5)

        # ── Name the method, then how many tokens one target pass can buy ──
        sd_title = VGroup(
            prose("Speculative", font_size=48),
            prose("Decoding", font_size=48),
        ).arrange(DOWN, buff=0.08, aligned_edge=RIGHT)
        sd_title.to_corner(UR, buff=0.28)
        self.play(Write(sd_title))
        self.wait(0.5)

        def case_row(head, item, color):
            h = MathTex(r"\textbf{" + head + r"}", font_size=34, color=color)
            it = MathTex(r"\rightarrow\ " + item, font_size=34, color=color)
            g = VGroup(h, it).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
            it.shift(0.24 * RIGHT)
            return g

        best = case_row("Best case:", r"K+1\ \text{tokens}", GREEN)
        worst = case_row("Worst case:", r"1\ \text{token}", MAROON)
        cases = VGroup(best, worst).arrange(DOWN, buff=0.55, aligned_edge=LEFT)
        cases.align_to(sd_title, RIGHT)
        cases.align_to(die, UP)

        self.play(Write(best))
        self.wait(0.5)

        self.play(Write(worst))
        self.wait(0.5)

        self.play(FadeOut(cases))
        self.wait(0.5)

        # ── Abstract each stack into a single labelled box ──
        tgt_box = SurroundingRectangle(
            blocks, corner_radius=0.12, color=BLUE, buff=0.08
        )
        tgt_box.set_fill(BLACK, opacity=0).set_z_index(5)
        self.play(Create(tgt_box))
        self.wait(0.5)

        self.play(tgt_box.animate.set_fill(BLACK, opacity=1.0))
        self.wait(0.5)

        tgt_label = prose("Target model", font_size=52).move_to(tgt_box)
        tgt_label.set_z_index(6)
        self.play(Write(tgt_label))
        self.wait(0.5)

        draft_box = SurroundingRectangle(
            draft_blocks, corner_radius=0.12, color=GREEN, buff=0.08
        )
        draft_box.set_fill(BLACK, opacity=0).set_z_index(5)
        self.play(Create(draft_box))
        self.wait(0.5)

        self.play(draft_box.animate.set_fill(BLACK, opacity=1.0))
        self.wait(0.5)

        draft_label = prose("Draft model", font_size=52).move_to(draft_box)
        draft_label.set_z_index(6)
        self.play(Write(draft_label))
        self.wait(0.5)

        # ── Keep only the two output probs above "the" (target vs draft) ──
        keep = (tgt_probs[2], q_the_prob)
        self.play(*[FadeOut(m) for m in self.mobjects if m not in keep])
        self.wait(0.5)

        # ── Stack them vertically, center on origin, and scale up ──
        two_probs = VGroup(tgt_probs[2], q_the_prob)
        two_probs.generate_target()
        two_probs.target.arrange(DOWN, buff=PAIR_BUFF).move_to(ORIGIN)
        two_probs.target.scale(PAIR_SCALE)
        self.play(MoveToTarget(two_probs))
        self.wait(0.5)

# ════════════════════════════════════════════════════════════════════
# ACT 1 — REJECTION SAMPLING (the draft pre-spends the target's budget)
# ════════════════════════════════════════════════════════════════════


class Act1RejectionSampling(SectionScene):
    """Opens on Act 0's closing frame — the target's prob above the draft's —
    then restates both over four classes and keeps that two-chart form.

    Visual-only; the narration carries the argument. Ends on the setup for the
    accept rule: the target's level carried down onto the draft's bars, so the
    draft's over-spend on "cat" (MAROON) and its shortfall on "dog" (the dashed
    empty box) are both visible. The accept/correct beats continue in the next
    scene.
    """

    def construct(self):
        # Phase 1: establish target and draft probability charts.
        CAT, DOG, BEAR, COW = 0, 1, 2, 3  # the four candidate classes

        # Every number sits right above its own bar, every class name right
        # under the axis — both kept tight, which is also what leaves room for
        # a third chart below.
        VAL_DY, NAME_DY = 0.20, 0.20
        TGT_VAL_Y = [TGT_BASE_Y + p * BAR_UNIT + VAL_DY for p in P4]
        DRF_VAL_Y = [DRF_BASE_Y + q * BAR_UNIT + VAL_DY for q in Q4]

        def val_label(v, color, i, ys):
            """The probability written directly on top of its own bar."""
            lbl = MathTex(f"{v:.2f}", font_size=30, color=color)
            lbl.move_to(np.array([CLASS_X[i], ys[i], 0.0]))
            return lbl

        # ── Act 0's closing frame, rebuilt with add() for a seamless cut ──
        pair = the_prob_pair()
        p_prob, q_prob = pair
        self.add(pair)

        # ── First: the same two probs, now over four classes ────────────
        #    Each keeps Act 0's own bar proportions and position.
        p_four = four_bars(P4, ORANGE, unit=1.53 / max(P4),
                           bw=0.11 * 0.75 * PAIR_SCALE,
                           gap=0.045 * 0.75 * PAIR_SCALE).move_to(p_prob)
        q_four = four_bars(Q4, PURPLE, unit=0.96 / max(Q4),
                           bw=0.08 * PAIR_SCALE,
                           gap=0.03 * PAIR_SCALE).move_to(q_prob)
        self.remove(pair)
        self.add(*p_prob[0], p_prob[1], *q_prob[0], q_prob[1])
        self.play(*[ReplacementTransform(p_prob[0][i], p_four[0][i])
                    for i in range(4)],
                  *[FadeOut(p_prob[0][i]) for i in (4, 5)],
                  ReplacementTransform(p_prob[1], p_four[1]),
                  *[ReplacementTransform(q_prob[0][i], q_four[0][i])
                    for i in range(4)],
                  *[FadeOut(q_prob[0][i]) for i in (4, 5)],
                  ReplacementTransform(q_prob[1], q_four[1]))
        self.wait(0.5)

        # ── Then: spread both charts over the class columns, one above the
        #    other, at a shared scale ─────────────────────────────────────
        t_bars, keeps, overs, misses = {}, {}, {}, {}
        tgt_levels, drf_levels = {}, {}
        for i, (p, q, x) in enumerate(zip(P4, Q4, CLASS_X)):
            t_bars[i] = target_bar(p, x)
            keeps[i], overs[i], misses[i] = draft_pieces(p, q, x)
            tgt_levels[i] = level_marker(p, x, TGT_BASE_Y, dashed=False)
            drf_levels[i] = level_marker(p, x, DRF_BASE_Y)

        t_axis, d_axis = chart_axis(TGT_BASE_Y), chart_axis(DRF_BASE_Y)
        draft_bars = [VGroup(*[m for m in (keeps[i], overs[i])
                               if m is not None]) for i in range(4)]

        # Class names under both charts, grouped per class so a word lands on
        # both charts at once.
        #
        # All four words of a chart are typeset as ONE MathTex row so LaTeX
        # puts them on a common baseline, and only their x is moved afterwards.
        # A \vphantom strut cannot do this job: it draws no glyph, so manim's
        # bounding box never sees it, and centering each word's own box lands
        # "bear" (ascender, no descender) 2px below "dog" (both).
        name_rows = {}
        for base_y in (TGT_BASE_Y, DRF_BASE_Y):
            row = MathTex(*[r"\text{" + w + r"}" for w in WORDS],
                          arg_separator=r"\;", font_size=30, color=WHITE)
            row.set_y(base_y - NAME_DY)
            for i in range(len(WORDS)):
                row[i].set_x(CLASS_X[i])       # x only — the baseline is shared
            name_rows[base_y] = row
        word_pairs = [VGroup(name_rows[TGT_BASE_Y][i], name_rows[DRF_BASE_Y][i])
                      for i in range(len(WORDS))]

        self.play(*[ReplacementTransform(p_four[0][i], t_bars[i])
                    for i in range(4)],
                  ReplacementTransform(p_four[1], t_axis),
                  *[ReplacementTransform(q_four[0][i], draft_bars[i])
                    for i in range(4)],
                  ReplacementTransform(q_four[1], d_axis))
        self.wait(0.5)

        self.play(LaggedStart(*[FadeIn(pair, shift=0.15 * UP)
                                for pair in word_pairs],
                              lag_ratio=0.75))
        self.wait(0.5)

        # ── Name the two distributions. Only the symbol itself is
        #    colored; the argument stays white. ──────────────────────
        def sym(letter, tail, color, font_size=42):
            m = MathTex(letter, tail, font_size=font_size)
            m[0].set_color(color)
            m[1].set_color(WHITE)
            return m

        p_head = VGroup(prose("Target model", font_size=34),
                        sym(r"p", r"(x)", ORANGE))
        p_head.arrange(RIGHT, buff=0.32)
        p_head.next_to(np.array([CLASS_X[0] - 1.05,
                                 TGT_VAL_Y[0] + 0.40, 0.0]), RIGHT, buff=0.0)
        q_head = VGroup(prose("Draft model", font_size=34),
                        sym(r"q", r"(x)", PURPLE))
        q_head.arrange(RIGHT, buff=0.32)
        q_head.next_to(np.array([CLASS_X[0] - 1.05,
                                 DRF_VAL_Y[0] + 0.45, 0.0]), RIGHT, buff=0.0)
        # where a draft value has to step aside for an incoming level marker
        # above it (only where p > q), it rises just clear of that marker
        stepped_aside = {i: np.array([CLASS_X[i],
                                      DRF_BASE_Y + P4[i] * BAR_UNIT + 0.32,
                                      0.0])
                         for i in range(4) if P4[i] > Q4[i]}

        self.play(FadeIn(p_head))
        self.wait(0.5)
        self.play(FadeIn(q_head))
        self.wait(0.5)

        # ── Each class's probability, written on top of its bar ──────
        p_vals = VGroup(*[val_label(P4[i], ORANGE, i, TGT_VAL_Y)
                          for i in range(4)])
        q_vals = VGroup(*[val_label(Q4[i], PURPLE, i, DRF_VAL_Y)
                          for i in range(4)])
        self.play(LaggedStart(*[FadeIn(m, shift=0.15 * UP) for m in p_vals],
                              lag_ratio=0.4))
        self.wait(0.5)
        self.play(LaggedStart(*[FadeIn(m, shift=0.15 * UP) for m in q_vals],
                              lag_ratio=0.4))
        self.wait(0.5)

        # ── Spell the distributions out class by class, to the right of
        #    each name. The skeleton p(x = ...) = ... is written once and
        #    stays put; only the class label and the number swap out, so
        #    nothing else on the line moves. ──────────────────────────
        SEQ_X = 0.5
        SEQ_FS = 44

        def seq_skeleton(letter, color, y):
            # the label slot is sized by the longest word so the closing
            # bracket and the number never shift
            row = MathTex(letter, r"(x =", r"\text{``bear''}", r") =",
                          r"0.0", font_size=SEQ_FS)
            row.set_color(WHITE)
            row[0].set_color(color)
            row.next_to(np.array([SEQ_X, y, 0.0]), RIGHT, buff=0.0)
            return row, VGroup(row[0], row[1], row[3])

        p_row, p_static = seq_skeleton(r"p", ORANGE, p_head.get_y())
        q_row, q_static = seq_skeleton(r"q", PURPLE, q_head.get_y())
        self.play(FadeIn(p_static), FadeIn(q_static))
        self.wait(0.5)

        def in_slot(tex, slot):
            return MathTex(tex, font_size=SEQ_FS).move_to(slot)

        swapped = None
        for i, w in enumerate(WORDS):
            fresh = [in_slot(rf"\text{{``{w}''}}", p_row[2]),
                     in_slot(f"{P4[i]:.1f}", p_row[4]),
                     in_slot(rf"\text{{``{w}''}}", q_row[2]),
                     in_slot(f"{Q4[i]:.1f}", q_row[4])]
            # everything on the line travels upward: the old value rises
            # out of frame as the new one rises into place
            arriving = [FadeIn(m, shift=0.25 * UP) for m in fresh]
            if swapped is None:
                self.play(*arriving)
                self.wait(0.5)
            else:
                self.play(*[FadeOut(m, shift=0.25 * UP) for m in swapped],
                          *arriving)
                self.wait(0.5)
            swapped = fresh

        self.play(FadeOut(p_static), FadeOut(q_static),
                  *[FadeOut(m, shift=0.25 * UP) for m in swapped])
        self.wait(0.5)

        # ── Mark each target level, then carry those levels down onto
        #    the draft's bars ─────────────────────────────────────────
        self.play(LaggedStart(*[Create(tgt_levels[i]) for i in range(4)],
                              lag_ratio=0.15))
        self.wait(0.5)
        self.play(LaggedStart(*[TransformFromCopy(tgt_levels[i],
                                                  drf_levels[i])
                                for i in range(4)],
                              lag_ratio=0.15),
                  *[q_vals[i].animate.move_to(pos)
                    for i, pos in stepped_aside.items()])
        self.wait(0.5)

        # Where the draft misjudged: cat and cow spill over their level, dog
        # and bear leave part of theirs unfilled. Each gets a YELLOW box.
        flagged = [(CAT, overs[CAT], "overestimates"),
                   (DOG, misses[DOG], "underestimates"),
                   (BEAR, misses[BEAR], "underestimates"),
                   (COW, overs[COW], "overestimates")]
        boxes = [SurroundingRectangle(piece, color=YELLOW,
                                      buff=0.04, stroke_width=3.5)
                 for _, piece, _ in flagged]

        def verdict(text, word):
            note = VGroup(prose(text, font_size=32, color=YELLOW),
                          MathTex(r"\text{``" + word + r"''}",
                                  font_size=34, color=WHITE))
            return note.arrange(RIGHT, buff=0.22)

        # The notes stack as a list in the left margin: with four of them the
        # boxes' own heights no longer separate the notes (bear's shortfall and
        # cow's excess sit at exactly the same level), so each note is keyed to
        # its class by the word it quotes.
        NOTE_X = -6.9
        lane = (CLASS_X[0] - BAR_W / 2 - 0.3) - NOTE_X     # room on the left
        notes = VGroup(*[verdict(text, WORDS[k]) for k, _, text in flagged])
        for note in notes:
            if note.width > lane:
                note.scale_to_fit_width(lane)
        notes.arrange(DOWN, buff=0.4, aligned_edge=LEFT)
        notes.next_to(np.array([NOTE_X, -1.7, 0.0]), RIGHT, buff=0.0)

        for note, box in zip(notes, boxes):
            self.play(Create(box), FadeIn(note, shift=0.2 * RIGHT))
            self.wait(0.5)

        # ── Clear the annotations: notes, boxes and every level marker.
        #    With the markers gone, the value that stepped aside drops back
        #    to sitting right above its bar. ──────────────────────────
        self.play(FadeOut(notes), *[FadeOut(b) for b in boxes],
                  *[FadeOut(tgt_levels[i]) for i in range(4)],
                  *[FadeOut(drf_levels[i]) for i in range(4)],
                  *[q_vals[i].animate.move_to(
                      np.array([CLASS_X[i], DRF_VAL_Y[i], 0.0]))
                    for i in stepped_aside])
        self.wait(0.5)

        # ── Make room on the right: the columns pull together and the whole
        #    stage slides to the left edge. Only positions change, so no
        #    glyph or bar gets distorted. ─────────────────────────────
        SQUEEZE = 0.62                       # of the original column pitch
        pivot = CLASS_X[0]
        tight_x = [pivot + (x - pivot) * SQUEEZE for x in CLASS_X]
        DX = -6.9 - p_head.get_left()[0]     # slide to the left margin

        moves = []
        for i in range(4):
            column = [t_bars[i], keeps[i], p_vals[i], q_vals[i],
                      *word_pairs[i]]
            if overs[i] is not None:
                column.append(overs[i])
            step = np.array([tight_x[i] - CLASS_X[i] + DX, 0.0, 0.0])
            moves += [m.animate.shift(step) for m in column]
        moves += [m.animate.shift(np.array([DX, 0.0, 0.0]))
                  for m in (p_head, q_head)]
        for ax, base_y in ((t_axis, TGT_BASE_Y), (d_axis, DRF_BASE_Y)):
            moves.append(ax.animate.put_start_and_end_on(
                np.array([tight_x[0] - 0.6 + DX, base_y, 0.0]),
                np.array([tight_x[-1] + 0.6 + DX, base_y, 0.0])))

        self.play(*moves)
        self.wait(0.5)

        # ── What we are actually after, in the freed right half ─────
        goal = ImageMobject(os.path.join(IMAGES_DIR, "goal.png"))
        # speed.png's art fills only ~73% of its canvas while goal.png fills all
        # of it, so equal heights read as unequal icons. Match what's visible.
        goal.height = 1.0 * 372 / 512
        goal.to_edge(UP, buff=0.2)
        goal.set_x(-1.0)
        self.play(FadeIn(goal, scale=0.8))
        self.wait(0.5)

        draw = MathTex(r"x \sim", r"p", font_size=48)
        draw[0].set_color(WHITE)
        draw[1].set_color(ORANGE)
        aim = VGroup(prose("Sampling token from target model:",
                           font_size=34), draw)
        aim.arrange(RIGHT, buff=0.3)
        aim.next_to(goal, RIGHT, buff=0.4).set_y(goal.get_y())
        self.play(Write(aim))
        self.wait(0.5)

        # ── What we settle for instead: draw from the draft, then judge it
        propose = MathTex(r"x \sim", r"q", font_size=48)
        propose[0].set_color(WHITE)
        propose[1].set_color(PURPLE)
        propose.next_to(aim, DOWN, buff=0.75)
        propose.align_to(aim, LEFT)
        self.play(Write(propose))
        self.wait(0.5)

        speed = ImageMobject(os.path.join(IMAGES_DIR, "speed.png"))
        speed.height = 1.0
        speed.move_to(np.array([goal.get_x(), propose.get_y(), 0.0]))
        self.play(FadeIn(speed, scale=0.8))
        self.wait(0.5)

        judge = prose("Accept/Reject the sample", font_size=34)
        judge.next_to(propose, RIGHT, buff=0.55).set_y(propose.get_y())
        self.play(Write(judge))
        self.wait(0.5)

        think = ImageMobject(os.path.join(IMAGES_DIR, "thinking.png"))
        think.height = 0.9
        think.next_to(judge, RIGHT, buff=0.4).set_y(judge.get_y())
        self.play(GrowFromCenter(think))
        self.wait(0.5)

        self.play(FadeOut(think))
        self.wait(0.5)

        # ── The greedy reading: keep only the target's top class ────
        greedy = MathTex(r"\operatorname*{argmax}_x\;", r"p", r"(x) = ",
                         r"\text{``cat''}", font_size=38)
        greedy.set_color(WHITE)
        greedy[1].set_color(ORANGE)
        greedy.next_to(propose, DOWN, buff=0.32)
        greedy.align_to(aim, LEFT)
        self.play(Write(greedy))
        self.wait(0.5)

        # every class, with the verdict a greedy check would give it
        verdicts = ["accept", "reject", "reject", "reject"]
        CLASS_ROW_Y = greedy.get_bottom()[1] - 0.95
        pitch = 1.75
        row_x = [2.6 + (i - 1.5) * pitch for i in range(4)]

        pics = Group()
        for w, x in zip(WORDS, row_x):
            pic = ImageMobject(os.path.join(IMAGES_DIR, f"{w}.png"))
            pic.height = 1.05
            pic.move_to(np.array([x, CLASS_ROW_Y, 0.0]))
            pics.add(pic)
        for pic in pics:
            self.play(FadeIn(pic, shift=0.15 * UP))
            self.wait(0.5)

        icons = Group()
        for pic, v in zip(pics, verdicts):
            icon = ImageMobject(os.path.join(IMAGES_DIR, f"{v}.png"))
            icon.height = 0.8
            icon.next_to(pic, DOWN, buff=0.32)
            icons.add(icon)
        for icon in icons:
            self.play(FadeIn(icon, scale=0.6))
            self.wait(0.5)

        self.play(*[FadeOut(icon) for icon in icons])
        self.wait(0.5)

        # ── 100 draws from the draft, laid out as a 10 x 10 grid: the class
        #    counts are q x 100, so the grid fills exactly. Every cell is a
        #    copy of its class image above. ───────────────────────────
        GRID_N = 10
        CELL, GAP = 0.45, 0.11
        step = CELL + GAP
        counts = [int(round(q * GRID_N * GRID_N)) for q in Q4]
        # the argmax line makes way for the grid, so the block can start at
        # that line's top and run the full height of the right half
        x0 = 3.1 - (GRID_N - 1) * step / 2
        y0 = greedy.get_top()[1] - CELL / 2

        # each class owns whole columns, so the blocks tile the grid left to
        # right: cats 10x5, dogs 10x2, bears 10x2, cows 10x1
        cells = [Group() for _ in WORDS]
        col_cursor = 0
        for k, n in enumerate(counts):
            n_cols = n // GRID_N
            for c in range(n_cols):
                for row in range(GRID_N):
                    cell = ImageMobject(
                        os.path.join(IMAGES_DIR, f"{WORDS[k]}.png")
                    )
                    cell.height = CELL
                    cell.move_to(np.array([x0 + (col_cursor + c) * step,
                                           y0 - row * step, 0.0]))
                    cells[k].add(cell)
            col_cursor += n_cols

        # All four blocks spawn at once. The label itself becomes the first
        # cell of its own block; every other cell is a transformed copy of
        # it, so nothing merely fades away.
        spawn = []
        for k in range(len(WORDS)):
            block = list(cells[k])
            spawn.append(ReplacementTransform(pics[k], block[0]))
            spawn += [ReplacementTransform(pics[k].copy(), cell)
                      for cell in block[1:]]
        self.play(*spawn, FadeOut(greedy))
        self.wait(0.5)

        # ── Read off the blocks one class at a time ─────────────────
        for k in range(len(WORDS)):
            self.play(Circumscribe(cells[k], color=YELLOW, buff=0.1,
                                   stroke_width=3.5, fade_out=True))
            self.wait(0.5)

        # ── Back to the target: what it actually asks for on "cat" ──
        self.play(Circumscribe(VGroup(t_bars[CAT], p_vals[CAT]),
                               color=YELLOW, buff=0.12, stroke_width=3.5,
                               fade_out=True))
        self.wait(0.5)

        # ── What the draft proposes on "cat" (50) against what the target
        #    actually wants (40): the last 10 are the ones to reject. ──
        cat_cells = list(cells[CAT])
        q_box = SurroundingRectangle(cells[CAT], color=PURPLE, buff=0.13,
                                     stroke_width=4)
        p_box = SurroundingRectangle(Group(*cat_cells[:40]), color=ORANGE,
                                     buff=0.04, stroke_width=4)
        self.play(Create(q_box))
        self.wait(0.5)
        self.play(Create(p_box))
        self.wait(0.5)

        self.play(FadeOut(q_box), FadeOut(p_box))
        self.wait(0.5)

        # ── Collapse the grid back into the row of four labels: every cell
        #    converges onto its own class, and the pile is replaced by the
        #    single label it landed on. ───────────────────────────────
        # the row is spaced a little wider than before so each label has room
        # for its acceptance ratio underneath
        back_x = [2.7 + (i - 1.5) * 2.3 for i in range(len(WORDS))]
        back = Group()
        for w, x in zip(WORDS, back_x):
            pic = ImageMobject(os.path.join(IMAGES_DIR, f"{w}.png"))
            pic.height = 1.05
            pic.move_to(np.array([x, CLASS_ROW_Y, 0.0]))
            back.add(pic)

        collapse, pile = [], []
        for k in range(len(WORDS)):
            for cell in cells[k]:
                clone = back[k].copy()
                pile.append(clone)
                collapse.append(ReplacementTransform(cell, clone))
        self.play(*collapse)
        self.wait(0.5)
        self.remove(*pile)
        self.add(back)

        # ── The ratio each class will be judged by: p over q, built as a
        #    stacked fraction so only the symbols carry colour ────────
        ratios = VGroup()
        for w, pic in zip(WORDS, back):
            num = MathTex(r"p", rf"(x{{=}}\text{{``{w}''}})", font_size=26)
            num[0].set_color(ORANGE)
            num[1].set_color(WHITE)
            den = MathTex(r"q", rf"(x{{=}}\text{{``{w}''}})", font_size=26)
            den[0].set_color(PURPLE)
            den[1].set_color(WHITE)
            bar = Line(LEFT * 0.5, RIGHT * 0.5, stroke_width=2, color=WHITE)
            bar.set_width(max(num.width, den.width) + 0.12)
            frac = VGroup(num, bar, den).arrange(DOWN, buff=0.1)
            frac.next_to(pic, DOWN, buff=0.3)
            ratios.add(frac)
        # "cat" is worked through first: its ratio, then the numbers, then
        # the value they come to.
        self.play(Write(ratios[CAT]))
        self.wait(0.5)

        # A numeric ratio, stacked so each number keeps its model's colour:
        # the target's value orange over the draft's value purple.
        def num_frac(k):
            num = MathTex(f"{P4[k]:.1f}", font_size=30, color=ORANGE)
            den = MathTex(f"{Q4[k]:.1f}", font_size=30, color=PURPLE)
            bar = Line(LEFT * 0.5, RIGHT * 0.5, stroke_width=2, color=WHITE)
            bar.set_width(max(num.width, den.width) + 0.1)
            return VGroup(num, bar, den).arrange(DOWN, buff=0.08)

        # the "=" is written once and stays; only the numbers collapse
        cat_eq = MathTex("=", font_size=30)
        cat_frac = num_frac(CAT)
        cat_line = VGroup(cat_eq, cat_frac).arrange(RIGHT, buff=0.15)
        cat_line.next_to(ratios[CAT], DOWN, buff=0.3)
        cat_line.align_to(ratios[CAT], LEFT)
        self.play(Write(cat_line))
        self.wait(0.5)

        cat_val = MathTex(rf"{P4[CAT] / Q4[CAT]:.1f}", font_size=30)
        cat_val.next_to(cat_eq, RIGHT, buff=0.15).set_y(cat_eq.get_y())
        self.play(ReplacementTransform(cat_frac, cat_val))
        self.wait(0.5)

        rest = [k for k in range(len(WORDS)) if k != CAT]
        for k in rest:
            self.play(Write(ratios[k]))
            self.wait(0.5)

        # every value line: numbers first, then collapsed to the value, with
        # the "=" written once and left-aligned under its own ratio
        def value_line(k):
            eq = MathTex("=", font_size=30)
            frac = num_frac(k)
            line = VGroup(eq, frac).arrange(RIGHT, buff=0.15)
            line.align_to(ratios[k], LEFT)
            line.shift(UP * (cat_eq.get_y() - eq.get_y()))
            return eq, frac, line

        # the classes the draft did not under-spend on come first; every ratio
        # above 1 is held back for the reveal
        over_one = [k for k in rest if P4[k] > Q4[k]]
        safe = [k for k in rest if k not in over_one]
        num_lines = []
        for k in safe:
            eq, frac, line = value_line(k)
            self.play(Write(line))
            self.wait(0.5)

            num_lines.append((eq, frac, k))

        # every "=" and its value are kept: the whole row travels later
        eq_of = {CAT: cat_eq}
        val_of = {CAT: cat_val}

        collapse_vals = []
        for eq, frac, k in num_lines:
            val = MathTex(rf"{P4[k] / Q4[k]:.1f}", font_size=30)
            val.next_to(eq, RIGHT, buff=0.15).set_y(eq.get_y())
            eq_of[k], val_of[k] = eq, val
            collapse_vals.append(ReplacementTransform(frac, val))
        self.play(*collapse_vals)
        self.wait(0.5)

        # ── The awkward ones ("dog" first): their ratios come out above 1 ──
        awkward = [DOG] + [k for k in over_one if k != DOG]
        awk_lines = []
        for k in awkward:
            eq, frac, line = value_line(k)
            self.play(Write(line))
            self.wait(0.5)

            awk_lines.append((eq, frac, k))

        awk_vals = {}
        collapse_awk = []
        for eq, frac, k in awk_lines:
            val = MathTex(rf"{P4[k] / Q4[k]:.1f}", font_size=30)
            val.next_to(eq, RIGHT, buff=0.15).set_y(eq.get_y())
            awk_vals[k] = val
            eq_of[k], val_of[k] = eq, val
            collapse_awk.append(ReplacementTransform(frac, val))
        self.play(*collapse_awk)
        self.wait(0.5)

        self.play(
            *[
                Circumscribe(
                    awk_vals[k],
                    color=YELLOW,
                    buff=0.12,
                    stroke_width=3.5,
                    fade_out=True,
                )
                for k in awkward
            ]
        )
        self.wait(0.5)

        shock = ImageMobject(os.path.join(IMAGES_DIR, "shock.png"))
        shock.height = 1.5
        # hangs under the pair of above-1 ratios, centered between them
        shock.next_to(awk_vals[DOG], DOWN, buff=0.45)
        xs_awk = [awk_vals[k].get_x() for k in awkward]
        shock.set_x((min(xs_awk) + max(xs_awk)) / 2)
        FLOOR = -3.85  # keep it clear of the frame edge
        if shock.get_bottom()[1] < FLOOR:
            shock.shift(UP * (FLOOR - shock.get_bottom()[1]))
        self.play(FadeIn(shock, scale=0.8))
        self.wait(0.5)

        # ── The four ratios are all one rule: they merge into p(x)/q(x).
        #    Both this and the min(...) below are split on the SAME tex parts,
        #    so TransformMatchingTex can carry p/q across untouched instead of
        #    morphing one shape into the other. ──────────────────────────
        FRAC_FS = 38  # sits with the "Accept …" line (36)
        FRAC_PARTS = (r"\frac{", r"p", r"(x)}{", r"q", r"(x)}")

        def tex_frac(head="", tail=""):
            """The fraction, optionally wrapped. The wrapper is split off into
            its own parts so all five fraction parts keep matching keys."""
            m = MathTex(
                *[s for s in (head, *FRAC_PARTS, tail) if s],
                font_size=FRAC_FS,
                color=WHITE,
            )
            m.set_color_by_tex(r"p", ORANGE)
            m.set_color_by_tex(r"q", PURPLE)
            return m

        merged = tex_frac()
        merged.move_to(
            np.array(
                [
                    (ratios[0].get_left()[0] + ratios[-1].get_right()[0]) / 2,
                    ratios[0].get_y(),
                    0.0,
                ]
            )
        )
        self.play(*[ReplacementTransform(r, merged) for r in ratios])
        self.wait(0.5)

        # ── The rule that fixes it: an accept probability can never exceed 1.
        #    Only the min(1, ...) wrapper is new; p, (x)}{ and q match. ──
        rule = tex_frac(r"\min\left(1,\ ", r"\right)")
        rule.move_to(merged)
        self.play(TransformMatchingTex(merged, rule))
        self.wait(0.5)

        # ── Under that rule every ratio above 1 comes back down to 1 ──
        ones = [MathTex("1.0", font_size=30).move_to(awk_vals[k]) for k in awkward]
        self.play(
            *[ReplacementTransform(awk_vals[k], one) for k, one in zip(awkward, ones)],
            FadeOut(shock),
        )
        self.wait(0.5)

        for k, one in zip(awkward, ones):
            val_of[k] = one  # the clamped value travels later

        # both clamped values get the same callout the surprise got
        self.play(
            *[
                Circumscribe(
                    one, color=YELLOW, buff=0.12, stroke_width=3.5, fade_out=True
                )
                for one in ones
            ]
        )
        self.wait(0.5)

        # ── Name what the rule is: the eqn slides right to open the space ──
        accept = MathTex(
            r"\text{Accept token }x\text{ with prob.}", font_size=36, color=WHITE
        )
        accept.set_y(rule.get_y())
        accept.align_to(back[CAT], LEFT)  # starts under the first class
        self.play(
            rule.animate.set_x(accept.get_right()[0] + 0.5 + rule.width / 2),
            FadeIn(accept, shift=0.25 * RIGHT),
        )
        self.wait(0.5)

        # ── The whole judged row rises to sit under "Accept/Reject the
        #    sample": the four classes, the rule, and every value line ──
        judged = Group(
            *back,
            accept,
            rule,
            *[eq_of[k] for k in range(len(WORDS))],
            *[val_of[k] for k in range(len(WORDS))],
        )
        dy = (judge.get_bottom()[1] - 0.5) - judged.get_top()[1]
        self.play(judged.animate.shift(UP * dy))
        self.wait(0.5)

        # ── The ratios the draft can honour outright: both at or below 1 ──
        self.play(
            *[
                Circumscribe(
                    val_of[k], color=YELLOW, buff=0.12, stroke_width=3.5, fade_out=True
                )
                for k in [CAT] + safe
            ]
        )
        self.wait(0.5)

        # ── And what happens the rest of the time ──
        rejected = ImageMobject(
            os.path.join(IMAGES_DIR, "rejected.png")
        )
        rejected.height = 1.3
        rejected.next_to(judged, DOWN, buff=0.5)
        rejected.set_x(judged.get_x())  # centered in the right panel
        self.play(FadeIn(rejected))
        self.wait(0.5)

        self.play(FadeOut(rejected))
        self.wait(0.5)

        # ── What one proposal actually keeps. Written as the product first,
        #    split so q(x) and the min(...) can be braced separately. ──
        LAW_FS = 40
        law = MathTex(
            r"q",
            r"(x)",
            r"\cdot",
            r"\min\left(1,\ ",
            r"\frac{",
            r"p",
            r"(x)}{",
            r"q",
            r"(x)}",
            r"\right)",
            font_size=LAW_FS,
            color=WHITE,
        )
        law.set_color_by_tex(r"p", ORANGE)
        law.set_color_by_tex(r"q", PURPLE)
        law.next_to(judged, DOWN, buff=0.5)
        law.set_x(judged.get_x())  # centered under the right block
        self.play(Write(law))
        self.wait(0.5)

        # ── Name each factor, then drop the braces again ──
        def brace_label(obj, text, font_size=28, buff=0.12):
            """BraceLabel with the text pulled in close to the bracket
            (manim's default leaves a full next_to buffer)."""
            br = BraceLabel(
                obj, text, brace_direction=DOWN, font_size=font_size, buff=buff
            )
            br.label.shift(UP * 0.14)
            return br

        br_propose = brace_label(VGroup(law[0], law[1]), r"\text{prob. of proposing }x")
        br_accept = brace_label(VGroup(*law[3:]), r"\text{prob. of accepting }x")
        # q(x)'s box is far shallower than the min(...) box (tall parentheses),
        # so the two brackets would hang at different depths. Drop both to the
        # deeper one — brace and label together — so brackets AND labels line up.
        deep = min(br_propose.brace.get_y(), br_accept.brace.get_y())
        for br in (br_propose, br_accept):
            br.shift(UP * (deep - br.brace.get_y()))
        # Both labels are far wider than the spans they mark, so they lean
        # outward: the left one ends at its brace's right edge, the right one
        # starts at its brace's left edge.
        br_propose.label.align_to(br_propose.brace, RIGHT)
        br_accept.label.align_to(br_accept.brace, LEFT)
        br_accept.label.set_y(br_propose.label.get_y())
        self.play(FadeIn(br_propose, shift=0.15 * DOWN))
        self.wait(0.5)

        self.play(FadeIn(br_accept, shift=0.15 * DOWN))
        self.wait(0.5)

        self.play(FadeOut(br_propose), FadeOut(br_accept))
        self.wait(0.5)

        # ── The product collapses: p and q carry across by matching tex,
        #    only the wrapper is rewritten ──
        keep_eq = MathTex(
            r"\min\left(",
            r"q",
            r"(x)",
            r",\ ",
            r"p",
            r"(x)",
            r"\right)",
            font_size=LAW_FS,
            color=WHITE,
        )
        keep_eq.set_color_by_tex(r"p", ORANGE)
        keep_eq.set_color_by_tex(r"q", PURPLE)
        keep_eq.set_x(law.get_x()).set_y(law.get_y())
        self.play(TransformMatchingTex(law, keep_eq))
        self.wait(0.5)

        # ── Name what the product came to ──
        br_mass = brace_label(keep_eq, r"\text{accepted mass}")
        self.play(FadeIn(br_mass, shift=0.15 * DOWN))
        self.wait(0.5)

        # ── Pack both charts upward to open the bottom band. They are
        #    TRANSLATED, never scaled — the bars keep their size — which is
        #    also what keeps all three sets of columns aligned. ──
        GAP = 0.12  # all the slack there is: three
        TOP = 3.88  # full-size charts fill the column
        tgt_block = VGroup(
            p_head,
            t_axis,
            *[t_bars[i] for i in range(len(WORDS))],
            *p_vals,
            *[wp[0] for wp in word_pairs],
        )
        drf_block = VGroup(
            q_head,
            d_axis,
            *[keeps[i] for i in range(len(WORDS))],
            *[overs[i] for i in range(len(WORDS)) if overs[i] is not None],
            *q_vals,
            *[wp[1] for wp in word_pairs],
        )
        dy_t = TOP - tgt_block.get_top()[1]
        dy_d = (tgt_block.get_bottom()[1] + dy_t - GAP) - drf_block.get_top()[1]
        self.play(
            tgt_block.animate.shift(UP * dy_t), drf_block.animate.shift(UP * dy_d)
        )
        self.wait(0.5)

        # ── The overlap chart: min(q, p), the mass both models agree on.
        #    Copied from the draft's kept pieces — those already ARE min(p, q)
        #    — so it inherits the charts' scale AND their column positions. ──
        MIN4 = [min(p, q) for p, q in zip(P4, Q4)]

        ov_axis = d_axis.copy()
        ov_bars = VGroup(
            *[keeps[i].copy().set_fill(TEAL, opacity=0.85) for i in range(len(WORDS))]
        )
        ov_names = VGroup(*[word_pairs[i][1].copy() for i in range(len(WORDS))])
        ov_vals = VGroup()
        for i, m in enumerate(MIN4):
            lbl = MathTex(f"{m:.2f}", font_size=30, color=TEAL)
            lbl.next_to(ov_bars[i], UP, buff=VAL_DY - 0.14)
            ov_vals.add(lbl)
        ov_chart = VGroup(ov_axis, ov_bars, ov_names, ov_vals)

        # titled above its own chart, left-aligned with the other two heads
        ov_head = VGroup(
            prose("Overlap", font_size=34),
            MathTex(
                r"\min(", r"q", r"(x),\ ", r"p", r"(x))", font_size=42, color=WHITE
            ),
        )
        ov_head[1].set_color_by_tex(r"p", ORANGE)
        ov_head[1].set_color_by_tex(r"q", PURPLE)
        ov_head.arrange(RIGHT, buff=0.32)
        ov_head.next_to(ov_chart, UP, buff=0.14).align_to(p_head, LEFT)

        # The block travels STRAIGHT DOWN only — never sideways — so every
        # overlap bar stays exactly under its own column in the charts above.
        ov_block = VGroup(ov_head, ov_chart)
        ov_block.shift(
            DOWN * (ov_block.get_top()[1] - (drf_block.get_bottom()[1] - GAP))
        )

        self.play(Write(ov_head))
        self.wait(0.5)

        self.play(FadeIn(ov_axis), *[FadeIn(n) for n in ov_names])
        self.wait(0.5)

        self.play(*[TransformFromCopy(keeps[i], ov_bars[i]) for i in range(len(WORDS))])
        self.wait(0.5)

        self.play(*[FadeIn(v, shift=0.1 * UP) for v in ov_vals])
        self.wait(0.5)

        # ── What the overlap does NOT cover: p(x) - min(q, p). Built up a
        #    piece at a time around the min(q, p) already on screen, which
        #    slides over to make room instead of being redrawn. ──
        corr = MathTex(
            r"p",
            r"(x)",
            r"\ -\ ",
            r"\min\left(",
            r"q",
            r"(x)",
            r",\ ",
            r"p",
            r"(x)",
            r"\right)",
            font_size=LAW_FS,
            color=WHITE,
        )
        corr.set_color_by_tex(r"p", ORANGE)
        corr.set_color_by_tex(r"q", PURPLE)
        corr.set_x(keep_eq.get_x()).set_y(keep_eq.get_y())
        tgt_part = VGroup(corr[0], corr[1])  # p(x)
        minus = corr[2]
        min_part = VGroup(*corr[3:])  # min(q(x), p(x))

        # 1) p(x) is written while min(q, p) — and its brace — shift into place
        dx = min_part.get_center() - keep_eq.get_center()
        self.play(Write(tgt_part), keep_eq.animate.shift(dx), br_mass.animate.shift(dx))
        self.wait(0.5)

        # 2) name the new factor, at the same depth as "accepted mass"
        br_target = brace_label(tgt_part, r"\text{target mass}")
        self.play(FadeIn(br_target, shift=0.15 * DOWN))
        self.wait(0.5)

        # 3) the minus lands in the gap the shift opened
        self.play(Write(minus))
        self.wait(0.5)

        # 4) name the whole thing, and slide the equation clear of the label
        corr_lbl = prose("Correction mass", font_size=36)
        corr_lbl.set_y(keep_eq.get_y()).align_to(back[CAT], LEFT)
        eqn = VGroup(tgt_part, minus, keep_eq, br_target, br_mass)
        self.play(
            FadeIn(corr_lbl, shift=0.25 * RIGHT),
            eqn.animate.shift(
                RIGHT * (corr_lbl.get_right()[0] + 0.2 - eqn.get_left()[0])
            ),
        )
        self.wait(0.5)

        # ── The per-class ratios and their classes have served their purpose:
        #    drop them, and let both rules rise into the space they leave ──
        val_row = VGroup(
            *[eq_of[k] for k in range(len(WORDS))],
            *[val_of[k] for k in range(len(WORDS))],
        )
        accept_row = VGroup(accept, rule)
        corr_row = VGroup(corr_lbl, eqn)
        dy_a = (judge.get_bottom()[1] - 0.5) - accept_row.get_top()[1]
        dy_c = (accept_row.get_bottom()[1] + dy_a - 0.5) - corr_row.get_top()[1]
        self.play(
            FadeOut(val_row),
            FadeOut(back),
            accept_row.animate.shift(UP * dy_a),
            corr_row.animate.shift(UP * dy_c),
        )
        self.wait(0.5)

        # ── The correction, case by case. Split so every p and q is its own
        #    tex part (they all carry their model's colour) and so the two
        #    branches can be dropped on their own later. ──
        PIECE_FS = 32  # the branch form plus max(...) must fit one line
        piece = MathTex(
            r"p",
            r"-\min(",
            r"p",
            r",",
            r"q",
            r")",
            r"\ =\ ",
            r"\begin{cases} 0 & ",
            r"p",
            r"\le",
            r"q",
            r"\\[2pt] ",
            r"p",
            r"-",
            r"q",
            r"\ &\ ",
            r"p",
            r">",
            r"q",
            r"\end{cases}",
            font_size=PIECE_FS,
            color=WHITE,
        )
        piece.set_color_by_tex(r"p", ORANGE)
        piece.set_color_by_tex(r"q", PURPLE)
        piece.next_to(corr_row, DOWN, buff=0.7).align_to(corr_lbl, LEFT)
        self.play(Write(piece))
        self.wait(0.5)

        lhs, eq_sign, cases = VGroup(*piece[:6]), piece[6], VGroup(*piece[7:])

        # ── Both branches in one expression. The "=" is its own mobject and
        #    the body its own MathTex: TransformMatchingTex recurses into a
        #    VGroup down to raw glyph paths, so it can only ever be handed a
        #    whole MathTex — never a slice of one. ──
        max_sign = MathTex(r"=", font_size=PIECE_FS, color=WHITE)
        max_body = MathTex(
            r"\max(", r"p", r"-", r"q", r",\ 0)", font_size=PIECE_FS, color=WHITE
        )
        max_body.set_color_by_tex(r"p", ORANGE)
        max_body.set_color_by_tex(r"q", PURPLE)
        max_sign.next_to(cases, RIGHT, buff=0.35).set_y(eq_sign.get_y())
        max_body.next_to(max_sign, RIGHT, buff=0.2).set_y(eq_sign.get_y())
        self.play(Write(max_sign), Write(max_body))
        self.wait(0.5)

        # ── Drop the branches; the closed form slides into their place ──
        max_row = VGroup(max_sign, max_body)
        self.play(
            FadeOut(cases),
            FadeOut(eq_sign),
            max_row.animate.shift(
                RIGHT * (lhs.get_right()[0] + 0.25 - max_row.get_left()[0])
            ),
        )
        self.wait(0.5)

        # ── ... and shortens to the positive part, p and q carried across ──
        plus_body = MathTex(
            r"(", r"p", r"-", r"q", r")_+", font_size=PIECE_FS, color=WHITE
        )
        plus_body.set_color_by_tex(r"p", ORANGE)
        plus_body.set_color_by_tex(r"q", PURPLE)
        plus_body.align_to(max_body, LEFT).set_y(max_body.get_y())
        self.play(TransformMatchingTex(max_body, plus_body))
        self.wait(0.5)

        # ── The long form has served its purpose ──
        self.play(FadeOut(eqn))
        self.wait(0.5)

        # ── ... and the closed form alone moves up beside its name — the "="
        #    goes with the rest, and the arguments are spelled out again at
        #    that row's size, leaving "Correction mass (p(x) - q(x))_+" ──
        final = MathTex(
            r"(",
            r"p",
            r"(x)",
            r"-",
            r"q",
            r"(x)",
            r")_+",
            font_size=LAW_FS,
            color=WHITE,
        )
        final.set_color_by_tex(r"p", ORANGE)
        final.set_color_by_tex(r"q", PURPLE)
        final.next_to(corr_lbl, RIGHT, buff=0.4).set_y(corr_lbl.get_y())
        self.play(
            FadeOut(lhs), FadeOut(max_sign), TransformMatchingTex(plus_body, final)
        )
        self.wait(0.5)

        # ── The residual chart, beside the overlap chart: what the draft
        #    under-spent, class by class. Same bar geometry, new lane. ──
        RES4 = [max(p - q, 0.0) for p, q in zip(P4, Q4)]
        DX_RES = (ov_chart.get_right()[0] + 0.6) - ov_chart.get_left()[0]
        res_base = ov_axis.get_y()

        res_axis = ov_axis.copy().shift(RIGHT * DX_RES)
        res_names = VGroup(*[n.copy().shift(RIGHT * DX_RES) for n in ov_names])

        def res_column(i, v, unit=BAR_UNIT):
            """One residual bar (empty when the class has no shortfall) and
            its value label, at `unit` screen units per unit of probability."""
            x = ov_bars[i].get_x() + DX_RES
            bar = None
            if v > 1e-6:
                bar = Rectangle(
                    width=BAR_W, height=v * unit, color=MAROON, stroke_width=0
                )
                bar.set_fill(MAROON, opacity=0.85)
                bar.move_to(np.array([x, res_base + v * unit / 2, 0.0]))
            lbl = MathTex(f"{v:.2f}", font_size=30, color=MAROON)
            lbl.move_to(np.array([x, res_base + v * unit + VAL_DY, 0.0]))
            return bar, lbl

        res_bars, res_vals = {}, VGroup()
        for i, v in enumerate(RES4):
            bar, lbl = res_column(i, v)
            if bar is not None:
                res_bars[i] = bar
            res_vals.add(lbl)

        # titled "Correction" to match the row above; the res_* names below
        # stay (residual mass is what (p - q)_+ is), corr_* is already taken
        res_head = VGroup(
            prose("Correction", font_size=34),
            MathTex(
                r"(",
                r"p",
                r"(x)",
                r"-",
                r"q",
                r"(x)",
                r")_+",
                font_size=42,
                color=WHITE,
            ),
        )
        res_head[1].set_color_by_tex(r"p", ORANGE)
        res_head[1].set_color_by_tex(r"q", PURPLE)
        res_head.arrange(RIGHT, buff=0.32)
        res_head.set_y(ov_head.get_y()).align_to(res_axis, LEFT)

        self.play(Write(res_head))
        self.wait(0.5)

        self.play(FadeIn(res_axis), *[FadeIn(n) for n in res_names])
        self.wait(0.5)

        self.play(
            *[GrowFromEdge(b, DOWN) for b in res_bars.values()],
            *[FadeIn(v, shift=0.1 * UP) for v in res_vals],
        )
        self.wait(0.5)

        # ── It is not a distribution yet: renormalize the two nonzero classes ──
        total = sum(RES4)
        RES_N = [v / total for v in RES4]
        # renormalizing doubles the tallest class past what the lane can hold,
        # so this chart gets its own scale — fitted to clear its own title
        unit_n = min(
            BAR_UNIT, (res_head.get_bottom()[1] - 0.55 - res_base) / max(RES_N)
        )
        new_bars, new_vals, grow = {}, VGroup(), []
        for i, v in enumerate(RES_N):
            bar, lbl = res_column(i, v, unit=unit_n)
            new_vals.add(lbl)
            if bar is not None:
                new_bars[i] = bar
                grow.append(
                    ReplacementTransform(res_bars[i], bar)
                    if i in res_bars
                    else GrowFromEdge(bar, DOWN)
                )
        self.play(
            *grow,
            *[
                ReplacementTransform(res_vals[i], new_vals[i])
                for i in range(len(WORDS))
            ],
        )
        self.wait(0.5)

        # ── The whole point, in one line, under the correction mass ──
        ident = MathTex(
            r"p",
            r"(x)",
            r"\ =\ ",
            r"\min(",
            r"p",
            r"(x)",
            r",\ ",
            r"q",
            r"(x)",
            r")",
            r"\ +\ ",
            r"(",
            r"p",
            r"(x)",
            r"-",
            r"q",
            r"(x)",
            r")_+",
            font_size=LAW_FS,
            color=WHITE,
        )
        ident.set_color_by_tex(r"p", ORANGE)
        ident.set_color_by_tex(r"q", PURPLE)
        ident.next_to(corr_lbl, DOWN, buff=0.55).align_to(corr_lbl, LEFT)
        self.play(Write(ident))
        self.wait(0.5)

        # the target's own distribution is what the two pieces add back up to
        self.play(
            Circumscribe(
                VGroup(ident[0], ident[1]),
                color=YELLOW,
                buff=0.12,
                stroke_width=3.5,
                fade_out=True,
            )
        )
        self.wait(0.5)

        loading = ImageMobject(
            os.path.join(IMAGES_DIR, "loading.png")
        )
        loading.height = 1.4
        loading.to_corner(DR, buff=0.4)
        self.play(GrowFromCenter(loading))
        self.wait(0.5)


# ════════════════════════════════════════════════════════════════════
# ACT 2 — DRAFT TREE (one wrong guess costs the whole tail)
# ════════════════════════════════════════════════════════════════════


class Act2DraftTree(SectionScene):
    """One draft is a gamble: a single rejection kills every token behind it,
    and each retry buys only one more token. Three attempts share the same
    prefix, so they collapse into one tree — which is what the draft should
    have proposed in the first place. SpecInfer linearizes that tree, applies
    tree attention, and verifies every branch in one target pass.
    """

    def construct(self):
        # Phase 1: build the shared prefix and the first draft attempt.
        KNOWN = ["The", "quick", "brown", "fox"]
        DRAFTS = [
            ["runs", "into", "the", "angry", "goblin"],
            ["jumps", "past", "the", "sleeping", "beauty"],
            ["jumps", "over", "the", "lazy", "bear"],
        ]
        # first row is drafted at FIRST_Y, then lifted to ROW_Y[0]
        FIRST_Y, ROW_Y, ROW_DY = 0.3, [2.3, 0.3, -1.7], 2.0
        COMPACT_GAP = 1.0  # row spacing after the unused tails drop
        TREE_SPREAD_X = 1.10  # final compact tree: widen slightly
        TREE_SPREAD_Y = (
            0.96  # final compact tree: keep it taller than before, but tighter
        )
        EDGE_BUFF = 0.5  # remaining tree sits this far from the top
        TOK_W, TOK_GAP = 1.0, 0.4
        PITCH = TOK_W + TOK_GAP
        NPRE = len(KNOWN)
        N = NPRE + len(DRAFTS[0])
        X0 = -(N - 1) * PITCH / 2  # the chain, centered
        ICON = IMAGES_DIR + os.sep

        def tok_x(i):
            return X0 + i * PITCH

        def retie(edge, a, b):
            """Pin `edge` to the visible rectangles: out the right of `a`,
            into the left of `b`. An orthogonal elbow so a steep branch
            still leaves and arrives from the sides, not the corners.
            token_box is a VGroup whose invisible strut inflates get_right()."""
            start = a[0].get_right()
            end = b[0].get_left()
            mx = 0.5 * (start[0] + end[0])
            edge.set_points_as_corners(
                [
                    start,
                    np.array([mx, start[1], 0.0]),
                    np.array([mx, end[1], 0.0]),
                    end,
                ]
            )

        def link(a, b):
            edge = VMobject()
            edge.set_stroke(WHITE, 2.5)
            edge.set_fill(opacity=0)
            retie(edge, a, b)
            return edge

        def pin(edge, a, b):
            edge.add_updater(lambda m, a=a, b=b: retie(m, a, b))

        def verdict(box, kind):
            icon = ImageMobject(f"{ICON}{kind}.png")
            icon.height = 0.5
            icon.next_to(box, DOWN, buff=0.22)
            return icon

        def draft_boxes(words, y):
            return [
                token_box(w, PURPLE, width=TOK_W).move_to(
                    np.array([tok_x(NPRE + j), y, 0.0])
                )
                for j, w in enumerate(words)
            ]

        # ── Attempt 1, token by token: the context, then the draft's guesses ──
        pre1 = [
            token_box(w, TEAL, width=TOK_W).move_to(np.array([tok_x(i), FIRST_Y, 0.0]))
            for i, w in enumerate(KNOWN)
        ]
        drf1 = draft_boxes(DRAFTS[0], FIRST_Y)
        chain1 = pre1 + drf1
        links1 = [link(chain1[i - 1], chain1[i]) for i in range(1, N)]
        for i in range(N):
            arriving = [FadeIn(chain1[i], shift=0.18 * UP)]
            if i:
                arriving.insert(0, Create(links1[i - 1]))
            self.play(*arriving)
            self.wait(0.5)

        # ── The first guess is turned down, and the tail dies with it ──
        icons1 = [verdict(drf1[0], "reject")]
        self.play(FadeIn(icons1[0], scale=0.6))
        self.wait(0.5)

        rest1 = [verdict(b, "reject") for b in drf1[1:]]
        self.play(LaggedStart(*[FadeIn(r, scale=0.6) for r in rest1], lag_ratio=0.25))
        self.wait(0.5)

        icons1 += rest1

        # ── Make room: the whole attempt rises ──
        self.play(Group(VGroup(*chain1, *links1), *icons1).animate.shift(UP * ROW_DY))
        self.wait(0.5)

        def copy_prefix(y):
            """The same context again, one row down."""
            dest = [
                pre1[i].copy().move_to(np.array([tok_x(i), y, 0.0]))
                for i in range(NPRE)
            ]
            dlinks = [link(dest[i - 1], dest[i]) for i in range(1, NPRE)]
            self.play(
                *[TransformFromCopy(pre1[i], dest[i]) for i in range(NPRE)],
                *[Create(m) for m in dlinks],
            )
            self.wait(0.5)

            return dest, dlinks

        def show_draft(words, prefix, y):
            """The drafted tail, each token linked to the one before it."""
            boxes = draft_boxes(words, y)
            chain = [prefix[-1]] + boxes
            edges = [link(chain[k], chain[k + 1]) for k in range(len(boxes))]
            self.play(
                LaggedStart(
                    *[
                        AnimationGroup(
                            Create(edges[k]), FadeIn(boxes[k], shift=0.18 * UP)
                        )
                        for k in range(len(boxes))
                    ],
                    lag_ratio=0.5,
                )
            )
            self.wait(0.5)

            return boxes, edges

        def show_verdicts(boxes, kinds):
            icons = [verdict(b, k) for b, k in zip(boxes, kinds)]
            self.play(FadeIn(icons[0], scale=0.6))
            self.wait(0.5)

            if len(icons) > 1:
                self.play(
                    LaggedStart(
                        *[FadeIn(m, scale=0.6) for m in icons[1:]], lag_ratio=0.25
                    )
                )
                self.wait(0.5)

            return icons

        # ── Attempt 2: one token further ──
        pre2, plinks2 = copy_prefix(ROW_Y[1])
        drf2, dlinks2 = show_draft(DRAFTS[1], pre2, ROW_Y[1])
        icons2 = show_verdicts(drf2, ["accept"] + ["reject"] * 4)

        # ── Attempt 3: four of five ──
        pre3, plinks3 = copy_prefix(ROW_Y[2])
        drf3, dlinks3 = show_draft(DRAFTS[2], pre3, ROW_Y[2])
        icons3 = show_verdicts(drf3, ["accept"] * 4 + ["reject"])

        # ── Three whole sequences drafted for three tokens of progress ──
        for row in (chain1, pre2 + drf2, pre3 + drf3):
            self.play(
                LaggedStart(
                    *[Indicate(b, color=YELLOW, scale_factor=1.06) for b in row],
                    lag_ratio=0.15,
                )
            )
            self.wait(0.5)

        self.play(*[FadeOut(m) for m in icons1 + icons2 + icons3])
        self.wait(0.5)

        # ── They all share the same context, so they are one tree. Keep the
        #    middle row as the trunk; row 1 drops into it, row 3 rises into it.
        #    The fox→runs and jumps→over edges stay pinned to those box
        #    sides (right of parent, left of child) as they become branches. ──
        row1_prefix = Group(VGroup(*pre1, *links1[: NPRE - 1]))
        row3_prefix = Group(VGroup(*pre3, *plinks3))
        merge_top = [pre1[i].animate.move_to(pre2[i]) for i in range(NPRE)]
        merge_bottom = [pre3[i].animate.move_to(pre2[i]) for i in range(NPRE)]
        merged_prefix_links = [link(pre2[i - 1], pre2[i]) for i in range(1, NPRE)]
        pin(links1[NPRE - 1], pre1[-1], drf1[0])  # fox → runs
        pin(dlinks3[0], pre3[-1], drf3[0])  # fox → jumps, rides up with row 3
        pin(dlinks3[1], drf3[0], drf3[1])  # jumps → over
        self.play(
            *merge_top,
            *merge_bottom,
            *[Transform(links1[i], merged_prefix_links[i]) for i in range(NPRE - 1)],
            *[Transform(plinks3[i], merged_prefix_links[i]) for i in range(NPRE - 1)],
            drf3[0].animate.move_to(drf2[0]),
        )
        self.wait(0.5)

        links1[NPRE - 1].clear_updaters()
        dlinks3[0].clear_updaters()
        dlinks3[1].clear_updaters()
        retie(links1[NPRE - 1], pre2[-1], drf1[0])
        retie(dlinks3[0], pre2[-1], drf2[0])
        retie(dlinks3[1], drf2[0], drf3[1])

        self.play(FadeOut(row1_prefix), FadeOut(row3_prefix), FadeOut(drf3[0]))
        self.wait(0.5)

        # ── Drop the shared prefix and the unused tails; keep the fork ──
        prefix_drop = [*pre2[:3], *plinks2]  # The, quick, brown + lines
        top_tail = [*drf1[2:], *links1[NPRE + 1 :]]  # the angry goblin + lines
        mid_tail = [*drf2[2:], *dlinks2[2:]]  # the sleeping beauty + lines
        self.play(*[FadeOut(m) for m in prefix_drop + top_tail + mid_tail])
        self.wait(0.5)

        # ── Pull the three remaining rows closer, lift to the top edge,
        #    and center the leftover tree on x. Place by the visible
        #    rectangle so the invisible strut cannot throw a column off. ──
        left_col, right_col = NPRE - 1, N - 1  # fox .. bear
        dx = -0.5 * (tok_x(left_col) + tok_x(right_col))

        def gx(col):
            return (tok_x(col) + dx) * TREE_SPREAD_X

        compact_top_y = ROW_Y[1] + COMPACT_GAP * TREE_SPREAD_Y
        compact_bot_y = ROW_Y[1] - COMPACT_GAP * TREE_SPREAD_Y
        lift = (config.frame_height / 2 - EDGE_BUFF) - (
            compact_top_y + drf1[0][0].height / 2
        )
        top_y = compact_top_y + lift
        mid_y = ROW_Y[1] + lift
        bot_y = compact_bot_y + lift

        def slide(tok, x, y):
            return tok.animate.shift(np.array([x, y, 0.0]) - tok[0].get_center())

        remaining_edges = [
            (links1[NPRE - 1], pre2[-1], drf1[0]),  # fox → runs
            (links1[NPRE], drf1[0], drf1[1]),  # runs → into
            (dlinks2[0], pre2[-1], drf2[0]),  # fox → jumps
            (dlinks3[0], pre2[-1], drf2[0]),
            (dlinks2[1], drf2[0], drf2[1]),  # jumps → past
            (dlinks3[1], drf2[0], drf3[1]),  # jumps → over
            (dlinks3[2], drf3[1], drf3[2]),  # over → the
            (dlinks3[3], drf3[2], drf3[3]),  # the → lazy
            (dlinks3[4], drf3[3], drf3[4]),  # lazy → bear
        ]
        for edge, a, b in remaining_edges:
            pin(edge, a, b)
        self.play(
            slide(pre2[-1], gx(NPRE - 1), mid_y),  # fox
            slide(drf1[0], gx(NPRE), top_y),  # runs
            slide(drf1[1], gx(NPRE + 1), top_y),  # into
            slide(drf2[0], gx(NPRE), mid_y),  # jumps
            slide(drf2[1], gx(NPRE + 1), mid_y),  # past
            slide(drf3[1], gx(NPRE + 1), bot_y),  # over
            slide(drf3[2], gx(NPRE + 2), bot_y),  # the
            slide(drf3[3], gx(NPRE + 3), bot_y),  # lazy
            slide(drf3[4], gx(NPRE + 4), bot_y),  # bear
        )
        self.wait(0.5)

        for edge, a, b in remaining_edges:
            edge.clear_updaters()
            retie(edge, a, b)

        # ── Depth-first order: number every token, then flatten to a line ──
        dfs = [
            pre2[-1],
            drf1[0],
            drf1[1],
            drf2[0],
            drf2[1],
            drf3[1],
            drf3[2],
            drf3[3],
            drf3[4],
        ]
        IDX_FS, IDX_BUFF = 22, 0.08
        idx_labels = []
        for k, tok in enumerate(dfs):
            lab = MathTex(rf"[{k}]", font_size=IDX_FS, color=GOLD)
            lab.next_to(tok[0], UP, buff=IDX_BUFF)
            self.play(Write(lab))
            self.wait(0.5)

            idx_labels.append(lab)

        LINE_Y = bot_y - 2.4
        line_x0 = -(len(dfs) - 1) * PITCH / 2
        lin_title = prose("Linearize the tree", font_size=32)
        lin_title.to_edge(LEFT, buff=0.5)
        lin_title.set_y(LINE_Y + 0.72)
        self.play(Write(lin_title))
        self.wait(0.5)

        dests, line_links = [], []
        for k, src in enumerate(dfs):
            dest = src.copy()
            dest.shift(
                np.array([line_x0 + k * PITCH, LINE_Y, 0.0]) - dest[0].get_center()
            )
            arriving = [TransformFromCopy(src, dest)]
            if k:
                edge = link(dests[-1], dest)
                line_links.append(edge)
                arriving.insert(0, Create(edge))
            self.play(*arriving)
            self.wait(0.5)

            dests.append(dest)

        # ── Attention over the linearized sequence: park the tree and the
        #    chain at the top, then copy-transform into Q, then into K. ──
        n = len(dests)
        ATT_CELL, ATT_GAP, ATT_LAB = 0.42, 0.12, 0.26
        ATT_P = ATT_CELL + ATT_GAP
        ATT_G = n * ATT_P - ATT_GAP
        GRID_CX = 0.50
        GRID_CY = -config.frame_height / 2 + 0.2 + ATT_G / 2
        LAB_BUFF = 0.16

        def cell_c(i, j):
            x = GRID_CX - ATT_G / 2 + j * ATT_P + ATT_CELL / 2
            y = GRID_CY + ATT_G / 2 - i * ATT_P - ATT_CELL / 2
            return np.array([x, y, 0.0])

        def mini_at(src, x, y):
            m = src.copy()
            m.scale(ATT_LAB / src[0].height)
            m.shift(np.array([x, y, 0.0]) - m[0].get_center())
            return m

        def att_arc(src, dst):
            start = src[0].get_top() + 0.03 * UP
            end = dst[0].get_top() + 0.03 * UP
            lift = 0.20 + 0.06 * abs(start[0] - end[0])
            c1 = start + lift * UP
            c2 = end + lift * UP
            arc = CubicBezier(start, c1, c2, end)
            arc.set_stroke(GOLD, width=2.6)
            arc.set_fill(opacity=0)
            return arc

        lab_w = ATT_LAB * TOK_W / 0.55
        row_x = cell_c(0, 0)[0] - ATT_CELL / 2 - LAB_BUFF - lab_w / 2
        col_y = cell_c(0, 0)[1] + ATT_CELL / 2 + LAB_BUFF + ATT_LAB / 2
        row_labs = [mini_at(dests[i], row_x, cell_c(i, 0)[1]) for i in range(n)]
        col_labs = [mini_at(dests[j], cell_c(0, j)[0], col_y) for j in range(n)]

        tree_body = VGroup(*dfs, *[edge for edge, _, _ in remaining_edges])
        tree_idx = VGroup(*idx_labels)
        tree = VGroup(tree_body, tree_idx)
        line = VGroup(*dests, *line_links)
        tree.generate_target()
        tree.target.scale(0.62).to_corner(UL, buff=0.24)
        line.generate_target()
        line.target.scale(0.62).to_corner(UR, buff=0.24)
        line.target.set_y(tree.target.get_y())
        self.play(MoveToTarget(tree), MoveToTarget(line), FadeOut(lin_title))
        self.wait(0.5)

        q_br = Brace(VGroup(*[m[0] for m in row_labs]), LEFT, buff=0.12)
        q_mark = MathTex(r"\text{Queries}", font_size=30, color=WHITE)
        q_mark.next_to(q_br, LEFT, buff=0.08)
        k_br = Brace(VGroup(*[m[0] for m in col_labs]), UP, buff=0.12)
        k_mark = MathTex(r"\text{Keys}", font_size=30, color=WHITE)
        k_mark.next_to(k_br, UP, buff=0.08)
        self.play(
            LaggedStart(
                *[TransformFromCopy(dests[k], row_labs[k]) for k in range(n)],
                lag_ratio=0.10,
            )
        )
        self.wait(0.5)

        self.play(GrowFromCenter(q_br), Write(q_mark))
        self.wait(0.5)

        self.play(
            LaggedStart(
                *[TransformFromCopy(dests[k], col_labs[k]) for k in range(n)],
                lag_ratio=0.10,
            )
        )
        self.wait(0.5)

        self.play(GrowFromCenter(k_br), Write(k_mark))
        self.wait(0.5)

        cells = []
        for i in range(n):
            row = []
            for j in range(n):
                sq = Square(side_length=ATT_CELL, color=WHITE, stroke_width=1.8)
                sq.set_fill(WHITE, opacity=0)
                sq.move_to(cell_c(i, j))
                row.append(sq)
            cells.append(row)
        self.play(
            LaggedStart(*[Create(sq) for row in cells for sq in row], lag_ratio=0.012)
        )
        self.wait(0.5)

        future = [cells[i][j] for i in range(n) for j in range(n) if j > i]
        self.play(*[sq.animate.set_fill(DARK_GRAY, opacity=0.8) for sq in future])
        self.wait(0.5)

        parent = [-1, 0, 1, 0, 3, 3, 5, 6, 7]
        anc = []
        for i in range(n):
            s = {i}
            p = parent[i]
            while p >= 0:
                s.add(p)
                p = parent[p]
            anc.append(s)
        for i in range(n):
            row_off = [cells[i][j] for j in range(i + 1) if j not in anc[i]]
            row_valid = [cells[i][j] for j in range(i + 1) if j in anc[i]]
            self.play(
                *[sq.animate.set_fill(DARK_GRAY, opacity=0.8) for sq in row_off],
                *[sq.animate.set_fill(YELLOW, opacity=0.5) for sq in row_valid],
            )
            self.wait(0.5)

            self.play(
                Circumscribe(dests[i][0], color=YELLOW, buff=0.10, time_width=0.70)
            )
            self.wait(0.5)

            prev_attended = sorted(j for j in anc[i] if j < i)
            if prev_attended:
                arcs = VGroup(*[att_arc(dests[i], dests[j]) for j in prev_attended])
                self.play(LaggedStart(*[Create(arc) for arc in arcs], lag_ratio=0.14))
                self.wait(0.5)

                self.play(FadeOut(arcs))
                self.wait(0.5)

        # ── Name the method with a small bottom-right tag. ──
        specinfer_tag = MathTex(
            r"\text{SpecInfer [Miao et al. 2024]}", font_size=24, color=GREY_B
        )
        specinfer_tag.to_corner(DR, buff=0.25)
        self.play(FadeIn(specinfer_tag))
        self.wait(0.5)

        closing = VGroup(
            line,
            q_br,
            q_mark,
            k_br,
            k_mark,
            specinfer_tag,
            *row_labs,
            *col_labs,
            *[sq for row in cells for sq in row],
        )
        handoff_tree = specinfer_handoff_tree()
        self.play(
            Transform(tree_body, handoff_tree), FadeOut(tree_idx), FadeOut(closing)
        )
        self.wait(0.5)


# ════════════════════════════════════════════════════════════════════
# ACT 3 — MEDUSA (parallel heads from one backbone pass)
# ════════════════════════════════════════════════════════════════════


class Act3Medusa(SectionScene):
    """Medusa: extra decoding heads draft several tokens from one backbone pass."""

    def construct(self):
        # Rebuild the handoff tree, then introduce the parallel prediction heads.
        tree = specinfer_handoff_tree()
        self.add(tree)

        draft_box = RoundedRectangle(
            width=2.45, height=1.10, corner_radius=0.14, color=GREEN, stroke_width=3
        )
        draft_box.set_fill(BLACK, opacity=0)
        draft_lab = prose("Draft model", font_size=34, color=WHITE)
        draft_lab.move_to(draft_box)
        draft = VGroup(draft_box, draft_lab)
        draft.move_to(np.array([-4.35, 2.0, 0.0]))

        target_box = RoundedRectangle(
            width=2.45, height=1.10, corner_radius=0.14, color=BLUE, stroke_width=3
        )
        target_box.set_fill(BLACK, opacity=0)
        target_lab = prose("Target model", font_size=34, color=WHITE)
        target_lab.move_to(target_box)
        target = VGroup(target_box, target_lab)
        target.move_to(np.array([-4.35, -0.55, 0.0]))

        verify_box = RoundedRectangle(
            width=3.95, height=0.92, corner_radius=0.12, color=GOLD, stroke_width=3
        )
        verify_box.set_fill(GOLD, opacity=0.10)
        verify_box.move_to(np.array([tree.get_center()[0], -0.55, 0.0]))
        verify_text = prose("Parallel tree verification", font_size=30, color=WHITE)
        verify_text.move_to(verify_box)
        verify = VGroup(verify_box, verify_text)
        search_img = ImageMobject(
            os.path.join(IMAGES_DIR, "search.png")
        )
        search_img.height = 1.15
        search_img.next_to(verify_box, RIGHT, buff=0.35)

        sync_img = ImageMobject(
            os.path.join(IMAGES_DIR, "synchronization.png")
        )
        sync_img.height = 1.34
        sync_lab = prose("Target/draft synchronization", font_size=30, color=WHITE)

        vocab_img = ImageMobject(
            os.path.join(IMAGES_DIR, "dictionary.png")
        )
        vocab_img.height = 1.34
        vocab_lab = prose("Vocabulary sharing", font_size=30, color=WHITE)

        memory_img = ImageMobject(
            os.path.join(IMAGES_DIR, "ram-memory_noborder.png")
        )
        memory_img.height = 1.34
        memory_lab = prose("Extra memory", font_size=30, color=WHITE)

        icon_row = Group(sync_img, vocab_img, memory_img).arrange(
            RIGHT, buff=2.8, aligned_edge=DOWN
        )
        icon_row.next_to(verify_box, DOWN, buff=0.50)
        icon_row.move_to(np.array([0.0, icon_row.get_center()[1], 0.0]))

        label_y = icon_row.get_bottom()[1] - 0.34
        sync_lab.move_to(np.array([sync_img.get_center()[0], label_y, 0.0]))
        vocab_lab.move_to(np.array([vocab_img.get_center()[0], label_y, 0.0]))
        memory_lab.move_to(np.array([memory_img.get_center()[0], label_y, 0.0]))

        sync_item = Group(sync_img, sync_lab)
        vocab_item = Group(vocab_img, vocab_lab)
        memory_item = Group(memory_img, memory_lab)

        tree_arrow = Arrow(
            tree.get_bottom(),
            verify_box.get_top(),
            buff=0.10,
            stroke_width=4.5,
            color=WHITE,
            max_tip_length_to_length_ratio=0.15,
        )
        target_arrow = Arrow(
            target.get_right(),
            verify_box.get_left(),
            buff=0.10,
            stroke_width=4.5,
            color=WHITE,
            max_tip_length_to_length_ratio=0.15,
        )
        draft_to_target = trail_arrow(
            draft_box.get_left() + 0.04 * DOWN,
            target_box.get_left() + 0.04 * UP,
            angle=PI / 2,
            color=YELLOW,
            stroke_width=6,
            tip_scale=0.13,
        )

        self.play(Write(draft_lab))
        self.wait(0.5)

        self.play(Create(draft_box))
        self.wait(0.5)

        self.play(Write(target_lab))
        self.wait(0.5)

        self.play(Create(target_box))
        self.wait(0.5)

        self.play(GrowArrow(tree_arrow), GrowArrow(target_arrow))
        self.wait(0.5)

        self.play(Write(verify_text))
        self.wait(0.5)

        self.play(FadeIn(verify_box), FadeIn(search_img))
        self.wait(0.5)

        self.play(Indicate(draft, color=GREEN, scale_factor=1.05))
        self.wait(0.5)

        self.play(Write(sync_lab), FadeIn(sync_img, shift=0.12 * UP))
        self.wait(0.5)

        self.play(Write(vocab_lab), FadeIn(vocab_img, shift=0.12 * UP))
        self.wait(0.5)

        self.play(Write(memory_lab), FadeIn(memory_img, shift=0.12 * UP))
        self.wait(0.5)

        self.play(
            forward_pass_flash(draft, color=YELLOW, time_width=0.26, stroke_width=9)
        )
        self.wait(0.5)

        self.play(draft_to_target)
        self.wait(0.5)

        self.play(
            forward_pass_flash(target, color=YELLOW, time_width=0.26, stroke_width=9)
        )
        self.wait(0.5)

        fade_keep = {target_box, target_lab}
        self.play(*[FadeOut(mob) for mob in self.mobjects if mob not in fade_keep])
        self.wait(0.5)

        # Token, embedding, each layer, output vector, head, and sample sit
        # on one even vertical ladder so the gaps stay readable.
        frame_top = 3.10
        frame_bot = -3.50
        n_rungs = 11
        rung_ys = [
            frame_bot + i * (frame_top - frame_bot) / (n_rungs - 1)
            for i in range(n_rungs)
        ]
        token_y, in_vec_y = rung_ys[0], rung_ys[1]
        out_vec_y, lin_y, soft_y, prob_y, sample_y = (
            rung_ys[6],
            rung_ys[7],
            rung_ys[8],
            rung_ys[9],
            rung_ys[10],
        )

        inner_block_w = target_box.width * 4.5 * 0.95
        inner_block_h = 0.48
        block_cx = 0.0
        target_rows = ["block", "block", "vdots", "block"]
        target_blocks = VGroup()
        for kind in target_rows:
            if kind == "vdots":
                item = MathTex(r"\vdots", font_size=40, color=BLUE)
                item.set_height(inner_block_h * 0.9)
            else:
                rect = RoundedRectangle(
                    width=inner_block_w,
                    height=inner_block_h,
                    corner_radius=0.08,
                    color=BLUE,
                    stroke_width=2.5,
                )
                rect.set_fill(BLUE, opacity=0.12)
                label = prose("Transformer block", font_size=28, color=WHITE)
                label.move_to(rect)
                item = VGroup(rect, label)
            target_blocks.add(item)
        block_step = inner_block_h + 0.08
        block_center_y = 0.5 * (rung_ys[2] + rung_ys[5])
        for i, block in enumerate(target_blocks):
            block.move_to(
                np.array(
                    [
                        block_cx,
                        block_center_y + (i - 1.5) * block_step,
                        0.0,
                    ]
                )
            )
        target_blocks.set_z_index(1)

        target_box_goal = target_box.copy()
        target_box_goal.stretch_to_fit_width(inner_block_w / 0.95)
        target_box_goal.stretch_to_fit_height(target_blocks.height + 0.36)
        target_box_goal.move_to(target_blocks.get_center())
        target_lab_goal = target_lab.copy()
        target_lab_goal.to_corner(UL, buff=0.2)
        self.play(
            Transform(target_box, target_box_goal),
            Transform(target_lab, target_lab_goal),
        )
        self.wait(0.5)

        self.play(
            LaggedStart(
                *[FadeIn(block, shift=0.18 * UP) for block in target_blocks],
                lag_ratio=0.12,
            )
        )
        self.wait(0.5)

        self.play(FadeOut(target_box))
        self.wait(0.5)

        target_blocks.set_z_index(1)
        mini_layers = VGroup(*[target_blocks[i][0] for i in (0, 1, 3)])

        # Keep the original three-column visual intact.  Medusa is added only
        # after the third final hidden state, in a new set of columns to its
        # right.
        demo_words = ["The", "quick", "brown", "fox"]
        n_steps = len(demo_words) - 1
        column_gap = 0.65
        column_pad = 0.04
        shared_stage_w = 1.10
        input_token_w = 0.80
        demo_xs = [
            target_blocks.get_left()[0]
            + column_pad
            + shared_stage_w / 2
            + i * (shared_stage_w + column_gap)
            for i in range(n_steps)
        ]
        col_left_x = demo_xs[0] - shared_stage_w / 2
        label_right_x = col_left_x - 0.2

        def left_label(text, y, font_size=26):
            parts = text if isinstance(text, (list, tuple)) else [text]
            rows = [prose(row, font_size=font_size, color=GREY_B) for row in parts]
            lab = (
                rows[0]
                if len(rows) == 1
                else VGroup(*rows).arrange(DOWN, buff=0.12, aligned_edge=RIGHT)
            )
            lab.set_y(y)
            lab.shift(RIGHT * (label_right_x - lab.get_right()[0])+0.1)
            return lab

        token_lab = left_label("Token", token_y)
        embed_lab = left_label("Embedding", in_vec_y)
        hidden_lab = left_label(["Final", "hidden state"], out_vec_y)
        proj_lab = left_label(["Output", "projection layer"], lin_y)
        prob_lab = left_label(["Token", "probability"], prob_y)

        def flat_vec(color=TEAL, width=shared_stage_w, stroke_color=WHITE):
            vec = RoundedRectangle(
                width=width,
                height=0.20,
                corner_radius=0.03,
                color=stroke_color,
                stroke_width=2.0,
            )
            vec.set_fill(color, opacity=0.16)
            return vec

        def stage_box(text, x, y, height=0.42):
            box = RoundedRectangle(
                width=shared_stage_w,
                height=height,
                corner_radius=0.04,
                color=WHITE,
                stroke_width=2.0,
            )
            box.set_fill(BLACK, opacity=0.0)
            label = prose(text, font_size=20, color=WHITE)
            label.move_to(box)
            group = VGroup(box, label)
            group.move_to(np.array([x, y, 0.0]))
            return group

        def place_token(tok, x, y):
            tok.shift(np.array([x, y, 0.0]) - tok[0].get_center())
            return tok

        input_tokens = []
        output_tokens = []
        hidden_states = []
        lin_boxes = []
        soft_boxes = []
        lin_arrows = []
        soft_arrows = []
        prob_charts = []
        column_mobjects = [[] for _ in range(n_steps)]
        pending_input = None
        for i in range(n_steps):
            if pending_input is not None:
                input_tok = pending_input
                pending_input = None
            else:
                input_tok = place_token(
                    token_box(demo_words[i], TEAL, width=input_token_w),
                    demo_xs[i],
                    token_y,
                )
                self.play(FadeIn(input_tok, shift=0.18 * UP))
                self.wait(0.5)

                self.play(FadeIn(token_lab, shift=0.22 * RIGHT))
                self.wait(0.5)

            column_x = input_tok[0].get_center()[0]
            input_tokens.append(input_tok)
            column_mobjects[i].append(input_tok)

            def up_arrow(src, dst):
                return Arrow(
                    np.array([column_x, src.get_top()[1], 0.0]),
                    np.array([column_x, dst.get_bottom()[1], 0.0]),
                    color=WHITE,
                    **ARROW_KW,
                )

            in_vec = flat_vec(TEAL).move_to(np.array([column_x, in_vec_y, 0.0]))
            in_arrow = up_arrow(input_tok[0], in_vec)
            column_mobjects[i].extend([in_arrow, in_vec])
            self.play(GrowArrow(in_arrow))
            self.wait(0.5)

            self.play(FadeIn(in_vec, shift=0.08 * UP))
            self.wait(0.5)

            if i == 0:
                self.play(FadeIn(embed_lab, shift=0.22 * RIGHT))
                self.wait(0.5)

            block_arrow = up_arrow(in_vec, target_blocks[0])
            column_mobjects[i].append(block_arrow)
            self.play(GrowArrow(block_arrow))
            self.wait(0.5)

            self.play(
                LaggedStart(
                    *[
                        Indicate(layer, color=YELLOW, scale_factor=1.04)
                        for layer in mini_layers
                    ],
                    lag_ratio=0.18,
                )
            )
            self.wait(0.5)

            out_vec = flat_vec(TEAL, stroke_color=TEAL).move_to(
                np.array([column_x, out_vec_y, 0.0])
            )
            out_arrow = up_arrow(target_blocks[-1], out_vec)
            column_mobjects[i].extend([out_arrow, out_vec])
            self.play(GrowArrow(out_arrow))
            self.wait(0.5)

            self.play(FadeIn(out_vec, shift=0.08 * UP))
            self.wait(0.5)

            hidden_states.append(out_vec)
            if i == 0:
                self.play(FadeIn(hidden_lab, shift=0.22 * RIGHT))
                self.wait(0.5)

            lin_box = stage_box("Linear", column_x, lin_y)
            lin_arrow = up_arrow(out_vec, lin_box[0])
            column_mobjects[i].extend([lin_arrow, lin_box])
            self.play(GrowArrow(lin_arrow))
            self.wait(0.5)

            self.play(FadeIn(lin_box[0]), Write(lin_box[1]))
            self.wait(0.5)

            if i == 0:
                self.play(FadeIn(proj_lab, shift=0.22 * RIGHT))
                self.wait(0.5)

            soft_box = stage_box("Softmax", column_x, soft_y)
            soft_arrow = up_arrow(lin_box[0], soft_box[0])
            self.play(GrowArrow(soft_arrow))
            self.wait(0.5)

            self.play(FadeIn(soft_box[0]), Write(soft_box[1]))
            self.wait(0.5)

            lin_boxes.append(lin_box)
            soft_boxes.append(soft_box)
            lin_arrows.append(lin_arrow)
            soft_arrows.append(soft_arrow)

            n_bars = len(TARGET_P)
            bar_gap = 0.04
            bar_overhang = 0.12
            bar_w = (shared_stage_w - bar_overhang - (n_bars - 1) * bar_gap) / n_bars
            prob = prob_bars(
                n=n_bars,
                tall=0.50,
                bw=bar_w,
                gap=bar_gap,
                color=ORANGE,
                raw=ACT3_LEFT_PROBS[i],
            )
            prob.move_to(np.array([column_x, prob_y, 0.0]))
            prob_charts.append(prob)
            column_mobjects[i].append(prob)
            self.play(FadeIn(prob, shift=0.12 * UP))
            self.wait(0.5)

            if i == 0:
                self.play(FadeIn(prob_lab, shift=0.22 * RIGHT))
                self.wait(0.5)

            sampled = place_token(
                token_box(demo_words[i + 1], ORANGE, width=shared_stage_w),
                column_x,
                sample_y,
            )
            self.play(FadeIn(sampled, shift=0.18 * UP))
            self.wait(0.5)

            output_tokens.append(sampled)
            column_mobjects[i].append(sampled)

            if i < n_steps - 1:
                nxt = place_token(
                    token_box(demo_words[i + 1], TEAL, width=input_token_w),
                    demo_xs[i + 1],
                    token_y,
                )
                self.play(TransformFromCopy(sampled, nxt))
                self.wait(0.5)

                pending_input = nxt


        merge_anims = []
        extra_heads = []
        for lin_box, soft_box, lin_arrow, soft_arrow in zip(
            lin_boxes, soft_boxes, lin_arrows, soft_arrows
        ):
            head_box = RoundedRectangle(
                width=shared_stage_w,
                height=soft_box[0].height,
                corner_radius=0.06,
                color=RED,
                stroke_width=3.0,
            )
            head_box.set_fill(RED, opacity=0.12)
            head_box.move_to(soft_box[0].get_center())
            head_box.align_to(soft_box[0], UP)
            head_lab = prose("LM head", font_size=20, color=WHITE)
            head_lab.move_to(head_box)
            head = VGroup(head_box, head_lab)
            extra = head.copy()
            extra_heads.append(extra)
            col_x = lin_box.get_center()[0]
            long_arrow = Arrow(
                np.array([col_x, lin_arrow.get_start()[1], 0.0]),
                np.array([col_x, head_box.get_bottom()[1], 0.0]),
                color=WHITE,
                buff=0,
                stroke_width=ARROW_KW["stroke_width"],
                max_tip_length_to_length_ratio=ARROW_KW[
                    "max_tip_length_to_length_ratio"
                ],
            )
            merge_anims.append(Transform(lin_box, head))
            merge_anims.append(Transform(soft_box, extra))
            merge_anims.append(Transform(lin_arrow, long_arrow))
            merge_anims.append(FadeOut(soft_arrow))
        lm_lab = left_label("LM head", soft_y)
        merge_anims.append(Transform(proj_lab, lm_lab))
        self.play(*merge_anims)
        self.wait(0.5)

        self.remove(*extra_heads, *soft_boxes)

        slow_img = ImageMobject(
            os.path.join(IMAGES_DIR, "snail.png")
        )
        slow_img.height = 1.5
        slow_img.next_to(target_blocks, UP, buff=0.2)
        slow_img.to_edge(RIGHT, buff=1.5)
        self.play(FadeIn(slow_img))
        self.wait(0.5)

        self.play(slow_img.animate.to_edge(RIGHT, buff=0.5))
        self.wait(0.5)

        self.play(FadeOut(slow_img))
        self.wait(0.5)

        medusa_cite = MathTex(
            r"\text{Medusa [Cai et al. 2024]}", font_size=22, color=GREY_B
        )
        medusa_cite.to_corner(DR, buff=0.25)
        self.play(Write(medusa_cite))
        self.wait(0.5)

        # ── Add Medusa only after the original third hidden state ──
        column_pitch = shared_stage_w + column_gap
        medusa_xs = [demo_xs[-1] + column_pitch * (i + 1) for i in range(3)]
        head_y = out_vec_y + 0.72
        head_w, head_h = 1.45, 0.62
        medusa_heads = VGroup()
        for i, x in enumerate(medusa_xs):
            box = RoundedRectangle(
                width=head_w,
                height=head_h,
                corner_radius=0.08,
                color=GREEN,
                stroke_width=2.8,
            )
            box.set_fill(GREEN, opacity=0.2)
            box.move_to([x, head_y, 0.0])
            label = prose(f"Medusa \\#{i + 1}", font_size=18, color=WHITE)
            label.move_to(box)
            medusa_heads.add(VGroup(box, label))

        def elbow_arrow(start, end, via_x, color=WHITE):
            # Same construction as the MTP branch elbows: one rounded polyline
            # with a native tip, never a stub Arrow glued onto a body.
            arrow = rounded_elbow(
                [
                    start,
                    np.array([via_x, start[1], 0.0]),
                    end,
                ],
                color=color,
                stroke_width=2.8,
                tip_length=0.15,
                radius=0.28,
            )
            arrow.set_z_index(4)
            return arrow

        medusa_source = hidden_states[-1].get_top() + 0.20 * UP
        elbow_arrows = VGroup(
            *[
                elbow_arrow(
                    medusa_source,
                    medusa_heads[i][0].get_bottom(),
                    medusa_heads[i][0].get_center()[0],
                )
                for i in range(3)
            ]
        )
        medusa_heads.set_z_index(1)
        elbow_arrows.set_z_index(2)
        self.play(*[Create(arrow) for arrow in elbow_arrows])
        self.wait(0.5)

        self.play(
            *[AnimationGroup(FadeIn(head[0]), Write(head[1])) for head in medusa_heads],
        )
        self.wait(0.5)

        lm_y = soft_y
        medusa_prob_y = prob_y
        medusa_lm_heads = VGroup()
        medusa_lm_arrows = VGroup()
        medusa_prob_charts = VGroup()
        prob_patterns = ACT3_MTP_PROBS
        for i, x in enumerate(medusa_xs):
            # Match the original LM-head boxes exactly.
            box = RoundedRectangle(
                width=shared_stage_w,
                height=soft_boxes[0][0].height,
                corner_radius=0.06,
                color=RED,
                stroke_width=3.0,
            )
            box.set_fill(RED, opacity=0.12)
            box.move_to([x, lm_y, 0.0])
            label = prose("LM head", font_size=20, color=WHITE)
            label.move_to(box)
            medusa_lm_heads.add(VGroup(box, label))
            medusa_lm_arrows.add(
                Arrow(medusa_heads[i][0].get_top(), box.get_bottom(), **ARROW_KW)
            )

            chart = prob_bars(
                n=len(TARGET_P),
                bw=0.095,
                gap=0.03,
                tall=0.45,
                color=PURPLE,
                raw=prob_patterns[i],
            )
            chart.move_to([x, medusa_prob_y, 0.0])
            medusa_prob_charts.add(chart)

        self.play(
            *[GrowArrow(arrow) for arrow in medusa_lm_arrows],
            *[FadeIn(head, shift=0.10 * UP) for head in medusa_lm_heads],
        )
        self.wait(0.5)

        self.play(*[FadeIn(chart, shift=0.10 * UP) for chart in medusa_prob_charts])
        self.wait(0.5)

        # Each Medusa head proposes two vertically stacked purple tokens.
        # Their row center aligns with the original output-token row.
        future_words = [
            ["jumps", "runs"],
            ["over", "into"],
            ["the"],
        ]
        purple_token_columns = VGroup()
        sample_token_h = 0.44
        sample_token_gap = 0.24
        for x, words in zip(medusa_xs, future_words):
            stack = VGroup(
                *[
                    token_box(
                        word,
                        PURPLE,
                        width=shared_stage_w,
                        height=sample_token_h,
                        font_size=22,
                    )
                    for word in words
                ]
            )
            token_row_step = sample_token_h + sample_token_gap
            for row, token in enumerate(stack):
                token_center = np.array(
                    [
                        x,
                        sample_y + (0.5 - row) * token_row_step,
                        0.0,
                    ]
                )
                token.shift(token_center - token[0].get_center())
                token[1][0].move_to(token[0].get_center())
            purple_token_columns.add(stack)

        fox_output = output_tokens[-1]
        token_links = VGroup(
            Line(
                fox_output[0].get_right(),
                purple_token_columns[0][0][0].get_left(),
                color=WHITE,
                stroke_width=2.4,
            ),
            Line(
                fox_output[0].get_right(),
                purple_token_columns[0][1][0].get_left(),
                color=WHITE,
                stroke_width=2.4,
            ),
            Line(
                purple_token_columns[0][0][0].get_right(),
                purple_token_columns[1][0][0].get_left(),
                color=WHITE,
                stroke_width=2.4,
            ),
            Line(
                purple_token_columns[0][1][0].get_right(),
                purple_token_columns[1][1][0].get_left(),
                color=WHITE,
                stroke_width=2.4,
            ),
            Line(
                purple_token_columns[1][0][0].get_right(),
                purple_token_columns[2][0][0].get_left(),
                color=WHITE,
                stroke_width=2.4,
            ),
        )
        self.play(
            LaggedStart(
                *[
                    Indicate(head, color=GREEN, scale_factor=1.08)
                    for head in medusa_heads
                ],
                lag_ratio=0.35,
            )
        )
        self.wait(0.5)

        # ── Zoom one new head out to the right: MLP + residual ──
        zoom_anchor = medusa_heads[1].copy()
        zoom_anchor.to_edge(RIGHT, buff=0.2)
        zoom_anchor.shift(0.30 * DOWN)

        # Expand the copied head into its internal residual MLP computation.
        frame = RoundedRectangle(
            width=head_w, height=2.10, corner_radius=0.12, color=GREEN, stroke_width=3.0
        )
        frame.set_fill(GREEN, opacity=0.2)
        frame.move_to(zoom_anchor[0])
        frame.to_edge(RIGHT, buff=0.2)
        frame_label = prose("Medusa head", font_size=20, color=WHITE)
        frame_label.next_to(frame, DOWN, buff=0.50)
        zoom_target = VGroup(frame, frame_label)

        frame_cx = frame.get_center()[0]
        frame_cy = frame.get_center()[1]
        mlp_box = RoundedRectangle(
            width=0.62, height=0.58, corner_radius=0.08, color=TEAL, stroke_width=2.8
        )
        mlp_box.set_fill(TEAL, opacity=0.18)
        mlp_box.move_to([frame_cx, frame_cy - 0.15, 0.0])
        mlp_label = prose("MLP", font_size=24, color=WHITE)
        mlp_label.move_to(mlp_box)
        mlp_fire = ImageMobject(os.path.join(IMAGES_DIR, "fire.png"))
        mlp_fire.height = 0.28
        mlp_fire.move_to(mlp_box.get_right() + 0.16 * RIGHT)
        mlp_fire.set_z_index(2)

        input_point = np.array([frame_cx, frame.get_bottom()[1] - 0.22, 0.0])
        mlp_input = Arrow(input_point, mlp_box.get_bottom(), **{**ARROW_KW, "buff": 0})

        plus = Circle(radius=0.17, color=WHITE, stroke_width=2.5)
        plus.set_fill(BLACK, opacity=0.9)
        plus.move_to([frame_cx, frame_cy + 0.55, 0.0])
        plus_label = MathTex(r"+", font_size=26, color=WHITE)
        plus_label.move_to(plus)

        mlp_to_plus = Arrow(
            mlp_box.get_top(), plus.get_bottom(), color=WHITE, **ARROW_KW
        )
        residual_start = np.array([frame_cx, mlp_box.get_bottom()[1] - 0.5, 0.0])
        residual = rounded_elbow(
            [
                residual_start,
                np.array([frame.get_left()[0] + 0.22, residual_start[1], 0.0]),
                np.array([frame.get_left()[0] + 0.22, plus.get_center()[1], 0.0]),
                plus.get_left(),
            ],
            color=WHITE,
            stroke_width=2.8,
            tip_length=0.10,
        )
        output_arrow = Arrow(
            plus.get_top(),
            np.array([plus.get_center()[0], frame.get_top()[1] + 0.32, 0.0]),
            color=WHITE,
            **ARROW_KW,
        )

        self.play(TransformFromCopy(medusa_heads[1], zoom_target))
        self.wait(0.5)

        self.play(GrowArrow(mlp_input))
        self.wait(0.5)

        self.play(FadeIn(mlp_box), Write(mlp_label), FadeIn(mlp_fire, scale=0.7))
        self.wait(0.5)

        self.play(Create(residual))
        self.wait(0.5)

        self.play(GrowArrow(mlp_to_plus), GrowFromCenter(plus), Write(plus_label))
        self.wait(0.5)

        self.play(GrowArrow(output_arrow))
        self.wait(0.5)

        self.play(
            FadeOut(zoom_target),
            FadeOut(mlp_box),
            FadeOut(mlp_label),
            FadeOut(mlp_fire),
            FadeOut(mlp_input),
            FadeOut(residual),
            FadeOut(mlp_to_plus),
            FadeOut(plus),
            FadeOut(plus_label),
            FadeOut(output_arrow),
        )
        self.wait(0.5)

        # Reveal the sampled tokens only after the zoom-in visual has faded out.
        self.play(FadeIn(purple_token_columns, shift=0.10 * UP))
        self.wait(0.5)

        self.play(LaggedStart(*[Create(link) for link in token_links], lag_ratio=0.5))
        self.wait(0.5)

        draft_visual = VGroup(
            medusa_heads,
            medusa_lm_heads,
            medusa_prob_charts,
            purple_token_columns,
        )
        parallel_label = VGroup(
            prose("Parallel", font_size=24, color=WHITE),
            prose("tree verification", font_size=24, color=WHITE),
        ).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        parallel_label.stretch_to_fit_width(1.70)
        parallel_label.next_to(draft_visual, RIGHT, buff=0.35)
        parallel_label.align_to(draft_visual, UP)
        parallel_label.set_z_index(4)
        parallel_search_img = ImageMobject(
            os.path.join(IMAGES_DIR, "search.png")
        )
        parallel_search_img.height = 0.60
        parallel_search_img.next_to(parallel_label, DOWN, buff=0.10)
        parallel_search_img.align_to(parallel_label, LEFT)
        parallel_search_img.set_z_index(4)
        self.play(Write(parallel_label), FadeIn(parallel_search_img, scale=0.8))
        self.wait(0.5)

        self.play(FadeOut(parallel_label), FadeOut(parallel_search_img))
        self.wait(0.5)

        draft_rect = RoundedRectangle(
            width=draft_visual.width + 0.45,
            height=draft_visual.height + 0.75,
            corner_radius=0.12,
            color=WHITE,
            stroke_width=2.2,
        )
        draft_rect.move_to(draft_visual)
        draft_rect.shift(0.20 * DOWN)
        draft_frame = DashedVMobject(draft_rect, num_dashes=80)
        draft_frame.set_z_index(-1)
        draft_fill = draft_rect.copy()
        draft_fill.set_stroke(opacity=0)
        draft_fill.set_fill(GREEN, opacity=0.2)
        draft_fill.set_z_index(-2)
        draft_label = prose("Draft model", font_size=24, color=WHITE)
        draft_label.move_to(
            draft_rect.get_corner(DR)
            + 0.5 * draft_label.width * LEFT
            + (0.5 * draft_label.height + 0.10) * DOWN
        )
        draft_label.set_z_index(4)
        self.play(Create(draft_frame))
        self.wait(0.5)

        self.play(FadeIn(draft_fill))
        self.wait(0.5)

        self.play(Write(draft_label))
        self.wait(0.5)

        self.play(FadeOut(draft_frame), FadeOut(draft_fill), FadeOut(draft_label))
        self.wait(0.5)

        self.play(FadeOut(token_links))
        self.wait(0.5)

        mtp_labels = VGroup(
            *[
                prose(f"MTP \\#{i + 1}", font_size=18, color=WHITE).move_to(
                    medusa_heads[i][0]
                )
                for i in range(3)
            ]
        )
        self.play(
            FadeOut(purple_token_columns[0][1]),
            FadeOut(purple_token_columns[1][1]),
            *[Transform(medusa_heads[i][1], mtp_labels[i]) for i in range(3)],
            FadeOut(medusa_cite),
        )
        self.wait(0.5)

        top_tokens = [purple_token_columns[i][0] for i in range(len(medusa_xs))]
        top_token_row = VGroup(*top_tokens)
        self.play(top_token_row.animate.to_edge(UP, buff=0.2))
        self.wait(0.5)

        chart_top_y = max(chart.get_top()[1] for chart in medusa_prob_charts)
        token_bottom_y = min(token.get_bottom()[1] for token in top_tokens)
        loss_y = 0.5 * (chart_top_y + token_bottom_y)
        loss_boxes = VGroup()
        loss_labels = VGroup()
        for x in medusa_xs:
            box = Rectangle(
                width=shared_stage_w,
                height=0.36,
                color=YELLOW,
                stroke_width=2.8,
            )
            box.move_to([x, loss_y, 0.0])
            label = prose("Loss", font_size=22, color=WHITE)
            label.move_to(box)
            loss_boxes.add(box)
            loss_labels.add(label)
        loss_up_arrows = VGroup(
            *[
                Arrow(
                    np.array([medusa_xs[i], medusa_prob_charts[i].get_top()[1], 0.0]),
                    np.array([medusa_xs[i], loss_boxes[i].get_bottom()[1], 0.0]),
                    color=WHITE,
                    **{
                        **ARROW_KW,
                        "buff": 0.02,
                        "max_tip_length_to_length_ratio": 0.15,
                    },
                )
                for i in range(len(medusa_xs))
            ]
        )
        loss_down_arrows = VGroup(
            *[
                Arrow(
                    np.array([medusa_xs[i], top_tokens[i].get_bottom()[1], 0.0]),
                    np.array([medusa_xs[i], loss_boxes[i].get_top()[1], 0.0]),
                    color=WHITE,
                    **{
                        **ARROW_KW,
                        "buff": 0.02,
                        "max_tip_length_to_length_ratio": 0.15,
                    },
                )
                for i in range(len(medusa_xs))
            ]
        )
        self.play(
            *[FadeIn(box, shift=0.08 * UP) for box in loss_boxes],
            *[Write(label) for label in loss_labels],
        )
        self.wait(0.5)

        self.play(
            *[GrowArrow(arrow) for arrow in loss_up_arrows],
            *[GrowArrow(arrow) for arrow in loss_down_arrows],
        )
        self.wait(0.5)

        mtp_full_name = MathTex(
            r"\text{M}",
            r"\text{ulti-}",
            r"\text{t}",
            r"\text{oken}",
            "~",
            r"\text{P}",
            r"\text{rediction}",
            font_size=28,
            color=WHITE,
        )
        for part in mtp_full_name.submobjects[1:]:
            if part.has_points():
                part.set_y(mtp_full_name[0].get_center()[1])
        mtp_full_name.next_to(medusa_heads, DOWN, buff=0.42)
        mtp_full_name.align_to(medusa_heads[0][0], LEFT)
        lowest_transformer = target_blocks[0]
        definition_y = (
            lowest_transformer.get_bottom()[1] - 0.30 - 0.5 * mtp_full_name.height
        )
        mtp_full_name.set_y(definition_y)
        mtp_ref = MathTex(r"\text{[Gloeckle et al. 2024]}", font_size=20, color=GREY_B)
        mtp_ref.to_corner(DR, buff=0.25)
        self.play(Write(mtp_full_name), Write(mtp_ref))
        self.wait(0.5)

        mtp_acronym = prose("MTP", font_size=28, color=WHITE)
        mtp_left_paren = prose("(", font_size=28, color=WHITE)
        mtp_right_paren = prose(")", font_size=28, color=WHITE)
        mtp_left_paren.next_to(mtp_full_name, RIGHT, buff=0.20)
        mtp_left_paren.set_y(mtp_full_name.get_center()[1])
        mtp_acronym.next_to(mtp_left_paren, RIGHT, buff=0.03)
        mtp_acronym.set_y(mtp_full_name.get_center()[1])
        mtp_right_paren.next_to(mtp_acronym, RIGHT, buff=0.03)
        mtp_right_paren.set_y(mtp_full_name.get_center()[1])
        mtp_initials = VGroup(mtp_full_name[0], mtp_full_name[2], mtp_full_name[5])
        mtp_initials_source = mtp_initials.copy()
        self.play(TransformFromCopy(mtp_initials_source, mtp_acronym, path_arc=-PI / 5))
        self.wait(0.5)

        self.play(FadeIn(mtp_left_paren), FadeIn(mtp_right_paren))
        self.wait(0.5)

        mtp_full_name.set_opacity(1)
        mtp_initials.set_opacity(1)

        self.play(FadeOut(elbow_arrows[1]), FadeOut(elbow_arrows[2]))
        self.wait(0.5)

        def mtp_index_sequence(labels, side_length=0.32, font_size=18, gap=0.07):
            sequence = VGroup()
            for label_text in labels:
                square = Square(side_length=side_length, color=TEAL, stroke_width=2.0)
                square.set_fill(TEAL, opacity=0.2)
                label = MathTex(label_text, font_size=font_size, color=WHITE)
                label.move_to(square)
                sequence.add(VGroup(square, label))
            sequence.arrange(RIGHT, buff=gap)
            return sequence

        def mtp_sequence(head, labels):
            sequence = mtp_index_sequence(labels)
            sequence.next_to(head[0], DOWN, buff=0.44)
            sequence.set_x(head[0].get_x())
            return sequence

        def mtp_word_labels(words, digit_row, buff=0.1):
            """One word under each index square, centered on that square.

            An invisible strut (same trick as ``token_box``) gives every word
            the same vertical extent, then the row shares one baseline so
            "over" (no descender) sits as far under its square as "jumps".
            """
            labels = VGroup()
            glyphs = []
            for word, digit in zip(words, digit_row):
                run = MathTex(
                    r"\text{" + word + r"}", r"\text{bAgy}", font_size=22, color=TEAL
                )
                glyph, strut = run[0], run[1]
                strut.set_opacity(0)
                box = digit[0]
                run.next_to(box, DOWN, buff=buff)
                run.shift(RIGHT * (box.get_center()[0] - glyph.get_center()[0]))
                labels.add(run)
                glyphs.append(glyph)
            baseline = min(g.get_center()[1] for g in glyphs)
            for run, glyph in zip(labels, glyphs):
                run.shift(DOWN * (glyph.get_center()[1] - baseline))
            return labels

        def mtp_branch_arrow(source_head, target_head, route_y, color=WHITE):
            # Anchor each branch just above its source MTP box so resizing or
            # moving the boxes never leaves an arrow starting inside one.
            start = source_head[0].get_top() + 0.10 * UP
            end = target_head[0].get_bottom()
            # Place the vertical elbow in the center of the gap between the
            # two modules; `route_y` is shared by both branch arrows.
            turn_x = 0.5 * (
                source_head[0].get_right()[0] + target_head[0].get_left()[0]
            )
            arrow = rounded_elbow(
                [
                    start,
                    np.array([turn_x, start[1], 0.0]),
                    np.array([turn_x, route_y, 0.0]),
                    np.array([end[0], route_y, 0.0]),
                    end,
                ],
                color=color,
                stroke_width=2.8,
                tip_length=0.15,
                radius=0.28,
            )
            arrow.set_z_index(4)
            return arrow

        mtp_seq_1 = mtp_sequence(medusa_heads[0], ["2", "3", "4"])
        self.play(
            LaggedStart(
                *[
                    AnimationGroup(FadeIn(item[0]), Write(item[1]))
                    for item in mtp_seq_1
                ],
                lag_ratio=0.18,
            )
        )
        self.wait(0.5)


        # Align the branch arrows' bottom turn to the left→MTP#1 elbow's
        # horizontal run so all the downward→rightward corners share one line.
        mtp_branch_route_y = medusa_source[1]
        mtp_branch_12 = mtp_branch_arrow(
            medusa_heads[0], medusa_heads[1], mtp_branch_route_y
        )
        self.play(Create(mtp_branch_12))
        self.wait(0.5)


        mtp_seq_2 = mtp_sequence(medusa_heads[1], ["3", "4", "5"])
        self.play(
            LaggedStart(
                *[
                    AnimationGroup(FadeIn(item[0]), Write(item[1]))
                    for item in mtp_seq_2
                ],
                lag_ratio=0.18,
            )
        )
        self.wait(0.5)


        mtp_branch_23 = mtp_branch_arrow(
            medusa_heads[1], medusa_heads[2], mtp_branch_route_y
        )
        self.play(Create(mtp_branch_23))
        self.wait(0.5)


        mtp_seq_3 = mtp_sequence(medusa_heads[2], ["4", "5", "6"])
        self.play(
            LaggedStart(
                *[
                    AnimationGroup(FadeIn(item[0]), Write(item[1]))
                    for item in mtp_seq_3
                ],
                lag_ratio=0.18,
            )
        )
        self.wait(0.5)

        sequential_label = prose("Sequential MTP modules", font_size=24, color=WHITE)
        sequential_label.next_to(mtp_full_name, DOWN, buff=0.18)
        sequential_label.align_to(mtp_full_name, LEFT)

        deepseek_full_name = MathTex(
            r"\text{D}",
            r"\text{eepSeek}",
            "~",
            r"\text{M}",
            r"\text{ulti-}",
            r"\text{t}",
            r"\text{oken}",
            "~",
            r"\text{P}",
            r"\text{rediction}",
            font_size=28,
            color=WHITE,
        )
        deepseek_full_name.align_to(mtp_full_name, LEFT)
        deepseek_full_name.align_to(mtp_full_name, UP)

        deepseek_left_paren = mtp_left_paren.copy()
        deepseek_left_paren.next_to(deepseek_full_name, RIGHT, buff=0.20)
        deepseek_left_paren.set_y(deepseek_full_name.get_center()[1])
        deepseek_acronym = mtp_acronym.copy()
        deepseek_acronym.next_to(deepseek_left_paren, RIGHT, buff=0.03)
        deepseek_acronym.set_y(deepseek_full_name.get_center()[1])
        deepseek_right_paren = mtp_right_paren.copy()
        deepseek_right_paren.next_to(deepseek_acronym, RIGHT, buff=0.03)
        deepseek_right_paren.set_y(deepseek_full_name.get_center()[1])

        deepseek_ref = MathTex(
            r"\text{[DeepSeek-V3, 2024]}", font_size=20, color=GREY_B
        )
        deepseek_ref.to_corner(DR, buff=0.25)
        self.play(Write(sequential_label))
        self.wait(0.5)

        deepseek_full_name[0].set_opacity(0)
        deepseek_full_name[1].set_opacity(0)
        self.play(
            TransformMatchingTex(mtp_full_name, deepseek_full_name),
            mtp_left_paren.animate.move_to(deepseek_left_paren),
            mtp_acronym.animate.move_to(deepseek_acronym),
            mtp_right_paren.animate.move_to(deepseek_right_paren),
            FadeOut(mtp_ref),
            Write(deepseek_ref),
        )
        self.wait(0.5)

        self.play(
            deepseek_full_name[0].animate.set_opacity(1),
            deepseek_full_name[1].animate.set_opacity(1),
        )
        self.wait(0.5)

        # Drop only the side labels and the sequential caption.  Keep the MTP
        # blocks, remaining elbow, numbered tokens, and branch arrows.
        left_side_labels = VGroup(
            token_lab,
            embed_lab,
            hidden_lab,
            proj_lab,
            prob_lab,
            target_lab,
        )
        self.play(FadeOut(left_side_labels), FadeOut(sequential_label))
        self.wait(0.5)


        deepseek_title = VGroup(
            deepseek_full_name,
            mtp_left_paren,
            mtp_acronym,
            mtp_right_paren,
        )
        deepseek_title.generate_target()
        deepseek_title.target.scale(20 / 28)
        deepseek_title.target.next_to(deepseek_ref, LEFT, buff=0.16)
        deepseek_title.target.set_y(deepseek_ref.get_y())
        self.play(MoveToTarget(deepseek_title))
        self.wait(0.5)

        target_pad = 0.08
        target_model_frame = RoundedRectangle(
            width=target_blocks.width + 2 * target_pad,
            height=target_blocks.height + 2 * target_pad,
            corner_radius=0.08,
            color=BLUE,
            stroke_width=3.0,
        )
        target_model_frame.set_fill(BLACK, opacity=0.0)
        target_model_frame.move_to(target_blocks)
        target_model_frame.set_z_index(2)
        target_model_label = prose("Target model", font_size=36, color=WHITE)
        target_model_label.move_to(target_model_frame)
        target_model_label.set_z_index(3)
        self.play(Create(target_model_frame))
        self.wait(0.5)

        self.play(target_model_frame.animate.set_fill(BLACK, opacity=0.9))
        self.wait(0.5)

        self.play(Write(target_model_label))
        self.wait(0.5)

        # ── Reflow: collapse the target stack and clear the top-right ──
        # Phase A: shrink the box tight to its label, compress the three demo
        # columns and slide them to the left edge, drop the target box + final
        # hidden states down next to the embeddings, and lower the MTP block.
        new_gap = 0.12
        new_pitch = shared_stage_w + new_gap
        new_left_edge = -config.frame_width / 2 + 0.2
        new_demo_xs = [
            new_left_edge + shared_stage_w / 2 + i * new_pitch for i in range(n_steps)
        ]
        box_center_y = in_vec_y + 0.62
        hidden_new_y = box_center_y + 0.70
        delta_up = hidden_new_y - out_vec_y

        # Wide box aligned with the outer embedding columns; upright arrows.
        box_left = new_demo_xs[0] - shared_stage_w / 2
        box_right = new_demo_xs[-1] + shared_stage_w / 2
        tb_w = box_right - box_left
        box_center_x = 0.5 * (box_left + box_right)
        label_scale = 0.62
        tb_h = target_model_label.height * label_scale + 0.30
        tight_box = RoundedRectangle(
            width=tb_w, height=tb_h, corner_radius=0.08, color=BLUE, stroke_width=3.0
        )
        tight_box.set_fill(BLACK, opacity=0.9)
        tight_box.move_to(np.array([box_center_x, box_center_y, 0.0]))
        tight_box.set_z_index(2)

        reflow_anims = [
            Transform(target_model_frame, tight_box),
            target_model_label.animate.scale(label_scale).move_to(
                np.array([box_center_x, box_center_y, 0.0])
            ),
            FadeOut(target_blocks),
        ]
        box_bottom_y = box_center_y - tb_h / 2
        box_top_y = box_center_y + tb_h / 2
        for i in range(n_steps):
            (
                token,
                in_arrow,
                in_vec_m,
                block_arrow,
                out_arrow,
                hidden,
                long_arrow,
                lm_head,
                prob,
                sampled,
            ) = column_mobjects[i]
            dx = new_demo_xs[i] - demo_xs[i]
            col_x = new_demo_xs[i]
            # LM head, probability and output token keep their y; only the
            # hidden state drops down next to the target-model box.
            lower = VGroup(token, in_arrow, in_vec_m)
            top_group = VGroup(lm_head, prob, sampled)
            reflow_anims.append(lower.animate.shift(dx * RIGHT))
            reflow_anims.append(top_group.animate.shift(dx * RIGHT))
            reflow_anims.append(hidden.animate.shift(dx * RIGHT + delta_up * UP))
            new_block = Arrow(
                np.array([col_x, in_vec_m.get_top()[1], 0.0]),
                np.array([col_x, box_bottom_y, 0.0]),
                color=WHITE,
                **ARROW_KW,
            )
            new_out = Arrow(
                np.array([col_x, box_top_y, 0.0]),
                np.array([col_x, hidden.get_bottom()[1] + delta_up, 0.0]),
                color=WHITE,
                **ARROW_KW,
            )
            new_long = Arrow(
                np.array([col_x, hidden.get_top()[1] + delta_up, 0.0]),
                np.array([col_x, lm_head.get_bottom()[1], 0.0]),
                color=WHITE,
                **ARROW_KW,
            )
            reflow_anims.append(Transform(block_arrow, new_block))
            reflow_anims.append(Transform(out_arrow, new_out))
            reflow_anims.append(Transform(long_arrow, new_long))

        mtp_all = VGroup(
            medusa_heads,
            medusa_lm_arrows,
            medusa_lm_heads,
            medusa_prob_charts,
            loss_up_arrows,
            loss_boxes,
            loss_labels,
            loss_down_arrows,
            top_token_row,
            mtp_seq_1,
            mtp_seq_2,
            mtp_seq_3,
            mtp_branch_12,
            mtp_branch_23,
        )
        reflow_anims.append(mtp_all.animate.shift(delta_up * UP))

        last_dx = new_demo_xs[-1] - demo_xs[-1]
        new_elbow_src = (
            hidden_states[-1].get_top() + last_dx * RIGHT + delta_up * UP + 0.20 * UP
        )
        new_elbow_end = medusa_heads[0][0].get_bottom() + delta_up * UP
        new_elbow = elbow_arrow(
            new_elbow_src, new_elbow_end, medusa_heads[0][0].get_center()[0]
        )
        reflow_anims.append(Transform(elbow_arrows[0], new_elbow))

        self.play(*reflow_anims)
        self.wait(0.5)

        # Phase B: place the expanded MTP group immediately beside the
        # compressed target tableau, with a clear gap between its columns.
        # Anchor the full visible group—not just the MTP#1 head—0.2 units
        # from the tableau's right edge.
        mtp_seqs = [mtp_seq_1, mtp_seq_2, mtp_seq_3]
        mtp_seq_numbers = [["2", "3", "4"], ["3", "4", "5"], ["4", "5", "6"]]
        mtp_seq_words = [
            ["quick", "brown", "fox"],
            ["brown", "fox", "jumps"],
            ["fox", "jumps", "over"],
        ]
        digit_side = 0.42
        digit_gap = 0.32
        sample_digits = mtp_index_sequence(
            ["2", "3", "4"], side_length=digit_side, font_size=22, gap=digit_gap
        )
        # Divide the remaining width into four equal spaces: before MTP#1,
        # between MTP#1–#2, between MTP#2–#3, and after MTP#3.
        final_head_w = 2.40
        mtp_column_widths = [max(final_head_w, sample_digits.width) for _ in range(3)]
        right_edge = config.frame_width / 2 - 0.20
        mtp_gap = (right_edge - box_right - sum(mtp_column_widths)) / 4
        mtp_new_xs = []
        cursor_x = box_right + mtp_gap
        for column_width in mtp_column_widths:
            mtp_new_xs.append(cursor_x + column_width / 2)
            cursor_x += column_width + mtp_gap
        token_top_y = config.frame_height / 2 - 0.20
        upper_raises = [
            token_top_y - top_tokens[i].height / 2 - top_tokens[i].get_center()[1]
            for i in range(3)
        ]
        final_mtp_bottom_y = hidden_states[-1].get_top()[1] + 0.45
        final_mtp_heads = []
        for i, x in enumerate(mtp_new_xs):
            final_mtp_top_y = (
                medusa_lm_heads[i][0].get_bottom()[1] + upper_raises[i] - 0.20
            )
            final_mtp_h = final_mtp_top_y - final_mtp_bottom_y
            box = RoundedRectangle(
                width=final_head_w,
                height=final_mtp_h,
                corner_radius=0.08,
                color=GREEN,
                stroke_width=2.8,
            )
            box.set_fill(GREEN, opacity=0.2)
            box.move_to(
                [
                    x,
                    0.5 * (final_mtp_top_y + final_mtp_bottom_y),
                    0.0,
                ]
            )
            label = prose(f"MTP \\#{i + 1}", font_size=18, color=WHITE)
            label.move_to(box)
            final_mtp_heads.append(VGroup(box, label))

        spread_anims = []
        for i in range(3):
            mdx = mtp_new_xs[i] - medusa_heads[i][0].get_center()[0]
            upper_raise = upper_raises[i]
            upper_mtp = VGroup(
                medusa_lm_heads[i],
                medusa_prob_charts[i],
                loss_up_arrows[i],
                loss_boxes[i],
                loss_labels[i],
                loss_down_arrows[i],
                top_tokens[i],
            )
            spread_anims.append(Transform(medusa_heads[i], final_mtp_heads[i]))
            expanded_digits = mtp_index_sequence(
                mtp_seq_numbers[i], side_length=digit_side, font_size=22, gap=digit_gap
            )
            # Park the 2/3/4/5 index row on the visible target model's top edge.
            expanded_digits.move_to(
                [
                    mtp_new_xs[i],
                    target_model_frame.get_top()[1] - expanded_digits.height / 2,
                    0.0,
                ]
            )
            spread_anims.append(Transform(mtp_seqs[i], expanded_digits))
            spread_anims.append(upper_mtp.animate.shift(mdx * RIGHT + upper_raise * UP))
            new_lm_arrow = Arrow(
                final_mtp_heads[i][0].get_top(),
                medusa_lm_heads[i][0].get_bottom() + mdx * RIGHT + upper_raise * UP,
                color=WHITE,
                **{**ARROW_KW, "buff": 0.02, "max_tip_length_to_length_ratio": 0.15},
            )
            spread_anims.append(Transform(medusa_lm_arrows[i], new_lm_arrow))

        heads_moved = [head.copy() for head in final_mtp_heads]
        # Both branch elbows descend to the incoming left elbow's horizontal
        # run before turning right, so all three routes share one baseline.
        branch_route_y = new_elbow_src[1]
        new_branch_12 = mtp_branch_arrow(heads_moved[0], heads_moved[1], branch_route_y)
        new_branch_23 = mtp_branch_arrow(heads_moved[1], heads_moved[2], branch_route_y)
        spread_anims.append(Transform(mtp_branch_12, new_branch_12))
        spread_anims.append(Transform(mtp_branch_23, new_branch_23))

        incoming_end = heads_moved[0][0].get_bottom() - 0.03 * UP
        new_elbow_2 = elbow_arrow(new_elbow_src, incoming_end, mtp_new_xs[0])
        new_elbow_2.set_z_index(4)
        spread_anims.append(Transform(elbow_arrows[0], new_elbow_2))

        self.play(*spread_anims)
        self.wait(0.5)

        self.bring_to_front(elbow_arrows[0], mtp_branch_12, mtp_branch_23)

        word_label_groups = VGroup(
            *[mtp_word_labels(mtp_seq_words[i], mtp_seqs[i]) for i in range(3)]
        )
        self.play(Write(word_label_groups))
        self.wait(0.5)


# ════════════════════════════════════════════════════════════════════
# Act 3 → Act 4 handoff: the reflowed MTP diagram
# ════════════════════════════════════════════════════════════════════


def make_act3_mtp_frame():
    """Rebuild Act3Medusa's closing frame from pinned geometry.

    Index order is the contract Act4MTP unpacks:
      [0] left_columns  [1] target_model  [2] mtp_modules
      [3] mtp_upper     [4] index_rows    [5] word_labels
      [6] elbows        [7] citation
    """
    shared_stage_w = 1.10
    input_token_w = 0.80
    n_steps = 3
    demo_in = ["The", "quick", "brown"]
    demo_out = ["quick", "brown", "fox"]
    mtp_out = ["jumps", "over", "the"]
    mtp_seq_numbers = [["2", "3", "4"], ["3", "4", "5"], ["4", "5", "6"]]
    mtp_seq_words = [
        ["quick", "brown", "fox"],
        ["brown", "fox", "jumps"],
        ["fox", "jumps", "over"],
    ]

    frame_top, frame_bot = 3.10, -3.50
    n_rungs = 11
    rung_ys = [
        frame_bot + i * (frame_top - frame_bot) / (n_rungs - 1) for i in range(n_rungs)
    ]
    token_y, in_vec_y = rung_ys[0], rung_ys[1]
    soft_y, prob_y, sample_y = rung_ys[8], rung_ys[9], rung_ys[10]

    new_gap = 0.12
    new_pitch = shared_stage_w + new_gap
    new_left_edge = -config.frame_width / 2 + 0.2
    new_demo_xs = [
        new_left_edge + shared_stage_w / 2 + i * new_pitch for i in range(n_steps)
    ]
    box_center_y = in_vec_y + 0.62
    hidden_new_y = box_center_y + 0.70
    box_left = new_demo_xs[0] - shared_stage_w / 2
    box_right = new_demo_xs[-1] + shared_stage_w / 2
    tb_w = box_right - box_left
    box_center_x = 0.5 * (box_left + box_right)

    def flat_vec(color=TEAL, width=shared_stage_w, stroke_color=WHITE):
        vec = RoundedRectangle(
            width=width,
            height=0.20,
            corner_radius=0.03,
            color=stroke_color,
            stroke_width=2.0,
        )
        vec.set_fill(color, opacity=0.16)
        return vec

    def place_token(tok, x, y):
        tok.shift(np.array([x, y, 0.0]) - tok[0].get_center())
        return tok

    def lm_head(x, y):
        box = RoundedRectangle(
            width=shared_stage_w,
            height=0.42,
            corner_radius=0.06,
            color=RED,
            stroke_width=3.0,
        )
        box.set_fill(RED, opacity=0.12)
        box.move_to([x, y, 0.0])
        lab = prose("LM head", font_size=20, color=WHITE)
        lab.move_to(box)
        return VGroup(box, lab)

    def up_arrow(x, src_top, dst_bot, **extra):
        kw = {**ARROW_KW, **extra}
        return Arrow(
            np.array([x, src_top, 0.0]), np.array([x, dst_bot, 0.0]), color=WHITE, **kw
        )

    def elbow_arrow(start, end, via_x):
        arrow = rounded_elbow(
            [
                start,
                np.array([via_x, start[1], 0.0]),
                end,
            ],
            color=WHITE,
            stroke_width=2.8,
            tip_length=0.15,
            radius=0.28,
        )
        arrow.set_z_index(4)
        return arrow

    def mtp_branch_arrow(source_box, target_box, route_y):
        start = source_box.get_top() + 0.10 * UP
        end = target_box.get_bottom()
        turn_x = 0.5 * (source_box.get_right()[0] + target_box.get_left()[0])
        arrow = rounded_elbow(
            [
                start,
                np.array([turn_x, start[1], 0.0]),
                np.array([turn_x, route_y, 0.0]),
                np.array([end[0], route_y, 0.0]),
                end,
            ],
            color=WHITE,
            stroke_width=2.8,
            tip_length=0.15,
            radius=0.28,
        )
        arrow.set_z_index(4)
        return arrow

    def mtp_index_sequence(labels, side_length=0.42, font_size=22, gap=0.32):
        sequence = VGroup()
        for label_text in labels:
            square = Square(side_length=side_length, color=TEAL, stroke_width=2.0)
            square.set_fill(TEAL, opacity=0.2)
            label = MathTex(label_text, font_size=font_size, color=WHITE)
            label.move_to(square)
            sequence.add(VGroup(square, label))
        sequence.arrange(RIGHT, buff=gap)
        return sequence

    def mtp_word_labels(words, digit_row, buff=0.1):
        labels = VGroup()
        glyphs = []
        for word, digit in zip(words, digit_row):
            run = MathTex(
                r"\text{" + word + r"}", r"\text{bAgy}", font_size=22, color=TEAL
            )
            glyph, strut = run[0], run[1]
            strut.set_opacity(0)
            box = digit[0]
            run.next_to(box, DOWN, buff=buff)
            run.shift(RIGHT * (box.get_center()[0] - glyph.get_center()[0]))
            labels.add(run)
            glyphs.append(glyph)
        baseline = min(g.get_center()[1] for g in glyphs)
        for run, glyph in zip(labels, glyphs):
            run.shift(DOWN * (glyph.get_center()[1] - baseline))
        return labels

    # ── Target model box ──
    target_lab = prose("Target model", font_size=36, color=WHITE)
    tb_h = target_lab.height * 0.62 + 0.30
    target_lab.scale(0.62)
    target_box = RoundedRectangle(
        width=tb_w, height=tb_h, corner_radius=0.08, color=BLUE, stroke_width=3.0
    )
    target_box.set_fill(BLACK, opacity=0.9)
    target_box.move_to(np.array([box_center_x, box_center_y, 0.0]))
    target_box.set_z_index(2)
    target_lab.move_to(target_box)
    target_lab.set_z_index(3)
    target_model = VGroup(target_box, target_lab)
    box_bottom_y = target_box.get_bottom()[1]
    box_top_y = target_box.get_top()[1]

    n_bars = len(TARGET_P)
    bar_gap = 0.04
    bar_overhang = 0.12
    bar_w = (shared_stage_w - bar_overhang - (n_bars - 1) * bar_gap) / n_bars

    left_columns = VGroup()
    hidden_states = []
    for i, x in enumerate(new_demo_xs):
        tok_in = place_token(
            token_box(demo_in[i], TEAL, width=input_token_w), x, token_y
        )
        embed = flat_vec(TEAL).move_to(np.array([x, in_vec_y, 0.0]))
        hidden = flat_vec(TEAL, stroke_color=TEAL).move_to(
            np.array([x, hidden_new_y, 0.0])
        )
        hidden_states.append(hidden)
        head = lm_head(x, soft_y)
        n_bars_i = len(ACT3_LEFT_PROBS[i])
        chart = prob_bars(
            n=n_bars_i,
            tall=0.50,
            bw=bar_w,
            gap=bar_gap,
            color=ORANGE,
            raw=ACT3_LEFT_PROBS[i],
        )
        chart.move_to(np.array([x, prob_y, 0.0]))
        tok_out = place_token(
            token_box(demo_out[i], ORANGE, width=shared_stage_w), x, sample_y
        )
        a_in = up_arrow(x, tok_in[0].get_top()[1], embed.get_bottom()[1])
        a_block = up_arrow(x, embed.get_top()[1], box_bottom_y)
        a_out = up_arrow(x, box_top_y, hidden.get_bottom()[1])
        a_long = up_arrow(x, hidden.get_top()[1], head[0].get_bottom()[1])
        left_columns.add(
            VGroup(
                tok_in,
                a_in,
                embed,
                a_block,
                a_out,
                hidden,
                a_long,
                head,
                chart,
                tok_out,
            )
        )

    # ── MTP columns ──
    digit_side, digit_gap = 0.42, 0.32
    sample_digits = mtp_index_sequence(
        ["2", "3", "4"], side_length=digit_side, font_size=22, gap=digit_gap
    )
    final_head_w = 2.40
    mtp_column_widths = [max(final_head_w, sample_digits.width) for _ in range(3)]
    right_edge = config.frame_width / 2 - 0.20
    mtp_gap = (right_edge - box_right - sum(mtp_column_widths)) / 4
    mtp_new_xs = []
    cursor_x = box_right + mtp_gap
    for column_width in mtp_column_widths:
        mtp_new_xs.append(cursor_x + column_width / 2)
        cursor_x += column_width + mtp_gap

    sample_token_h = 0.44
    token_top_y = config.frame_height / 2 - 0.20
    mtp_token_y = token_top_y - sample_token_h / 2
    lm_h = 0.42
    mtp_lm_bottom = soft_y - lm_h / 2
    final_mtp_bottom_y = hidden_states[-1].get_top()[1] + 0.45
    final_mtp_top_y = mtp_lm_bottom - 0.20

    mtp_modules = VGroup()
    mtp_upper = VGroup()
    index_rows = VGroup()
    word_label_groups = VGroup()
    for i, x in enumerate(mtp_new_xs):
        box = RoundedRectangle(
            width=final_head_w,
            height=final_mtp_top_y - final_mtp_bottom_y,
            corner_radius=0.08,
            color=GREEN,
            stroke_width=2.8,
        )
        box.set_fill(GREEN, opacity=0.2)
        box.move_to([x, 0.5 * (final_mtp_top_y + final_mtp_bottom_y), 0.0])
        lab = prose(f"MTP \\#{i + 1}", font_size=18, color=WHITE)
        lab.move_to(box)
        module = VGroup(box, lab)
        mtp_modules.add(module)

        head = lm_head(x, soft_y)
        chart = prob_bars(
            n=len(TARGET_P),
            bw=0.095,
            gap=0.03,
            tall=0.45,
            color=PURPLE,
            raw=ACT3_MTP_PROBS[i],
        )
        chart.move_to([x, prob_y, 0.0])
        tok = token_box(
            mtp_out[i],
            PURPLE,
            width=shared_stage_w,
            height=sample_token_h,
            font_size=22,
        )
        tok.shift(np.array([x, mtp_token_y, 0.0]) - tok[0].get_center())
        tok[1][0].move_to(tok[0].get_center())

        lm_arrow = Arrow(
            box.get_top(),
            head[0].get_bottom(),
            color=WHITE,
            **{**ARROW_KW, "buff": 0.02, "max_tip_length_to_length_ratio": 0.15},
        )

        loss_y = 0.5 * (chart.get_top()[1] + tok[0].get_bottom()[1])
        loss_box = Rectangle(
            width=shared_stage_w, height=0.36, color=YELLOW, stroke_width=2.8
        )
        loss_box.move_to([x, loss_y, 0.0])
        loss_lab = prose("Loss", font_size=22, color=WHITE)
        loss_lab.move_to(loss_box)
        loss_up = Arrow(
            np.array([x, chart.get_top()[1], 0.0]),
            np.array([x, loss_box.get_bottom()[1], 0.0]),
            color=WHITE,
            **{**ARROW_KW, "buff": 0.02, "max_tip_length_to_length_ratio": 0.15},
        )
        loss_down = Arrow(
            np.array([x, tok[0].get_bottom()[1], 0.0]),
            np.array([x, loss_box.get_top()[1], 0.0]),
            color=WHITE,
            **{**ARROW_KW, "buff": 0.02, "max_tip_length_to_length_ratio": 0.15},
        )
        mtp_upper.add(
            VGroup(lm_arrow, head, chart, loss_up, loss_box, loss_lab, loss_down, tok)
        )

        digits = mtp_index_sequence(
            mtp_seq_numbers[i], side_length=digit_side, font_size=22, gap=digit_gap
        )
        digits.move_to([x, 0.0, 0.0])
        digits.shift(UP * (box_top_y - digits.get_top()[1]))
        index_rows.add(digits)
        word_label_groups.add(mtp_word_labels(mtp_seq_words[i], digits))

    elbow_src = hidden_states[-1].get_top() + 0.20 * UP
    incoming = elbow_arrow(
        elbow_src, mtp_modules[0][0].get_bottom() - 0.03 * UP, mtp_new_xs[0]
    )
    branch_12 = mtp_branch_arrow(mtp_modules[0][0], mtp_modules[1][0], elbow_src[1])
    branch_23 = mtp_branch_arrow(mtp_modules[1][0], mtp_modules[2][0], elbow_src[1])
    elbows = VGroup(incoming, branch_12, branch_23)

    deepseek_ref = MathTex(r"\text{[DeepSeek-V3, 2024]}", font_size=20, color=GREY_B)
    deepseek_ref.to_corner(DR, buff=0.25)
    deepseek_title = MathTex(
        r"\text{DeepSeek Multi-token Prediction (MTP)}", font_size=20, color=WHITE
    )
    deepseek_title.next_to(deepseek_ref, LEFT, buff=0.16)
    deepseek_title.set_y(deepseek_ref.get_y())
    citation = VGroup(deepseek_title, deepseek_ref)

    return VGroup(
        left_columns,
        target_model,
        mtp_modules,
        mtp_upper,
        index_rows,
        word_label_groups,
        elbows,
        citation,
    )


def mtp_inner_stage(text, width, height, font_size=28):
    """One labelled GOLD box inside an MTP module (RMSNorm, Concat, Linear, …)."""
    box = RoundedRectangle(
        width=width,
        height=height,
        corner_radius=0.05,
        stroke_color=GOLD,
        stroke_width=2.0,
        fill_color=GOLD,
        fill_opacity=0.2,
    )
    box.set_fill(GOLD, 0.2)
    box.set_z_index(6)
    lab = prose(text, font_size=font_size, color=WHITE)
    if lab.width > width - 0.12:
        lab.scale((width - 0.12) / lab.width)
    lab.move_to(box)
    lab.set_z_index(10)
    return VGroup(box, lab)


def build_mtp_internals(mtp_box):
    """RMSNorm pair → Concat → Linear projection → Transformer block."""
    pad = 0.06
    cx = mtp_box.get_center()[0]
    inner_bot = mtp_box.get_bottom()[1] + pad
    inner_top = mtp_box.get_top()[1] - pad
    inner_w = mtp_box.width - 2 * pad
    inner_h = inner_top - inner_bot

    rms_h, concat_h, lin_h = 0.40, 0.30, 0.40
    elbow_span = 0.18
    arrow_span = 0.14
    used = rms_h + elbow_span + concat_h + arrow_span + lin_h + arrow_span
    tf_h = max(0.42, inner_h - used)

    rms_gap = 0.04
    rms_w = min(1.12, (inner_w - rms_gap) / 2)
    rms_dx = 0.5 * (rms_w + rms_gap)

    y = inner_bot
    rms_y = y + rms_h / 2
    y += rms_h + elbow_span
    concat_y = y + concat_h / 2
    y += concat_h + arrow_span
    lin_y = y + lin_h / 2
    y += lin_h + arrow_span
    tf_y = y + tf_h / 2

    rms_left = mtp_inner_stage("RMSNorm", rms_w, rms_h, font_size=20)
    rms_right = mtp_inner_stage("RMSNorm", rms_w, rms_h, font_size=20)
    rms_left.move_to([cx - rms_dx, rms_y, 0.0])
    rms_right.move_to([cx + rms_dx, rms_y, 0.0])

    concat = mtp_inner_stage("Concat", 0.78, concat_h, font_size=20)
    concat.move_to([cx, concat_y, 0.0])

    lin = mtp_inner_stage("Linear projection", inner_w * 0.94, lin_h, font_size=20)
    lin.move_to([cx, lin_y, 0.0])

    tf = mtp_inner_stage("Transformer block", inner_w * 0.94, tf_h, font_size=20)
    tf.move_to([cx, tf_y, 0.0])

    mid_y = concat[0].get_y()
    left_x = rms_left[0].get_left()[0] + 0.10
    right_x = rms_right[0].get_right()[0] - 0.10
    elbow_l = rounded_elbow(
        [
            np.array([left_x, rms_left[0].get_top()[1], 0.0]),
            np.array([left_x, mid_y, 0.0]),
            concat[0].get_left(),
        ],
        color=WHITE,
        stroke_width=2.4,
        tip_length=0.10,
        radius=0.08,
    )
    elbow_r = rounded_elbow(
        [
            np.array([right_x, rms_right[0].get_top()[1], 0.0]),
            np.array([right_x, mid_y, 0.0]),
            concat[0].get_right(),
        ],
        color=WHITE,
        stroke_width=2.4,
        tip_length=0.10,
        radius=0.08,
    )

    def stack_arrow(src, dst):
        return Arrow(
            src[0].get_top(),
            dst[0].get_bottom(),
            color=WHITE,
            **{**ARROW_KW, "buff": 0.02, "max_tip_length_to_length_ratio": 0.22},
        )

    return {
        "rms": VGroup(rms_left, rms_right),
        "elbows": VGroup(elbow_l, elbow_r),
        "concat": concat,
        "a_lin": stack_arrow(concat, lin),
        "lin": lin,
        "a_tf": stack_arrow(lin, tf),
        "tf": tf,
    }


# ════════════════════════════════════════════════════════════════════
# ACT 4 — MTP AND EAGLE
# ════════════════════════════════════════════════════════════════════


class Act4MTPandEagle(SectionScene):
    """MTP trains extra tokens into the backbone; EAGLE drafts from features."""

    def construct(self):
        # Phase 1: reconstruct the retained Act 3 frame.
        # Ordering set by make_act3_mtp_frame.
        frame = make_act3_mtp_frame()
        (
            left_columns,
            target_model,
            mtp_modules,
            mtp_upper,
            index_rows,
            word_labels,
            elbows,
            citation,
        ) = frame
        self.add(frame)

        mtp_boxes = VGroup(*[module[0] for module in mtp_modules])
        mtp_labs = VGroup(*[module[1] for module in mtp_modules])
        label_dest = []
        for i, lab in enumerate(mtp_labs):
            dest = lab.copy()
            dest.next_to(mtp_boxes[i], UP, buff=0.08)
            dest.align_to(mtp_boxes[i], LEFT)
            dest.shift(0.18 * LEFT)
            label_dest.append(dest)

        self.play(
            *[box.animate.set_fill(GREEN, opacity=0) for box in mtp_boxes],
            *[lab.animate.move_to(label_dest[i]) for i, lab in enumerate(mtp_labs)],
        )
        self.wait(0.5)

        mtp_vecs = VGroup()
        col_vecs = []
        for row in index_rows:
            group = VGroup()
            for digit in row:
                square = digit[0]
                vec = RoundedRectangle(
                    width=square.width,
                    height=0.14,
                    corner_radius=0.03,
                    color=WHITE,
                    stroke_width=2.0,
                )
                vec.set_fill(TEAL, opacity=0.16)
                vec.next_to(square, UP, buff=0.08)
                vec.set_x(square.get_x())
                group.add(vec)
            col_vecs.append(group)
            mtp_vecs.add(*group)
        self.play(*[FadeIn(vec, shift=0.08 * UP) for vec in mtp_vecs])
        self.wait(0.5)

        def lock_gold(*stages):
            for stage in stages:
                stage[0].set_fill(GOLD, 0.2)
                stage[0].set_stroke(GOLD, 2.0)

        internals = [build_mtp_internals(box) for box in mtp_boxes]
        lm_arrows = [mtp_upper[i][0] for i in range(3)]
        lm_heads = [mtp_upper[i][1] for i in range(3)]

        hidden_last = left_columns[2][5]
        elbow_src = hidden_last.get_top() + 0.20 * UP
        route_y = elbow_src[1]
        left_rms = [part["rms"][0][0] for part in internals]
        new_incoming = rounded_elbow(
            [
                elbow_src,
                np.array([left_rms[0].get_x(), route_y, 0.0]),
                left_rms[0].get_bottom(),
            ],
            color=WHITE,
            stroke_width=2.8,
            tip_length=0.15,
            radius=0.28,
        )
        new_incoming.set_z_index(4)

        def branch_to_rms(source_box, target_rms):
            start = source_box.get_top() + 0.10 * UP
            end = target_rms.get_bottom()
            turn_x = 0.5 * (source_box.get_right()[0] + target_rms.get_left()[0])
            arrow = rounded_elbow(
                [
                    start,
                    np.array([turn_x, start[1], 0.0]),
                    np.array([turn_x, route_y, 0.0]),
                    np.array([end[0], route_y, 0.0]),
                    end,
                ],
                color=WHITE,
                stroke_width=2.8,
                tip_length=0.15,
                radius=0.28,
            )
            arrow.set_z_index(4)
            return arrow

        new_branch_12 = branch_to_rms(mtp_boxes[0], left_rms[1])
        new_branch_23 = branch_to_rms(mtp_boxes[1], left_rms[2])

        def token_group_frame(vecs, buff=0.06):
            base = Rectangle(
                width=vecs.width + 2 * buff,
                height=vecs.height + 2 * buff,
                color=TEAL,
                stroke_width=2.4,
            )
            base.set_fill(TEAL, opacity=0.06)
            base.move_to(vecs.get_center())
            frame = DashedVMobject(base, num_dashes=36)
            frame.set_z_index(2)
            return frame

        def group_to_rms(frame, rms_box):
            start = frame.get_top()
            end = rms_box.get_bottom()
            via_y = start[1] + 0.40 * (end[1] - start[1])
            arrow = rounded_elbow(
                [
                    start,
                    np.array([start[0], via_y, 0.0]),
                    np.array([end[0], via_y, 0.0]),
                    end,
                ],
                color=WHITE,
                stroke_width=2.4,
                tip_length=0.12,
                radius=0.08,
            )
            arrow.set_z_index(3)
            return arrow

        group_frames = [token_group_frame(col_vecs[i]) for i in range(3)]
        embed_arrows = [
            group_to_rms(group_frames[i], internals[i]["rms"][1][0]) for i in range(3)
        ]

        # Left RMSNorm first, fed by the hidden-state elbow.
        self.play(
            *[FadeIn(part["rms"][0], shift=0.06 * UP) for part in internals],
            Transform(elbows[0], new_incoming),
            Transform(elbows[1], new_branch_12),
            Transform(elbows[2], new_branch_23),
        )
        self.wait(0.5)

        lock_gold(*[part["rms"][0] for part in internals])

        # Its elbow arrow up toward the Concat.
        self.play(
            *[Create(part["elbows"][0]) for part in internals],
        )
        self.wait(0.5)

        # Right RMSNorm joins with the embedding group and its arrow.
        self.play(
            *[FadeIn(part["rms"][1], shift=0.06 * UP) for part in internals],
            *[Create(frame) for frame in group_frames],
            *[Create(arrow) for arrow in embed_arrows],
        )
        self.wait(0.5)

        lock_gold(*[part["rms"][1] for part in internals])

        # Both paths meet in the Concat.
        self.play(
            *[Create(part["elbows"][1]) for part in internals],
            *[FadeIn(part["concat"], shift=0.06 * UP) for part in internals],
        )
        self.wait(0.5)

        lock_gold(*[part["concat"] for part in internals])

        self.play(
            *[GrowArrow(part["a_lin"]) for part in internals],
            *[FadeIn(part["lin"], shift=0.06 * UP) for part in internals],
        )
        self.wait(0.5)

        lock_gold(*[part["lin"] for part in internals])

        self.play(
            *[GrowArrow(part["a_tf"]) for part in internals],
            *[FadeIn(part["tf"], shift=0.06 * UP) for part in internals],
        )
        self.wait(0.5)

        lock_gold(*[part["tf"] for part in internals])

        new_lm_arrows = [
            Arrow(
                part["tf"][0].get_top(),
                lm_heads[i][0].get_bottom(),
                color=WHITE,
                **{**ARROW_KW, "buff": 0.02, "max_tip_length_to_length_ratio": 0.15},
            )
            for i, part in enumerate(internals)
        ]
        self.play(*[FadeOut(a) for a in lm_arrows])
        self.wait(0.5)

        self.play(*[GrowArrow(a) for a in new_lm_arrows])
        self.wait(0.5)

        # Black mask over MTP modules 2 and 3; module 1 and the demo columns
        # stay lit.  Padded 0.5 wider on each side, 0.2 taller on each side.
        mask_pad_w, mask_pad_h = 0.5, 0.2
        cover_top = config.frame_height / 2 + mask_pad_h
        cover_bottom = -config.frame_height / 2 - mask_pad_h
        cover_left = mtp_boxes[1].get_left()[0] - mask_pad_w
        cover_right = mtp_boxes[2].get_right()[0] + mask_pad_w

        right_block = Rectangle(
            width=cover_right - cover_left,
            height=cover_top - cover_bottom,
            fill_color=BLACK,
            fill_opacity=0.9,
            stroke_width=0.0,
        )
        right_block.move_to(
            np.array(
                [
                    0.5 * (cover_left + cover_right),
                    0.5 * (cover_top + cover_bottom),
                    0.0,
                ]
            )
        )
        right_block.set_z_index(FRONT_MASK_Z_INDEX)
        self.play(FadeIn(right_block))
        self.wait(0.5)

        # Circumscribe the "jumps" token in purple as the verified result.
        jumps_token = mtp_upper[0][7][0]
        jumps_outline = (
            jumps_token.copy().set_fill(opacity=0).set_stroke(PURPLE, width=5)
        )
        self.play(ShowPassingFlash(jumps_outline, time_width=0.5))
        self.wait(0.5)


        # Drop the DeepSeek name and reference.
        self.play(FadeOut(citation))
        self.wait(0.5)


        # Lift the mask.
        self.play(FadeOut(right_block))
        self.wait(0.5)


        # EAGLE citation, same corner style as the DeepSeek one.
        eagle_ref = MathTex(r"\text{[Li et al. 2024]}", font_size=20, color=GREY_B)
        eagle_ref.to_corner(DR, buff=0.25)
        eagle_title = MathTex(r"\text{EAGLE}", font_size=20, color=WHITE)
        eagle_title.next_to(eagle_ref, LEFT, buff=0.16)
        eagle_title.set_y(eagle_ref.get_y())
        eagle_cite = VGroup(eagle_title, eagle_ref)
        self.play(Write(eagle_cite))
        self.wait(0.5)

        # Replace the three overlapping MTP windows with one continuous token
        # stream before introducing the feature-level targets.  The complete
        # row (including the continuation mark) spans exactly the old rows'
        # combined left/right extent.
        stream_left = min(row.get_left()[0] for row in index_rows)
        stream_right = max(row.get_right()[0] for row in index_rows)
        stream_y = index_rows[0].get_y()
        stream_side = index_rows[0][0][0].width
        stream_labels = ["1", "2", "3", "4", "5", "6", "7"]

        stream_boxes = VGroup()
        for i, label_text in enumerate(stream_labels):
            fill_square = Square(side_length=stream_side, stroke_width=0)
            fill_square.set_fill(TEAL, opacity=0.2)
            if i < 4:
                border = Square(
                    side_length=stream_side,
                    color=TEAL,
                    stroke_width=2.0,
                )
            else:
                border = DashedVMobject(
                    Square(
                        side_length=stream_side,
                        color=MAROON,
                        stroke_width=2.0,
                    ),
                    num_dashes=12,
                )
            label = MathTex(label_text, font_size=22, color=WHITE)
            token = VGroup(fill_square, border, label)
            label.move_to(fill_square)
            stream_boxes.add(token)

        stream_ellipsis = MathTex(r"\cdots", font_size=28, color=WHITE)
        stream_items = [*stream_boxes, stream_ellipsis]
        item_width = sum(item.width for item in stream_items)
        stream_gap = (stream_right - stream_left - item_width) / (len(stream_items) - 1)
        cursor_x = stream_left
        for item in stream_items:
            item.move_to(
                np.array([cursor_x + item.width / 2, stream_y, 0.0])
            )
            cursor_x += item.width + stream_gap
        continuous_stream = VGroup(stream_boxes, stream_ellipsis)

        stream_vecs = VGroup()
        for token in stream_boxes:
            vec = RoundedRectangle(
                width=stream_side,
                height=0.14,
                corner_radius=0.03,
                color=WHITE,
                stroke_width=2.0,
            )
            vec.set_fill(TEAL, opacity=0.16)
            vec.next_to(token, UP, buff=0.08)
            vec.set_x(token.get_x())
            stream_vecs.add(vec)

        self.play(
            FadeOut(mtp_labs),
            FadeOut(index_rows),
            FadeOut(word_labels),
            FadeOut(mtp_vecs),
            *[FadeOut(frame) for frame in group_frames],
            *[FadeOut(arrow) for arrow in embed_arrows],
        )
        self.wait(0.5)

        self.play(
            LaggedStart(
                *[
                    AnimationGroup(FadeIn(token[0]), Create(token[1]), Write(token[2]))
                    for token in stream_boxes
                ],
                FadeIn(stream_ellipsis),
                lag_ratio=0.10,
            ),
            LaggedStart(
                *[FadeIn(vec, shift=0.08 * UP) for vec in stream_vecs],
                lag_ratio=0.10,
            ),
        )
        self.wait(0.5)

        # Enclose the continuous EAGLE input stream, then feed that shared
        # stream vertically into the right-hand RMSNorm of every module.
        stream_content = VGroup(continuous_stream, stream_vecs)
        stream_frame_pad_x = 0.10
        stream_frame_pad_y = 0.09
        stream_frame_base = RoundedRectangle(
            width=stream_content.width + 2 * stream_frame_pad_x,
            height=stream_content.height + 2 * stream_frame_pad_y,
            corner_radius=0.10,
            color=TEAL,
            stroke_width=2.4,
        )
        stream_frame_base.set_fill(opacity=0)
        stream_frame_base.move_to(stream_content)
        stream_frame = DashedVMobject(stream_frame_base, num_dashes=72)
        stream_frame.set_z_index(2)
        self.play(Create(stream_frame))
        self.wait(0.5)

        eagle_embed_arrows = VGroup()
        for part in internals:
            right_rms_box = part["rms"][1][0]
            arrow_x = right_rms_box.get_x()
            arrow = Arrow(
                np.array([arrow_x, stream_frame.get_top()[1], 0.0]),
                right_rms_box.get_bottom(),
                color=WHITE,
                **{
                    **ARROW_KW,
                    "buff": 0.02,
                    "max_tip_length_to_length_ratio": 0.18,
                },
            )
            arrow.set_z_index(3)
            eagle_embed_arrows.add(arrow)
        self.play(*[GrowArrow(arrow) for arrow in eagle_embed_arrows])
        self.wait(0.5)

        eagle_module_labels = VGroup()
        for old_label in mtp_labs:
            label = prose("EAGLE module", font_size=16, color=WHITE)
            label.move_to(old_label)
            label.set_z_index(5)
            eagle_module_labels.add(label)
        self.play(*[Write(label) for label in eagle_module_labels])
        self.wait(0.5)

        # Once the continuous stream is established, introduce the challenge
        # card below MTP#1 and its token-level prediction label.
        challenge = ImageMobject(os.path.join(IMAGES_DIR, "challenge.png"))
        challenge.height = 1.0
        challenge.move_to(
            np.array(
                [mtp_boxes[0].get_left()[0] + challenge.get_width() / 2, -3.35, 0.0]
            )
        )
        token_lab = prose("Token-level prediction", font_size=28, color=WHITE)
        token_lab.next_to(challenge, RIGHT, buff=0.30)
        token_lab.align_to(challenge, UP)
        self.play(FadeIn(challenge, shift=0.2 * UP))
        self.wait(0.5)

        self.play(Write(token_lab))
        self.wait(0.5)

        # ── Feature-level prediction story ──
        # Actual features f_2..f_4 sit on the demo columns' final hidden vectors.
        f_labels = []
        for i in range(3):
            hv = left_columns[i][5]
            lab = MathTex(rf"f_{i + 2}", font_size=32, color=TEAL)
            lab.next_to(hv, UP, buff=0.12)
            lab.align_to(hv, LEFT)
            f_labels.append(lab)
        self.play(*[Write(lab) for lab in f_labels])
        self.wait(0.5)


        # Predicted features hat-f_5..7 above the MTP boxes, right of each
        # column's LM head, bottom-aligned with that head.
        hat_f_labels = []
        for i in range(3):
            head_box = lm_heads[i][0]
            lab = MathTex(rf"\hat{{f}}_{i + 5}", font_size=32, color=TEAL)
            lab.align_to(head_box, DOWN)
            region_cx = 0.5 * (head_box.get_right()[0] + mtp_boxes[i].get_right()[0])
            lab.set_x(region_cx + 0.14)
            hat_f_labels.append(lab)
        self.play(*[Write(lab) for lab in hat_f_labels])
        self.wait(0.5)


        # Loss boxes above the predicted features, same style as the
        # token-level Loss boxes: plain rectangle, yellow border, no fill.
        new_loss_boxes = []
        new_loss_labs = []
        for i in range(3):
            box = Rectangle(width=0.78, height=0.36, color=YELLOW, stroke_width=2.8)
            box.next_to(hat_f_labels[i], UP, buff=0.22)
            box.set_x(hat_f_labels[i].get_x())
            lab = MathTex(r"L_{\text{reg}}", font_size=22, color=WHITE)
            if lab.width > box.width - 0.12:
                lab.scale((box.width - 0.12) / lab.width)
            lab.move_to(box)
            new_loss_boxes.append(box)
            new_loss_labs.append(lab)
        self.play(
            *[Create(b) for b in new_loss_boxes],
            *[FadeIn(l, shift=0.05 * UP) for l in new_loss_labs],
        )
        self.wait(0.5)


        # Ground-truth features f_5..7 above the loss boxes.
        f_upper = []
        for i in range(3):
            lab = MathTex(rf"f_{i + 5}", font_size=32, color=TEAL)
            lab.next_to(new_loss_boxes[i], UP, buff=0.20)
            lab.set_x(new_loss_boxes[i].get_x())
            f_upper.append(lab)
        self.play(*[Write(lab) for lab in f_upper])
        self.wait(0.5)


        # Wire each loss box: predicted feature in from below, actual from above.
        feat_up = []
        feat_down = []
        for i in range(3):
            up = Arrow(
                hat_f_labels[i].get_top(),
                new_loss_boxes[i].get_bottom(),
                color=WHITE,
                **{**ARROW_KW, "buff": 0.02},
            )
            down = Arrow(
                f_upper[i].get_bottom(),
                new_loss_boxes[i].get_top(),
                color=WHITE,
                **{**ARROW_KW, "buff": 0.02},
            )
            feat_up.append(up)
            feat_down.append(down)
        self.play(
            *[GrowArrow(a) for a in feat_up],
            *[GrowArrow(a) for a in feat_down],
        )
        self.wait(0.5)

        # Keep the feature-level cluster visible for now.

        # Idea card right of the token-level label, then "Feature-level".
        idea = ImageMobject(os.path.join(IMAGES_DIR, "idea.png"))
        idea.height = 1.0
        idea.next_to(token_lab, RIGHT, buff=0.30)
        idea.align_to(challenge, UP)
        feat_lab = prose("Feature-level prediction", font_size=28, color=WHITE)
        feat_lab.next_to(idea, RIGHT, buff=0.30)
        feat_lab.align_to(idea, UP)
        self.play(
            FadeIn(idea, shift=0.2 * UP),
        )
        self.wait(0.5)

        self.play(Write(feat_lab))
        self.wait(0.5)


        # Black mask over the three demo columns on the left; MTP modules and
        # the bottom row stay lit. Full frame height, opacity 1.
        left_pad_w = 0.1
        cover_top = config.frame_height / 2 + 0.2
        cover_bottom = -config.frame_height / 2 - 0.2
        cover_left = -config.frame_width / 2 - left_pad_w
        cover_right = mtp_boxes[0].get_left()[0] - 0.1

        left_block = Rectangle(
            width=cover_right - cover_left,
            height=cover_top - cover_bottom,
            fill_color=BLACK,
            fill_opacity=1.0,
            stroke_width=0.0,
        )
        left_block.move_to(
            np.array(
                [
                    0.5 * (cover_left + cover_right),
                    0.5 * (cover_top + cover_bottom),
                    0.0,
                ]
            )
        )
        left_block.set_z_index(FRONT_MASK_Z_INDEX)
        self.play(FadeIn(left_block))
        self.wait(0.5)

        # ── Draft-shape comparison over the masked left region ──
        # Each panel: two examples. Known tokens teal, draft tokens purple.
        EDGE_BUFF = 0.2
        B_W, B_H = 0.45, 0.45
        GAP_X = 0.17
        BRANCH_DY = 0.40
        TITLE_FS = 28
        TOKEN_FS = 28
        PANEL_Z = FRONT_MASK_Z_INDEX + 1

        def tbox(glyph, color, x, y):
            box = token_box(glyph, color, width=B_W, height=B_H, font_size=TOKEN_FS)
            box.move_to(np.array([x, y, 0.0]))
            box.set_z_index(PANEL_Z)
            return box

        def link(a, b):
            ln = Line(a[0].get_right(), b[0].get_left(), color=WHITE, stroke_width=3.0)
            ln.set_z_index(PANEL_Z)
            return ln

        def make_fork(known, drafts):
            """Horizontal known prefix, then two draft branches off the last."""
            known_boxes = []
            x = 0.0
            for glyph in known:
                known_boxes.append(tbox(glyph, TEAL, x, 0.0))
                x += B_W + GAP_X
            last = known_boxes[-1]
            bx = last.get_center()[0] + B_W + GAP_X
            d0 = tbox(drafts[0], PURPLE, bx, BRANCH_DY)
            d1 = tbox(drafts[1], PURPLE, bx, -BRANCH_DY)
            lines = [link(a, b) for a, b in zip(known_boxes, known_boxes[1:])]
            lines.append(link(last, d0))
            lines.append(link(last, d1))
            return (VGroup(*known_boxes), VGroup(d0, d1), VGroup(*lines))

        def make_chain(known, drafts):
            """Single horizontal run: known prefix, then draft tokens in line."""
            known_boxes = []
            x = 0.0
            for glyph in known:
                known_boxes.append(tbox(glyph, TEAL, x, 0.0))
                x += B_W + GAP_X
            last = known_boxes[-1]
            draft_boxes = []
            bx = last.get_center()[0] + B_W + GAP_X
            for glyph in drafts:
                box = tbox(glyph, PURPLE, bx, 0.0)
                draft_boxes.append(box)
                bx += B_W + GAP_X
            lines = [link(a, b) for a, b in zip(known_boxes, known_boxes[1:])]
            lines += [
                link(a, b) for a, b in zip([last] + draft_boxes[:-1], draft_boxes)
            ]
            return (VGroup(*known_boxes), VGroup(*draft_boxes), VGroup(*lines))

        def place_left(mob, ref, buff):
            mob.next_to(ref, DOWN, buff=buff)
            mob.align_to(ref, LEFT)
            return mob

        def emphasized_draft_title(head, tail):
            title = MathTex(
                r"\textbf{" + head + r"}",
                r"\text{ " + tail + r"}",
                font_size=TITLE_FS,
            )
            title[0].set_color(YELLOW)
            title[1].set_color(WHITE)
            return title

        # Fixed draft shape (EAGLE): same 2-way tree on two prefixes.
        fixed_title = emphasized_draft_title("Fixed", "draft shape (EAGLE)")
        fixed_title.to_edge(LEFT, buff=EDGE_BUFF)
        fixed_title.to_edge(UP, buff=EDGE_BUFF)
        fixed_title.set_z_index(PANEL_Z)

        f1_known, f1_draft, f1_lines = make_fork(["10", "+", "2"], ["=", "+"])
        f1 = VGroup(f1_known, f1_draft, f1_lines)
        place_left(f1, fixed_title, 0.18)

        f2_known, f2_draft, f2_lines = make_fork(["10", "+", "2", "="], ["1", "3"])
        f2 = VGroup(f2_known, f2_draft, f2_lines)
        place_left(f2, f1, 0.22)

        self.play(Write(fixed_title))
        self.wait(0.5)

        self.play(
            *[FadeIn(b, shift=0.06 * UP) for b in f1_known],
            *[Create(ln) for ln in f1_lines[:2]],
        )
        self.wait(0.5)

        self.play(
            *[FadeIn(b, shift=0.06 * UP) for b in f1_draft],
            *[Create(ln) for ln in f1_lines[2:]],
        )
        self.wait(0.5)

        self.play(
            *[FadeIn(b, shift=0.06 * UP) for b in f2_known],
            *[Create(ln) for ln in f2_lines[:3]],
        )
        self.wait(0.5)

        self.play(
            *[FadeIn(b, shift=0.06 * UP) for b in f2_draft],
            *[Create(ln) for ln in f2_lines[3:]],
        )
        self.wait(0.5)


        # The fixed shape's "3" branch is the wasted effort the dynamic shape
        # will adapt around — call it out before the transition.
        three_box = f2_draft[1]
        three_outline = three_box.copy().set_fill(opacity=0).set_stroke(MAROON, width=5)
        self.play(ShowPassingFlash(three_outline, time_width=0.5))
        self.wait(0.5)


        # Dynamic draft shape (EAGLE-2): same two examples, context-adaptive.
        dyn_title = emphasized_draft_title("Dynamic", "draft shape (EAGLE-2)")
        dyn_title.set_z_index(PANEL_Z)
        place_left(dyn_title, f2, 0.30)
        dyn_title.align_to(fixed_title, LEFT)

        d1_known, d1_draft, d1_lines = make_fork(["10", "+", "2"], ["=", "+"])
        d1 = VGroup(d1_known, d1_draft, d1_lines)
        place_left(d1, dyn_title, 0.18)

        d2_known, d2_draft, d2_lines = make_chain(["10", "+", "2", "="], ["1", "2"])
        d2 = VGroup(d2_known, d2_draft, d2_lines)
        place_left(d2, d1, 0.22)

        self.play(Write(dyn_title))
        self.wait(0.5)

        self.play(
            *[FadeIn(b, shift=0.06 * UP) for b in d1_known],
            *[Create(ln) for ln in d1_lines[:2]],
        )
        self.wait(0.5)

        self.play(
            *[FadeIn(b, shift=0.06 * UP) for b in d1_draft],
            *[Create(ln) for ln in d1_lines[2:]],
        )
        self.wait(0.5)

        self.play(
            *[FadeIn(b, shift=0.06 * UP) for b in d2_known],
            *[Create(ln) for ln in d2_lines[:3]],
        )
        self.wait(0.5)

        self.play(
            *[FadeIn(b, shift=0.06 * UP) for b in d2_draft],
            *[Create(ln) for ln in d2_lines[3:]],
        )
        self.wait(0.5)

        # Add the EAGLE-2 citation to the bottom-left, beside the dynamic
        # draft shape it describes.
        eagle2_ref = MathTex(r"\text{[Li et al. 2024]}", font_size=20, color=GREY_B)
        eagle2_ref.to_corner(DL, buff=0.25)
        eagle2_title = MathTex(r"\text{EAGLE-2}", font_size=20, color=WHITE)
        eagle2_title.next_to(eagle2_ref, LEFT, buff=0.16)
        eagle2_title.set_y(eagle2_ref.get_y())
        eagle2_cite = VGroup(eagle2_title, eagle2_ref)
        self.play(Write(eagle2_cite))
        self.wait(0.5)

        self.play(
            FadeOut(eagle_cite),
            FadeOut(challenge),
            FadeOut(token_lab),
            FadeOut(idea),
            FadeOut(feat_lab),
            FadeOut(eagle2_cite),
            FadeOut(fixed_title),
            FadeOut(f1),
            FadeOut(f2),
            FadeOut(dyn_title),
            FadeOut(d1),
            FadeOut(d2),
        )
        self.wait(0.5)

        self.play(FadeOut(left_block))
        self.wait(0.5)

        # ── Closing feature hierarchy ──
        # Clear the feature-regression comparison before moving the retained
        # f_2..f_4 features into the target-model hierarchy.
        self.play(
            *[
                FadeOut(mob)
                for mob in (
                    hat_f_labels
                    + f_upper
                    + new_loss_boxes
                    + new_loss_labs
                    + feat_up
                    + feat_down
                )
            ],
        )
        self.wait(0.5)


        # Keep the bottom of the target-model frame fixed, and raise its top
        # above the linear-projection box.
        target_frame = target_model[0]
        hierarchy_bottom = target_frame.get_bottom()[1]
        hierarchy_top = internals[0]["lin"].get_top()[1] + 0.15
        hierarchy_width = target_frame.width
        hierarchy_height = hierarchy_top - hierarchy_bottom
        hierarchy_frame = RoundedRectangle(
            width=hierarchy_width,
            height=hierarchy_height,
            corner_radius=0.08,
            color=BLUE,
            stroke_width=3.0,
        )
        hierarchy_frame.set_fill(BLACK, opacity=0.9)
        hierarchy_frame.move_to(
            np.array(
                [
                    target_frame.get_center()[0],
                    0.5 * (hierarchy_bottom + hierarchy_top),
                    0.0,
                ]
            )
        )
        # Keep the existing Target model text exactly as it is.

        # Three stacked transformer blocks make the feature hierarchy
        # explicit.  The intermediate vectors sit immediately above them.
        block_w = hierarchy_frame.width - 0.34
        block_h = 0.42
        block_bottom = target_model[1].get_top()[1] + 0.12
        block_top = hierarchy_top - 0.10
        block_centers = np.linspace(
            block_bottom + block_h / 2,
            block_top - block_h / 2,
            3,
        )[::-1]
        hierarchy_blocks = VGroup()
        hierarchy_vecs = VGroup()
        hierarchy_levels = VGroup()
        for i, level in enumerate(("high-level", "mid-level", "low-level")):
            y = block_centers[i]
            block = RoundedRectangle(
                width=block_w,
                height=block_h,
                corner_radius=0.08,
                color=BLUE,
                stroke_width=2.5,
            )
            block.set_fill(BLUE, opacity=0.14)
            block.move_to(np.array([hierarchy_frame.get_center()[0], y, 0.0]))
            block.set_z_index(8)
            block_label = prose("Transformer blocks", font_size=24, color=WHITE)
            block_label.move_to(block)
            block_label.set_z_index(9)
            hierarchy_blocks.add(VGroup(block, block_label))

        # Two intermediate vector rows, each with one vector per position.
        # Their columns share the x coordinates of the three hidden states.
        vector_xs = [left_columns[i][5].get_x() for i in range(3)]
        vector_rows = [
            ("low-level", block_centers[2] + block_h / 2 + 0.15),
            ("mid-level", block_centers[1] + block_h / 2 + 0.15),
        ]
        for level, row_y in vector_rows:
            row = VGroup()
            for x in vector_xs:
                vec = left_columns[0][5].copy()
                vec.move_to(np.array([x, row_y, 0.0]))
                vec.set_z_index(8)
                row.add(vec)
                hierarchy_vecs.add(vec)
            level_label = prose(level, font_size=22, color=WHITE)
            level_label.next_to(row, UP, buff=0.08)
            level_label.set_z_index(9)
            hierarchy_levels.add(level_label)

        # Move only the final hidden states and f_2..f_4 vertically.  Their
        # tops align with the Transformer block labels; embeddings stay put.
        feature_pairs = []
        feature_targets = []
        right_transformer_label = internals[0]["tf"][1]
        for i in range(3):
            hidden = left_columns[i][5]
            feature = f_labels[i]
            hidden.set_z_index(20)
            hidden_target = hidden.copy()
            hidden_target.set_x(hidden.get_x())
            hidden_target.set_y(right_transformer_label.get_y())
            feature_target = feature.copy()
            feature_target.next_to(hidden_target, UP, buff=0.12)
            feature_target.set_x(feature.get_x())
            feature_pairs.append((hidden, feature))
            feature_targets.append((hidden_target, feature_target))

        high_level_label = prose("high-level", font_size=22, color=WHITE)
        high_level_label.move_to(
            np.array(
                [
                    np.mean([target[0].get_x() for target in feature_targets]),
                    feature_targets[1][0].get_y(),
                    0.0,
                ]
            )
        )
        high_level_label.set_z_index(9)
        hierarchy_levels.add(high_level_label)

        # Retie the incoming elbow to the moved third hidden state in the
        # same animation, so its source remains immediately after that state.
        final_elbow_src = feature_targets[2][0].get_top() + 0.20 * UP
        final_elbow_turn_x = mtp_boxes[0].get_left()[0] - 0.18
        final_elbow_route_y = mtp_boxes[0].get_bottom()[1] - 0.22
        final_incoming = rounded_elbow(
            [
                final_elbow_src,
                np.array([final_elbow_turn_x, final_elbow_src[1], 0.0]),
                np.array([final_elbow_turn_x, final_elbow_route_y, 0.0]),
                np.array([left_rms[0].get_x(), final_elbow_route_y, 0.0]),
                left_rms[0].get_bottom(),
            ],
            color=WHITE,
            stroke_width=2.8,
            tip_length=0.15,
            radius=0.28,
        )
        final_incoming.set_z_index(4)
        final_hidden_arrows = []
        for i, (hidden_target, _) in enumerate(feature_targets):
            lm_head = left_columns[i][7][0]
            final_hidden_arrows.append(
                Arrow(
                    hidden_target.get_top(),
                    lm_head.get_bottom(),
                    color=WHITE,
                    **ARROW_KW,
                )
            )

        self.play(
            *[
                hidden.animate.move_to(hidden_target)
                for (hidden, _), (hidden_target, _) in zip(
                    feature_pairs, feature_targets
                )
            ],
            *[
                feature.animate.move_to(feature_target)
                for (_, feature), (_, feature_target) in zip(
                    feature_pairs, feature_targets
                )
            ],
            Transform(target_frame, hierarchy_frame),
            *[Transform(left_columns[i][6], final_hidden_arrows[i]) for i in range(3)],
            FadeOut(elbows[0]),
            Create(final_incoming),
        )
        self.wait(0.5)

        self.bring_to_front(*[left_columns[i][5] for i in range(3)])

        self.play(
            LaggedStart(
                *[FadeIn(block, shift=0.12 * UP) for block in hierarchy_blocks],
                lag_ratio=0.15,
            )
        )
        self.wait(0.5)

        self.play(
            LaggedStart(
                *[FadeIn(vec, shift=0.08 * UP) for vec in hierarchy_vecs],
                lag_ratio=0.15,
            )
        )
        self.wait(0.5)

        for label in hierarchy_levels:
            self.play(Write(label))
            self.wait(0.5)


        # ── Fuse the three feature levels into MTP#1 ──
        # Remove the old direct hidden-state connection before drawing the
        # multi-level feature path.
        self.play(Uncreate(final_incoming))
        self.wait(0.5)


        low_third = hierarchy_vecs[2]
        mid_third = hierarchy_vecs[5]
        high_third = left_columns[2][5]
        source_vectors = [low_third, mid_third, high_third]

        fuse_left = hierarchy_frame.get_right()[0] + 0.18
        fuse_right = mtp_boxes[0].get_left()[0] - 0.18
        fuse_width = 1.0
        fuse_box = RoundedRectangle(
            width=fuse_width,
            height=0.30,
            corner_radius=0.08,
            color=GOLD,
            stroke_width=2.8,
        )
        fuse_box.set_fill(GOLD, opacity=0.20)
        fuse_y = hierarchy_vecs[2].get_y()
        fuse_box.move_to(
            np.array(
                [
                    left_rms[0].get_x(),
                    fuse_y,
                    0.0,
                ]
            )
        )
        fuse_label = prose("Fuse", font_size=20, color=WHITE)
        fuse_label.move_to(fuse_box)
        fuse_box.set_z_index(8)
        fuse_label.set_z_index(9)

        fuse_arrows = []
        # Keep the vertical turns in the gap left of MTP#1; the final
        # horizontal runs enter the Fuse from below the RMSNorm.
        fuse_turn_x = mtp_boxes[0].get_left()[0] - 0.14
        for vec in source_vectors:
            start = vec.get_right()
            end = fuse_box.get_left()
            fuse_arrows.append(
                rounded_elbow(
                    [
                        start,
                        np.array([fuse_turn_x, start[1], 0.0]),
                        np.array([fuse_turn_x, end[1], 0.0]),
                        end,
                    ],
                    color=WHITE,
                    stroke_width=2.6,
                    tip_length=0.13,
                    radius=0.16,
                )
            )

        fuse_out = Arrow(
            fuse_box.get_top(),
            left_rms[0].get_bottom(),
            color=WHITE,
            **{**ARROW_KW, "max_tip_length_to_length_ratio": 0.30},
        )
        fuse_out.set_z_index(4)

        self.play(
            *[Create(arrow) for arrow in fuse_arrows],
            FadeIn(fuse_box, shift=0.08 * RIGHT),
            Write(fuse_label),
        )
        self.wait(0.5)

        self.play(Create(fuse_out))
        self.wait(0.5)


        eagle3_ref = MathTex(r"\text{[Li et al. 2025]}", font_size=20, color=GREY_B)
        eagle3_ref.to_corner(DR, buff=0.25)
        eagle3_title = MathTex(r"\text{EAGLE-3}", font_size=20, color=WHITE)
        eagle3_title.next_to(eagle3_ref, LEFT, buff=0.16)
        eagle3_title.set_y(eagle3_ref.get_y())
        eagle3_cite = VGroup(eagle3_title, eagle3_ref)
        self.play(Write(eagle3_cite))
        self.wait(0.5)

        for i in range(3):
            self.play(Indicate(mtp_upper[i][7], color=PURPLE, scale_factor=1.12))
            self.wait(0.5)


        # ── Autoregressive comparison ──
        # The middle MTP column gets the slow-generation caption.  A snail
        # crawls underneath the tableau from left to right at the same time.
        ar_label = prose("Autoregressive generation", font_size=32, color=WHITE)
        ar_label.move_to(np.array([mtp_boxes[1].get_x(), -3.22, 0.0]))

        snail = ImageMobject(os.path.join(IMAGES_DIR, "snail.png"))
        snail.height = 0.52
        snail.set_y(ar_label.get_bottom()[1] - snail.height / 2 - 0.12)
        snail.set_x(ar_label.get_left()[0] - snail.width / 2 - 0.20)
        snail_end_x = ar_label.get_right()[0] + snail.width / 2 + 0.20

        self.play(Write(ar_label))
        self.wait(0.5)

        self.play(
            FadeIn(snail, shift=0.12 * RIGHT),
            snail.animate.set_x(snail_end_x),
        )
        self.wait(0.5)


        # Clear the right-side comparison while retaining the three left
        # columns and the Fuse block/path for the next transition.
        right_objects = [
            mtp_boxes,
            mtp_vecs,
            word_labels,
            continuous_stream,
            stream_vecs,
            stream_frame,
            eagle_embed_arrows,
            eagle_module_labels,
            *mtp_upper,
            *index_rows,
            *elbows[1:],
            *group_frames,
            *embed_arrows,
            *new_lm_arrows,
            eagle3_cite,
            ar_label,
            snail,
            fuse_out,
        ]

        def add_right_objects(value):
            if isinstance(value, Mobject):
                right_objects.append(value)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    add_right_objects(item)

        for part in internals:
            for value in part.values():
                add_right_objects(value)

        # Avoid scheduling the same mobject more than once when nested groups
        # share references.
        unique_right_objects = []
        seen_ids = set()
        for mob in right_objects:
            if mob is not None and id(mob) not in seen_ids:
                unique_right_objects.append(mob)
                seen_ids.add(id(mob))
        self.play(*[FadeOut(mob) for mob in unique_right_objects])
        self.wait(0.5)


# ════════════════════════════════════════════════════════════════════
# ACT 5 — DFLASH
# ════════════════════════════════════════════════════════════════════


class Act5DFlash(SectionScene):
    """DFlash: parallel block drafting, then DFlash 2's dynamic depthwise mix."""

    def construct(self):
        # Phase 1: reconstruct the shared Act 4 handoff frame.
        frame = make_act3_mtp_frame()
        (
            left_columns,
            target_model,
            mtp_modules,
            mtp_upper,
            index_rows,
            word_labels,
            elbows,
            citation,
        ) = frame

        # Use the Act 4 MTP geometry as an invisible layout reference while
        # rebuilding only the three retained columns and Fuse path.
        mtp_boxes = VGroup(*[module[0] for module in mtp_modules])
        internals = [build_mtp_internals(box) for box in mtp_boxes]
        target_frame = target_model[0]
        hierarchy_bottom = target_frame.get_bottom()[1]
        hierarchy_top = internals[0]["lin"].get_top()[1] + 0.15
        hierarchy_frame = RoundedRectangle(
            width=target_frame.width,
            height=hierarchy_top - hierarchy_bottom,
            corner_radius=0.08,
            color=BLUE,
            stroke_width=3.0,
        )
        hierarchy_frame.set_fill(BLACK, opacity=0.9)
        hierarchy_frame.move_to(
            np.array(
                [
                    target_frame.get_center()[0],
                    0.5 * (hierarchy_bottom + hierarchy_top),
                    0.0,
                ]
            )
        )

        block_w = hierarchy_frame.width - 0.34
        block_h = 0.42
        block_bottom = target_model[1].get_top()[1] + 0.12
        block_top = hierarchy_top - 0.10
        block_centers = np.linspace(
            block_bottom + block_h / 2,
            block_top - block_h / 2,
            3,
        )[::-1]
        hierarchy_blocks = VGroup()
        for y in block_centers:
            block = RoundedRectangle(
                width=block_w,
                height=block_h,
                corner_radius=0.08,
                color=BLUE,
                stroke_width=2.5,
            )
            block.set_fill(BLUE, opacity=0.14)
            block.move_to([hierarchy_frame.get_center()[0], y, 0.0])
            label = prose("Transformer blocks", font_size=24, color=WHITE)
            label.move_to(block)
            hierarchy_blocks.add(VGroup(block, label))

        vector_xs = [left_columns[i][5].get_x() for i in range(3)]
        hierarchy_vecs = VGroup()
        hierarchy_levels = VGroup()
        for level, row_y in (
            ("low-level", block_centers[2] + block_h / 2 + 0.15),
            ("mid-level", block_centers[1] + block_h / 2 + 0.15),
        ):
            row = VGroup()
            for x in vector_xs:
                vec = left_columns[0][5].copy().move_to([x, row_y, 0.0])
                row.add(vec)
                hierarchy_vecs.add(vec)
            label = prose(level, font_size=22, color=WHITE)
            label.next_to(row, UP, buff=0.08)
            hierarchy_levels.add(label)

        f_labels = VGroup()
        right_tf_label = internals[0]["tf"][1]
        for i in range(3):
            hidden = left_columns[i][5]
            hidden.set_y(right_tf_label.get_y())
            feature = MathTex(rf"f_{i + 2}", font_size=32, color=TEAL)
            feature.next_to(hidden, UP, buff=0.12)
            feature.align_to(hidden, LEFT)
            f_labels.add(feature)
            left_columns[i][6].become(
                Arrow(
                    hidden.get_top(),
                    left_columns[i][7][0].get_bottom(),
                    color=WHITE,
                    **ARROW_KW,
                )
            )

        high_level = prose("high-level", font_size=22, color=WHITE)
        high_level.move_to([np.mean(vector_xs), left_columns[2][5].get_y(), 0.0])
        hierarchy_levels.add(high_level)

        source_vectors = [hierarchy_vecs[2], hierarchy_vecs[5], left_columns[2][5]]
        fuse_box = RoundedRectangle(
            width=1.0, height=0.30, corner_radius=0.08, color=GOLD, stroke_width=2.8
        )
        fuse_box.set_fill(GOLD, opacity=0.20)
        fuse_box.move_to(
            [internals[0]["rms"][0][0].get_x(), hierarchy_vecs[2].get_y(), 0.0]
        )
        fuse_label = prose("Fuse", font_size=20, color=WHITE)
        fuse_label.move_to(fuse_box)
        fuse_turn_x = mtp_boxes[0].get_left()[0] - 0.14
        fuse_arrows = [
            rounded_elbow(
                [
                    vec.get_right(),
                    np.array([fuse_turn_x, vec.get_y(), 0.0]),
                    np.array([fuse_turn_x, fuse_box.get_y(), 0.0]),
                    fuse_box.get_left(),
                ],
                color=WHITE,
                stroke_width=2.6,
                tip_length=0.13,
                radius=0.16,
            )
            for vec in source_vectors
        ]
        fuse_out = Arrow(
            fuse_box.get_top(),
            internals[0]["rms"][0][0].get_bottom(),
            color=WHITE,
            **{**ARROW_KW, "max_tip_length_to_length_ratio": 0.30},
        )

        self.add(
            left_columns,
            target_model[1],
            hierarchy_frame,
            hierarchy_blocks,
            hierarchy_vecs,
            hierarchy_levels,
            f_labels,
            fuse_box,
            fuse_label,
            *fuse_arrows,
        )

        # ── DFlash: bidirectional masked drafting ──
        n_positions = 5
        token_w, token_h = 0.78, 0.44
        token_y = fuse_box.get_y() - 1.7
        token_pitch = 0.92
        token_x0 = (
            config.frame_width / 2 - 0.5 - (n_positions - 1) * token_pitch - token_w / 2
        )
        token_xs = [token_x0 + i * token_pitch for i in range(n_positions)]

        fox_input = token_box("fox", TEAL, width=token_w, height=token_h, font_size=24)
        fox_input.move_to([token_xs[0], token_y, 0.0])
        mask_inputs = VGroup(
            *[
                token_box(
                    "[MASK]", TEAL, width=token_w, height=token_h, font_size=18
                ).move_to([token_xs[i], token_y, 0.0])
                for i in range(1, n_positions)
            ]
        )

        self.play(
            TransformFromCopy(left_columns[2][9], fox_input),
        )
        self.wait(0.5)

        self.play(
            LaggedStart(
                *[FadeIn(tok, shift=0.10 * RIGHT) for tok in mask_inputs],
                lag_ratio=0.16,
            ),
        )
        self.wait(0.5)


        embedding_y = token_y + 0.70
        embeddings = VGroup()
        token_embed_arrows = VGroup()
        for x, tok in zip(token_xs, [fox_input, *mask_inputs]):
            vec = RoundedRectangle(
                width=token_w,
                height=0.16,
                corner_radius=0.03,
                color=WHITE,
                stroke_width=2.0,
            )
            vec.set_fill(TEAL, opacity=0.2)
            vec.move_to([tok.get_center()[0], embedding_y, 0.0])
            vec.align_to(tok, LEFT)
            embeddings.add(vec)
            token_embed_arrows.add(
                Arrow(
                    tok[0].get_top(),
                    vec.get_bottom(),
                    color=WHITE,
                    **{**ARROW_KW, "buff": 0.02},
                )
            )

        embedding_label = prose("Token embeddings", font_size=26, color=WHITE)
        embedding_label.next_to(embeddings, LEFT, buff=0.18)
        embedding_label.set_y(embedding_y)
        self.play(
            *[GrowArrow(a) for a in token_embed_arrows],
            *[FadeIn(v, shift=0.06 * UP) for v in embeddings],
        )
        self.wait(0.5)

        self.play(Write(embedding_label))
        self.wait(0.5)


        # Each bidirectional-attention layer and MLP layer has its own
        # semantic color, alternating from the bottom of the stack upward.
        mlp_color = MAROON_B
        layer_colors = [GREEN, mlp_color, GREEN, mlp_color, GREEN, mlp_color]
        layer_names = ["Bi-directional Attention", "MLP"] * 3
        input_token_boxes = [fox_input[0], *[tok[0] for tok in mask_inputs]]
        layer_w = (
            input_token_boxes[-1].get_right()[0]
            - input_token_boxes[0].get_left()[0]
            + 0.18
        )
        layer_h, layer_gap = 0.34, 0.10
        layer_bottom = embedding_y + 0.42
        token_row_center_x = 0.5 * (
            input_token_boxes[0].get_center()[0] + input_token_boxes[-1].get_center()[0]
        )
        attention_layers = VGroup()
        for i, (color, layer_name) in enumerate(zip(layer_colors, layer_names)):
            layer = RoundedRectangle(
                width=layer_w,
                height=layer_h,
                corner_radius=0.07,
                color=color,
                stroke_width=2.4,
            )
            layer.set_fill(color, opacity=0.16)
            layer.move_to(
                [
                    token_row_center_x,
                    layer_bottom
                    + i * (layer_h + layer_gap)
                    + (0.45 if i >= 2 else 0.0)
                    + (0.70 if i >= 4 else 0.0),
                    0.0,
                ]
            )
            layer_label = prose(layer_name, font_size=20, color=WHITE)
            layer_label.move_to(layer)
            attention_layers.add(VGroup(layer, layer_label))

        layer_ellipsis = MathTex(r"\vdots", font_size=26, color=WHITE)
        layer_ellipsis.move_to(
            np.array(
                [
                    token_row_center_x,
                    attention_layers[3][0].get_top()[1] + 0.20,
                    0.0,
                ]
            )
        )

        previous_vectors = embeddings
        biatt_input_rows = [embeddings]
        for pair_start in (0, 2, 4):
            if pair_start == 4:
                self.play(FadeIn(layer_ellipsis))
                self.wait(0.5)

            for layer_index in (pair_start, pair_start + 1):
                layer_box = attention_layers[layer_index][0]
                # Token embeddings directly feed the first BiAtt.  Only the
                # later BiAtt inputs receive a copied vector row; MLP layers
                # are shown without an additional copy-transform beat.
                if layer_index in (2, 4):
                    input_y = layer_box.get_bottom()[1] - 0.28
                    input_vectors = VGroup()
                    for source_vector in previous_vectors:
                        target_vector = RoundedRectangle(
                            width=token_w,
                            height=0.16,
                            corner_radius=0.03,
                            color=TEAL,
                            stroke_width=2.0,
                        )
                        target_vector.set_fill(TEAL, opacity=0.2)
                        target_vector.move_to([source_vector.get_x(), input_y, 0.0])
                        input_vectors.add(target_vector)

                    self.play(
                        *[
                            TransformFromCopy(source, target)
                            for source, target in zip(previous_vectors, input_vectors)
                        ],
                    )
                    self.wait(0.5)

                    previous_vectors = input_vectors
                    biatt_input_rows.append(input_vectors)
                self.play(
                    FadeIn(layer_box, shift=0.10 * UP),
                    Write(attention_layers[layer_index][1]),
                )
                self.wait(0.5)


        top_layer = attention_layers[-1][0]
        hidden_y = top_layer.get_top()[1] + 0.35
        hidden_states = VGroup()
        hidden_arrows = VGroup()
        for x, tok in zip(token_xs, [fox_input, *mask_inputs]):
            column_x = tok.get_center()[0]
            vec = RoundedRectangle(
                width=token_w,
                height=0.16,
                corner_radius=0.03,
                color=TEAL,
                stroke_width=2.0,
            )
            vec.set_fill(TEAL, opacity=0.2)
            vec.move_to([column_x, hidden_y, 0.0])
            vec.align_to(tok, LEFT)
            hidden_states.add(vec)
            hidden_arrows.add(
                Arrow(
                    np.array([vec.get_x(), top_layer.get_top()[1], 0.0]),
                    vec.get_bottom(),
                    color=WHITE,
                    **{**ARROW_KW, "buff": 0.02},
                )
            )

        self.play(
            *[
                TransformFromCopy(source, target)
                for source, target in zip(previous_vectors, hidden_states)
            ],
        )
        self.wait(0.5)

        self.play(*[GrowArrow(a) for a in hidden_arrows])
        self.wait(0.5)


        head_y = hidden_y + 0.52
        lm_heads = VGroup()
        head_arrows = VGroup()
        for vec in hidden_states:
            column_x = vec.get_center()[0]
            head_arrows.add(
                Arrow(
                    vec.get_top(),
                    np.array([column_x, head_y - 0.20, 0.0]),
                    color=WHITE,
                    **{**ARROW_KW, "buff": 0.02},
                )
            )
            head = RoundedRectangle(
                width=token_w,
                height=0.36,
                corner_radius=0.06,
                color=RED,
                stroke_width=2.6,
            )
            head.set_fill(RED, opacity=0.12)
            head.move_to([column_x, head_y, 0.0])
            head.set_x(column_x)
            lab = prose("LM head", font_size=16, color=WHITE)
            lab.move_to(head)
            lm_heads.add(VGroup(head, lab))

        self.play(*[GrowArrow(a) for a in head_arrows])
        self.wait(0.5)

        self.play(
            *[FadeIn(h, shift=0.06 * UP) for h in lm_heads],
        )
        self.wait(0.5)


        prob_y = head_y + 0.55
        prob_charts = VGroup()
        prob_arrows = VGroup()
        for i, (head, vec) in enumerate(zip(lm_heads, hidden_states)):
            column_x = head[0].get_center()[0]
            prob_arrows.add(
                Arrow(
                    head[0].get_top(),
                    np.array([column_x, prob_y - 0.25, 0.0]),
                    color=WHITE,
                    **{**ARROW_KW, "buff": 0.02},
                )
            )
            chart = prob_bars(
                n=5,
                bw=0.075,
                gap=0.025,
                tall=0.34,
                color=PURPLE,
            )
            chart.move_to([column_x, prob_y, 0.0])
            chart.set_x(column_x)
            prob_charts.add(chart)

        self.play(
            *[GrowArrow(a) for a in prob_arrows],
            *[FadeIn(chart, shift=0.06 * UP) for chart in prob_charts],
        )
        self.wait(0.5)


        draft_words = ["jumps", "over", "the", "lazy", "dog"]
        output_xs = [head[0].get_center()[0] for head in lm_heads]
        draft_y = prob_y + 0.52
        draft_tokens = VGroup(
            *[
                token_box(
                    word, PURPLE, width=token_w, height=token_h, font_size=22
                ).move_to([x, draft_y, 0.0])
                for x, word in zip(output_xs, draft_words)
            ]
        )
        for x, tok in zip(output_xs, draft_tokens):
            tok[0].set_x(x)
            tok[1][0].move_to(tok[0])
        draft_arrows = VGroup(
            *[
                Arrow(
                    np.array(
                        [
                            draft_tokens[i][0].get_center()[0],
                            draft_tokens[i][0].get_bottom()[1],
                            0.0,
                        ]
                    ),
                    np.array(
                        [draft_tokens[i][0].get_center()[0], chart.get_top()[1], 0.0]
                    ),
                    color=WHITE,
                    **{**ARROW_KW, "buff": 0.02},
                )
                for i, chart in enumerate(prob_charts)
            ]
        )
        self.play(
            *[GrowArrow(a) for a in draft_arrows],
            *[FadeIn(tok, shift=0.08 * UP) for tok in draft_tokens],
        )
        self.wait(0.5)


        # Phase 2: create the fused target-context feature below the Fuse box.
        # ── Fuse the target-context feature into the masked sequence ──
        self.play(FadeOut(embedding_label))
        self.wait(0.5)

        fused_y = fuse_box.get_bottom()[1] - 0.42
        fused_vector = RoundedRectangle(
            width=token_w, height=0.16, corner_radius=0.03, color=GOLD, stroke_width=2.0
        )
        fused_vector.set_fill(TEAL, opacity=0.2)
        fused_vector.move_to([fuse_box.get_x(), fused_y, 0.0])
        fuse_down = Arrow(
            fuse_box.get_bottom(),
            fused_vector.get_top(),
            color=WHITE,
            **{**ARROW_KW, "buff": 0.02},
        )
        self.play(GrowArrow(fuse_down))
        self.wait(0.5)

        travel_copies = []
        for source_vector, elbow in zip(source_vectors, fuse_arrows):
            travel_copy = source_vector.copy()
            travel_copy.move_to(elbow[0].get_start())
            travel_copies.append(travel_copy)

        self.play(
            *[
                Indicate(source, color=YELLOW, scale_factor=1.10)
                for source in source_vectors
            ],
        )
        self.wait(0.5)

        self.play(
            *[
                TransformFromCopy(source, target)
                for source, target in zip(source_vectors, travel_copies)
            ],
        )
        self.wait(0.5)

        for segment_index in range(3):
            self.play(
                *[
                    MoveAlongPath(copy, elbow[segment_index])
                    for copy, elbow in zip(travel_copies, fuse_arrows)
                ],
            )
            self.wait(0.5)

        fused_targets = [fused_vector] + [fused_vector.copy() for _ in range(2)]
        self.play(
            *[
                Transform(copy, target)
                for copy, target in zip(travel_copies, fused_targets)
            ],
        )
        self.wait(0.5)

        fused_vector = travel_copies[0]
        self.play(
            FadeOut(travel_copies[1]),
            FadeOut(travel_copies[2]),
        )
        self.wait(0.5)

        self.remove(travel_copies[1], travel_copies[2])

        fused_label = prose("Fused target feature", font_size=24, color=WHITE)
        fused_label.next_to(fused_vector, DOWN, buff=0.16)
        self.play(Write(fused_label))
        self.wait(0.5)


        fused_to_fox = fused_vector.copy()
        embedding_gap = token_pitch - token_w
        fused_to_fox.set_x(
            embeddings[0].get_left()[0] - fused_to_fox.width / 2 - embedding_gap
        )
        fused_to_fox.set_y(embeddings[0].get_y())
        self.play(TransformFromCopy(fused_vector, fused_to_fox))
        self.wait(0.5)


        first_biatt = attention_layers[0][0]
        first_biatt_label = attention_layers[0][1]
        extended_left = fused_to_fox.get_left()[0] - 0.18
        extended_box = first_biatt.copy()
        extended_box.stretch(
            (first_biatt.get_right()[0] - extended_left) / first_biatt.width,
            dim=0,
        )
        extended_box.set_x(0.5 * (extended_left + first_biatt.get_right()[0]))
        extended_label = first_biatt_label.copy()
        extended_label.move_to(extended_box)
        self.play(
            Transform(first_biatt, extended_box),
            Transform(first_biatt_label, extended_label),
        )
        self.wait(0.5)


        # Phase 3: compare autoregressive decoding with parallel refinement.
        ar_title = VGroup(
            prose("Autoregressive", font_size=28, color=WHITE),
            prose("next-token prediction", font_size=28, color=WHITE),
        ).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        ar_title.next_to(left_columns[2][9], RIGHT, buff=0.2)
        ar_title.align_to(left_columns[2][9], UP)
        parallel_title = VGroup(
            prose("Parallel", font_size=26, color=WHITE),
            prose("masked-token prediction/refinement", font_size=26, color=WHITE),
        ).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        parallel_title.next_to(ar_title, DOWN, buff=0.75)
        parallel_title.align_to(ar_title, LEFT)
        arrow_x = ar_title.get_center()[0]
        down_arrow = Arrow(
            np.array([arrow_x, ar_title.get_bottom()[1] - 0.14, 0.0]),
            np.array([arrow_x, parallel_title.get_top()[1] + 0.14, 0.0]),
            color=WHITE,
            **{**ARROW_KW, "buff": 0.02, "stroke_width": 5},
        )
        annotation_shift = 0.30 * LEFT
        ar_title.shift(annotation_shift)
        parallel_title.shift(annotation_shift)
        down_arrow.shift(annotation_shift)

        self.play(Write(ar_title))
        self.wait(0.5)

        self.play(GrowArrow(down_arrow))
        self.wait(0.5)

        self.play(Write(parallel_title))
        self.wait(0.5)

        self.play(
            FadeOut(ar_title),
            FadeOut(parallel_title),
            FadeOut(down_arrow),
        )
        self.wait(0.5)

        # Phase 4: distribute one fused context feature to each model column.
        # Replace the single target-context feature with one fused feature
        # per retained target-model column.
        self.play(
            FadeOut(fused_vector),
            FadeOut(fused_to_fox),
            FadeOut(fuse_down),
        )
        self.wait(0.5)

        per_column_y = fuse_box.get_bottom()[1] - 0.42
        per_column_pitch = token_pitch
        per_column_xs = [
            fuse_box.get_x() - per_column_pitch,
            fuse_box.get_x(),
            fuse_box.get_x() + per_column_pitch,
        ]
        per_column_features = VGroup()
        for column_index, x in enumerate(per_column_xs):
            fused_feature = RoundedRectangle(
                width=token_w,
                height=0.16,
                corner_radius=0.03,
                color=GOLD,
                stroke_width=2.0,
            )
            fused_feature.set_fill(TEAL, opacity=0.2)
            fused_feature.move_to([x, per_column_y, 0.0])

            column_sources = [
                hierarchy_vecs[column_index],
                hierarchy_vecs[column_index + 3],
                left_columns[column_index][5],
            ]
            self.play(
                *[
                    Indicate(source, color=YELLOW, scale_factor=1.10)
                    for source in column_sources
                ],
            )
            self.wait(0.5)

            # Reuse the existing third-column Fuse elbows; create matching
            # temporary elbows for the first two columns.
            temporary_elbows = VGroup()
            if column_index == 2:
                column_elbows = fuse_arrows
            else:
                fuse_turn_x = fuse_box.get_left()[0] - 0.14
                column_elbows = []
                for source in column_sources:
                    elbow = rounded_elbow(
                        [
                            source.get_right(),
                            np.array([fuse_turn_x, source.get_y(), 0.0]),
                            np.array([fuse_turn_x, fuse_box.get_y(), 0.0]),
                            fuse_box.get_left(),
                        ],
                        color=WHITE,
                        stroke_width=2.6,
                        tip_length=0.13,
                        radius=0.16,
                    )
                    elbow.set_opacity(0)
                    column_elbows.append(elbow)
                    temporary_elbows.add(elbow)

            travel_copies = []
            for source, elbow in zip(column_sources, column_elbows):
                travel_copy = source.copy()
                travel_copy.move_to(elbow[0].get_start())
                travel_copies.append(travel_copy)
            self.play(
                *[
                    TransformFromCopy(source, target)
                    for source, target in zip(column_sources, travel_copies)
                ],
            )
            self.wait(0.5)

            for segment_index in range(3):
                self.play(
                    *[
                        MoveAlongPath(copy, elbow[segment_index])
                        for copy, elbow in zip(travel_copies, column_elbows)
                    ],
                )
                self.wait(0.5)

            fused_copies = [
                fused_feature,
                fused_feature.copy(),
                fused_feature.copy(),
            ]
            self.play(
                *[
                    Transform(copy, target)
                    for copy, target in zip(travel_copies, fused_copies)
                ],
            )
            self.wait(0.5)

            fused_feature = travel_copies[0]
            self.play(
                FadeOut(travel_copies[1]),
                FadeOut(travel_copies[2]),
            )
            self.wait(0.5)

            self.remove(travel_copies[1], travel_copies[2])
            per_column_features.add(fused_feature)

        # Phase 5: project the fused features into the key-value cache.
        # Project the three fused features through W_K and W_V before
        # distributing them to the BiAtt input rows.
        wkv_blocks = VGroup()
        wkv_names = []
        for name in (r"W_K", r"W_V"):
            box = RoundedRectangle(
                width=0.62,
                height=0.30,
                corner_radius=0.05,
                color=WHITE,
                stroke_width=2.0,
            )
            label = MathTex(name, font_size=22, color=WHITE)
            label.move_to(box)
            wkv_blocks.add(VGroup(box, label))
            wkv_names.append(name[-1])
        wkv_blocks.arrange(RIGHT, buff=0.22)
        wkv_blocks.next_to(fused_label, DOWN, buff=0.22)
        for block in wkv_blocks:
            block[0].become(
                Rectangle(
                    width=0.62,
                    height=0.30,
                    color=WHITE,
                    stroke_width=2.0,
                ).move_to(block[0])
            )
            block[1].move_to(block[0])
        key_value_labels = VGroup(
            *[prose(name, font_size=20, color=WHITE) for name in ("Key", "Value")]
        )
        for label, block in zip(key_value_labels, wkv_blocks):
            label.next_to(block[0], DOWN, buff=0.05)
        self.play(
            *[FadeIn(block[0]) for block in wkv_blocks],
            *[Write(block[1]) for block in wkv_blocks],
        )
        self.wait(0.5)

        self.play(Write(key_value_labels))
        self.wait(0.5)

        kv_cache_label = prose("Key-Value cache", font_size=24, color=WHITE)

        projection_y = key_value_labels.get_bottom()[1] - 0.16
        projection_xs = [
            wkv_blocks.get_x() - token_pitch,
            wkv_blocks.get_x(),
            wkv_blocks.get_x() + token_pitch,
        ]
        projection_targets = VGroup(
            *[
                RoundedRectangle(
                    width=token_w,
                    height=0.16,
                    corner_radius=0.03,
                    color=GOLD,
                    stroke_width=2.0,
                )
                .set_fill(TEAL, opacity=0.2)
                .move_to([x, projection_y, 0.0])
                for x in projection_xs
            ]
        )
        kv_cache_label.next_to(projection_targets, DOWN, buff=0.20)
        kv_cache_label.align_to(key_value_labels, LEFT)
        # For each layer, independently copy the original fused features to
        # the W_K/W_V position, then move that copy into the layer and leave
        # it there.
        context_xs = [
            embeddings[0].get_x() - (3 - index) * token_pitch for index in range(3)
        ]
        all_context_inputs = []
        for input_row in biatt_input_rows:
            next_context_inputs = VGroup(
                *[
                    RoundedRectangle(
                        width=token_w,
                        height=0.16,
                        corner_radius=0.03,
                        color=GOLD,
                        stroke_width=2.0,
                    )
                    .set_fill(TEAL, opacity=0.2)
                    .move_to([x, input_row[0].get_y(), 0.0])
                    for x in context_xs
                ]
            )
            projection_copies = VGroup(
                *[
                    source.copy().move_to(target)
                    for source, target in zip(per_column_features, projection_targets)
                ]
            )
            self.play(
                *[
                    TransformFromCopy(source, target)
                    for source, target in zip(per_column_features, projection_copies)
                ],
            )
            self.wait(0.5)

            self.play(
                *[
                    Transform(source, target)
                    for source, target in zip(projection_copies, next_context_inputs)
                ],
            )
            self.wait(0.5)
            # Transform keeps the source mobjects on screen.  Retain those
            # actual displayed vectors so later group moves/fades cannot
            # leave their animated copies behind.
            all_context_inputs.append(projection_copies)

        # Phase 6: extend every bidirectional-attention block with context.
        # The contextual features are inputs alongside the token vectors, so
        # extend every bidirectional-attention block to cover them.
        self.play(
            FadeOut(fused_label),
            FadeOut(per_column_features),
            FadeOut(wkv_blocks),
            FadeOut(key_value_labels),
        )
        self.wait(0.5)

        context_inputs = all_context_inputs[0]
        context_left = context_inputs[0].get_left()[0] - 0.18
        biatt_boxes = [attention_layers[index][0] for index in (0, 2, 4)]
        biatt_labels = [attention_layers[index][1] for index in (0, 2, 4)]
        expanded_biatt_boxes = []
        expanded_biatt_labels = []
        for box, label in zip(biatt_boxes, biatt_labels):
            expanded_box = box.copy()
            expanded_box.stretch(
                (box.get_right()[0] - context_left) / box.width,
                dim=0,
            )
            expanded_box.set_x(0.5 * (context_left + box.get_right()[0]))
            expanded_label = label.copy()
            expanded_label.move_to(expanded_box)
            expanded_biatt_boxes.append(expanded_box)
            expanded_biatt_labels.append(expanded_label)
        self.play(
            *[
                Transform(box, expanded_box)
                for box, expanded_box in zip(biatt_boxes, expanded_biatt_boxes)
            ],
            *[
                Transform(label, expanded_label)
                for label, expanded_label in zip(biatt_labels, expanded_biatt_labels)
            ],
        )
        self.wait(0.5)

        kv_cache_label.align_to(biatt_boxes[0], LEFT)
        kv_cache_label.set_y(fox_input[0].get_top()[1] + kv_cache_label.height / 2)

        kv_cache_boxes = VGroup()
        for input_row in [context_inputs, *all_context_inputs[1:]]:
            for feature in input_row:
                box = Rectangle(
                    width=token_w + 0.14,
                    height=0.28,
                    color=GREY_B,
                    stroke_width=2.0,
                )
                box.move_to(feature)
                kv_cache_boxes.add(DashedVMobject(box, num_dashes=16))
        self.play(
            *[Create(box) for box in kv_cache_boxes],
        )
        self.wait(0.5)

        self.play(Write(kv_cache_label))
        self.wait(0.5)

        dflash_citation = VGroup(
            prose("DFlash", font_size=20, color=WHITE),
            prose("[Chen et al. 2026]", font_size=20, color=GREY_B),
        ).arrange(RIGHT, buff=0.12)
        dflash_citation.to_corner(DR, buff=0.25)
        self.play(Write(dflash_citation))
        self.wait(0.5)

        # Phase 7: mask the original right-side diagram and reveal the path table.
        self.play(FadeOut(dflash_citation))
        self.wait(0.5)


        mask_targets = [
            *[head[0] for head in lm_heads],
            fox_input[0],
            *[token[0] for token in mask_inputs],
            *[attention_layers[index][0] for index in (0, 2, 4)],
        ]
        mask_left = min(target.get_left()[0] for target in mask_targets) - 0.08
        mask_right = max(target.get_right()[0] for target in mask_targets) + 0.08
        mask_bottom = min(target.get_bottom()[1] for target in mask_targets) - 0.08
        # Keep the top output-token/probability row visible.  The mask ends
        # just below that row while still covering the LM heads and lower
        # bidirectional-attention/input region.
        mask_top = (
            min(
                min(tok[0].get_bottom()[1] for tok in draft_tokens),
                min(chart.get_bottom()[1] for chart in prob_charts),
            )
            - 0.08
        )
        black_mask = Rectangle(
            width=mask_right - mask_left,
            height=mask_top - mask_bottom,
            color=BLACK,
            stroke_width=0,
        )
        black_mask.set_fill(BLACK, opacity=1.0)
        black_mask.move_to(
            [(mask_left + mask_right) / 2, (mask_bottom + mask_top) / 2, 0]
        )
        self.play(FadeIn(black_mask))
        self.wait(0.5)

        token_x = mask_left - 0.35 + 0.90 * np.arange(4)
        table_x = np.array(output_xs)
        table_top = 1.55
        candidate_ys = [0.80, 0.0, -0.80]
        token_y = 0.0
        teal_tokens = VGroup()
        for x, word in zip(token_x, ["The", "quick", "brown", "fox"]):
            tok = token_box(
                word, color=TEAL, width=0.72, height=0.42, font_size=24, fit_text=False
            )
            tok.move_to([x, token_y, 0])
            tok[0].set_x(x)
            tok[1][0].set_x(x)
            teal_tokens.add(tok)

        pos_labels = VGroup(
            *[
                prose(f"Pos {index}", font_size=24, color=WHITE).move_to(
                    [x, table_top, 0]
                )
                for index, x in enumerate(table_x, start=1)
            ]
        )

        candidate_words = [
            ["jumps", "runs", "leaps"],
            ["fast", "over", "at"],
            ["the", "some", "a"],
            ["some", "lazy", "small"],
            ["fox", "dog", "cat"],
        ]
        purple_tokens = VGroup()
        for x, words in zip(table_x, candidate_words):
            for y, word in zip(candidate_ys, words):
                tok = token_box(
                    word,
                    color=PURPLE,
                    width=0.72,
                    height=0.42,
                    font_size=24,
                    fit_text=False,
                )
                tok.move_to([x, y, 0])
                tok[0].set_x(x)
                tok[1][0].set_x(x)
                purple_tokens.add(tok)

        table_group = VGroup(pos_labels, teal_tokens, purple_tokens)
        table_group.shift(DOWN * table_group.get_center()[1])
        table_group.shift(UP * 1.0)
        self.play(LaggedStart(*[FadeIn(tok) for tok in teal_tokens], lag_ratio=0.25))
        self.wait(0.5)

        teal_prefix_boxes = VGroup(*[tok[0] for tok in teal_tokens])
        prefix_brace_label = BraceLabel(
            teal_prefix_boxes,
            r"\text{Prefix (verified tokens)}",
            brace_direction=UP,
            font_size=24,
            buff=0.06,
        )
        prefix_brace_label.label.shift(DOWN * 0.18)
        self.play(
            Create(prefix_brace_label.brace),
            Write(prefix_brace_label.label),
        )
        self.wait(0.5)

        for column_index, x in enumerate(table_x):
            trail = trail_arrow(
                prob_charts[column_index].get_bottom(),
                pos_labels[column_index].get_top(),
                angle=0,
                color=WHITE,
                stroke_width=3,
                tip_scale=0.10,
                travel_portion=0.68,
                head_hide_until=0.06,
                tip_fade_portion=0.12,
            )
            self.play(trail)
            self.wait(0.5)

            self.play(Write(pos_labels[column_index]))
            self.wait(0.5)

            column_tokens = purple_tokens[3 * column_index : 3 * column_index + 3]
            self.play(
                LaggedStart(*[FadeIn(tok) for tok in column_tokens], lag_ratio=0.5)
            )
            self.wait(0.5)

        paths = [
            [1, 1, 1, 1, 1],
            [2, 1, 2, 3, 3],
            [3, 3, 2, 1, 3],
            [1, 2, 1, 2, 1],
        ]
        for path_index, path in enumerate(paths):
            selected_tokens = [
                purple_tokens[3 * column_index + token_index - 1]
                for column_index, token_index in enumerate(path)
            ]
            path_lines = VGroup()
            path_sources = [teal_tokens[3], *selected_tokens[:-1]]
            path_targets = selected_tokens
            for source, target in zip(path_sources, path_targets):
                path_lines.add(
                    Line(
                        source[0].get_right(),
                        target[0].get_left(),
                        color=YELLOW,
                        stroke_width=3.0,
                    )
                )
            path_lines.set_z_index(2)
            self.play(
                FadeIn(path_lines),
                *[token[0].animate.set_stroke(YELLOW) for token in selected_tokens],
            )
            self.wait(0.5)

            if path_index < len(paths) - 1:
                self.play(
                    FadeOut(path_lines),
                    *[token[0].animate.set_stroke(PURPLE) for token in selected_tokens],
                )
                self.wait(0.5)

        all_path_lines = VGroup()
        first_column = purple_tokens[0:3]
        for target in first_column:
            all_path_lines.add(
                Line(
                    teal_tokens[3][0].get_right(),
                    target[0].get_left(),
                    color=DARK_GRAY,
                    stroke_width=1.0,
                )
            )
        for column_index in range(1, 5):
            previous_column = purple_tokens[3 * (column_index - 1) : 3 * column_index]
            current_column = purple_tokens[3 * column_index : 3 * (column_index + 1)]
            for source in previous_column:
                for target in current_column:
                    all_path_lines.add(
                        Line(
                            source[0].get_right(),
                            target[0].get_left(),
                            color=DARK_GRAY,
                            stroke_width=1.0,
                        )
                    )
        all_path_lines.set_z_index(1)
        self.play(FadeIn(all_path_lines))
        self.wait(0.5)

        # Phase 8: build the pairwise compatibility example beside the table.
        jumps_token = token_box(
            "jumps",
            color=PURPLE,
            width=0.90,
            height=0.46,
            font_size=24,
            fit_text=False,
        )
        jumps_token.move_to([table_x[0], -0.72, 0])
        jumps_token[0].set_x(table_x[0])
        jumps_token[1][0].set_x(table_x[0])
        a_label = prose("a", font_size=28, color=WHITE)
        a_label.next_to(jumps_token, DOWN, buff=0.2)

        stack_x = table_x[0] + 1.35
        stack_tokens = VGroup()
        for y, word in zip([-0.40, -1.10, -1.80], ["fast", "over", "at"]):
            tok = token_box(
                word,
                color=PURPLE,
                width=0.90,
                height=0.46,
                font_size=24,
                fit_text=False,
            )
            tok.move_to([stack_x, y, 0])
            tok[0].set_x(stack_x)
            tok[1][0].set_x(stack_x)
            stack_tokens.add(tok)
        b_label = MathTex("b", font_size=28, color=WHITE)
        b_label.next_to(stack_tokens, DOWN, buff=0.08)

        mapping_group = VGroup(jumps_token, a_label, stack_tokens, b_label)
        mapping_group.shift(LEFT * 2.20 + DOWN * 0.45)
        jumps_token[0].align_to(teal_tokens[1][0], UL)
        jumps_token[1][0].move_to(jumps_token[0])
        jumps_token[0].align_to(fuse_box, UP)
        jumps_token[1][0].move_to(jumps_token[0])
        a_label.next_to(jumps_token[0], DOWN, buff=0.2)
        a_label.move_to(
            [
                jumps_token[0].get_center()[0],
                jumps_token[0].get_bottom()[1] - 0.2 - a_label.height / 2,
                0,
            ]
        )
        stack_tokens.shift(
            UP * (jumps_token[0].get_top()[1] - stack_tokens[0][0].get_top()[1])
        )
        b_label.set_x(stack_tokens.get_x())
        b_label.next_to(stack_tokens[2], DOWN, buff=0.08)
        b_label.set_x(stack_tokens[2].get_center()[0])
        b_label.move_to(
            [stack_tokens[2][0].get_center()[0], b_label.get_center()[1], 0]
        )
        stack_tokens.shift(RIGHT * 1.0)
        b_label.shift(RIGHT * 1.0)
        stack_tokens.align_to(teal_tokens[3][0], LEFT)
        for tok in stack_tokens:
            tok[1][0].set_x(tok[0].get_x())
        jumps_token.shift(LEFT * 0.3)
        a_label.shift(LEFT * 0.3)
        stack_tokens.shift(LEFT * 0.3)
        b_label.shift(LEFT * 0.3)
        stack_tokens.shift(LEFT * 0.5)
        b_label.next_to(stack_tokens[2], DOWN, buff=0.08)
        b_label.set_x(stack_tokens[2].get_center()[0])
        score_x = max(tok[0].get_right()[0] for tok in stack_tokens) + 0.45
        score_labels = VGroup(
            *[
                prose(score, font_size=24, color=WHITE).move_to(
                    [score_x, tok.get_y(), 0]
                )
                for score, tok in zip(["1.5", "1.2", "0.2"], stack_tokens)
            ]
        )
        utility_label = MathTex(r"U_t(b)", font_size=28, color=WHITE)
        utility_label.next_to(score_labels, DOWN, buff=0.12)
        utility_label.set_x(score_x)
        utility_label.set_y(b_label.get_y())
        mapping_group.add(score_labels, utility_label)

        self.play(FadeIn(jumps_token))
        self.wait(0.5)

        self.play(Write(a_label))
        self.wait(0.5)

        self.play(LaggedStart(*[FadeIn(tok) for tok in stack_tokens], lag_ratio=0.5))
        self.wait(0.5)

        self.play(Write(b_label))
        self.wait(0.5)

        self.play(Write(score_labels))
        self.wait(0.5)

        self.play(Write(utility_label))
        self.wait(0.5)

        right_table_x = score_x + 1.20
        right_value_x = right_table_x + 0.92
        right_jumps = token_box(
            "jumps",
            color=PURPLE,
            width=0.90,
            height=0.46,
            font_size=24,
            fit_text=False,
        )
        right_jumps.move_to([right_table_x, stack_tokens[0].get_y() + 0.42, 0])
        right_words = ["fast", "over", "at"]
        right_rows = VGroup()
        for word, row in zip(right_words, stack_tokens):
            dest = token_box(
                word,
                color=PURPLE,
                width=0.90,
                height=0.46,
                font_size=24,
                fit_text=False,
            )
            dest.move_to([right_table_x, row.get_y(), 0])
            right_rows.add(dest)
        for tok in [right_jumps, *right_rows]:
            tok[0].set_x(right_table_x)
            tok[1][0].set_x(right_table_x)
        numeric_values = [0.1, 0.5, -0.2]
        compatibility_trackers = [ValueTracker(value) for value in numeric_values]
        right_values = VGroup(
            *[
                DecimalNumber(
                    value,
                    num_decimal_places=1,
                    include_sign=True,
                    font_size=22,
                    color=RED if value > 0 else BLUE,
                ).move_to([right_value_x, row.get_y(), 0])
                for value, row in zip(numeric_values, right_rows)
            ]
        )
        for label, tracker in zip(right_values, compatibility_trackers):
            label.add_updater(lambda mob, tr=tracker: mob.set_value(tr.get_value()))
        right_table_group = VGroup(right_jumps, right_rows, right_values)
        right_table_group.shift(RIGHT * 1.0)
        right_table_group.shift(
            RIGHT * (pos_labels[1].get_left()[0] - right_table_group.get_left()[0])
        )
        compatibility_label = MathTex(r"C_t(a,b)", font_size=28, color=WHITE)
        compatibility_label.next_to(right_rows[2][0], DOWN, buff=0.2)
        compatibility_label.align_to(right_rows[2][0], LEFT)
        compatibility_label.set_y(utility_label.get_y())
        fast_box = right_rows[0][0]
        right_jumps[0].move_to(
            [
                fast_box.get_right()[0] + right_jumps[0].width / 2,
                fast_box.get_top()[1] + right_jumps[0].height / 2,
                0,
            ]
        )
        right_jumps[1][0].move_to(right_jumps[0])
        mapping_group.add(right_table_group, compatibility_label)
        self.play(
            TransformFromCopy(jumps_token, right_jumps),
            *[
                TransformFromCopy(source, target)
                for source, target in zip(stack_tokens, right_rows)
            ],
        )
        self.wait(0.5)

        for value_label in right_values:
            self.play(Write(value_label))
            self.wait(0.5)

        self.play(Write(compatibility_label))
        self.wait(0.5)

        ram_image = ImageMobject(
            os.path.join(IMAGES_DIR, "ram-memory_noborder.png")
        )
        ram_image.height = 0.85
        ram_image.next_to(right_table_group, RIGHT, buff=0.3)
        self.play(FadeIn(ram_image))
        self.wait(0.5)

        # Phase 9: cycle through candidate triplets and update their scores.
        triplet_specs = [
            (["jumps", "over", "at", "quickly"], [0.3, 0.8, -0.6]),
            (["runs", "toward", "across", "fast"], [0.9, 0.2, -0.4]),
            (["eats", "the", "quickly", "at"], [0.5, 0.7, -0.1]),
            (["flies", "over", "toward", "quickly"], [0.2, 0.9, -0.8]),
            (["walks", "toward", "across", "slowly"], [0.8, 0.4, -0.3]),
            (["looks", "at", "toward", "quickly"], [0.6, 0.1, -0.7]),
            (["drives", "toward", "across", "fast"], [0.4, 0.9, -0.2]),
            (["throws", "the", "toward", "quickly"], [0.7, 0.3, -0.5]),
        ]
        right_token_labels = [
            right_jumps[1][0],
            *[token[1][0] for token in right_rows],
        ]
        all_triplet_specs = triplet_specs + [
            (["jumps", "fast", "over", "at"], numeric_values),
        ]
        current_labels = right_token_labels
        for words, values in all_triplet_specs:
            replacement_labels = [
                prose(word, font_size=24, color=WHITE) for word in words
            ]
            for replacement, current in zip(replacement_labels, current_labels):
                replacement.move_to(current)
            self.play(
                *[FadeOut(current, shift=0.06 * UP) for current in current_labels],
                *[
                    FadeIn(replacement, shift=0.06 * UP)
                    for replacement in replacement_labels
                ],
                *[
                    tracker.animate.set_value(value)
                    for tracker, value in zip(compatibility_trackers, values)
                ],
            )
            self.wait(0.5)

            current_labels = replacement_labels
        compatibility_expanded = MathTex(
            r"C_t(a,b)",
            r"=",
            r"\langle",
            r"A(a)",
            r",",
            r"B(b)",
            r"\rangle",
            font_size=28,
            color=WHITE,
        )
        # [0]=C_t(a,b)  [1]==  [2]=\langle  [3]=A(a)  [4]=,  [5]=B(b)  [6]=\rangle
        compatibility_expanded.align_to(compatibility_label, LEFT)
        compatibility_expanded.set_y(compatibility_label.get_y())
        mapping_group.remove(compatibility_label)
        self.play(TransformMatchingTex(compatibility_label, compatibility_expanded))
        self.wait(0.5)
        mapping_group.add(compatibility_expanded)

        compatibility_contextual = MathTex(
            r"C_t(a,b)",
            r"=",
            r"\langle",
            r"A(a)",
            r"\odot",
            r"H(x_t)",
            r",",
            r"B(b)",
            r"\rangle",
            font_size=28,
            color=WHITE,
        )
        # [0]=C_t(a,b)  [1]==  [2]=\langle  [3]=A(a)  [4]=\odot
        # [5]=H(x_t)  [6]=,  [7]=B(b)  [8]=\rangle
        compatibility_contextual.align_to(compatibility_expanded, LEFT)
        compatibility_contextual.set_y(compatibility_expanded.get_y())
        mapping_group.remove(compatibility_expanded)
        self.play(
            TransformMatchingTex(compatibility_expanded, compatibility_contextual)
        )
        self.wait(0.5)
        mapping_group.add(compatibility_contextual)

        self.play(FadeOut(ram_image))
        self.wait(0.5)

        # Phase 10: expand the compatibility equation and assemble the score.
        score_start = MathTex(r"S_t(a,b)", font_size=26, color=WHITE)
        score_start.next_to(jumps_token[0], UP, buff=0.2)
        score_start.align_to(jumps_token[0], LEFT)
        mapping_group.add(score_start, utility_label, compatibility_contextual)
        self.play(Write(score_start))
        self.wait(0.5)

        score_equals = MathTex("=", font_size=26, color=WHITE)
        score_equals.next_to(score_start, RIGHT, buff=0.12)
        mapping_group.add(score_equals)
        self.play(Write(score_equals))
        self.wait(0.5)

        score_utility = MathTex(r"U_t(b)", font_size=26, color=WHITE)
        score_utility.next_to(score_equals, RIGHT, buff=0.12)
        self.play(TransformFromCopy(utility_label, score_utility, path_arc=PI / 6))
        self.wait(0.5)

        score_plus = MathTex("+", font_size=26, color=WHITE)
        score_plus.next_to(score_utility, RIGHT, buff=0.12)
        mapping_group.add(score_utility, score_plus)
        self.play(Write(score_plus))
        self.wait(0.5)

        score_context = MathTex(r"C_t(a,b)", font_size=26, color=WHITE)
        score_context.next_to(score_plus, RIGHT, buff=0.12)
        mapping_group.add(score_context)
        self.play(
            TransformFromCopy(compatibility_contextual[0], score_context, path_arc=PI / 6)
        )
        self.wait(0.5)

        # Remove all temporary table, equation, and annotation objects.
        mapping_group.remove(
            jumps_token,
            stack_tokens,
            b_label,
            right_table_group,
            compatibility_contextual,
            score_start,
            score_equals,
            score_utility,
            score_plus,
            score_context,
        )
        self.play(
            FadeOut(pos_labels),
            FadeOut(teal_tokens),
            FadeOut(purple_tokens),
            FadeOut(prefix_brace_label.brace),
            FadeOut(prefix_brace_label.label),
            FadeOut(path_lines),
            FadeOut(all_path_lines),
            FadeOut(mapping_group),
            FadeOut(jumps_token),
            FadeOut(stack_tokens),
            FadeOut(b_label),
            FadeOut(right_jumps),
            *[FadeOut(token) for token in right_rows],
            *[FadeOut(value) for value in right_values],
            *[FadeOut(label) for label in current_labels],
            FadeOut(compatibility_contextual),
            FadeOut(score_start),
            FadeOut(score_equals),
            FadeOut(score_utility),
            FadeOut(score_plus),
            FadeOut(score_context),
        )
        self.wait(0.5)

        path_selector_label = prose("Path selector", font_size=26, color=WHITE)
        path_selector_label.next_to(prob_charts, LEFT, buff=0.24)
        self.play(Write(path_selector_label))
        self.wait(0.5)

        self.play(FadeOut(black_mask))
        self.wait(0.5)

        # Keep the first attention/MLP pair together with the cache/input row
        # immediately above its MLP.  The bottom (first-layer) cache and token
        # input rows stay anchored, as do the final hidden states beneath the
        # LM heads.
        retained_attention_layers = VGroup(
            attention_layers[0],
            attention_layers[1],
        )
        stationary_first_context_vectors = all_context_inputs[0]
        stationary_first_cache_boxes = VGroup(*kv_cache_boxes[:3])
        retained_context_vectors = all_context_inputs[1]
        retained_input_vectors = biatt_input_rows[1]
        retained_cache_boxes = VGroup(*kv_cache_boxes[3:6])
        retained_layer_group = VGroup(
            retained_attention_layers,
            retained_context_vectors,
            retained_input_vectors,
            retained_cache_boxes,
        )

        # Capture the original six-layer bounds before anything fades.  The
        # enclosure itself is not drawn until after the retained group moves.
        original_six_layer_diagram = VGroup(
            attention_layers,
            VGroup(*all_context_inputs[1:]),
            VGroup(*biatt_input_rows[1:]),
            VGroup(*kv_cache_boxes[3:]),
            layer_ellipsis,
        )
        retained_block_label = MathTex(r"5 \times", font_size=26, color=WHITE)
        outline_buff = 0.08
        diagram_left = attention_layers[0][0].get_left()[0]
        diagram_right = attention_layers[0][0].get_right()[0]
        diagram_bottom = original_six_layer_diagram.get_bottom()[1] - outline_buff
        diagram_top = original_six_layer_diagram.get_top()[1] + outline_buff
        retained_block_label.move_to(
            [
                diagram_right - outline_buff - retained_block_label.width / 2,
                diagram_bottom + outline_buff + retained_block_label.height / 2,
                0,
            ]
        )
        retained_block_outline = DashedVMobject(
            Rectangle(
                width=diagram_right - diagram_left,
                height=diagram_top - diagram_bottom,
                color=GREY_B,
                stroke_width=2.0,
            ).move_to(
                [
                    0.5 * (diagram_left + diagram_right),
                    0.5 * (diagram_top + diagram_bottom),
                    0,
                ]
            ),
            num_dashes=96,
        )

        # Fade the repeated layers and the uppermost cache/input row as before.
        self.play(
            FadeOut(attention_layers[2]),
            FadeOut(attention_layers[3]),
            FadeOut(attention_layers[4]),
            FadeOut(attention_layers[5]),
            FadeOut(all_context_inputs[2]),
            FadeOut(biatt_input_rows[2]),
            FadeOut(VGroup(*kv_cache_boxes[6:9])),
            FadeOut(layer_ellipsis),
        )
        self.wait(0.5)

        # Move only the retained content to y=0.5.
        retained_move = np.array(
            [0, 0.5 - retained_layer_group.get_center()[1], 0]
        )
        self.play(
            retained_layer_group.animate.shift(retained_move),
        )
        self.wait(0.5)

        # Draw the anchored six-layer enclosure only after the move finishes.
        self.play(Create(retained_block_outline))
        self.wait(0.5)

        self.play(Write(retained_block_label))
        self.wait(0.5)

        quality_label = prose("Quality", font_size=28, color=WHITE)
        quality_label.next_to(retained_cache_boxes, UP, buff=0.22)
        self.play(Write(quality_label))
        self.wait(0.5)

        quality_bar_heights = [0.62, 0.50, 0.38, 0.26, 0.14]
        quality_bars = VGroup()
        for vector, bar_height in zip(retained_input_vectors, quality_bar_heights):
            bar = Rectangle(
                width=0.16,
                height=bar_height,
                color=RED,
                stroke_width=0,
                fill_color=RED,
                fill_opacity=0.9,
            )
            bar.move_to(
                [
                    vector.get_x(),
                    vector.get_top()[1] + 0.08 + bar_height / 2,
                    0,
                ]
            )
            quality_bars.add(bar)
        self.play(
            LaggedStart(
                *[GrowFromEdge(bar, DOWN) for bar in quality_bars],
                lag_ratio=0.12,
            )
        )
        self.wait(0.5)

        self.play(
            FadeOut(quality_label),
            FadeOut(quality_bars),
        )
        self.wait(0.5)

        left_mask_right = fuse_box.get_right()[0] + 0.10
        left_side_mask = Rectangle(
            width=left_mask_right + config.frame_width / 2,
            height=config.frame_height,
            color=BLACK,
            stroke_width=0,
        )
        left_side_mask.set_fill(BLACK, opacity=1.0)
        left_side_mask.move_to(
            [
                0.5 * (-config.frame_width / 2 + left_mask_right),
                0,
                0,
            ]
        )

        left_side_mask.set_z_index(20)
        self.play(FadeIn(left_side_mask))
        self.wait(0.5)

        # Closing trade-off: autoregressive drafting preserves local
        # consistency, while parallel drafting buys speed.  Keep this summary
        # above the left-side mask so it cleanly occupies the released lane.
        table_left = -6.65
        table_right = left_mask_right - 0.28
        header_bottom = 0.62
        speed_bottom = -0.42
        row_label_right = -4.90
        column_split = 0.5 * (row_label_right + table_right)
        table_stroke = 2.0
        icon_height = 0.58
        table_z = 21

        comparison_divider = Line(
            [table_left, header_bottom, 0],
            [table_right, header_bottom, 0],
            color=WHITE,
            stroke_width=table_stroke,
        )
        comparison_divider.set_z_index(table_z)

        ar_header = prose("Autoregressive", font_size=28, color=WHITE)
        ar_header_2 = prose("drafting", font_size=28, color=WHITE)
        ar_header = VGroup(ar_header, ar_header_2).arrange(
            DOWN, buff=0.06, aligned_edge=LEFT
        )
        ar_header.move_to([(row_label_right + column_split) / 2, 1.03, 0])
        parallel_header = prose("Parallel", font_size=28, color=WHITE)
        parallel_header_2 = prose("drafting", font_size=28, color=WHITE)
        parallel_header = VGroup(parallel_header, parallel_header_2).arrange(
            DOWN, buff=0.06, aligned_edge=LEFT
        )
        parallel_header.move_to([(column_split + table_right) / 2, 1.03, 0])
        speed_label = prose("Speed", font_size=30, color=WHITE)
        speed_label.move_to([table_left, (header_bottom + speed_bottom) / 2, 0], aligned_edge=LEFT)
        consistency_label = VGroup(
            prose("Local", font_size=28, color=WHITE),
            prose("consistency", font_size=28, color=WHITE),
        ).arrange(DOWN, buff=0.05, aligned_edge=LEFT)
        consistency_label.move_to([table_left, -0.94, 0], aligned_edge=LEFT)
        header_labels = VGroup(ar_header, parallel_header)
        row_labels = VGroup(speed_label, consistency_label)
        header_labels.set_z_index(table_z)
        row_labels.set_z_index(table_z)

        icon_path = os.path.join(IMAGES_DIR, "{}")
        ar_speed_bad = ImageMobject(icon_path.format("bad.png")).set_height(icon_height)
        parallel_speed_good = ImageMobject(icon_path.format("good.png")).set_height(icon_height)
        ar_consistency_good = ImageMobject(icon_path.format("good.png")).set_height(icon_height)
        parallel_consistency_bad = ImageMobject(icon_path.format("bad.png")).set_height(icon_height)
        comparison_icons = Group(
            ar_speed_bad,
            parallel_speed_good,
            ar_consistency_good,
            parallel_consistency_bad,
        )
        for icon, x, y in zip(
            comparison_icons,
            [(row_label_right + column_split) / 2, (column_split + table_right) / 2] * 2,
            [(header_bottom + speed_bottom) / 2] * 2 + [-0.94] * 2,
        ):
            icon.move_to([x, y, 0])
            icon.set_z_index(table_z)

        comparison_content = Group(
            comparison_divider,
            header_labels,
            row_labels,
            comparison_icons,
        )
        comparison_content.shift(LEFT * 0.20 + UP * 1.85)

        self.play(
            Create(comparison_divider),
            Write(header_labels),
        )
        self.wait(0.5)

        self.play(Write(speed_label))
        self.wait(0.5)

        self.play(FadeIn(parallel_speed_good))
        self.wait(0.5)

        self.play(FadeIn(ar_speed_bad))
        self.wait(0.5)

        self.play(Write(consistency_label))
        self.wait(0.5)

        self.play(FadeIn(ar_consistency_good))
        self.wait(0.5)

        self.play(FadeIn(parallel_consistency_bad))
        self.wait(0.5)

        parallel_bad_outline = SurroundingRectangle(
            parallel_consistency_bad, color=YELLOW, buff=0.10, stroke_width=4
        )
        parallel_bad_outline.set_z_index(table_z + 1)
        self.play(
            ShowPassingFlash(parallel_bad_outline, time_width=0.30),
        )
        self.wait(0.5)

        # Recall falls with distance from the verified prefix.  The compact
        # comparison grows one row at a time before the closing thought beat.
        recall_left = comparison_content.get_left()[0]
        recall_header_y = comparison_content.get_bottom()[1] - 0.38
        recall_row_ys = [recall_header_y - 0.54, recall_header_y - 1.12]
        recall_column_xs = [recall_left + 2.35, recall_left + 3.82]
        recall_bar_width = 1.05
        recall_bar_height = 0.16
        recall_z = table_z

        position_headers = VGroup(
            prose("Position 0", font_size=24, color=WHITE),
            prose("Position 6", font_size=24, color=WHITE),
        )
        for header, x in zip(position_headers, recall_column_xs):
            header.move_to([x, recall_header_y, 0])
        recall_divider = Line(
            [recall_left, recall_header_y - 0.22, 0],
            [recall_left + 4.48, recall_header_y - 0.22, 0],
            color=WHITE,
            stroke_width=1.8,
        )
        recall_row_labels = VGroup(
            prose("Top-1 recall", font_size=24, color=WHITE),
            prose("Top-16 recall", font_size=24, color=WHITE),
        )
        for label, y in zip(recall_row_labels, recall_row_ys):
            label.move_to([recall_left, y, 0], aligned_edge=LEFT)

        recall_values = [[85.4, 72.9], [99.5, 87.8]]
        recall_colors = [BLUE, PURPLE]
        recall_backgrounds = []
        recall_fills = []
        recall_value_labels = []
        for row_y, values in zip(recall_row_ys, recall_values):
            row_backgrounds = VGroup()
            row_fills = VGroup()
            row_value_labels = VGroup()
            for x, value, color in zip(recall_column_xs, values, recall_colors):
                background = RoundedRectangle(
                    width=recall_bar_width,
                    height=recall_bar_height,
                    corner_radius=0.04,
                    color=GREY_B,
                    stroke_width=1.4,
                )
                background.set_fill(GREY_B, opacity=0.25)
                background.move_to([x, row_y, 0])
                fill = RoundedRectangle(
                    width=recall_bar_width * value / 100,
                    height=recall_bar_height,
                    corner_radius=0.04,
                    color=color,
                    stroke_width=0,
                )
                fill.set_fill(color, opacity=0.9)
                fill.align_to(background, LEFT)
                fill.set_y(background.get_y())
                value_label = MathTex(
                    rf"{value:.1f}\%", font_size=20, color=WHITE
                )
                value_label.next_to(background, DOWN, buff=0.07)
                row_backgrounds.add(background)
                row_fills.add(fill)
                row_value_labels.add(value_label)
            recall_backgrounds.append(row_backgrounds)
            recall_fills.append(row_fills)
            recall_value_labels.append(row_value_labels)

        recall_table = VGroup(
            position_headers,
            recall_divider,
            recall_row_labels,
            *recall_backgrounds,
            *recall_fills,
            *recall_value_labels,
        )
        recall_table.set_z_index(recall_z)

        self.play(Write(position_headers), Create(recall_divider))
        self.wait(0.5)

        for label, backgrounds, fills, values in zip(
            recall_row_labels,
            recall_backgrounds,
            recall_fills,
            recall_value_labels,
        ):
            self.play(Write(label), FadeIn(backgrounds))
            self.wait(0.5)
            self.play(
                *[GrowFromEdge(fill, LEFT) for fill in fills],
                Write(values),
            )
            self.wait(0.5)

        thinking_icon = ImageMobject(os.path.join(IMAGES_DIR, "thinking.png"))
        thinking_icon.height = 1.15
        thinking_icon.next_to(recall_table, DOWN, buff=0.32)
        thinking_icon.set_x(recall_table.get_center()[0])
        thinking_icon.set_z_index(table_z + 1)
        self.play(GrowFromCenter(thinking_icon))
        self.wait(0.5)

        # Re-add the comparison after the image reveal so the high-z icon
        # cannot replace the existing comparison layer during its transform.
        self.add(
            comparison_divider,
            header_labels,
            speed_label,
            consistency_label,
            comparison_icons,
            recall_table,
        )

        right_outline_flash = retained_block_outline.copy()
        right_outline_flash.set_color(YELLOW)
        right_outline_flash.set_stroke(width=3.5)
        right_outline_flash.set_z_index(table_z + 1)
        self.play(
            ShowPassingFlash(
                right_outline_flash,
                time_width=0.70,
            )
        )
        self.wait(0.5)

        # Hold the right-side diagram alongside the trade-off table.

        # Clear the temporary upper-left comparison, position-decay table,
        # and thinking image before continuing with the main diagram.
        self.play(
            FadeOut(comparison_content),
            FadeOut(recall_table),
            FadeOut(thinking_icon),
        )
        self.wait(0.5)

        # Expand the retained pair into the depth-wise-convolution stack:
        # top-to-bottom, Conv / MLP / Conv / Attention / Conv.
        cache_vector_group = VGroup(
            retained_cache_boxes,
            retained_context_vectors,
            retained_input_vectors,
        )
        stack_bottom = retained_block_label.get_top()[1] + 0.10 + layer_h / 2
        stack_top = cache_vector_group.get_top()[1] - 0.5 - layer_h / 2
        stack_ys = np.linspace(stack_bottom, stack_top, 5)

        self.play(
            attention_layers[0].animate.shift(
                UP * (stack_ys[1] - attention_layers[0].get_center()[1])
            ),
            attention_layers[1].animate.shift(
                UP * (stack_ys[3] - attention_layers[1].get_center()[1])
            ),
        )
        self.wait(0.5)

        mlp_box = attention_layers[1][0]
        stack_x = mlp_box.get_right()[0] - mlp_box.width / 2

        conv_boxes = VGroup()
        conv_labels = VGroup()
        for y in (stack_ys[0], stack_ys[2], stack_ys[4]):
            conv_box = RoundedRectangle(
                width=attention_layers[1][0].width,
                height=attention_layers[1][0].height,
                corner_radius=0.07,
                color=GOLD,
                stroke_width=2.4,
            )
            conv_box.set_fill(GOLD, opacity=0.16)
            conv_box.move_to([stack_x, y, 0])
            conv_box.align_to(mlp_box, RIGHT)
            conv_boxes.add(conv_box)

            conv_label = prose("Depthwise Convolution", font_size=20, color=WHITE)
            conv_label.move_to(conv_box)
            conv_labels.add(conv_label)

        self.play(FadeIn(conv_boxes, shift=0.10 * UP))
        self.wait(0.5)

        self.play(*[Write(label) for label in conv_labels])
        self.wait(0.5)

        right_diagram = VGroup(
            draft_tokens,
            draft_arrows,
            prob_charts,
            prob_arrows,
            path_selector_label,
            lm_heads,
            head_arrows,
            hidden_states,
            hidden_arrows,
            retained_block_outline,
            retained_block_label,
            retained_layer_group,
            conv_boxes,
            conv_labels,
            embeddings,
            token_embed_arrows,
            fox_input,
            mask_inputs,
            stationary_first_context_vectors,
            stationary_first_cache_boxes,
            kv_cache_label,
        )
        self.play(right_diagram.animate.to_edge(RIGHT, buff=0.2))
        self.wait(0.5)

        # Build a left-side depthwise-convolution module from four input
        # vectors. Keep the leftmost column where it is and tighten the
        # remaining pitch, still clearing the dashed 5x block by 0.2.
        source_vectors = list(embeddings[:4])
        source_pitch = source_vectors[1].get_x() - source_vectors[0].get_x()
        left_x0 = -4.07 - 1.5 * 1.80 * source_pitch
        vector_width = source_vectors[0].width
        max_right_x = (
            retained_block_outline.get_left()[0] - 0.2 - vector_width / 2
        )
        vector_spacing = min(2.00 * source_pitch, (max_right_x - left_x0) / 3)
        left_xs = [left_x0 + i * vector_spacing for i in range(4)]
        vector_center_y = 0.0
        vector_gap = 2.00
        bottom_y = vector_center_y - vector_gap / 2 - 1.0
        top_y = vector_center_y + vector_gap / 2 + 1.0

        bottom_vectors = VGroup()
        top_vectors = VGroup()
        for source_vector, x in zip(source_vectors, left_xs):
            bottom_vectors.add(source_vector.copy().move_to([x, bottom_y, 0]))
            top_vectors.add(source_vector.copy().move_to([x, top_y, 0]))
        vector_pair = VGroup(bottom_vectors, top_vectors)
        vector_shift_y = (-config.frame_height / 2 + 1.0) - vector_pair.get_bottom()[1]
        vector_pair.shift([0, vector_shift_y, 0])
        bottom_y += vector_shift_y
        top_y += vector_shift_y
        bottom_vectors.shift(UP)
        bottom_y += 1.0
        bottom_vectors.set_z_index(21)
        top_vectors.set_z_index(21)

        self.play(
            *[
                TransformFromCopy(source, target)
                for source, target in zip(source_vectors, bottom_vectors)
            ]
        )
        self.wait(0.5)

        self.play(FadeIn(top_vectors, shift=0.10 * DOWN))
        self.wait(0.5)

        depthwise_box = RoundedRectangle(
            width=left_xs[-1] - left_xs[0] + source_vectors[0].width + 0.30,
            height=top_y - bottom_y - 0.50,
            corner_radius=0.12,
            color=GOLD,
            stroke_width=2.4,
        )
        depthwise_box.set_fill(GOLD, opacity=0.16)
        depthwise_box.move_to(
            [
                0.5 * (left_xs[0] + left_xs[-1]),
                0.5 * (bottom_y + top_y),
                0,
            ]
        )
        depthwise_box.set_z_index(21)
        depthwise_label = prose(
            "Depthwise Convolution", font_size=32, color=WHITE
        )
        depthwise_label.move_to(depthwise_box)
        depthwise_label.set_z_index(22)

        self.play(TransformFromCopy(conv_boxes[0], depthwise_box))
        self.wait(0.5)

        self.play(Write(depthwise_label))
        self.wait(0.5)

        input_labels = VGroup(
            *[
                MathTex(rf"x_{index}", font_size=26, color=WHITE)
                for index in range(4)
            ]
        )
        for label, vector in zip(input_labels, bottom_vectors):
            label.next_to(vector, DOWN, buff=0.14)
        input_labels.set_z_index(22)
        self.play(*[Write(label) for label in input_labels])
        self.wait(0.5)

        verified_label = prose("(verified)", font_size=20, color=WHITE)
        verified_label.next_to(input_labels[0], DOWN, buff=0.10)
        verified_label.set_z_index(22)
        self.play(Write(verified_label))
        self.wait(0.5)

        output_labels = VGroup(
            *[
                MathTex(rf"y_{index}", font_size=26, color=WHITE)
                for index in range(4)
            ]
        )
        for label, vector in zip(output_labels, top_vectors):
            label.next_to(vector, UP, buff=0.14)
        output_labels.set_z_index(22)
        self.play(*[Write(label) for label in output_labels])
        self.wait(0.5)

        self.play(
            FadeOut(depthwise_box),
            FadeOut(depthwise_label),
        )
        self.wait(0.5)

        # Apply the graph in place, one output position at a time.  Position 0
        # has no preceding token and is intentionally skipped.
        left_conv_diagram = VGroup(
            bottom_vectors,
            top_vectors,
            input_labels,
            verified_label,
            output_labels,
        )
        for position in (1, 2, 3):
            previous_vector = bottom_vectors[position - 1]
            current_vector = bottom_vectors[position]
            output_vector = top_vectors[position]
            graph_y = 0.5 * (bottom_y + top_y)

            odot_previous = MathTex(r"\odot", font_size=42, color=WHITE)
            odot_current = MathTex(r"\odot", font_size=42, color=WHITE)
            odot_previous.move_to(
                [previous_vector.get_x() + 0.52, graph_y, 0]
            )
            odot_current.move_to(
                [current_vector.get_x() - 0.52, graph_y, 0]
            )
            odot_previous.set_z_index(22)
            odot_current.set_z_index(22)

            k1_label = MathTex(r"k_1", font_size=28, color=GOLD)
            k0_label = MathTex(r"k_0", font_size=28, color=GOLD)
            k1_label.next_to(odot_previous, LEFT, buff=0.16)
            k0_label.next_to(odot_current, LEFT, buff=0.16)
            k1_label.shift(DOWN * 0.50 + RIGHT * 0.08)
            k0_label.shift(DOWN * 0.50 + RIGHT * 0.08)
            k1_label.set_z_index(22)
            k0_label.set_z_index(22)

            kernel_arrows = VGroup(
                Arrow(
                    k1_label.get_right(),
                    odot_previous.get_left(),
                    color=GOLD,
                    stroke_width=2.4,
                    buff=0.03,
                    max_tip_length_to_length_ratio=0.18,
                ),
                Arrow(
                    k0_label.get_right(),
                    odot_current.get_left(),
                    color=GOLD,
                    stroke_width=2.4,
                    buff=0.03,
                    max_tip_length_to_length_ratio=0.18,
                ),
            )
            kernel_arrows.set_z_index(21)

            plus_box = Circle(
                radius=0.5 * max(odot_previous.height, odot_current.height),
                color=WHITE,
                stroke_width=2.4,
            )
            plus_box.set_fill(BLACK, opacity=1.0)
            plus_box.move_to(
                [
                    output_vector.get_x(),
                    output_vector.get_bottom()[1] - 0.40 - plus_box.height / 2,
                    0,
                ]
            )
            plus_icon = MathTex(r"+", font_size=32, color=WHITE).move_to(plus_box)
            plus_box.set_z_index(21)
            plus_icon.set_z_index(22)

            elbow_tip_kw = dict(
                color=WHITE,
                stroke_width=2.4,
                tip_length=0.10,
                max_tip_length_to_length_ratio=0.15,
            )
            # Jog near the source vectors so the final vertical into each
            # odot is long enough for a 0.15-ratio tip to stay visible.
            previous_jog_y = previous_vector.get_top()[1] + 0.22
            current_jog_y = current_vector.get_top()[1] + 0.22
            input_arrows = VGroup(
                rounded_elbow(
                    [
                        previous_vector.get_top(),
                        np.array([previous_vector.get_x(), previous_jog_y, 0]),
                        np.array([odot_previous.get_x(), previous_jog_y, 0]),
                        odot_previous.get_bottom() + 0.04 * DOWN,
                    ],
                    radius=0.10,
                    **elbow_tip_kw,
                ),
                rounded_elbow(
                    [
                        current_vector.get_top(),
                        np.array([current_vector.get_x(), current_jog_y, 0]),
                        np.array([odot_current.get_x(), current_jog_y, 0]),
                        odot_current.get_bottom() + 0.04 * DOWN,
                    ],
                    radius=0.10,
                    **elbow_tip_kw,
                ),
            )
            input_arrows.set_z_index(21)
            combine_arrows = VGroup(
                rounded_elbow(
                    [
                        odot_previous.get_top(),
                        np.array([
                            odot_previous.get_x(),
                            plus_box.get_y(),
                            0,
                        ]),
                        plus_box.get_left(),
                    ],
                    radius=0.12,
                    **elbow_tip_kw,
                ),
                rounded_elbow(
                    [
                        odot_current.get_right(),
                        np.array([
                            plus_box.get_x(),
                            odot_current.get_right()[1],
                            0,
                        ]),
                        plus_box.get_bottom(),
                    ],
                    radius=0.12,
                    **elbow_tip_kw,
                ),
            )
            combine_arrows.set_z_index(21)
            output_arrow = Arrow(
                plus_box.get_top(),
                output_vector.get_bottom(),
                color=WHITE,
                **{**ARROW_KW, "buff": 0.08, "max_tip_length_to_length_ratio": 0.15},
            )
            output_arrow.set_z_index(21)

            self.play(
                *[Create(arrow) for arrow in input_arrows],
                *[Create(arrow) for arrow in kernel_arrows],
                Write(odot_previous),
                Write(odot_current),
                Write(k1_label),
                Write(k0_label),
            )
            self.wait(0.5)

            self.play(
                FadeIn(plus_box),
                Write(plus_icon),
            )
            self.wait(0.5)

            self.play(
                *[Create(path) for path in combine_arrows],
            )
            self.wait(0.5)

            self.play(Create(output_arrow), Indicate(output_vector, color=GOLD))
            self.wait(0.5)

            left_conv_diagram.add(
                odot_previous,
                odot_current,
                k1_label,
                k0_label,
                kernel_arrows,
                plus_box,
                plus_icon,
                input_arrows,
                combine_arrows,
                output_arrow,
            )

        equations = VGroup(
            MathTex(r"y_0 = x_0", font_size=30, color=WHITE),
            # [0]=y_i=  [1]=k_0  [2]=odot x_i+  [3]=k_1  [4]=odot x_{i-1}
            MathTex(
                r"y_1 =", r"k_0", r"\odot x_1 +", r"k_1", r"\odot x_0",
                font_size=30,
                color=WHITE,
            ),
            MathTex(
                r"y_2 =", r"k_0", r"\odot x_2 +", r"k_1", r"\odot x_1",
                font_size=30,
                color=WHITE,
            ),
            MathTex(
                r"y_3 =", r"k_0", r"\odot x_3 +", r"k_1", r"\odot x_2",
                font_size=30,
                color=WHITE,
            ),
            # [0]=y_t=  [1]=k_0  [2]=odot x_t+  [3]=k_1  [4]=odot x_{t-1}
            MathTex(
                r"y_t =", r"k_0", r"\odot x_t +", r"k_1", r"\odot x_{t-1}",
                font_size=30,
                color=WHITE,
            ),
        ).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        for equation in equations[1:]:
            equation[1].set_color(GOLD)
            equation[3].set_color(GOLD)
        equations.to_corner(UL, buff=0.35)
        equations.set_z_index(22)
        self.play(*[Write(equation) for equation in equations[:4]])
        self.wait(0.5)
        self.play(Write(equations[4]))
        self.wait(0.5)

        # [0]=y_i=  [1]=k_{i,0}  [2]=odot x_i+  [3]=k_{i,1}  [4]=odot x_{i-1}
        indexed_equations = VGroup(
            MathTex(
                r"y_1 =", r"k_{1,0}", r"\odot x_1 +", r"k_{1,1}", r"\odot x_0",
                font_size=30,
                color=WHITE,
            ),
            MathTex(
                r"y_2 =", r"k_{2,0}", r"\odot x_2 +", r"k_{2,1}", r"\odot x_1",
                font_size=30,
                color=WHITE,
            ),
            MathTex(
                r"y_3 =", r"k_{3,0}", r"\odot x_3 +", r"k_{3,1}", r"\odot x_2",
                font_size=30,
                color=WHITE,
            ),
            MathTex(
                r"y_t =", r"k_{t,0}", r"\odot x_t +", r"k_{t,1}", r"\odot x_{t-1}",
                font_size=30,
                color=WHITE,
            ),
        )
        for src, dst in zip(equations[1:], indexed_equations):
            dst[1].set_color(GOLD)
            dst[3].set_color(GOLD)
            dst.move_to(src).align_to(src, LEFT)
            dst.set_z_index(22)
        self.play(
            *[
                TransformMatchingTex(src, dst)
                for src, dst in zip(equations[1:], indexed_equations)
            ]
        )
        self.wait(0.5)

        # [0]=k_{t,i}  [1]==  [2]=k_i  [3]=+  [4]=u/v(x_t)
        kernel_defs = VGroup(
            MathTex(
                r"k_{t,0}", r"=", r"k_0", r"+", r"u(x_t)",
                font_size=30,
                color=WHITE,
            ),
            MathTex(
                r"k_{t,1}", r"=", r"k_1", r"+", r"v(x_t)",
                font_size=30,
                color=WHITE,
            ),
        ).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        for definition in kernel_defs:
            definition[0].set_color(GOLD)
            definition[2].set_color(GOLD)
        kernel_defs.next_to(
            VGroup(equations[0], indexed_equations), RIGHT, buff=0.50
        )
        kernel_defs.set_z_index(22)
        self.play(*[Write(definition) for definition in kernel_defs])
        self.wait(0.5)

        self.play(
            FadeOut(left_conv_diagram),
            FadeOut(equations[0]),
            FadeOut(indexed_equations),
            FadeOut(kernel_defs),
        )
        self.wait(0.5)

        self.play(FadeOut(left_side_mask))
        self.wait(0.5)

        dflash2_citation = VGroup(
            prose("DFlash2", font_size=20, color=WHITE),
            prose("[Inco AI 2026]", font_size=20, color=GREY_B),
        ).arrange(RIGHT, buff=0.12)
        dflash2_citation.to_corner(DR, buff=0.25)
        dflash2_citation.set_z_index(22)
        self.play(Write(dflash2_citation))
        self.wait(0.5)


# ════════════════════════════════════════════════════════════════════
# ACT 6 — OUTRO (one row per method)
# ════════════════════════════════════════════════════════════════════


class Act6Outro(SectionScene):
    """Recap of the methods in the video, then the closing claim.

    This scene starts clean: Act 5 ends on the DFlash-2 diagram, and the
    editor cut to a table is the recap beat, not a continuation of that
    architecture.
    """

    def construct(self):
        # ── Geometry constants ──────────────────────────────────────
        EDGE_BUFF = 0.40
        NAME_X = -5.05
        NAME_FONT = 40
        IDEA_FONT = 32
        ICON_HEIGHT = 1.12
        ICON_EDGE_BUFF = 0.50
        TITLE_TEXT_BUFF = 0.40

        recap_spec = [
            (
                "Speculative decoding",
                "Cheap draft; one target pass verifies many",
                BLUE,
                "verified.png",
            ),
            (
                "Draft trees",
                "Several branches, verified in one pass",
                GOLD,
                "decision.png",
            ),
            (
                "Medusa",
                "Heads on the target; no second model",
                ORANGE,
                "myth.png",
            ),
            (
                "Multi-token training",
                "Lookahead trained into the model",
                GREEN,
                "forecasting.png",
            ),
            (
                "EAGLE 1-3",
                "Feature drafts, dynamic trees, multi-level features",
                TEAL,
                "process-flow.png",
            ),
            (
                "DFlash 1 and 2",
                "Parallel block draft, path selector and local mixing",
                PURPLE,
                "lightning-bolt.png",
            ),
        ]

        n_rows = len(recap_spec)
        slot = (config.frame_height - 2 * EDGE_BUFF) / n_rows
        row_ys = [
            config.frame_height / 2 - EDGE_BUFF - slot / 2 - i * slot
            for i in range(n_rows)
        ]

        recap_rows = Group()
        row_names = []
        row_ideas = []
        row_icons = []
        for row_y, (name_text, idea_text, name_color, icon_file) in zip(row_ys, recap_spec):
            row_name = MathTex(
                r"\textbf{" + name_text + r"}", font_size=NAME_FONT, color=name_color
            )
            row_name.align_to([NAME_X, 0, 0], LEFT)
            row_name.set_y(row_y)
            row_idea = prose(idea_text, font_size=IDEA_FONT, color=WHITE)
            row_idea.set_y(row_y)
            row_icon = ImageMobject(os.path.join(IMAGES_DIR, icon_file))
            row_icon.height = ICON_HEIGHT
            row_icon.to_edge(LEFT, buff=ICON_EDGE_BUFF)
            row_icon.set_y(row_y)
            if icon_file == "decision.png":
                row_icon.set_color(WHITE)
            row_names.append(row_name)
            row_ideas.append(row_idea)
            row_icons.append(row_icon)

        idea_left = max(name.get_right()[0] for name in row_names) + TITLE_TEXT_BUFF
        for row_idea in row_ideas:
            row_idea.align_to([idea_left, 0, 0], LEFT)

        for row_name, row_icon, row_idea in zip(row_names, row_icons, row_ideas):
            recap_rows.add(Group(row_name, row_icon, row_idea))

        for recap_row in recap_rows:
            self.play(FadeIn(recap_row, shift=0.12 * UP))
            self.wait(0.5)
