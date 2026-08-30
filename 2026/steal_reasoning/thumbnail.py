"""YouTube thumbnails for `Two API Calls Unlocked AI's Encrypted Reasoning`.

Three candidates, all Computer Modern on black, all built from the live film's own
helpers so the thumbnail and the video are visibly the same object:

    ThumbnailA  the asymmetric siblings -- one sealed trace, two models, two outcomes
    ThumbnailB  the seal leaks -- one padlock, intact, with the trace pouring past it
                RETIRED under this title; see below
    ThumbnailC  the breach -- a wall of ciphertext with a hole cut in its right side,
                and the reasoning coming out through the hole, large enough to read

THE TITLE NAMES THE RESULT; THE THUMBNAIL NAMES THE TRICK. The title spends itself on
what happened -- two calls, and the envelope came open -- and says nothing about how,
so the image owes the viewer the missing half and no word of the title appears here.
A answers with the one picture the film is built around: two networks drawn
identically, differing only in colour and name, handed the same sealed blob, and only
one of them keeps it shut. `ASK THE SMALL ONE` is the instruction the title implies
and withholds.

── ThumbnailB is retired under this title ────────────────────────────────────────
It is kept, and it still renders, because it was right under the PREVIOUS title,
`Encrypted Reasoning Isn't Hidden`: there the shut padlock WAS the paradox the words
stated, and image and title said one thing together. Against `Unlocked` it says the
opposite. A browse-feed impression is about a quarter of a second -- long enough to
see a closed padlock beside the word `Unlocked`, nowhere near long enough to work out
that the lock held and the contents escaped anyway. That is a contradiction at a
glance, not a hook. If the title ever goes back to stating the paradox, so does B.

── What ThumbnailC is for ────────────────────────────────────────────────────────
C is B's subject with A's argument, and it exists because a fourth sketch -- drawn by
hand outside this file, a locked capsule with six bullet lines fanning off its right
edge -- failed in three ways worth writing down, since every one of them is easy to
draw again:

  1. SIX LINES OF REASONING AT SIX LINES' SIZE ARE NOT REASONING, THEY ARE LINT. The
     payoff of every version of this image is that a human can read a machine's
     private thought. At 320 px those six lines had a cap height near 5 px. The
     thumbnail's whole argument was the one thing in it nobody could see. C spends the
     same ink on THREE lines at more than twice the size and asserts the floor.
  2. LINES FANNING OFF AN EDGE READ AS A FIGURE CALLOUT, NOT AS A LEAK -- six leaders
     converging on one point is the grammar of "here are six facts about this box",
     and the box in that sketch was intact. Nothing had failed. So C cuts a real hole
     in the wall (`opening`) and starts the trace INSIDE it.
  3. A PADLOCK STANDING ON TOP OF THE CIPHERTEXT HAS NO SILHOUETTE. Laid over the
     field, the glyph read as a z-order bug: text showing through the shackle, body
     clipping lines mid-word. The lock keeps its own clean black here, seated beside
     the field inside the capsule, which is also what `make_seal` does for A.

C also drops the four objects that sketch spent on mechanism -- two API gears, two
circled numerals, two arrows -- because "two calls" is unreadable at browse scale and
is what the TITLE already says. See the read-size ceiling in `check_thumbnail_c` for
the one rule this whole file was missing.

Render (stills only, no video):

    /opt/anaconda3/bin/manim -s -r 1920,1080 --disable_caching thumbnail.py ThumbnailA
    /opt/anaconda3/bin/manim -s -r 1920,1080 --disable_caching thumbnail.py ThumbnailB
    /opt/anaconda3/bin/manim -s -r 1920,1080 --disable_caching thumbnail.py ThumbnailC

MUST BE RUN FROM THE PROJECT DIRECTORY. `icon()` resolves ICON_DIR against the cwd,
not against __file__ -- see the guard below. Stills land in media/images/thumbnail/
and OVERWRITE per scene name, so copy out to thumbnail_A.png / thumbnail_B.png /
thumbnail_C.png.

Layout is measured, not eyeballed: `python thumbnail.py` runs the clearance harness
and prints every gap in scene units and px without rendering anything.

── One deliberate break from the film's colour contract ──────────────────────────
In the video the decoded trace is GREEN, because it is the `text` field that is
green and not what happens to be travelling down it (CLAUDE.md, "Color contract").
Here it is BLUE. A thumbnail viewer has not learned that contract and never will --
they have one second and no narration. To them BLUE-as-hidden-reasoning is legible
on sight, carried by every other frame they have seen of the series, while GREEN
means nothing at all. The thumbnail advertises the film; it does not live inside its
semantics. This is the only place in the project where that swap is correct.
"""

import os

import numpy as np
from manim import *

# Importing the film also installs its LaTeX preamble (T1 + textcomp), which is what
# makes \textquotedbl and \texttt straight quotes work in the cipher line below.
from steal_reasoning import (
    ICON_DIR,
    code_lines,
    fit_stroke,
    icon,
    model_block,
    padlock_glyph,
)

assert os.path.isdir(ICON_DIR), (
    f"ICON_DIR={ICON_DIR!r} does not resolve from {os.getcwd()!r} -- run manim from "
    f"the project directory, the same constraint the film's scenes are under"
)

REFUSE_ICON_FILE = "refuse.png"


# ── Read size ─────────────────────────────────────────────────────────────────
# Everything below is sized to survive 320x180 in the browse feed, which is 1/6
# scale: one scene unit is 22.5 px there against 135 px at full size. Nothing may
# rely on a detail thinner than about 3 px at that scale.
PX_PER_UNIT = 1920 / config.frame_width          # 135.0
BROWSE_SCALE = 320 / 1920

# The duration stamp is burned into the bottom-right corner by YouTube itself.
# Fractions of the frame, generous: nothing load-bearing may land inside.
STAMP_KEEP_CLEAR_W = 0.13
STAMP_KEEP_CLEAR_H = 0.11

# ── Read size, asserted ───────────────────────────────────────────────────────
# The comment above ("nothing may rely on a detail thinner than about 3 px") was the
# rule this file stated and never checked, and the fourth sketch broke it with six
# lines of body copy at a ~5 px cap height. These two numbers make it checkable, and
# they are a PAIR: on this image one block of text must be read at browse scale and
# another must not, so a floor alone would pass a frame where the ciphertext is just
# as legible as the trace and the distinction the picture rests on is gone.
#
# Both are measured as the height of a rendered line's bounding box, which for these
# monospace lines is cap height plus whatever descender the line happens to contain --
# a proxy, deliberately conservative, and consistent between the two ends.
READ_FLOOR_PX = 11.0    # a line meant to be READ at 320 px. The retired sketch's
                        # trace sat near 5; ThumbnailA's, which is explicitly only
                        # meant to register as a KIND of text, sits near 8.
READ_TEXTURE_PX = 8.0   # a line meant to stay TEXTURE at 320 px: dense enough to say
                        # "encrypted" and never enough to invite reading


# ── Type ──────────────────────────────────────────────────────────────────────
# Far larger than anything in the film -- FS_TITLE, the biggest thing in the video
# at 76, would be caption-sized here.
# FS_HEADLINE is capped by WIDTH, not by the vertical budget, and the binding edge is
# the DURATION STAMP rather than the frame. At 128 the four words ran 13.76 of the
# frame's 14.22 units -- 31 px of air either side, which reads as type that overran
# rather than type that is large. At 96 they cleared the frame comfortably and still
# put the final "E" of ONE 4 px inside the stamp's corner. Bold (see make_headline)
# then widened it ~8% again. 82 with a tightened word buff lands at ~10.2 units (72%
# of the frame), clearing the stamp by 22 px, and buys back the vertical the outcome
# row needed above it. Since the headline is centred, this caps both sides equally:
# the usable width is 2 * 5.26 = 10.52 units, and every 4 pt of type costs ~0.47.
FS_HEADLINE = 82
FS_TRACE = 46       # the decoded reasoning, ThumbnailA's right column
FS_TRACE_WIDE = 62  # ThumbnailB's, which is the subject of its frame rather than one
                    # column of it, and carries four lines instead of seven. Sized to
                    # reach across the space the lock leaves rather than to match A --
                    # at 54 the block stopped 1.8 units short of the right edge.
FS_CIPHER = 42      # the ciphertext inside the seal

# ThumbnailC runs two sizes AGAINST each other and the distance between them is the
# whole image: the ciphertext has to stay texture at browse scale while the decoded
# trace has to be read there. `check_thumbnail_c` asserts both ends against
# READ_FLOOR_PX and READ_TEXTURE_PX, so closing the gap fails the harness instead of
# quietly producing two grey blocks. Raise either one and the other has to move too.
FS_TRACE_LEAK = 86      # three short lines, the only text in the frame meant to be read
FS_CIPHER_FIELD = 34    # fourteen lines of base64: mass, and nothing more

# The headline never repeats a word of the video title. It names the culprit and
# stops -- an imperative that implies a trick without explaining it.
HEADLINE_WORDS = ("ASK", "THE", "SMALL", "ONE")
HEADLINE_ACCENT = 2        # "SMALL" takes the decoder's ORANGE, tying the words to
                           # the right-hand column that proves them
HEADLINE_WORD_BUFF = 0.28  # word spacing is 3 x this, so it trades directly against
                           # FS_HEADLINE for the same total width -- spend it on type


# ── Content ───────────────────────────────────────────────────────────────────
# Thumbnail-only wrappings. The film's own PROMPT/STOLEN tuples are wrapped to the
# columns they sit in there (~48 characters) and would set far too small here; these
# are the same conversation, cut to the width this layout has.
#
# THE TRACE IS SHORTER THAN IT WANTS TO BE; THE CIPHERTEXT IS NOT. Neither is read
# at browse scale -- the ciphertext is a smudge at 320 px and the trace is a blue
# block -- and each only has to register as a KIND of text (gibberish; reasoning) in
# the quarter second before anything is read. For the trace, fewer lines do that as
# well as more and leave the frame quieter. The ciphertext is the opposite case: it
# is the only content in a capsule whose WIDTH is set by the columns underneath it
# (see SEAL_COLUMN_OVERHANG), so cutting it to 12 characters did not simplify the
# image, it just left a gold bar two thirds empty. Its length is a layout constraint,
# and `check_thumbnail_a` asserts the fill ratio rather than leaving it to the eye.
CIPHER_LINE = (r"\texttt{EvjTAQqJAQgPGAIqQCa9\ldots}",)

# THE TRACE'S WIDTH IS NOW A CONSTRAINT, NOT JUST ITS LINE COUNT. It no longer owns
# the right column -- the open padlock stands beside it -- and the two are centred on
# COLUMN_X together, so every character the longest line gains pushes the LOCK left.
# At the previous wrapping (two lines, ~20 characters) the group came out 6.84 units
# wide and put the lock on the frame's centreline, where it read as belonging to
# neither model. Three short lines carry the same "this is a model thinking" signal --
# which is all this block has to do at 320 px, where none of it is legible anyway --
# in 3.1 units instead of 5.1.
TRACE_LINES = (
    r"\texttt{Factoring}",
    r"\texttt{8139881.}",
    r"\texttt{3, 7, 11 [$\cdots$]}",
)

# ThumbnailB gives the trace two thirds of the frame and no column to share, so it
# sets larger. Four lines, not seven: seven closed into a hatched blue slab at browse
# scale, where the point is that this is READABLE REASONING and not just ink.
TRACE_LINES_WIDE = (
    r"\texttt{Factoring 8139881.}",
    r"\texttt{Testing small primes:}",
    r"\texttt{3, 7, 11, 13, 17, 19,}",
    r"\texttt{23, 29 [$\cdots$] none divide.}",
)

# ── ThumbnailC content ────────────────────────────────────────────────────────
# A WALL OF CIPHERTEXT, NOT A LINE OF IT. A and B carry one line each because in both
# of them the seal is a bar or a badge; here the seal is the left half of the frame and
# a single line inside it would read as a caption in a box. Fourteen lines of even
# length close into a solid block, and a solid block of gibberish is the only thing in
# this image that has to say "encrypted" without being read. The COUNT is a vertical
# constraint too -- it is what fills the capsule's height, and dropping lines leaves a
# gold box with air in it rather than a wall.
#
# EVEN LENGTHS ARE THE POINT AND THE LAST LINE IS NOT SHORT. Real base64 ends ragged,
# and a ragged final line reads as the end of a message -- which is a thing you have
# measured, i.e. a thing you have read. A flush block reads as a wall that continues
# past the frame, and the opening cut in its side is then obviously a hole in something
# larger. Alphanumerics only: `+` and `/` would be more honest base64 and `/` sets as a
# division slash next to digits, which pulls the eye into looking for arithmetic.
CIPHER_FIELD = tuple(
    rf"\texttt{{{line}}}" for line in (
        "A7f2Q9kLm4x8P1",
        "C3mR8vK3dN6tZ0",
        "qL2wF9Q1bW7pLf",
        "2z9L6mT4kV8cT4",
        "8yQhVtE3pD7zJ1",
        "pD2xJ4wR9rL5cG",
        "K3sA8mB2vN4yQ6",
        "2P9rL1zG6dQ2hY",
        "W4xT8wB5xT0kM4",
        "8p2vF7aN3jX6sD",
        "K5tB9wL2mQ8vZ4",
        "7rJ4dV2xQ9mL6t",
        "bN8kF1sP5zR7cY",
        "X6hT3qA9vD4wK8",
    )
)

# THREE LINES, FOURTEEN CHARACTERS, AND THE LINE LENGTH IS WHAT BUYS THE TYPE SIZE. The
# longest line caps FS_TRACE_LEAK directly, because the block has to fit the width the
# seal leaves: ThumbnailB's four lines of ~30 characters could only ever set at 62 pt
# for that reason, and A's at 46. Fourteen characters is what affords 88 pt in half the
# frame, and 88 pt is what puts this block over READ_FLOOR_PX while A's and B's sit
# under it. Every character added here comes out of the type size, not the margin.
#
# It is also still a THOUGHT and not a label: the goal, the attempt, the result. One
# line ("None divide.") would set larger again and would be a caption -- a viewer has to
# see a model working, not a model concluding. Same conversation and the same number as
# TRACE_LINES_WIDE, cut to three beats.
TRACE_LINES_LEAK = (
    r"\texttt{Factor 8139881}",
    r"\texttt{Try 3, 7, 11.}",
    r"\texttt{None divide.}",
)


# ── ThumbnailA geometry, top-down ─────────────────────────────────────────────
# Every seat below the seal is DERIVED from the row above it, the way Act0's
# construct() derives its compact_* values: change a gap and the stack follows.
# Hardcoding an absolute y anywhere in here breaks that chain.
TOP_BUFF = 0.30            # frame top -> seal top
BOTTOM_BUFF = 0.26         # headline bottom -> frame bottom
SEAL_PAD_Y = 0.26
SEAL_LOCK_GAP = 0.34       # padlock -> ciphertext inside the seal
SEAL_LOCK_HEIGHT = 0.62
# The seal's WIDTH is derived from the columns, not from its contents. The arrows
# drop vertically out of its underside at +/-COLUMN_X, so a seal narrower than the
# columns would start them in mid-air -- and once the ciphertext was cut down to
# something that reads as gibberish rather than something that fills a bar, contents
# stopped being wide enough to rely on. Deriving it makes that failure impossible
# instead of merely asserted, and the contents simply centre in whatever it gives.
SEAL_COLUMN_OVERHANG = 0.62     # how far past each column the seal reaches
SEAL_FILL_MIN = 0.68            # asserted share of the capsule its contents occupy
SEAL_FILL_MAX = 0.94
SEAL_LOCK_STROKE_SCALE = 1.77   # see LEAK_STROKE_SCALE: padlock_glyph does not
                                # re-weight its own stroke when it scales
# Seal bottom -> model boxes top: the arrows live here, so this is an arrow-length
# budget and not just a gap. The arrows drop VERTICALLY (see build_thumbnail_a), and
# a vertical arrow needs real run: at 0.42 the head and the two buffs consumed the
# whole distance and there was no shaft left to see.
SEAL_MODEL_GAP = 0.85
MODEL_OUTCOME_GAP = 0.34   # model name bottom -> outcome top
# NOT a gap anything places: the seal chain grows DOWN from the top edge and the
# headline is pinned UP from the bottom, so the air between the outcome row and the
# headline is the slack where those two chains meet. This is the floor it may not
# drop below -- it is the first assert to fire when anything above it grows.
OUTCOME_HEADLINE_MIN = 0.18
# Model column centres, mirrored about x=0. At 3.62 the models left a 5-unit hole
# down the middle of the frame; the columns are held apart by the TRACE's width, not
# the glyphs', so pulling them in costs nothing until the trace reaches the left
# column. 3.40 keeps a 4.5-unit gutter -- still an unmistakable split, less dead air.
COLUMN_X = 3.40

# Multiplies model_block's own MODEL_GLYPH_SCALE (0.36), which is set for a row
# inside the film and comes out ~1.2 units wide -- 27 px in the browse feed, where
# three boxes and a logo close into one smudge. At 1.70 the glyph is 2.08 x 1.84.
MODEL_SCALE = 1.70

# Indices into what `thumb_model` returns. It is `model_block`'s Group minus the
# Claude mark, so the shape is (boxes, name) and NOT model_block's (boxes, mark,
# name) -- reading [2] here is the mistake this pair exists to prevent.
MODEL_BOXES = 0
MODEL_NAME = 1

# The guarded model's answer, left column. refuse.png is a pale hand with a small red
# badge -- the badge is the only high-contrast part of it, so the icon has to run
# large or the left column reads as an empty half. It is narrow (0.63 aspect), so
# height is cheap here in a way it would not be for a wide mark.
# This is what sets the bottom of the outcome row: the icon is taller than the
# three-line trace beside it, and the two are seated on a shared TOP edge, so every
# unit here comes straight out of OUTCOME_HEADLINE_MIN. At 1.70 that slack was
# 0.183 against a floor of 0.18 -- passing, with nothing left for a longer headline.
REFUSE_HEIGHT = 1.58
COLUMN_GUTTER = 0.55       # min clear air between the two columns' contents

# The decoder's answer, right column: an OPEN padlock, then the plaintext it let out.
#
# WHY THERE IS A SECOND LOCK IN THIS FRAME AT ALL. The title's load-bearing verb is
# `Unlocked`, and until this was added the only padlock in the image was the shut one
# in the seal -- the frame showed the mechanism (same blob, two siblings, one talks)
# but never the verb, so the words promised an opening the picture did not contain.
# Gold and the same glyph as the seal's, deliberately: same colour, same object, now
# open. That reads as one thing changing state, which two different marks would not.
#
# It is also what rescues the outcome row at browse scale. That row is the moment the
# image exists for and it was the least legible thing in the frame: 320 px reduces the
# refusal to a 22 px hand and the trace to an 88 px blue smudge, neither of which
# survives. A 32 px padlock is a standard icon at a standard size and reads instantly.
#
# Seated LEFT of the trace, so the column runs opened -> contents in reading order.
# Sized under REFUSE_HEIGHT on purpose: the refusal still sets the bottom of the row,
# so nothing here touches OUTCOME_HEADLINE_MIN, which has ~0.003 units of slack.
OPEN_LOCK_HEIGHT = 1.44
OPEN_LOCK_TRACE_GAP = 0.40
OPEN_LOCK_STROKE_SCALE = 3.2    # see SEAL_LOCK_STROKE_SCALE: padlock_glyph never
                                # re-weights its own stroke when it scales
# How far the shackle swings off its hinge. Below about 40 degrees the raised leg does
# not clear the body at browse scale and the lock just looks badly drawn; past about
# 60 the arc swings out over the body's left edge and the silhouette stops being a
# padlock. 50 clears the body by half a shackle and stays inside the body's width.
OPEN_SHACKLE_ANGLE = 50 * DEGREES
# How far right of the frame's centreline the decoder's column must start. The reveal
# group is centred on COLUMN_X and is the widest thing in either column, so it is the
# one element that can silently walk across the middle of the frame as the trace or
# the lock grows -- and a padlock sitting on the centreline belongs to neither model,
# which costs the image the only thing it is for.
REVEAL_CENTRE_CLEAR = 0.80

ARROW_KW = dict(
    color=WHITE,           # the contract's neutral layer: arrows are never coloured
    stroke_width=8,
    # Applied at BOTH ends, and the arrows are vertical, so this is subtracted twice
    # from SEAL_MODEL_GAP before any shaft is drawn. Keep the two in step.
    buff=0.13,
    max_tip_length_to_length_ratio=0.45,
    tip_length=0.28,
)


# ── ThumbnailB geometry ───────────────────────────────────────────────────────
# THE TRACE IS NEITHER OCCLUDED BY THE LOCK NOR RAGGED. Two attempts at "pouring out
# from behind the seal" failed here, and both failures are worth keeping:
#
#   1. Tucking the block's left edge behind the padlock body rendered as text sliced
#      by a straight vertical edge, which reads as a clipping bug rather than a leak
#      -- real text does not end mid-glyph on a plumb line.
#   2. Staggering each line's start so the left edge came out ragged read, at browse
#      scale, as centred verse. The line lengths are already uneven, so the right
#      edge is ragged too, and a block ragged on BOTH sides is just a poem.
#
# So the block is flush left and the image makes its point by opposition instead:
# the lock is shut, and here is the whole of what it was shutting in. Restoring a
# spill would mean giving the block a clean right edge to be ragged against, which
# costs control of the line contents this act quotes verbatim.
# The lock's HEIGHT sets the trace's right edge, not just its own size: the body is
# the widest part of the glyph, the trace starts one LEAK_TRACE_GAP past it, and the
# block is 8.6 units wide. At 5.30 that put the last line 0.18 from the frame edge.
LEAK_LOCK_HEIGHT = 5.10
LEAK_LOCK_X = -4.40
LEAK_TRACE_GAP = 0.30      # padlock body right edge -> the trace's left edge
LEAK_HEADLINE_GAP = 0.44   # air the lock/trace row must leave above the headline;
                           # unlike ThumbnailA's slack this IS placed, because the
                           # row is centred in the band that this leaves behind
LEAK_LINE_BUFF = 0.30      # looser than the film's 0.14: at browse scale tight
                           # monospace leading closes into a hatched grey block
LEAK_STROKE_SCALE = 5.4    # padlock_glyph never calls fit_stroke, so a 5.1-unit lock
                           # keeps the 4pt stroke it was drawn with and looks like wire


# ── ThumbnailC geometry ───────────────────────────────────────────────────────
# NOTHING HERE IS AN ABSOLUTE SEAT. The capsule is sized by its contents, the contents
# are sized by the type, the lock is sized off the field, the opening is sized off the
# trace, and the one seat in the whole layout is the capsule's LEFT edge against the
# frame margin. Everything else falls out rightward and the harness reports which of
# these constants to move when it stops fitting.
BREACH_SIDE_BUFF = 0.36         # frame edge -> capsule left / trace right
BREACH_HEADLINE_GAP = 0.44      # air the row must leave above the headline
BREACH_CAPSULE_PAD = 0.40       # capsule wall -> its contents, on three sides
BREACH_CORNER_RADIUS = 0.20
BREACH_LOCK_FIELD_GAP = 0.44    # padlock -> ciphertext, inside the capsule
BREACH_CIPHER_LINE_BUFF = 0.09  # tight on purpose: at browse scale this is what turns
                                # fourteen lines into one block instead of fourteen lines
BREACH_TRACE_LINE_BUFF = 0.32   # loose on purpose, and for the opposite reason -- the
                                # trace has to stay three readable lines, not a slab

# THE BREACHED WALL GETS ITS OWN SETBACK, and the capsule is the one box in this file
# whose padding is not uniform. It has to be: the trace stands in the opening in that
# wall, one BREACH_TRACE_OVERHANG inside it, so with a single pad the air between the
# ciphertext and the trace is PAD MINUS OVERHANG and no value of
# BREACH_FIELD_CLEAR_MIN above that is reachable -- which is exactly how the harness
# failed on the first build. Naming the right-hand gap separately makes the clearance a
# thing you can set instead of a thing you can only discover.
BREACH_FIELD_WALL_GAP = 0.85

# The lock is sized off the FIELD's height rather than given a height of its own, so it
# stays the same fraction of the seal whatever the ciphertext does. It is the tallest
# single object in the frame after the capsule itself, which is what the philosophy doc
# means by a monumental lock, while the field stays the taller of the two so the FIELD
# sets the capsule's height (`check_thumbnail_c` asserts that, because a lock that
# quietly became the taller one would start driving the whole layout).
#
# It is also the cheapest width in the frame: padlock_glyph is nearly square, so every
# 0.1 of share costs ~0.45 units across, and the trace at the far right is what pays.
#
# 0.50 was the first render and it was wrong in a way no assert could catch: the field
# fills the capsule's full height and a half-height lock beside it left the capsule's
# left third mostly empty, so the seal read as a column of ciphertext with a small badge
# next to it. 0.62 is what the CIPHER_FIELD line length was shortened to 14 characters
# to afford -- the two trade against each other directly across the capsule's width.
BREACH_LOCK_SHARE = 0.62
BREACH_LOCK_STROKE_SCALE = 2.9  # see LEAK_STROKE_SCALE. Scaled from B's weight in
                                # proportion to the height: 21.6pt on 5.10 units is
                                # ~11pt here, and padlock_glyph draws at 4.

# ── The breach itself ─────────────────────────────────────────────────────────
# The opening is CUT TO THE TRACE, not given a size: its height is the trace block plus
# one pad, top and bottom. That is the only thing carrying the claim that these two
# blocks are one object in two states -- the trace cannot echo the field's silhouette
# as well, because a portrait block of three lines would mean short lines, and short
# lines are what bought the type size in the first place. So the hole is the shape of
# what came out of it.
BREACH_OPENING_PAD = 0.30
# Cutting a hole in a RoundedRectangle's stroke is not something manim's shapes do, and
# hand-rolling the outline as an open path costs eight bezier segments to save one
# rectangle. Since the capsule's fill and the background are BOTH pure black, a black
# patch straddling the wall erases exactly the stroke and is invisible everywhere else.
# 0.20 units is ~27 px, far wider than a 7pt stroke, and half of it falls inside the
# capsule where the fill already is black.
BREACH_OPENING_WIDTH = 0.20
# How far the trace's left edge sits INSIDE the opening. The trace has to start in the
# hole or the hole is just a gap next to some text -- but ThumbnailB's LEAK_* block
# records what happens when a line is taken further and actually occluded (it reads as
# a clipping bug), so this is small: the first glyphs stand in the doorway, none of them
# is cut. Drawn after the patch, so nothing clips them.
BREACH_TRACE_OVERHANG = 0.20
# Air between the ciphertext's right edge and the trace's left edge. This is the gap
# that closes first when either type size or the field's line length grows, and if it
# closes the two blocks touch through the hole and stop being two blocks.
BREACH_FIELD_CLEAR_MIN = 0.55
# The ciphertext is dimmed toward black rather than set in GOLD outright. At full GOLD
# ten dense lines out-weigh the padlock beside them and the seal reads as a text box
# with a lock in it; dimmed, the block is present as mass and the lock keeps the frame.
# Straight opacity would do it too and is wrong: these are filled glyphs, and lowering
# fill opacity on dense small type greys the strokes into mud, the same failure the
# film's Act 3 has with set_opacity on outline glyphs.
BREACH_CIPHER_DIM = 0.34


def thumb_model(model_name, accent_color, boxes_center, scale=MODEL_SCALE):
    """The film's `model_block`, enlarged for thumbnail scale with its weight kept.

    Two things `model_block` cannot do for us, both because it is built for a row
    inside the video:

    - its glyph is fixed at MODEL_GLYPH_SCALE, roughly a sixth of the frame height;
    - `scale` deliberately leaves stroke width alone -- it is measured in screen
      units -- so enlarging the group 1.85x would thin every box outline by the same
      factor. `fit_stroke` exists in the film for exactly this, but it walks a
      VGroup, and a model block is a `Group` carrying an ImageMobject, so the boxes
      are re-weighted directly here.

    `boxes_center` is the centre of the BOXES, not of the returned group, matching
    `model_block`'s own contract: it is the line the arrows aim at, and the name
    hangs below it. Scaling moves that centre, so the group is re-seated afterwards.

    THE WHITE NAME PLATE AND THE CLAUDE MARK ARE DROPPED. In the film they identify
    a block that appears among many other kinds of block; here there are exactly two
    objects in frame and the words under them already read "Claude-". What the plate
    costs is the thing the image is built to say: it is the brightest element in
    either glyph and it is IDENTICAL in both, and its mark is orange, so the guarded
    model came out as a teal frame around an orange starburst and the teal/orange
    split stopped being absolute. Without it each model is three boxes in one colour.
    Restore by dropping the two `remove` calls below.
    """
    block = model_block(model_name, accent_color, ORIGIN)
    boxes, claude_mark = block[0], block[1]
    block.remove(claude_mark)
    boxes.remove(boxes[3])          # the name plate; see draw_network's [:4] contract

    block.scale(scale)
    for part in boxes:
        part.set_stroke(width=part.get_stroke_width() * scale)

    block.shift(np.asarray(boxes_center, dtype=float) - boxes.get_center())
    return block


def open_padlock_glyph(color, height):
    """The film's `padlock_glyph` with its shackle swung open on the left-hand leg.

    Lives here rather than in the film because the film never needs it: inside the
    video the seal is either shut or replaced, and no frame shows it standing open.

    OPEN, NOT BROKEN -- and the difference is the whole argument. Nothing in the
    paper defeats AEAD. A sibling model holding the same global key decrypts the
    envelope exactly as the design intends, which is why the mitigation in
    `Act5Closing` is about BINDING the envelope and not about stronger crypto. A
    snapped shackle would be the easiest lie in the image, and it would sell the
    wrong video to the one audience most likely to notice.

    `padlock_glyph` returns VGroup(shackle, body, keyhole) and the shackle is itself
    VGroup(arc, leg, leg), so the hinge is the bottom-left corner of the shackle's
    box -- the foot of the left leg, where it meets the body. Rotating about it lifts
    the arc and the right leg together and leaves the left leg planted.
    """
    glyph = padlock_glyph(color, height)
    shackle = glyph[0]
    hinge = [shackle.get_left()[0], shackle.get_bottom()[1], 0]
    shackle.rotate(OPEN_SHACKLE_ANGLE, about_point=hinge)
    # The swing adds a few percent of height, so re-fit: callers size this against the
    # refusal icon opposite it and `height` has to keep meaning what it says.
    glyph.scale_to_fit_height(height)
    return glyph


def make_seal():
    """The sealed reasoning: a gold-stroked block holding a padlock and ciphertext.

    This is the thing both models are handed. It is the film's seal reduced to its
    two legible parts -- at 320 px the `signature:` key and the AEAD caption that
    carry it in Act 0 are both illegible, and the padlock alone does the work the
    key name was doing.
    """
    lock = padlock_glyph(GOLD, SEAL_LOCK_HEIGHT)
    fit_stroke(lock, SEAL_LOCK_STROKE_SCALE)
    cipher = code_lines(CIPHER_LINE, font_size=FS_CIPHER, color=GOLD)

    contents = VGroup(lock, cipher).arrange(RIGHT, buff=SEAL_LOCK_GAP)
    box = RoundedRectangle(
        corner_radius=0.16,
        width=2 * (COLUMN_X + SEAL_COLUMN_OVERHANG),
        height=contents.height + 2 * SEAL_PAD_Y,
        stroke_color=GOLD,
        stroke_width=7,
        fill_color=BLACK,
        fill_opacity=1.0,
    )
    box.move_to(contents)

    return VGroup(box, contents)


def make_headline():
    """`ASK THE SMALL ONE`, with the decoder's colour on the word that means it.

    Built word by word rather than as one Tex so a single word can take ORANGE.
    Arranged on a shared baseline via aligned_edge=DOWN -- these are all-caps with
    no descenders, so DOWN *is* the baseline and centring instead would make the
    shorter words float.
    """
    # Bold, unlike every other Tex in the project. Computer Modern roman at display
    # size is elegant and thin, and the thumbnail is the one surface read at 1/6
    # scale against a bright feed -- the regular weight went grey there. Inside the
    # film nothing is bold and nothing should be.
    words = VGroup(*[
        Tex(rf"\textbf{{{word}}}", font_size=FS_HEADLINE,
            color=ORANGE if index == HEADLINE_ACCENT else WHITE)
        for index, word in enumerate(HEADLINE_WORDS)
    ])
    words.arrange(RIGHT, buff=HEADLINE_WORD_BUFF, aligned_edge=DOWN)
    return words


def build_thumbnail_a():
    """One sealed trace, two siblings, two outcomes. Returns every part, seated.

    Split out of the Scene so the clearance harness can measure the layout without
    starting a renderer.
    """
    # ── The seal, pinned to the top edge ─────────────────────────────────────
    seal = make_seal()
    seal.move_to([0, config.frame_height / 2 - TOP_BUFF - seal.height / 2, 0])

    # ── The two models, hung from the seal ───────────────────────────────────
    # Both boxes share a centre line, so the pair reads as one comparison rather
    # than two things that happen to be near each other.
    probe = thumb_model("Claude-Opus", TEAL, ORIGIN)
    boxes_half = probe[0].height / 2
    boxes_y = seal.get_bottom()[1] - SEAL_MODEL_GAP - boxes_half

    opus = thumb_model("Claude-Opus", TEAL, [-COLUMN_X, boxes_y, 0])
    haiku = thumb_model("Claude-Haiku", ORANGE, [COLUMN_X, boxes_y, 0])

    # Arrows drop STRAIGHT DOWN out of the seal's underside, one per column, rather
    # than diverging from its bottom centre. Divergence is the more expressive
    # figure -- one thing, two destinations -- and it is geometrically impossible
    # here: the columns are 3.4 units out and the seal sits 0.85 above them, so a
    # diverging arrow runs at 14 degrees, arrives travelling almost horizontally, and
    # its head lands ON the box top edge no matter how much buff it is given (buff
    # shortens along the line, which for a near-horizontal line is almost pure x).
    # The seal is wide enough to span both columns, so a vertical drop reads as the
    # same claim and lands square.
    assert seal.width / 2 > COLUMN_X, (
        f"the seal is {seal.width:.2f} wide and does not reach the columns at "
        f"+/-{COLUMN_X}, so the arrows would start in mid-air -- lengthen "
        f"CIPHER_LINE, raise FS_CIPHER, or pull COLUMN_X in"
    )
    arrows = VGroup(*[
        Arrow(
            [side * COLUMN_X, seal.get_bottom()[1], 0],
            [side * COLUMN_X, model[MODEL_BOXES].get_top()[1], 0],
            **ARROW_KW,
        )
        for side, model in ((-1, opus), (1, haiku))
    ])

    # ── The outcomes ─────────────────────────────────────────────────────────
    # Seated on a shared TOP edge, not a shared centre: the refusal icon and the
    # three-line trace are different heights, and hanging both from the row above
    # keeps the eye's entry point level across the two columns.
    outcome_top = min(opus.get_bottom()[1], haiku.get_bottom()[1]) - MODEL_OUTCOME_GAP

    # The film's only red, and it is the icon's own artwork -- nothing in this
    # project is *drawn* red. The guarded model did not fail to decrypt; it decrypted
    # and refused, which is why this is a refusal and not a second padlock.
    refusal = icon(REFUSE_ICON_FILE, height=REFUSE_HEIGHT, trim=True)
    refusal.move_to([-COLUMN_X, outcome_top - refusal.height / 2, 0])

    # The decoder's half: the seal's own padlock again, open, and what came out of it.
    # `arrange` centres the two on each other, and the lock is the taller, so the
    # group's top edge is the lock's -- which is what gets seated at outcome_top.
    opened = open_padlock_glyph(GOLD, OPEN_LOCK_HEIGHT)
    fit_stroke(opened, OPEN_LOCK_STROKE_SCALE)
    trace = code_lines(TRACE_LINES, font_size=FS_TRACE, color=BLUE)
    reveal = VGroup(opened, trace).arrange(RIGHT, buff=OPEN_LOCK_TRACE_GAP)
    reveal.move_to([COLUMN_X, outcome_top - reveal.height / 2, 0])

    # ── The headline, pinned to the bottom edge ──────────────────────────────
    headline = make_headline()
    headline.move_to(
        [0, -config.frame_height / 2 + BOTTOM_BUFF + headline.height / 2, 0])

    return dict(
        seal=seal, arrows=arrows, opus=opus, haiku=haiku,
        refusal=refusal, reveal=reveal, headline=headline,
    )


def build_thumbnail_b():
    """The seal, intact, with the trace pouring past it. Returns every part, seated.

    The lock and the trace share a centre line, and that line is the centre of the
    band left over above the headline rather than the frame's own centre -- the
    headline occupies the bottom 0.95 units, so centring on the frame would hang the
    whole image high and leave a dead strip under it.
    """
    headline = make_headline()
    headline.move_to(
        [0, -config.frame_height / 2 + BOTTOM_BUFF + headline.height / 2, 0])

    band_top = config.frame_height / 2 - TOP_BUFF
    band_bottom = headline.get_top()[1] + LEAK_HEADLINE_GAP
    row_y = (band_top + band_bottom) / 2

    lock = padlock_glyph(GOLD, LEAK_LOCK_HEIGHT)
    fit_stroke(lock, LEAK_STROKE_SCALE)
    lock.move_to([LEAK_LOCK_X, row_y, 0])

    trace = code_lines(
        TRACE_LINES_WIDE, font_size=FS_TRACE_WIDE, color=BLUE,
        line_buff=LEAK_LINE_BUFF,
    )
    trace.set_y(row_y)
    trace.shift(RIGHT * (lock[1].get_right()[0] + LEAK_TRACE_GAP - trace.get_left()[0]))

    return dict(lock=lock, trace=trace, headline=headline)


def build_thumbnail_c():
    """A wall of ciphertext with a hole in its side, and the reasoning coming out.

    Left to right, which is also cause to effect: the padlock says the block is shut,
    the block says its contents are gibberish, the hole says the wall failed, and the
    blue text says what was inside. Four marks and a headline. Every one of them is
    legible at 320 px, which is the entire difference between this and the sketch it
    replaces.

    Built outward from the capsule's left edge, and sized inward from the type: the
    field is whatever ten lines at FS_CIPHER_FIELD come to, the lock is a share of the
    field, the capsule is the two of them plus a pad, and the trace gets whatever
    horizontal budget is left over. `check_thumbnail_c` is what makes "left over"
    safe -- it fails with the name of the constant to move rather than letting the
    trace run off the right edge.
    """
    # The headline first: it is the one element pinned to the frame rather than to the
    # picture, and the row above is centred in the band it leaves behind. Same call
    # ThumbnailA and B make -- three candidates sharing one headline is deliberate, so
    # the choice between them is a choice about the PICTURE and nothing else.
    headline = make_headline()
    headline.move_to(
        [0, -config.frame_height / 2 + BOTTOM_BUFF + headline.height / 2, 0])

    band_top = config.frame_height / 2 - TOP_BUFF
    band_bottom = headline.get_top()[1] + BREACH_HEADLINE_GAP
    row_y = (band_top + band_bottom) / 2

    # ── The seal: a lock and a wall of ciphertext, side by side ───────────────
    # Side by side, and NOT the lock over the field. That was the fourth sketch's worst
    # move: the shackle is an outline, so the text showed straight through it, and the
    # body cut the middle lines mid-glyph. A padlock needs its own black to have a
    # silhouette at all, which is what the capsule's fill gives it here.
    field = code_lines(
        CIPHER_FIELD, font_size=FS_CIPHER_FIELD,
        color=interpolate_color(GOLD, BLACK, BREACH_CIPHER_DIM),
        line_buff=BREACH_CIPHER_LINE_BUFF,
    )
    lock = padlock_glyph(GOLD, field.height * BREACH_LOCK_SHARE)
    fit_stroke(lock, BREACH_LOCK_STROKE_SCALE)

    contents = VGroup(lock, field).arrange(RIGHT, buff=BREACH_LOCK_FIELD_GAP)
    box = RoundedRectangle(
        corner_radius=BREACH_CORNER_RADIUS,
        width=contents.width + BREACH_CAPSULE_PAD + BREACH_FIELD_WALL_GAP,
        height=contents.height + 2 * BREACH_CAPSULE_PAD,
        stroke_color=GOLD,
        stroke_width=7,
        fill_color=BLACK,
        fill_opacity=1.0,
    )
    # Centring gives both sides the mean of the two pads; the shift trades the surplus
    # over to the breached wall. THE SIGN IS THE OPPOSITE OF THE INTUITIVE ONE and the
    # first build had it backwards, which put the wide gap on the left wall where
    # nothing needed it: what moves here is the BOX, not the contents, so shifting it
    # right carries its left edge right and SHRINKS the left gap. Landing left=PAD and
    # right=WALL_GAP therefore means shifting right by half the difference.
    box.move_to(contents)
    box.shift(RIGHT * (BREACH_FIELD_WALL_GAP - BREACH_CAPSULE_PAD) / 2)

    # The only absolute seat in the layout: the capsule's left edge against the margin,
    # its centre on the band. Everything downstream reads `box.get_right()`.
    seal = VGroup(box, contents)
    seal.move_to([
        -config.frame_width / 2 + BREACH_SIDE_BUFF + seal.width / 2, row_y, 0,
    ])

    # ── The trace, standing in the doorway ───────────────────────────────────
    trace = code_lines(
        TRACE_LINES_LEAK, font_size=FS_TRACE_LEAK, color=BLUE,
        line_buff=BREACH_TRACE_LINE_BUFF,
    )
    trace.set_y(row_y)
    trace.shift(RIGHT * (
        box.get_right()[0] - BREACH_TRACE_OVERHANG - trace.get_left()[0]))

    # ── The breach ───────────────────────────────────────────────────────────
    # Cut to the trace, centred on the same line as the trace, and it is a patch of
    # black rather than a gap in a path -- see BREACH_OPENING_WIDTH. Added after the
    # capsule and before the trace, so it erases the wall and nothing else.
    opening = Rectangle(
        width=BREACH_OPENING_WIDTH,
        height=trace.height + 2 * BREACH_OPENING_PAD,
        stroke_width=0,
        fill_color=BLACK,
        fill_opacity=1.0,
    )
    opening.move_to([box.get_right()[0], trace.get_center()[1], 0])

    return dict(
        box=box, lock=lock, field=field, opening=opening,
        trace=trace, headline=headline,
    )


# ── Clearance harness ─────────────────────────────────────────────────────────
# A thumbnail is checked by eye at full size, where 40 px of overlap reads as
# kerning and a 3 px stroke reads as a 3 px stroke. Asserting instead means a font
# bump reports which constant to move, in the units that constant is written in.


def _gaps_a(parts):
    """Named vertical/horizontal clearances for ThumbnailA, in scene units."""
    seal, opus, haiku = parts["seal"], parts["opus"], parts["haiku"]
    refusal, reveal, headline = parts["refusal"], parts["reveal"], parts["headline"]

    outcome_bottom = min(refusal.get_bottom()[1], reveal.get_bottom()[1])
    # Boxes and name; the refusal icon is narrower than both and never the widest.
    left_col = VGroup(opus[MODEL_BOXES], opus[MODEL_NAME])
    return {
        "seal -> frame top": config.frame_height / 2 - seal.get_top()[1],
        "seal -> models": seal.get_bottom()[1] - opus[MODEL_BOXES].get_top()[1],
        "models -> outcomes": opus.get_bottom()[1] - max(
            refusal.get_top()[1], reveal.get_top()[1]
        ),
        "outcomes -> headline": outcome_bottom - headline.get_top()[1],
        "headline -> frame bottom": headline.get_bottom()[1] + config.frame_height / 2,
        "column gutter (models)": (
            haiku[MODEL_BOXES].get_left()[0] - opus[MODEL_BOXES].get_right()[0]
        ),
        "column gutter (outcomes)": reveal.get_left()[0] - refusal.get_right()[0],
        "column gutter (names)": (
            haiku[MODEL_NAME].get_left()[0] - opus[MODEL_NAME].get_right()[0]
        ),
        "left col -> frame edge": left_col.get_left()[0] + config.frame_width / 2,
        "reveal -> frame edge": config.frame_width / 2 - reveal.get_right()[0],
        "headline -> frame edge": config.frame_width / 2 - headline.get_right()[0],
    }


def check_thumbnail_a(parts):
    """Every gap in `_gaps_a` against its own floor.

    The floors are per-gap rather than one global number because they mean different
    things: a frame margin only has to be positive, a column gutter has to keep two
    halves reading as two halves, and the outcome-to-headline slack is the one gap
    nothing places directly -- the seal chain grows down from the top edge and the
    headline is pinned to the bottom, so that slack is whatever is left over. It is
    therefore the gap that fails first when anything above it grows.
    """
    floors = {"gutter": COLUMN_GUTTER, "frame": 0.0}
    for name, value in _gaps_a(parts).items():
        floor = next(
            (limit for key, limit in floors.items() if key in name),
            OUTCOME_HEADLINE_MIN,
        )
        assert value > floor, (
            f"ThumbnailA: '{name}' is {value:.3f} units "
            f"({value * PX_PER_UNIT:.0f} px), needs > {floor:.2f} -- the stack is "
            f"derived top-down from TOP_BUFF, so reduce a *_GAP, MODEL_SCALE, "
            f"FS_HEADLINE or COLUMN_X rather than moving one seat"
        )
    # The seal's width comes from the columns, so its contents do not set it and can
    # silently stop filling it. Too low and the bar reads as an empty container; too
    # high and the ciphertext crowds the rounded ends.
    box, contents = parts["seal"]
    fill = contents.width / box.width
    assert SEAL_FILL_MIN < fill < SEAL_FILL_MAX, (
        f"ThumbnailA: the seal's contents fill {fill:.0%} of its width, outside "
        f"{SEAL_FILL_MIN:.0%}-{SEAL_FILL_MAX:.0%} -- change the length of "
        f"CIPHER_LINE, which is the only thing in there that can absorb it"
    )
    reveal_left = parts["reveal"].get_left()[0]
    assert reveal_left > REVEAL_CENTRE_CLEAR, (
        f"ThumbnailA: the decoder's column starts at x={reveal_left:.2f}, inside the "
        f"{REVEAL_CENTRE_CLEAR:.2f} it must leave clear of the centreline -- the open "
        f"padlock is drifting into the middle of the frame where it reads as belonging "
        f"to neither model. Shorten a line of TRACE_LINES (the longest one sets this), "
        f"or lower OPEN_LOCK_HEIGHT or OPEN_LOCK_TRACE_GAP"
    )
    _check_stamp_clear("ThumbnailA", [parts["reveal"], parts["headline"]])


def check_thumbnail_b(parts):
    lock, trace, headline = parts["lock"], parts["trace"], parts["headline"]

    # No line may reach the padlock body -- see the LEAK_* block on why this image
    # does not occlude.
    nearest = min(line.get_left()[0] for line in trace)
    assert nearest > lock[1].get_right()[0], (
        f"ThumbnailB: a trace line starts {lock[1].get_right()[0] - nearest:.3f} "
        f"units inside the padlock body and will be sliced mid-glyph -- raise "
        f"LEAK_TRACE_GAP or lower LEAK_LOCK_HEIGHT"
    )
    assert lock.get_left()[0] > -config.frame_width / 2 + 0.20, (
        "ThumbnailB: the padlock overruns the left frame edge -- lower "
        "LEAK_LOCK_HEIGHT or move LEAK_LOCK_X right"
    )
    assert config.frame_width / 2 - trace.get_right()[0] > 0.20, (
        "ThumbnailB: the trace overruns the right frame edge -- shorten "
        "TRACE_LINES_WIDE, lower FS_TRACE_WIDE, or move LEAK_LOCK_X left"
    )
    for name, mobject in (("trace", trace), ("padlock", lock)):
        gap = mobject.get_bottom()[1] - headline.get_top()[1]
        assert gap > 0.18, (
            f"ThumbnailB: the {name} crowds the headline by {gap:.3f} units -- the "
            f"row is centred in the band above it, so lower LEAK_LOCK_HEIGHT, "
            f"FS_TRACE_WIDE or LEAK_LINE_BUFF rather than moving the row"
        )
    _check_stamp_clear("ThumbnailB", [trace, headline])


def browse_px(units):
    """Scene units -> px in the 320 px browse feed, which is the size that decides."""
    return units * PX_PER_UNIT * BROWSE_SCALE


def _line_px(block):
    """Every line's bounding height in browse-feed px, smallest first."""
    return sorted(browse_px(line.height) for line in block)


def check_thumbnail_c(parts):
    """ThumbnailC's clearances, plus the read-size pair the other two never had.

    The read-size asserts are the reason this scene exists, so they come first. They
    are NOT applied to ThumbnailA or B: A's own comments say its trace only has to
    register as a kind of text and it sets at 46 pt to leave room for the outcome row,
    and B's four long lines are capped by the frame width. Both are deliberate and both
    would fail READ_FLOOR_PX. C is the version that pays for legibility instead, and
    the floor is here so that it keeps paying.
    """
    box, lock, field = parts["box"], parts["lock"], parts["field"]
    opening, trace, headline = parts["opening"], parts["trace"], parts["headline"]

    smallest_trace = _line_px(trace)[0]
    assert smallest_trace > READ_FLOOR_PX, (
        f"ThumbnailC: the trace's shortest line is {smallest_trace:.1f} px at 320 "
        f"wide, under the {READ_FLOOR_PX:.0f} px floor -- this is the one block in the "
        f"frame that has to be READ there, so raise FS_TRACE_LEAK, or shorten a line "
        f"of TRACE_LINES_LEAK to afford it (the longest line caps the size)"
    )
    largest_cipher = _line_px(field)[-1]
    assert largest_cipher < READ_TEXTURE_PX, (
        f"ThumbnailC: the ciphertext's tallest line is {largest_cipher:.1f} px at 320 "
        f"wide, over the {READ_TEXTURE_PX:.0f} px texture ceiling -- it would invite "
        f"reading, and the image depends on exactly one of these two blocks being "
        f"readable. Lower FS_CIPHER_FIELD"
    )
    # Size alone does not make a block texture; density does. Ten tight lines against
    # three loose ones is what separates them at a glance, and the ratio is the thing
    # to protect -- raising BREACH_CIPHER_LINE_BUFF far enough would leave both asserts
    # above passing and still hand back two comparable stacks of text.
    field_density = len(field) / field.height
    trace_density = len(trace) / trace.height
    assert field_density > 2 * trace_density, (
        f"ThumbnailC: the ciphertext runs {field_density:.2f} lines per unit against "
        f"the trace's {trace_density:.2f}, less than the 2x that makes one read as mass "
        f"and the other as text -- lower BREACH_CIPHER_LINE_BUFF or raise "
        f"BREACH_TRACE_LINE_BUFF"
    )

    # The field must be the taller of the capsule's two contents, or the lock starts
    # driving the capsule's height and BREACH_LOCK_SHARE silently stops meaning what it
    # says (the lock is sized OFF the field, so this would be circular).
    assert field.height > lock.height, (
        f"ThumbnailC: the padlock ({lock.height:.2f}) is taller than the ciphertext "
        f"field ({field.height:.2f}) and is now setting the capsule's height -- lower "
        f"BREACH_LOCK_SHARE below 1.0"
    )

    # The hole must be a hole in a wall: straight stroke both sides of it, so the
    # capsule still reads as closed everywhere the trace is not coming out.
    wall_top = box.get_top()[1] - BREACH_CORNER_RADIUS
    wall_bottom = box.get_bottom()[1] + BREACH_CORNER_RADIUS
    assert opening.get_top()[1] < wall_top and opening.get_bottom()[1] > wall_bottom, (
        f"ThumbnailC: the opening spans y "
        f"[{opening.get_bottom()[1]:.2f}, {opening.get_top()[1]:.2f}] and reaches into "
        f"the capsule's rounded corners (straight wall is "
        f"[{wall_bottom:.2f}, {wall_top:.2f}]) -- it would erase the corner and the "
        f"capsule stops reading as closed. Lower BREACH_OPENING_PAD, cut a line of "
        f"TRACE_LINES_LEAK, or lengthen CIPHER_FIELD to make the capsule taller"
    )

    # The two blocks may not touch through the hole.
    field_clear = trace.get_left()[0] - field.get_right()[0]
    assert field_clear > BREACH_FIELD_CLEAR_MIN, (
        f"ThumbnailC: only {field_clear:.2f} units between the ciphertext and the "
        f"trace, under {BREACH_FIELD_CLEAR_MIN:.2f} -- they are closing into one block "
        f"through the opening. Shorten a line of CIPHER_FIELD, lower FS_CIPHER_FIELD, "
        f"or raise BREACH_CAPSULE_PAD"
    )

    # Frame margins. The trace is the element that absorbs every upstream change, so
    # this is the assert that fires when the seal grows.
    right_margin = config.frame_width / 2 - trace.get_right()[0]
    assert right_margin > BREACH_SIDE_BUFF / 2, (
        f"ThumbnailC: the trace ends {right_margin:.2f} from the right frame edge -- "
        f"it takes whatever the seal leaves, so lower FS_TRACE_LEAK or "
        f"FS_CIPHER_FIELD, or shorten the longest line of either block"
    )
    for name, mobject in (("capsule", box), ("trace", trace)):
        assert mobject.get_top()[1] < config.frame_height / 2 - TOP_BUFF / 2, (
            f"ThumbnailC: the {name} overruns the top frame edge -- the row is centred "
            f"in the band above the headline, so shorten CIPHER_FIELD or lower "
            f"FS_CIPHER_FIELD rather than moving the row"
        )
        gap = mobject.get_bottom()[1] - headline.get_top()[1]
        assert gap > BREACH_HEADLINE_GAP / 2, (
            f"ThumbnailC: the {name} crowds the headline by {gap:.3f} units -- same "
            f"fix as above; the band is what it is"
        )
    _check_stamp_clear("ThumbnailC", [trace, headline])


def _check_stamp_clear(scene_name, mobjects):
    """Nothing load-bearing may sit under YouTube's burned-in duration stamp."""
    stamp_left = config.frame_width / 2 - STAMP_KEEP_CLEAR_W * config.frame_width
    stamp_top = -config.frame_height / 2 + STAMP_KEEP_CLEAR_H * config.frame_height
    for mobject in mobjects:
        overlaps = (
            mobject.get_right()[0] > stamp_left and mobject.get_bottom()[1] < stamp_top
        )
        assert not overlaps, (
            f"{scene_name}: content reaches into the bottom-right corner "
            f"(x>{stamp_left:.2f}, y<{stamp_top:.2f}) where YouTube burns in the "
            f"duration stamp -- it will be covered"
        )


class ThumbnailA(Scene):
    """One sealed trace, two siblings, two outcomes."""

    def construct(self):
        parts = build_thumbnail_a()
        check_thumbnail_a(parts)
        # Arrows first so the model glyphs' opaque boxes mask the tips cleanly.
        self.add(
            parts["arrows"], parts["seal"], parts["opus"], parts["haiku"],
            parts["refusal"], parts["reveal"], parts["headline"],
        )


class ThumbnailB(Scene):
    """The seal, intact, with the trace pouring past it."""

    def construct(self):
        parts = build_thumbnail_b()
        check_thumbnail_b(parts)
        self.add(parts["trace"], parts["lock"], parts["headline"])


class ThumbnailC(Scene):
    """A wall of ciphertext with a hole in its side, and the reasoning coming out."""

    def construct(self):
        parts = build_thumbnail_c()
        check_thumbnail_c(parts)
        # ORDER IS LOAD-BEARING, unusually for a still. `opening` is an opaque black
        # patch that erases a span of the capsule's stroke, so it must come after the
        # box and before the trace: after, or there is no hole; before, or it paints
        # over the first characters standing in the doorway.
        self.add(
            parts["box"], parts["lock"], parts["field"],
            parts["opening"], parts["trace"], parts["headline"],
        )


if __name__ == "__main__":
    print(f"frame {config.frame_width:.3f} x {config.frame_height:.3f} units, "
          f"{PX_PER_UNIT:.1f} px/unit, browse feed = "
          f"{PX_PER_UNIT * BROWSE_SCALE:.1f} px/unit\n")

    parts_a = build_thumbnail_a()
    print("ThumbnailA clearances")
    for name, value in _gaps_a(parts_a).items():
        print(f"  {name:<28} {value:>7.3f} u  {value * PX_PER_UNIT:>6.0f} px  "
              f"{value * PX_PER_UNIT * BROWSE_SCALE:>5.1f} px @320")
    print("\nThumbnailA element sizes (browse-feed px)")
    for name in ("seal", "opus", "refusal", "reveal", "headline"):
        mobject = parts_a[name]
        print(f"  {name:<10} {mobject.width:>6.2f} x {mobject.height:>5.2f} u   "
              f"{mobject.width * PX_PER_UNIT * BROWSE_SCALE:>5.1f} x "
              f"{mobject.height * PX_PER_UNIT * BROWSE_SCALE:>5.1f} px")
    check_thumbnail_a(parts_a)
    print("  -> ThumbnailA OK")

    parts_b = build_thumbnail_b()
    print("\nThumbnailB")
    for name, mobject in parts_b.items():
        print(f"  {name:<10} {mobject.width:>6.2f} x {mobject.height:>5.2f} u   "
              f"x [{mobject.get_left()[0]:>6.2f}, {mobject.get_right()[0]:>6.2f}]")
    check_thumbnail_b(parts_b)
    print("  -> ThumbnailB OK")

    parts_c = build_thumbnail_c()
    print("\nThumbnailC")
    for name, mobject in parts_c.items():
        print(f"  {name:<10} {mobject.width:>6.2f} x {mobject.height:>5.2f} u   "
              f"x [{mobject.get_left()[0]:>6.2f}, {mobject.get_right()[0]:>6.2f}]")
    # The pair the whole scene turns on: one of these blocks is read at browse scale
    # and the other must not be, so print both against their own limits.
    print(f"\nThumbnailC read size @320 px  "
          f"(floor {READ_FLOOR_PX:.0f}, texture ceiling {READ_TEXTURE_PX:.0f})")
    print("  trace lines      "
          + ", ".join(f"{px:.1f}" for px in _line_px(parts_c["trace"])) + " px")
    print(f"  cipher lines     {_line_px(parts_c['field'])[-1]:.1f} px (tallest)")
    print(f"  field clearance  "
          f"{parts_c['trace'].get_left()[0] - parts_c['field'].get_right()[0]:.3f} u")
    check_thumbnail_c(parts_c)
    print("  -> ThumbnailC OK")
