# PertFlow talk demo

A scrollable four-section visual for the five-minute talk:
**Problem → Our approach → What it looks like → Results**. Every section shows its final state
as soon as it is on screen; nothing plays by itself, nothing loops, and nothing reacts to scrolling.

## Run

```bash
cd demo
npm install          # once
npm run dev          # http://localhost:5173
```

For the talk, the built version:

```bash
npm run build && npm run preview   # http://localhost:4173
```

Everything is local: no external fonts, images, scripts or APIs.

## Controls

| Key | Action |
|---|---|
| ↓ / → / Page Down / Space | next section |
| ↑ / ← / Page Up | previous section |
| Home / End | first / last section |
| P (or R) | play or replay the current section's animation (sections 1 and 3) |
| N | show or hide presenter notes (hidden by default) |
| F | full screen |

Only two things move, and only when clicked: the **Play/Replay** button on section 1 and the
optional **Replay** on section 3. With the system's "reduce motion" setting on, both show the
final state immediately and scrolling is instant.

## Sections

A title slide (PertFlow, Suraj Godithi · Tuhin Chatterjee), then five slides following the 5-minute
script. Tuhin presents 1–3 (0:00–2:30), Suraj 4–5 (2:30–5:00). Slide titles: The problem's
question, then Why Flow Matching, What Flow Matching Looks Like, What We Built, Results.
Presenter notes (press N) carry the script lines and timings.

1. **The problem.** "When you turn down one gene, can you predict how a whole population of cells
   responds?" Click-to-play dimmer (turned down, not off), then two copies of the same fictional
   cells: every cell shifts the same amount vs some shift more and some barely move, with the same
   average. Footer: the *Nature Methods* benchmark citation (Ahlmann-Eltze, Huber & Anders 2025).
2. **Why flow matching?** Two rows, same illustrated cells as section 1. Diffusion (muted, "not
   tested here"): random noise → remove noise → a generated cloud of cells. Flow matching (what we
   used): the real cells before the change → move them → predicted cells after the knockdown. No
   mention of the guest speaker on screen.
3. **What flow matching looks like.** Fictional dots side by side: ridge's arrows are all the same
   (cloud keeps its shape); flow matching's arrows differ (shape changes). Replay moves the dots;
   the badge says arrows are how the model moves dots, not cells tracked over time.
4. **What we built.** Ridge (shared shift) + Flow (cell-specific adjustment) = PertFlow, with two
   cards: the real held-out split (1,283 train / 183 val / 366 test knockdowns) and STRING as the
   same gene input for both models, with one line comparing ridge on ESM2 and on STRING
   (correlation 0.19 → 0.27 on the test knockdowns).
5. **Results.** Two scorecards with full values and better-direction labels: average-shift
   correlation 0.271 → 0.280 (barely changed), energy distance 0.593 → 0.548 (about 8% lower score,
   not 8% more accurate).

## Look

The style adapts the editorial "research lab" DESIGN.md from
[awesome-design-md](https://github.com/voltagent/awesome-design-md), enlarged for a projector:
ivory paper, oat cards with hairline rules, serif headlines led by bold sans phrases, uppercase
mono section numbers, colour only in the data (grey = start, blue = ridge, orange = PertFlow).
System fonts only.

## Files

```
index.html      the four sections, captions and presenter notes
src/data.js     seeded synthetic clouds for section 3 (start, ridge shift, PertFlow adjustment)
src/main.js     all drawings in their final state; the two click-to-play animations; navigation
src/style.css   layout and type
```
