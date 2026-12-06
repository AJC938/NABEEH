# Design System: NABEEH dashboard

Since 2026-11-18 the dashboard follows the team's **NABEEH design system** (the zip
`design_system_Senior_Project`: its `README.md` is the source; tokens in its `tokens/tokens.json`).
The tokens live in `style.css` (`:root`, under the system's own names) and `.streamlit/config.toml`
(`[theme]`); change them there, not in single elements. The older names in `style.css` (`--bg`,
`--panel`, `--accent`, …) are mapped onto the tokens so the rules below them did not have to change.
The layout is unchanged from before (see sections 4-6); only the identity changed.

## 1. Atmosphere
**Attentive, calm, precise.** The operator is under pressure (a lost child, a crowd), so the screen
is clear at a glance, with no decorative noise. Black is the base and camera video is the hero.
Light blue is the voice of the system. **Yellow means "attention / found"** and is used sparingly:
if everything is yellow, nothing is.

## 2. Colours (Dark mode = "night"; the only mode the dashboard uses)
| Token | Value | Used for |
|---|---|---|
| `bg-000` | #0a0b0d | page background; the frame behind every picture |
| `bg-100` | #14171c | panels, camera list, camera cards, time bar |
| `bg-200` | #1e232b | inputs, buttons, hovered rows, menus |
| `line` | #2a303a | hairline dividers and panel edges only |
| `line-strong` | #6b7588 | borders of inputs, buttons and focusable controls |
| `ink` | #f2f4f7 | main text |
| `ink-muted` | #9aa4b4 | secondary text: captions, labels, times (the system has two text levels) |
| `sky` | #6ccaff | interaction: primary button, open tab text, focus ring, links, tracking boxes, LIVE dot, fine cameras |
| `sky-soft` | #12344d | the chosen tab, mode, layout, list row, day; confirmed badge |
| `yellow` | #ffd43b | attention only: alerts, over-limit counts, the waiting badge, search matches, the followed person |
| `on-accent` / `on-yellow` | #0a0b0d | text on sky / yellow fills |

- **There is no green.** LIVE and fine = sky; alert, over limit, waiting = yellow;
  false alarm / rejected = grey (`bg-200` + `ink-muted`); confirmed = `sky-soft` + `sky`.
  Streamlit's success / error boxes are recoloured the same way in `config.toml`.
- **Fall / person-down exception (user, 2026-11-19):** red `#eb4848` is reserved for a
  "Possible fall" or "Person down" box after the respective rule confirms its evidence. A rapid
  fall and sustained lying-down evidence have separate labels and alert types. The red box remains
  visible with pose joints hidden or another person followed. Pending identity adds no P-number.
  The same red marks the frozen local encounter in alert screenshots and recorded review.
  The saved alert stays available after the person sits up or the current red box clears.
- **Primary button** = sky fill + dark text, one per screen. The Settings "N Over-Limit Alerts"
  button is the one yellow button (it leads to alerts).
- **Yellow badge** = yellow fill + dark text (camera "ALERT", "Waiting", "HIGH", "14 / 5" over the limit).
- **Focus ring** = 2 px sky, 2 px offset.
- **No shadows, no glows, no gradients** (this replaces the 2026-10-08 "glassy and glowy" finish):
  layers are told apart by `bg-000 → bg-100 → bg-200`. Bars over video are see-through `bg-000`.
- Two derived values (not in the system, written down here): `--raised` #262c36 (hover of a control
  that is already `bg-200`) and `--yellow-soft` (12% yellow, behind a medium-severity badge).

## 3. Typography
- **IBM Plex Sans Arabic** for all text (Arabic and Latin), **IBM Plex Mono** for machine data.
  Weights 400 / 500 / 700 only. The font files are in `src/dashboard/static/fonts/` (open font
  licence, `OFL.txt`) and served by Streamlit (`enableStaticServing`, `[[theme.fontFaces]]`): no
  request to Google, works offline.
- Sizes: page title 24/700, panel heading 18/500, label (buttons, tabs, field labels) 13/500,
  caption 12/400 in `ink-muted`. The base size stays 14 px so every control is still 35 px high
  (the layout was measured with it).
- **Mono** = camera ids, clocks, dates, counts ("18 / 20"), similarity scores, time ruler, page
  numbers, the state words (LIVE, REPLAY, ALERT), group names in the camera list, column titles,
  and the small uppercase labels (letter-spaced .08em). Names and sentences stay in the sans font.
- Clocks and counts use tabular digits.

## 4. Logo and name
- The product is **NABEEH** (Arabic نبيه). The tab bar shows the system's **primary logo for dark
  backgrounds** (`assets/nabeeh-lockup-dark.svg`: eye mark + NABEEH + نبيه), 40 px high (≥ 120 px
  wide), as an image (`st.html` removes inline SVG). Never retype the name in a font, recolour,
  stretch or add effects.
- Page title "NABEEH"; browser / app icon = the system's app icon (`assets/nabeeh-app-icon.png` →
  `make_icon.py` → `icon.png` + `icon.ico`); desktop shortcut "NABEEH".

## 5. Video overlays (`overlays.py`, OpenCV, BGR)
- Tracking box = 2 px sky, every person the same colour (the system's tracking box). The followed
  person, a search match and an alert's person are **yellow**; a confirmed search match is drawn
  thicker with "FOUND". Others (when one person is followed) grey. A live person is followed on
  every camera (same number = same person); the big picture moves to the camera that shows them.
- A rule-confirmed possible fall or person down overrides the above with a red box and label; suspected
  falls keep the ordinary palette. The operator still confirms or rejects the alert.
- Capacity zone = sky, yellow when over its limit. Hazard zones and alerts = yellow.
- The Settings drawing tool: saved zones sky, the shape being drawn white with sky corner handles,
  the first corner yellow while a polygon is open.

## 6. Components and layout (unchanged)
- Corners: panels and cards 14 (`radius-lg`), controls 8 (`radius-md`), badges and chips 4
  (`radius-sm`). Control height 35 px. 10 px gutters.
- Tab bar 55 px (logo as wide as the camera list, then Live Feed, Recordings, Search, Settings; the
  page's buttons at its right end), camera list 225 px, one left edge, pictures never cropped
  (16:9 cards, pages when many cameras), Spotlight / Grid, focus view with the floating mode bar,
  Recordings = one camera with the time bar joined to it (white playhead), Alerts page tiles and
  cards (3 px severity edge: yellow high, faint yellow medium), Settings sections.
- Hover answers the mouse, small and never moving the layout (pictures grow 3% inside their frame,
  buttons lift 1 px, borders turn sky). `prefers-reduced-motion` turns motion off.

## 7. Voice
Short sentences, information first, calm even in alerts (yellow is enough: no exclamation marks).
Technical terms in English inside the mono font. Example: "Match found, CCTV 2, 2 min ago" rather
than "The matching operation was completed successfully".

## 8. Not used from the design system (on purpose)
- **Light ("day") mode:** the dashboard is a dark control-room screen; the tokens are ready if
  it is wanted later.
- **Graphic language** (corner lines, faint tracking background, hero frame with a diamond): made
  for the poster and the stand; on an operator screen every pixel is camera space.
- **Camera names** stay "CCTV 1" (the user's choice) rather than the prototype's `CAM_A`; they
  are set in mono like the system's camera ids.

## 9. Banned
No second decorative accent, no green, no red except fall/person-down evidence, no yellow text on light backgrounds, no shadows / glows /
gradients, no weights other than 400 / 500 / 700, no emojis or em dashes in interface text, no
decorative dots (a dot shows a real state).
