// Drawing a counting area on a camera picture (Settings page, src/dashboard/settings.py).
// The only JavaScript of the dashboard: Streamlit has no widget for drawing with the mouse.
// Rectangle: drag. Polygon: click each corner, click the first one again (or double-click, or
// Enter) to finish. Then drag a corner to adjust. Esc or Clear starts over.
// Python gets the corners in picture pixels as the component's `shape` value (null = nothing drawn).
// Streamlit calls this function again whenever Python sends new data, so the drawing in progress
// is kept on the root element and the mouse handlers are attached only once.

const HINTS = {
  rect: "Drag on the picture to draw a rectangle.",
  poly: "Click each corner. Click the first corner again, or double-click, to finish.",
  done: "Drag a corner to adjust it, then save the area on the right.",
};

const esc = (text) => String(text).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const path = (pts) => pts.map((p) => p.join(",")).join(" ");

function render(root, s) {
  const svg = root.querySelector("svg");
  const k = s.data.w / (svg.clientWidth || 800);            // picture pixels per screen pixel
  let out = "";
  for (const z of s.data.zones || []) {
    const top = z.points.reduce((a, b) => (b[1] < a[1] || (b[1] === a[1] && b[0] < a[0]) ? b : a));
    const label = esc(z.label) + (z.max ? " · max " + z.max : "");
    out += `<polygon class="zone${z.name === s.data.replacing ? " old" : ""}" points="${path(z.points)}"/>` +
           `<text class="zone-name" x="${top[0] + 8 * k}" y="${top[1] + 20 * k}" font-size="${13 * k}">${label}</text>`;
  }
  if (s.pts.length) {
    const line = s.done ? s.pts : s.pts.concat(s.cursor ? [s.cursor] : []);
    out += `<${s.done ? "polygon" : "polyline"} class="draft" points="${path(line)}"/>`;
    s.pts.forEach((p, i) => {
      out += `<circle class="handle${!s.done && i === 0 && s.pts.length > 2 ? " close" : ""}" data-i="${i}" ` +
             `cx="${p[0]}" cy="${p[1]}" r="${6 * k}"/>`;
    });
  }
  svg.innerHTML = out;
  svg.classList.toggle("adjust", s.done);
  root.querySelectorAll("[data-tool]").forEach((b) => b.classList.toggle("on", b.dataset.tool === s.tool));
  root.querySelector("[data-act=clear]").disabled = !s.pts.length;
  root.querySelector(".hint").textContent = s.done ? HINTS.done : HINTS[s.tool];
}

function bind(root, s) {
  const svg = root.querySelector("svg");
  const point = (e) => {
    const r = svg.getBoundingClientRect();
    const clamp = (v, max) => Math.round(Math.min(Math.max(v, 0), max));
    return [clamp((e.clientX - r.left) / r.width * s.data.w, s.data.w),
            clamp((e.clientY - r.top) / r.height * s.data.h, s.data.h)];
  };
  const near = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]) < 12 * s.data.w / (svg.clientWidth || 800);
  const send = () => s.send("shape", s.done ? s.pts : null);
  const finish = () => {
    if (s.tool !== "poly" || s.done || s.pts.length < 3) return;
    s.done = true; s.cursor = null; send(); render(root, s);
  };
  const clear = () => {
    const had = s.done;
    s.pts = []; s.done = false; s.cursor = null; s.drag = null;
    if (had) send();
    render(root, s);
  };

  svg.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    const p = point(e);
    svg.setPointerCapture(e.pointerId);
    if (s.done && e.target.dataset && e.target.dataset.i !== undefined) {
      s.drag = {corner: Number(e.target.dataset.i)};                       // adjust a corner
    } else if (s.tool === "rect") {
      s.pts = []; s.done = false; s.drag = {from: p};
    } else if (s.done) {
      s.pts = [p]; s.done = false;                                         // a new polygon
    } else if (s.pts.length > 2 && near(p, s.pts[0])) {
      finish();
    } else if (!s.pts.length || !near(p, s.pts[s.pts.length - 1])) {       // (a double-click's 2nd click adds nothing)
      s.pts.push(p);
    }
    render(root, s);
  });
  svg.addEventListener("pointermove", (e) => {
    const p = point(e);
    if (s.drag && s.drag.corner !== undefined) s.pts[s.drag.corner] = p;
    else if (s.drag && s.drag.from) {
      const a = s.drag.from;
      s.pts = [[a[0], a[1]], [p[0], a[1]], [p[0], p[1]], [a[0], p[1]]];
    } else if (s.tool === "poly" && !s.done && s.pts.length) s.cursor = p;
    else return;
    render(root, s);
  });
  svg.addEventListener("pointerup", () => {
    if (s.drag && s.drag.from) {
      const [a, , c] = s.pts.length === 4 ? s.pts : [[0, 0], 0, [0, 0]];
      const k = s.data.w / (svg.clientWidth || 800);
      if (Math.abs(c[0] - a[0]) > 12 * k && Math.abs(c[1] - a[1]) > 12 * k) s.done = true;
      else s.pts = [];                                                     // a click, not a drag
      send();
    } else if (s.drag) send();
    s.drag = null;
    render(root, s);
  });
  svg.addEventListener("dblclick", finish);
  root.addEventListener("keydown", (e) => {
    if (e.key === "Escape") clear();
    if (e.key === "Enter") finish();
  });
  root.querySelectorAll("[data-tool]").forEach((b) => b.addEventListener("click", () => {
    s.tool = b.dataset.tool;
    if (!s.done) { s.pts = []; s.cursor = null; }
    render(root, s);
  }));
  root.querySelector("[data-act=clear]").addEventListener("click", clear);
  root.querySelector("img").addEventListener("load", () => render(root, s));
  new ResizeObserver(() => render(root, s)).observe(svg);
}

export default function (component) {
  const { data, parentElement, setStateValue } = component;
  const root = parentElement.querySelector(".draw");
  const s = root.__s || (root.__s = {tool: "rect", pts: [], done: false, cursor: null, drag: null});
  s.data = data;
  s.send = setStateValue;
  const img = root.querySelector("img");
  if (img.getAttribute("src") !== data.image) img.setAttribute("src", data.image);
  root.querySelector("svg").setAttribute("viewBox", `0 0 ${data.w} ${data.h}`);
  if (!s.bound) { s.bound = true; bind(root, s); }
  render(root, s);
}
