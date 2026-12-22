// The interval contour chart of what the tutor plays (and, later, what the player plays), drawn in SVG.
// Fed with the events of the openxen tutor's screen stream (host/tutor/screen.py): a chart is sent
// whole once; afterwards only its clock, the note waited for, key presses, the teacher's notes and
// marks. The playhead runs on this page's own copy of the clock, so it moves every frame.
//
//   const chart = new ContourChart(svgElement, {onActive})
//   chart.event(ev)            // every screen event
//
// Notes view: every moment of the score is one column, evenly spaced. Rhythm view: x is time.
// y: steps of the tuning above the first note of the melody. Melody and bass are two lines over
// each other. The playhead stays a third from the left; the y range follows what is visible.

(function () {
  const NS = "http://www.w3.org/2000/svg";
  const LINE = {upper: "#e6e9f0", lower: "#6fa8ff"};       // the two hands' lines
  const COL_W = 64, PX_PER_S = 110, PAD_Y = 0.12;
  const LINGER_MS = 6000;                                   // a finished chart stays this long

  function el(name, attrs, parent) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  class ContourChart {
    constructor(svg, opts) {
      this.svg = svg; this.opts = opts || {};
      this.settings = {view: "notes", show: "auto"};
      this.chart = null; this.clock = null; this.at = null; this.notes = []; this.marks = []; this.presses = []; this.played = [];
      this.ended = 0; this.localView = null;
      this.yLo = null; this.yHi = null; this.scrollX = null;
      this.layers = {};
      for (const name of ["grid", "marks", "expected", "labels", "notes", "played", "playhead"])
        this.layers[name] = el("g", {class: "l-" + name}, svg);
      this._frame = this._frame.bind(this);
      requestAnimationFrame(this._frame);
    }

    get view() { return this.localView || this.settings.view; }
    toggleView() { this.localView = this.view === "notes" ? "rhythm" : "notes"; this._build(); }

    active() {
      if (this.settings.show === "hide") return false;
      if (this.settings.show === "show") return !!this.chart;
      return !!this.chart && (!this.ended || performance.now() - this.ended < LINGER_MS);
    }

    event(ev) {
      switch (ev.type) {
        case "settings": this.settings = {view: ev.view, show: ev.show}; this.localView = null; this._build(); break;
        case "chart": this.chart = ev; this.clock = null; this.at = null; this.notes = []; this.marks = []; this.presses = []; this.played = [];
                      this.ended = 0; this.yLo = this.yHi = this.scrollX = null; this._prepare(); this._build(); break;
        case "clock": this.clock = {pos: ev.pos, rate: ev.rate, paused: ev.paused, t0: performance.now()}; break;
        case "at": this.at = ev.i; break;
        case "press": this.presses.push({...ev, t: performance.now()}); if (this.presses.length > 400) this.presses.shift(); break;
        case "played": this._played(ev); break;
        case "notes": this.notes = ev.items; this._build(); break;
        case "marks": this.marks = ev.items; this._build(); break;
        case "chart_end": this.ended = performance.now(); break;
      }
      this._tellActive();
    }

    // the player's notes, as the tutor judged them: right ones fill their note, wrong ones are a red
    // cross at the height played, joined to the note expected and marked with the difference in steps
    _played(ev) {
      if (!this.chart) return;
      const notes = this.chart.notes, n = ev.i != null ? notes[ev.i] : null;
      if (ev.ok && n) { n.done = true; if (ev.off != null) n.off = ev.off; }
      else {
        const shift = n && n.s === "lower" ? this.bassShift * this.chart.edo : 0;
        this.played.push({p: ev.p, name: ev.n, y: ev.p - this.ref + shift, i: ev.i, dy: ev.dy, pos: ev.pos,
                          col: n ? n.col : null, wall: performance.now()});
        if (this.played.length > 200) this.played.shift();
      }
      this._dirtyPlayed = true;
    }

    _tellActive() {
      const on = this.active();
      if (on !== this._wasActive) { this._wasActive = on; if (this.opts.onActive) this.opts.onActive(on); }
    }

    // --- the score in the chart's terms ---
    _prepare() {
      const notes = this.chart.notes;
      // heights are steps from the melody's first note. The bass is drawn whole octaves higher, so the
      // two lines run near each other (in piano music they lie two or three octaves apart, and on one
      // scale both would flatten); shapes and interval sizes stay exact, the key says by how much.
      const bass = notes.filter(n => n.s === "lower" && !n.ch), melody = notes.filter(n => n.s === "upper" && !n.ch);
      const ref = (melody[0] || bass[0] || notes[0] || {p: 0}).p;
      this.hasBass = bass.length > 0 && melody.length > 0;
      const edo = this.chart.edo, mean = a => a.reduce((x, n) => x + n.p, 0) / a.length;
      let k = 0;
      if (this.hasBass) {
        k = Math.round((mean(melody) - mean(bass)) / edo);
        if (mean(bass) + k * edo > mean(melody)) k -= 1;
        k = Math.max(0, k);
      }
      this.bassShift = k;
      this.ref = ref;
      // columns: every moment something starts, in order
      const times = [...new Set(notes.map(n => n.t))].sort((a, b) => a - b);
      this.times = times;
      this.colOf = new Map(times.map((t, i) => [t, i]));
      for (const n of notes) { n.col = this.colOf.get(n.t); n.y = n.p - ref + (n.s === "lower" ? k * edo : 0); }
    }

    _x(n) { return this.view === "rhythm" ? n.t * PX_PER_S : n.col * COL_W; }
    _xAtPos(pos) {                      // the playhead's x for a clock position
      if (this.view === "rhythm") return pos * PX_PER_S;
      const t = this.times; if (!t.length) return 0;
      let i = 0; while (i + 1 < t.length && t[i + 1] <= pos) i++;
      if (pos <= t[0]) return 0;
      const next = i + 1 < t.length ? t[i + 1] : this.chart.length || t[i] + 1;
      const f = Math.max(0, Math.min(1, (pos - t[i]) / Math.max(1e-6, next - t[i])));
      return (i + f) * COL_W;
    }
    _pos() {
      const c = this.clock; if (!c) return null;
      let pos = c.paused ? c.pos : c.pos + (performance.now() - c.t0) / 1000 * c.rate;
      const L = this.chart.length;
      if (L > 0 && this.chart.repeat !== 1 && pos >= L) pos = pos % L;
      return pos;
    }
    _currentCol(pos) {
      if (this.chart.mode === "player" && this.at && this.at.length) return this.chart.notes[this.at[0]].col;
      if (pos == null) return 0;
      let i = -1; for (const [k, t] of this.times.entries()) if (t <= pos + 1e-6) i = k;
      return i;
    }

    // --- drawing: the static part once per change, the moving part every frame ---
    _build() {
      for (const k in this.layers) if (!["playhead"].includes(k)) this.layers[k].replaceChildren();
      if (!this.chart) return;
      const notes = this.chart.notes, L = this.layers;
      const edo = this.chart.edo;
      // marks: stretches the teacher points at
      for (const m of this.marks) {
        const a = notes[m.from], b = notes[m.to]; if (!a || !b) continue;
        el("rect", {"data-x0": this._x(a) - COL_W * 0.4, "data-x1": this._x(b) + COL_W * 0.4, class: "mark"}, L.marks);
      }
      // the lines of the two hands (main notes), then the notes as points
      for (const staff of ["lower", "upper"]) {
        const main = notes.filter(n => n.s === staff && !n.ch);
        if (main.length < 1) continue;
        el("path", {class: "line " + staff, "data-pts": JSON.stringify(main.map(n => [this._x(n), n.y, this.view === "rhythm" ? n.d * PX_PER_S : 0])),
                    stroke: LINE[staff]}, L.expected);
      }
      for (const n of notes) {
        el("circle", {class: "note " + n.s + (n.ch ? " ch" : ""), "data-i": n.i, "data-x": this._x(n), "data-y": n.y,
                      fill: n.c || LINE[n.s], r: n.ch ? 4.5 : 6}, L.notes);
        if (n.mv && n.s === "upper") {
          const up = n.mv[1] > 0, rel = n.y;
          el("text", {class: "mv", "data-x": this._x(n), "data-y": n.y, "data-up": up ? 1 : 0, "data-size": Math.abs(n.mv[1])},
             L.labels).textContent = `${up ? "Up" : "Down"} ${n.mv[0]} (${rel >= 0 ? "+" : ""}${rel})`;
        }
      }
      // the teacher's notes: bubbles pointing at their note
      for (const a of this.notes) {
        const n = notes[a.at]; if (!n) continue;
        const g = el("g", {class: "bubble", "data-x": this._x(n), "data-y": n.y}, L.labels);
        el("path", {class: "tail"}, g); el("rect", {rx: 7}, g);
        el("text", {}, g).textContent = a.text;
      }
      this._labelsFitted = false;
    }

    _frame() {
      requestAnimationFrame(this._frame);
      this._tellActive();
      if (!this.chart || !this.active()) return;
      const W = this.svg.clientWidth || 600, H = this.svg.clientHeight || 300;
      const top = 34 + (this.opts.topInset ? this.opts.topInset() : 0), bottom = H - 26, notes = this.chart.notes;
      const pos = this._pos();
      const cur = this._currentCol(pos);
      // where the view is: the playhead a third from the left
      let headX = this.chart.mode === "player" ? (cur >= 0 ? (this.view === "rhythm" ? this.times[cur] * PX_PER_S : cur * COL_W) : 0)
                                                : (pos == null ? 0 : this._xAtPos(Math.max(0, pos)));
      const wantScroll = headX - W / 3;
      this.scrollX = this.scrollX == null ? wantScroll
                   : this.chart.mode === "player" ? this.scrollX + (wantScroll - this.scrollX) * 0.18 : wantScroll;
      const sx = this.scrollX;
      // the y range: what is visible, at least about a fifth, eased
      const vis = notes.filter(n => { const x = this._x(n) - sx; return x > -COL_W && x < W + COL_W; });
      let lo = Math.min(0, ...vis.map(n => n.y)), hi = Math.max(0, ...vis.map(n => n.y));
      const minSpan = Math.round(this.chart.edo * 7 / 12);
      if (hi - lo < minSpan) { const mid = (hi + lo) / 2; lo = mid - minSpan / 2; hi = mid + minSpan / 2; }
      const pad = (hi - lo) * PAD_Y; lo -= pad; hi += pad;
      if (this.yLo == null || lo < this.yLo || hi > this.yHi || (this.yHi - this.yLo) > 1.8 * (hi - lo)) { this._tLo = lo; this._tHi = hi; }
      if (this.yLo == null) { this.yLo = lo; this.yHi = hi; }
      this.yLo += ((this._tLo ?? lo) - this.yLo) * 0.12; this.yHi += ((this._tHi ?? hi) - this.yHi) * 0.12;
      const Y = v => bottom - (v - this.yLo) / (this.yHi - this.yLo) * (bottom - top);
      const X = x => x - sx;

      // grid: the starting note, octaves, bar lines in the rhythm view
      const G = this.layers.grid; G.replaceChildren();
      const edo = this.chart.edo;
      for (let k = Math.ceil(this.yLo / edo); k <= Math.floor(this.yHi / edo); k++) {
        const y = Y(k * edo);
        el("line", {x1: 0, x2: W, y1: y, y2: y, class: k === 0 ? "zero" : "octave"}, G);
        el("text", {x: 6, y: y - 4, class: "axis"}, G).textContent = k === 0 ? `${notes.find(n => n.y === 0 && n.s === "upper")?.n || ""} 0` : `${k > 0 ? "+" : ""}${k * edo} (octave)`;
      }
      // the key of the two lines
      if (this.hasBass) {
        let kx = 10;
        const lower = this.bassShift ? `Bass, ${this.bassShift === 1 ? "an octave" : this.bassShift + " octaves"} lower` : "Bass";
        for (const [staff, word] of [["upper", "Melody"], ["lower", lower]]) {
          el("line", {x1: kx, x2: kx + 18, y1: 14, y2: 14, stroke: LINE[staff], class: "keyline"}, G);
          el("text", {x: kx + 24, y: 18, class: "keytext"}, G).textContent = word;
          kx += 24 + word.length * 7.5 + 18;
        }
      }
      if (this.view === "rhythm") for (const [n, t] of this.chart.bars || []) {
        const x = X(t * PX_PER_S); if (x < 0 || x > W) continue;
        el("line", {x1: x, x2: x, y1: top - 6, y2: bottom, class: "bar"}, G);
        el("text", {x: x + 3, y: bottom + 16, class: "axis"}, G).textContent = n;
      }
      // marks
      for (const r of this.layers.marks.children) {
        r.setAttribute("x", X(+r.dataset.x0)); r.setAttribute("width", +r.dataset.x1 - +r.dataset.x0);
        r.setAttribute("y", top - 8); r.setAttribute("height", bottom - top + 16);
      }
      // lines: ahead of the playhead faint (expected), behind it solid
      const curX = cur >= 0 ? (this.view === "rhythm" ? this.times[cur] * PX_PER_S : cur * COL_W) : -1;
      for (const p of this.layers.expected.children) {
        const pts = JSON.parse(p.dataset.pts);
        let d = "";
        pts.forEach(([x, y, len], k) => {
          d += (k ? " L" : "M") + X(x).toFixed(1) + " " + Y(y).toFixed(1);
          if (len) d += " L" + X(x + len * 0.92).toFixed(1) + " " + Y(y).toFixed(1);
        });
        p.setAttribute("d", d);
      }
      // notes: past solid, ahead faint, the current one ringed
      const curSet = new Set(this.chart.mode === "player" && this.at ? this.at : notes.filter(n => n.col === cur).map(n => n.i));
      for (const c of this.layers.notes.children) {
        const x = X(+c.dataset.x), y = Y(+c.dataset.y), i = +c.dataset.i;
        c.setAttribute("cx", x); c.setAttribute("cy", y);
        const ahead = +c.dataset.x > curX + 0.5;
        c.setAttribute("opacity", ahead ? 0.45 : 1);
        c.classList.toggle("now", curSet.has(i));
      }
      // move labels: above a rise, below a fall; one that would collide with the one before is dropped
      let lastRight = -1e9;
      for (const t of this.layers.labels.querySelectorAll("text.mv")) {
        const x = X(+t.dataset.x), y = Y(+t.dataset.y), up = t.dataset.up === "1";
        t.setAttribute("x", x); t.setAttribute("y", up ? y - 12 : y + 20);
        const w = t.textContent.length * 6.6;
        const show = x - w / 2 > lastRight + 4 && x > -w && x < W + w;
        t.setAttribute("visibility", show ? "visible" : "hidden");
        if (show) lastRight = x + w / 2;
      }
      // the teacher's bubbles
      for (const g of this.layers.labels.querySelectorAll("g.bubble")) {
        const x = X(+g.dataset.x), y = Y(+g.dataset.y);
        const [tail, rect, text] = g.children;
        const w = text.textContent.length * 7.4 + 16, h = 24;
        const bx = Math.max(4, Math.min(W - w - 4, x - w / 2)), by = Math.max(24, y - 66);
        rect.setAttribute("x", bx); rect.setAttribute("y", by); rect.setAttribute("width", w); rect.setAttribute("height", h);
        text.setAttribute("x", bx + 8); text.setAttribute("y", by + 16.5);
        tail.setAttribute("d", `M${Math.min(Math.max(x, bx + 10), bx + w - 10) - 6} ${by + h} L${x} ${y - 8} L${Math.min(Math.max(x, bx + 10), bx + w - 10) + 6} ${by + h} Z`);
      }
      // the playhead
      const P = this.layers.playhead; P.replaceChildren();
      if (this.chart.mode === "clock" && pos != null) {
        const x = X(headX);
        el("line", {x1: x, x2: x, y1: top - 10, y2: bottom + 4, class: "head"}, P);
      }
      // the player's notes
      const PL = this.layers.played; PL.replaceChildren();
      for (const n of notes) {
        if (!n.done) continue;
        const x = X(this._x(n)), y = Y(n.y);
        if (x < -20 || x > W + 20) continue;
        el("circle", {cx: x, cy: y, r: n.ch ? 7 : 9, class: "done"}, PL);
        if (this.view === "rhythm" && n.off != null && Math.abs(n.off) > 0.06) {      // early or late: where it really came
          const ax = X((n.t + n.off) * PX_PER_S);
          el("line", {x1: x, x2: ax, y1: y + 12, y2: y + 12, class: n.off < 0 ? "early" : "late"}, PL);
        }
      }
      let k = 0;
      for (const w of this.played) {
        const n = w.i != null ? notes[w.i] : null;
        let x;
        if (this.view === "rhythm" && w.pos != null) x = X(w.pos * PX_PER_S);
        else if (n) x = X(this._x(n)) + 10 + 6 * (k++ % 3);
        else x = X(headX);
        if (x < -20 || x > W + 20) continue;
        const y = Y(w.y);
        if (n) {
          el("line", {x1: x, y1: y, x2: X(this._x(n)), y2: Y(n.y), class: "miss-link"}, PL);
          if (w.dy) el("text", {x: x + 9, y: y + 4, class: "miss-dy"}, PL).textContent = (w.dy > 0 ? "+" : "\u2212") + Math.abs(w.dy);
        }
        el("path", {d: `M${x - 5} ${y - 5} L${x + 5} ${y + 5} M${x + 5} ${y - 5} L${x - 5} ${y + 5}`, class: "miss"}, PL);
      }
    }
  }

  window.ContourChart = ContourChart;
})();
