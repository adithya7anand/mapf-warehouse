/* Shared navigation and drawing helpers for the step-by-step explainer.
   Pages load data.js (and demo-trace.js where needed) before this file. */
(function () {
  "use strict";

  const STEPS = [
    { n: 1, f: "01-problem.html", t: "The problem we study", p: "Question" },
    { n: 2, f: "02-map.html", t: "The warehouse map and its aisle segments", p: "World" },
    { n: 3, f: "03-congestion.html", t: "Hidden congestion and robot reports", p: "World" },
    { n: 4, f: "04-hmm-filter.html", t: "M1: the HMM filter", p: "M1" },
    { n: 5, f: "05-risk-map.html", t: "M1: from belief to a risk map", p: "M1" },
    { n: 6, f: "06-baum-welch.html", t: "M1: learning the model with Baum–Welch", p: "M1" },
    { n: 7, f: "07-assignment.html", t: "M2: tasks, the queue and greedy rules", p: "M2" },
    { n: 8, f: "08-learned-assignment.html", t: "M2: Q-learning, DQN and Double DQN", p: "M2" },
    { n: 9, f: "09-collision-free-paths.html", t: "M3: paths that do not collide", p: "M3" },
    { n: 10, f: "10-rolling-windows.html", t: "M3: rolling windows and risk cost", p: "M3" },
    { n: 11, f: "11-one-tick.html", t: "One tick of the full system", p: "System" },
    { n: 12, f: "12-fair-tests.html", t: "How we test fairly", p: "Testing" },
    { n: 13, f: "13-results-m1.html", t: "Results: estimation (E1–E3)", p: "Results" },
    { n: 14, f: "14-results-m2.html", t: "Results: assignment (E4–E5)", p: "Results" },
    { n: 15, f: "15-results-m3.html", t: "Results: routing (E6–E8)", p: "Results" },
    { n: 16, f: "16-results-system.html", t: "Results: the full system (E9)", p: "Results" },
    { n: 17, f: "17-verdict.html", t: "The verdict on four hypotheses", p: "Results" },
    { n: 18, f: "18-timeline.html", t: "How we built it, and what remains", p: "Delivery" }
  ];
  const PHASES = {
    Question: "The question", World: "The simulated world", M1: "Module 1: estimation",
    M2: "Module 2: assignment", M3: "Module 3: routing", System: "The full system",
    Testing: "Fair tests", Results: "Results", Delivery: "Delivery"
  };

  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  /* ---------- theme-aware redraw ---------- */
  const redraws = [];
  function redrawAll() { for (const f of redraws) { try { f(); } catch (e) { console.error(e); } } }
  const themeWatch = new MutationObserver(redrawAll);
  themeWatch.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  const mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  if (mq && mq.addEventListener) mq.addEventListener("change", redrawAll);

  let probe = null;
  function color(name) {
    if (!probe) { probe = document.createElement("i"); probe.style.display = "none"; document.body.appendChild(probe); }
    probe.style.color = name.startsWith("--") ? "var(" + name + ")" : name;
    return getComputedStyle(probe).color;
  }

  /* fig(el, draw): call draw(W, H) now, on resize and on theme change */
  function fig(el, draw) {
    if (!el) return;
    let last = "";
    const run = (force) => {
      const W = el.clientWidth, H = el.clientHeight;
      if (!W || !H) return;
      const key = W + "x" + H;
      if (!force && key === last) return;
      last = key;
      draw(W, H);
    };
    const sizeWatch = new ResizeObserver(() => run(false));
    sizeWatch.observe(el);
    redraws.push(() => run(true));
    run(true);
  }

  /* ---------- navigation ---------- */
  function nav() {
    const here = Number(document.body.dataset.step || 0);
    const strip = document.querySelector(".strip");
    if (strip) {
      strip.innerHTML = "<ol>" + STEPS.map((s, i) => {
        const gap = i > 0 && STEPS[i - 1].p !== s.p ? ' class="gap"' : "";
        const cur = s.n === here ? ' aria-current="page"' : "";
        return "<li" + gap + '><a href="' + s.f + '"' + cur + ' title="Step ' + s.n + ": " + esc(s.t) +
          '" aria-label="Step ' + s.n + ": " + esc(s.t) + '">' + s.n + "</a></li>";
      }).join("") + "</ol>";
      const cur = strip.querySelector("[aria-current]");
      if (cur) strip.scrollLeft = Math.max(0, cur.offsetLeft - strip.clientWidth / 2);
    }
    const pager = document.getElementById("pager");
    if (pager) {
      const i = STEPS.findIndex((s) => s.n === here);
      const prev = i > 0 ? STEPS[i - 1] : null;
      const next = i >= 0 && i < STEPS.length - 1 ? STEPS[i + 1] : null;
      const card = (s, cls, word) => s
        ? '<a class="' + cls + '" href="' + s.f + '"><span class="no">' + s.n + "</span><small>" + word + "</small><b>" + esc(s.t) + "</b></a>"
        : '<a class="' + cls + '" href="index.html"><span class="no">↩</span><small>' + word + "</small><b>Back to the overview</b></a>";
      pager.innerHTML = card(prev, "prev", "Previous step") + card(next, "next", next ? "Next step" : "Finished");
    }
  }

  /* ---------- warehouse map on canvas ---------- */
  const segCache = {};
  function segIndex(M) {
    if (segCache[M.name]) return segCache[M.name];
    const a = new Int32Array(M.rows * M.cols).fill(-1);
    M.segments.forEach((s, k) => {
      for (let r = s[0]; r <= s[2]; r++) for (let c = s[1]; c <= s[3]; c++) a[r * M.cols + c] = k;
    });
    segCache[M.name] = a;
    return a;
  }
  /* opts: map ('map1'|'map2'|object with rows, cols, grid, segments, name), crop [r0,c0,r1,c1],
     mode 'plain'|'segments', fill(r, c, seg) -> css colour or null, robots [{r,c,color,label}],
     outline [[r0,c0,r1,c1,colour]] */
  function drawMap(box, opts) {
    const D = window.EXPLAINER_DATA || {};
    const M = typeof opts.map === "string" ? D.maps[opts.map] : opts.map;
    const crop = opts.crop || [0, 0, M.rows - 1, M.cols - 1];
    const rows = crop[2] - crop[0] + 1, cols = crop[3] - crop[1] + 1;
    box.classList.add("mapbox");
    box.style.aspectRatio = cols + " / " + rows;
    let cv = box.querySelector("canvas");
    if (!cv) { cv = document.createElement("canvas"); box.appendChild(cv); }
    if (opts.label) { cv.setAttribute("role", "img"); cv.setAttribute("aria-label", opts.label); }
    const seg = M.segments ? segIndex(M) : null;
    fig(box, (W, H) => {
      const dpr = window.devicePixelRatio || 1;
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      const g = cv.getContext("2d");
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      const s = W / cols;
      const shelf = color("--rack"), open = color("--panel"), tintA = color("--seq1");
      const hseg = color("--tape");
      g.fillStyle = open; g.fillRect(0, 0, W, H);
      const inset = s >= 4 ? Math.min(1, s * 0.12) : 0;
      for (let r = crop[0]; r <= crop[2]; r++) {
        for (let c = crop[1]; c <= crop[3]; c++) {
          const x = (c - crop[1]) * s, y = (r - crop[0]) * s;
          const wall = M.grid[r][c] !== ".";
          if (wall) { g.fillStyle = shelf; g.fillRect(x, y, s + 0.5, s + 0.5); continue; }
          const k = seg ? seg[r * M.cols + c] : -1;
          let fillc = null;
          if (opts.fill) fillc = opts.fill(r, c, k);
          else if (opts.mode === "segments" && k >= 0) {
            const S = M.segments[k];
            fillc = S[0] === S[2] ? hseg : (k % 2 ? tintA : color("--grid"));
          }
          if (fillc) { g.fillStyle = fillc; g.fillRect(x + inset, y + inset, s - 2 * inset, s - 2 * inset); }
        }
      }
      for (const o of opts.outline || []) {
        g.strokeStyle = color(o[4] || "--ink"); g.lineWidth = Math.max(1.5, s * 0.25);
        g.strokeRect((o[1] - crop[1]) * s, (o[0] - crop[0]) * s, (o[3] - o[1] + 1) * s, (o[2] - o[0] + 1) * s);
      }
      for (const rb of opts.robots || []) {
        const cx = (rb.c - crop[1] + 0.5) * s, cy = (rb.r - crop[0] + 0.5) * s;
        const rad = Math.max(3, s * 0.42);
        g.beginPath(); g.arc(cx, cy, rad + 1.5, 0, 7); g.fillStyle = open; g.fill();
        g.beginPath(); g.arc(cx, cy, rad, 0, 7); g.fillStyle = color(rb.color || "--ink"); g.fill();
        if (rb.label && rad >= 7) {
          g.fillStyle = "#fff"; g.font = "600 " + Math.round(rad * 1.1) + "px Barlow, system-ui, sans-serif";
          g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(rb.label, cx, cy + 0.5);
        }
      }
      if (opts.after) opts.after(g, s, crop);
    });
  }

  /* ---------- tooltip ---------- */
  function tipFor(el) {
    let tip = el.querySelector(".tip");
    if (!tip) { tip = document.createElement("div"); tip.className = "tip"; el.appendChild(tip); }
    return {
      show(html, x, y) {
        tip.innerHTML = html; tip.style.display = "block";
        const W = el.clientWidth, w = tip.offsetWidth;
        tip.style.left = Math.max(0, Math.min(W - w, x + 12)) + "px";
        tip.style.top = Math.max(0, y - tip.offsetHeight - 10) + "px";
      },
      hide() { tip.style.display = "none"; }
    };
  }

  const niceTicks = (lo, hi, n) => {
    const span = hi - lo || 1, raw = span / Math.max(1, n);
    const p = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((v) => v >= raw) || raw;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  };

  /* line(el, spec): spec = {x:{min,max,ticks,fmt,label}, y:{min,max,ticks,fmt,label},
     series:[{name, c:'--s1', pts:[[x,y]], band:[[x,lo,hi]]}], refs:[{y,name}], tip:(x,rows)=>html} */
  function line(el, spec) {
    const key = document.createElement("ul");
    key.className = "key";
    const swBg = (s) => s.dash ? "repeating-linear-gradient(90deg,var(" + s.c + ") 0 5px,transparent 5px 8px)" : "var(" + s.c + ")";
    key.innerHTML = spec.series.map((s) => '<li><span class="sw line" style="background:' + swBg(s) + '"></span>' + esc(s.name) + "</li>").join("") +
      (spec.refs || []).map((r) => '<li><span class="sw line" style="background:var(--ink2);height:2px"></span>' + esc(r.name) + "</li>").join("");
    el.parentNode.insertBefore(key, el);
    let svg = el.querySelector("svg");
    if (!svg) { svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); el.appendChild(svg); }
    svg.setAttribute("role", "img");
    if (spec.label) svg.setAttribute("aria-label", spec.label);
    const tip = tipFor(el);
    fig(el, (W, H) => {
      const m = { l: spec.ml || 56, r: spec.mr || 18, t: 12, b: spec.x.label ? 46 : 28 };
      const iw = W - m.l - m.r, ih = H - m.t - m.b;
      const X = (v) => m.l + (v - spec.x.min) / (spec.x.max - spec.x.min) * iw;
      const Y = (v) => m.t + ih - (v - spec.y.min) / (spec.y.max - spec.y.min) * ih;
      const fx = spec.x.fmt || ((v) => v), fy = spec.y.fmt || ((v) => v);
      let xt = spec.x.ticks || niceTicks(spec.x.min, spec.x.max, 6);
      if (W < 520) xt = xt.filter((_, i) => i % 2 === 0);
      const yt = spec.y.ticks || niceTicks(spec.y.min, spec.y.max, 5);
      let h = "";
      for (const v of yt) h += '<line x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + Y(v) + '" y2="' + Y(v) + '" style="stroke:var(--grid)"/>' +
        '<text x="' + (m.l - 8) + '" y="' + (Y(v) + 4) + '" text-anchor="end">' + esc(fy(v)) + "</text>";
      h += '<line x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + (m.t + ih) + '" y2="' + (m.t + ih) + '" style="stroke:var(--axis)"/>';
      for (const v of xt) h += '<text x="' + X(v) + '" y="' + (m.t + ih + 18) + '" text-anchor="middle">' + esc(fx(v)) + "</text>";
      if (spec.x.label) h += '<text x="' + (m.l + iw / 2) + '" y="' + (H - 6) + '" text-anchor="middle">' + esc(spec.x.label) + "</text>";
      for (const r of spec.refs || []) h += '<line x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + Y(r.y) + '" y2="' + Y(r.y) + '" style="stroke:var(--ink2);stroke-width:1.5"/>';
      for (const s of spec.series) {
        if (s.band) h += '<path d="M' + s.band.map((p) => X(p[0]) + "," + Y(p[2])).join("L") + "L" + s.band.slice().reverse().map((p) => X(p[0]) + "," + Y(p[1])).join("L") + 'Z" style="fill:var(' + s.c + ');opacity:.12"/>';
        h += '<path d="M' + s.pts.map((p) => X(p[0]) + "," + Y(p[1])).join("L") + '" style="fill:none;stroke:var(' + s.c + ');stroke-width:2;stroke-linejoin:round;stroke-linecap:round' + (s.dash ? ";stroke-dasharray:6 5" : "") + '"/>';
        if (s.dots !== false) for (const p of s.pts) h += '<circle cx="' + X(p[0]) + '" cy="' + Y(p[1]) + '" r="' + (s.pts.length > 12 ? 0 : 4) + '" style="fill:var(' + s.c + ');stroke:var(--panel);stroke-width:2"/>';
      }
      h += '<line class="xh" x1="0" x2="0" y1="' + m.t + '" y2="' + (m.t + ih) + '" style="stroke:var(--ink2);display:none"/>';
      svg.setAttribute("viewBox", "0 0 " + W + " " + H);
      svg.innerHTML = h;
      const xs = [...new Set(spec.series.flatMap((s) => s.pts.map((p) => p[0])))].sort((a, b) => a - b);
      const xh = svg.querySelector(".xh");
      svg.onpointermove = (ev) => {
        const b = svg.getBoundingClientRect(), px = ev.clientX - b.left;
        const v = spec.x.min + (px - m.l) / iw * (spec.x.max - spec.x.min);
        let best = xs[0];
        for (const x of xs) if (Math.abs(x - v) < Math.abs(best - v)) best = x;
        xh.setAttribute("x1", X(best)); xh.setAttribute("x2", X(best)); xh.style.display = "";
        const rows = spec.series.map((s) => { const p = s.pts.find((q) => q[0] === best); return p ? { s, y: p[1] } : null; }).filter(Boolean);
        const html = spec.tip ? spec.tip(best, rows) :
          "<div>" + esc(fx(best)) + "</div>" + rows.map((r) => '<div><span class="sw line" style="background:' + swBg(r.s) + ';display:inline-block;vertical-align:4px"></span> <b>' + esc(fy(r.y)) + "</b> " + esc(r.s.name) + "</div>").join("");
        tip.show(html, X(best), ev.clientY - b.top);
      };
      svg.onpointerleave = () => { xh.style.display = "none"; tip.hide(); };
    });
  }

  /* ci(el, spec): spec = {rows:[{label, items:[{name, c, d, lo, hi, note}]}], fmt, unit, zeroLabel} */
  function ci(el, spec) {
    let svg = el.querySelector("svg");
    if (!svg) { svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); el.appendChild(svg); }
    svg.setAttribute("role", "img");
    if (spec.label) svg.setAttribute("aria-label", spec.label);
    const tip = tipFor(el);
    fig(el, (W, H) => {
      const narrow = W < 520;
      const m = { l: narrow ? 8 : (spec.ml || 130), r: 16, t: narrow ? 30 : 10, b: 34 };
      const vals = spec.rows.flatMap((r) => r.items.flatMap((i) => [i.lo, i.hi, i.d])).filter((v) => v != null);
      let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
      const pad = (hi - lo) * 0.08 || 1; lo -= pad; hi += pad;
      const iw = W - m.l - m.r, rowH = (H - m.t - m.b) / spec.rows.length;
      const X = (v) => m.l + (v - lo) / (hi - lo) * iw;
      const fmt = spec.fmt || ((v) => (v > 0 ? "+" : "") + v);
      let h = "";
      const ticks = niceTicks(lo, hi, narrow ? 3 : 5);
      for (const v of ticks) h += '<line x1="' + X(v) + '" x2="' + X(v) + '" y1="' + m.t + '" y2="' + (H - m.b) + '" style="stroke:var(--grid)"/><text x="' + X(v) + '" y="' + (H - m.b + 18) + '" text-anchor="middle">' + esc(fmt(v)) + "</text>";
      h += '<line x1="' + X(0) + '" x2="' + X(0) + '" y1="' + m.t + '" y2="' + (H - m.b) + '" style="stroke:var(--ink2);stroke-width:1.5"/>';
      const hits = [];
      spec.rows.forEach((row, ri) => {
        const y0 = m.t + ri * rowH;
        h += narrow
          ? '<text x="' + m.l + '" y="' + (y0 + 2) + '" class="k" dy="-6">' + esc(row.label) + "</text>"
          : '<text x="' + (m.l - 10) + '" y="' + (y0 + rowH / 2 + 4) + '" text-anchor="end" class="k">' + esc(row.label) + "</text>";
        const n = row.items.length;
        row.items.forEach((it, k) => {
          if (it.d == null) return;
          const y = y0 + rowH * (k + 1) / (n + 1);
          if (it.lo != null) h += '<line x1="' + X(it.lo) + '" x2="' + X(it.hi) + '" y1="' + y + '" y2="' + y + '" style="stroke:var(' + it.c + ');stroke-width:3;stroke-linecap:round"/>';
          h += '<circle cx="' + X(it.d) + '" cy="' + y + '" r="6" style="fill:var(' + it.c + ');stroke:var(--panel);stroke-width:2"/>';
          hits.push({ x: X(it.d), y, it, row });
        });
      });
      svg.setAttribute("viewBox", "0 0 " + W + " " + H);
      svg.innerHTML = h;
      svg.onpointermove = (ev) => {
        const b = svg.getBoundingClientRect(), px = ev.clientX - b.left, py = ev.clientY - b.top;
        let best = null, bd = 1e9;
        for (const p of hits) { const d = Math.hypot(p.x - px, p.y - py); if (d < bd) { bd = d; best = p; } }
        if (!best || bd > 40) { tip.hide(); return; }
        const it = best.it;
        tip.show("<b>" + esc(fmt(it.d)) + (spec.unit ? " " + esc(spec.unit) : "") + "</b> " + esc(it.name) +
          (it.lo != null ? "<div>95% interval " + esc(fmt(it.lo)) + " to " + esc(fmt(it.hi)) + "</div>" : "") +
          (it.note ? "<div>" + esc(it.note) + "</div>" : "") + "<div>" + esc(best.row.label) + "</div>", best.x, best.y);
      };
      svg.onpointerleave = () => tip.hide();
    });
  }

  /* bars(ul, rows, {max, fmt}): rows = [{label, v, c}] as HTML rows with % widths */
  function bars(ul, rows, o) {
    o = o || {};
    const max = o.max || Math.max(...rows.map((r) => r.v));
    const fmt = o.fmt || ((v) => v);
    ul.classList.add("bars");
    ul.innerHTML = rows.map((r) => "<li><span>" + esc(r.label) + '</span><span class="t"><i style="width:' +
      Math.max(0.5, 100 * r.v / max).toFixed(2) + "%;background:var(" + (r.c || "--s1") + ')"></i></span><span class="v">' + esc(fmt(r.v)) + "</span></li>").join("");
  }

  /* belief(el, [pF, pC, pB]): one tall segmented bar with the three state shares */
  function belief(el, p, o) {
    o = o || {};
    const names = ["Free", "Congested", "Blocked"], cs = ["--free", "--cong", "--block"];
    const total = p[0] + p[1] + p[2];
    el.classList.add("belief");
    el.setAttribute("role", "img");
    el.setAttribute("aria-label", (o.label ? o.label + ": " : "") + names.map((n, i) => n + " " + Math.round(100 * p[i] / total) + "%").join(", "));
    el.innerHTML = p.map((v, i) => {
      const pct = 100 * v / total;
      const txt = pct >= 14 ? Math.round(pct) + "%" : "";
      return '<span style="width:' + pct.toFixed(3) + "%;background:var(" + cs[i] + ')" title="' + names[i] + " " + pct.toFixed(1) + '%"><b>' + txt + "</b></span>";
    }).join("");
  }

  window.EX = { STEPS, PHASES, esc, color, fig, drawMap, line, ci, bars, belief, niceTicks, redraw: redrawAll };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", nav);
  else nav();
})();
