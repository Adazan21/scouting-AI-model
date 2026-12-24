    // Page behaviour that is only about presentation. The detector below does not depend on it,
    // and with reduced motion the page shows its final state with none of this running.
    (function () {
      const motion = document.documentElement.classList.contains("anim");
      const fine = matchMedia("(hover: hover) and (pointer: fine)").matches;
      const $ = (id) => document.getElementById(id);
      const verdict = $("verdict"), overlay = $("overlay"), scan = $("scan"), liveBtn = $("liveBtn");
      const samples = [...document.querySelectorAll(".sample")];
      const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

      // ----- Which example is showing -----
      const mark = (button) => samples.forEach((b) => b.classList.toggle("sel", b === button));
      samples.forEach((b) => b.addEventListener("click", () => mark(b)));
      $("fileInput").addEventListener("change", () => mark(null));
      liveBtn.addEventListener("click", () => mark(null));
      addEventListener("drop", () => mark(null));
      addEventListener("paste", () => mark(null));

      // ----- When the detector is ready, check one example so the page shows a real result -----
      const first = samples[1];
      let opened = false;
      const ready = new MutationObserver(() => {
        if (opened || first.disabled) return;
        opened = true;
        ready.disconnect();
        if ($("photo").classList.contains("hidden") && !liveBtn.classList.contains("active")) first.click();
      });
      ready.observe(first, { attributes: true, attributeFilter: ["disabled"] });

      // ----- The readouts in the scene mirror the detector's real state -----
      const hudState = $("hudState"), hudPill = $("hudPill"), hudRun = $("hudRun"), status = $("status");
      function readout() {
        const t = verdict.textContent;
        const loading = /^(Loading|Starting)/.test(t);
        const failed = /could not start/.test(t);
        hudState.textContent = failed ? "Detector: unavailable" : loading ? "Detector: " + t.replace(/\.\.\./, "").replace(/^Loading the detector\s*/, "loading ").replace(/^Starting the detector/, "starting").trim() : "Detector: ready";
        hudPill.classList.toggle("ok", !loading && !failed);
        const m = /with (WebGPU|WebAssembly)/.exec(status.textContent);
        if (m) hudRun.textContent = m[1];
      }
      new MutationObserver(readout).observe(verdict, { childList: true, characterData: true, subtree: true });
      new MutationObserver(readout).observe(status, { childList: true, characterData: true, subtree: true });
      readout();

      // ----- Top bar: tightens after the scene, marker slides to the section being read -----
      const topbar = $("topbar"), progress = $("progress");
      const nav = topbar.querySelector("nav");
      const ind = document.createElement("span");
      ind.className = "ind";
      nav.prepend(ind);
      const links = [...nav.querySelectorAll('a[href^="#"]')];
      const targets = links.map((a) => document.querySelector(a.getAttribute("href")));
      let current;

      // ----- The scroll story -----
      const story = $("story"), steps = [...$("steps").children], beam = $("beam"), meter = $("meter"), cluster = $("cluster");
      const boxes = [...$("shot").querySelectorAll(".m")].map((el) => ({ el, mid: (Number(el.getAttribute("y")) + Number(el.getAttribute("height")) / 2) / 12.8 }));
      if (motion) { story.classList.add("live"); cluster.style.strokeDasharray = 1; }
      let lastStep = -1;
      function playStory() {
        const r = story.getBoundingClientRect();
        const p = clamp(-r.top / (r.height - innerHeight), 0, 1);
        const at = p * 4, step = Math.min(3, Math.floor(at)), q = clamp(at - step, 0, 1);
        meter.style.transform = `scaleX(${p})`;
        if (step !== lastStep) {
          lastStep = step;
          steps.forEach((li, i) => li.classList.toggle("on", i === step));
          story.classList.toggle("s2", step === 2);
          story.classList.toggle("s3", step === 3);
        }
        // Step 2: the beam sweeps down and each box appears as the beam passes it.
        const sweep = step < 1 ? 0 : step > 1 ? 1 : clamp(q / 0.85, 0, 1);
        beam.style.top = sweep * 100 + "%";
        beam.style.opacity = step === 1 && sweep < 1 ? 1 : 0;
        boxes.forEach((b) => b.el.classList.toggle("on", sweep * 100 >= b.mid));
        // Step 3: the cluster outline draws itself around them.
        cluster.style.strokeDashoffset = step < 2 ? 1 : step > 2 ? 0 : 1 - clamp(q / 0.8, 0, 1);
      }

      function onFrame() {
        queued = false;
        const y = scrollY, max = document.documentElement.scrollHeight - innerHeight;
        progress.style.transform = `scaleX(${max > 0 ? y / max : 0})`;
        topbar.classList.toggle("tight", y > innerHeight * 0.55);
        const line = innerHeight * 0.4;
        let now = null;
        targets.forEach((t, i) => { if (t && t.getBoundingClientRect().top <= line) now = links[i]; });
        if (now !== current) { current = now; links.forEach((a) => a.classList.toggle("on", a === now)); }
        if (now && now.offsetWidth) { ind.style.width = now.offsetWidth + "px"; ind.style.transform = `translateX(${now.offsetLeft}px)`; ind.style.opacity = 1; }
        else ind.style.opacity = 0;
        if (motion) playStory();
      }
      let queued = false;
      const onScroll = () => { if (!queued) { queued = true; requestAnimationFrame(onFrame); } };
      addEventListener("scroll", onScroll, { passive: true });
      addEventListener("resize", onScroll);
      onFrame();

      // ----- Light that follows the pointer on cards and on the closing band -----
      document.querySelectorAll(".lightup, .partner").forEach((el) => {
        el.addEventListener("pointermove", (e) => {
          const r = el.getBoundingClientRect();
          el.style.setProperty("--mx", e.clientX - r.left + "px");
          el.style.setProperty("--my", e.clientY - r.top + "px");
          el.classList.add("lit");
        });
        el.addEventListener("pointerleave", () => el.classList.remove("lit"));
      });

      if (!motion) {
        // Still picture of the example field for people who asked for no motion: rows only.
        return;
      }

      // ----- Things rise into place as they are reached; figures count up; chart lines draw -----
      document.querySelectorAll(".body").forEach((body) => {
        for (const child of body.children) {
          if (child.tagName === "UL") for (const li of child.children) li.setAttribute("data-r", "");
          else child.setAttribute("data-r", "");
        }
      });
      function countUp(el) {
        const to = Number(el.dataset.to), dec = Number(el.dataset.dec || 0), final = el.textContent, start = performance.now() + 250, length = 1700;
        const step = (t) => {
          const k = clamp((t - start) / length, 0, 1);
          el.textContent = k < 1 ? (to * (1 - Math.pow(1 - k, 4))).toFixed(dec) : final;
          if (k < 1) requestAnimationFrame(step);
        };
        el.textContent = (0).toFixed(dec);
        requestAnimationFrame(step);
      }
      const seen = new IntersectionObserver((entries) => {
        let n = 0;
        for (const e of entries) {
          if (!e.isIntersecting) continue;
          if (!e.target.style.getPropertyValue("--d")) e.target.style.setProperty("--d", Math.min(n++, 8) * 70 + "ms");
          e.target.classList.add("in");
          e.target.querySelectorAll(".count").forEach(countUp);
          seen.unobserve(e.target);
        }
      }, { rootMargin: "0px 0px -8% 0px" });
      document.querySelectorAll("[data-r]").forEach((el) => seen.observe(el));

      // ----- The result's outlines are revealed top to bottom behind a scan line (photos only) -----
      if (overlay.animate) {
        let last = "";
        new MutationObserver(() => {
          const now = verdict.className + "|" + verdict.textContent;
          if (now === last) return;
          last = now;
          if (liveBtn.classList.contains("active")) return;
          if (!/^(Pollen detected|Possible pollen|No pollen)/.test(verdict.textContent)) return;
          const timing = { duration: 900, easing: "cubic-bezier(0.23, 1, 0.32, 1)" };
          overlay.animate([{ clipPath: "inset(0 0 100% 0)" }, { clipPath: "inset(0 0 0 0)" }], timing);
          scan.animate([{ top: "0%", opacity: 1 }, { top: "100%", opacity: 1, offset: 0.9 }, { top: "100%", opacity: 0 }], timing);
        }).observe(verdict, { attributes: true, childList: true, characterData: true, subtree: true });
      }

      // ----- Pollen drifting through the scene -----
      const scene = $("scene"), canvas = $("pollen"), ctx = canvas.getContext("2d");
      let W = 0, H = 0, grains = [], sceneOn = true, px = 0.5, py = 0.5;
      function size() {
        const d = Math.min(2, devicePixelRatio || 1);
        W = scene.clientWidth; H = scene.clientHeight;
        canvas.width = W * d; canvas.height = H * d;
        ctx.setTransform(d, 0, 0, d, 0, 0);
        const count = Math.round(clamp(W * H / 14000, 40, 120));
        grains = Array.from({ length: count }, (_, i) => {
          const depth = 0.25 + ((i * 0.6180339) % 1) * 0.75;      // spread evenly, no random needed twice
          return { x: Math.random() * W, y: Math.random() * H, r: 0.8 + depth * depth * 5.5, depth, sway: Math.random() * 6.28, speed: 6 + depth * 16 };
        });
      }
      size();
      addEventListener("resize", size);
      new IntersectionObserver(([e]) => { sceneOn = e.isIntersecting; if (sceneOn) requestAnimationFrame(drawPollen); }).observe(scene);
      let before = performance.now();
      function drawPollen(now) {
        if (!sceneOn) return;
        const dt = Math.min(0.05, (now - before) / 1000); before = now;
        ctx.clearRect(0, 0, W, H);
        for (const g of grains) {
          g.sway += dt * (0.3 + g.depth * 0.5);
          g.y -= g.speed * dt; g.x += Math.sin(g.sway) * 10 * dt + 5 * g.depth * dt;
          if (g.y < -20) { g.y = H + 20; g.x = Math.random() * W; }
          if (g.x > W + 20) g.x = -20;
          const x = g.x + (px - 0.5) * -46 * g.depth, y = g.y + (py - 0.5) * -30 * g.depth;
          const glow = ctx.createRadialGradient(x, y, 0, x, y, g.r * 3.2);
          glow.addColorStop(0, `rgba(232, 244, 150, ${0.16 + g.depth * 0.5})`);
          glow.addColorStop(0.35, `rgba(214, 232, 108, ${0.06 + g.depth * 0.16})`);
          glow.addColorStop(1, "rgba(214, 232, 108, 0)");
          ctx.fillStyle = glow;
          ctx.beginPath(); ctx.arc(x, y, g.r * 3.2, 0, 6.2832); ctx.fill();
        }
        requestAnimationFrame(drawPollen);
      }
      requestAnimationFrame(drawPollen);

      // ----- The field behind the screen: a made-up example, drawn here, no map service -----
      // Crop rows from above, with a drone flying them in a grid. The positions are invented.
      const field = $("field"), fc = field.getContext("2d"), FW = field.width, FH = field.height;
      const base = document.createElement("canvas"); base.width = FW; base.height = FH;
      (function drawRows() {
        const b = base.getContext("2d");
        b.strokeStyle = "rgba(238, 244, 234, 0.045)"; b.lineWidth = 1;
        for (let x = 0; x <= FW; x += 150) { b.beginPath(); b.moveTo(x, 0); b.lineTo(x, FH); b.stroke(); }
        for (let y = 0; y <= FH; y += 150) { b.beginPath(); b.moveTo(0, y); b.lineTo(FW, y); b.stroke(); }
        for (let row = 0, y = 50; y < FH - 30; y += 26, row++) {
          if (row % 9 === 8) continue;                                  // a walkway every ninth row
          for (let x = 60, n = 0; x < FW - 40; x += 15, n++) {
            if (x > 870 && x < 930) continue;                           // the centre track
            const wob = Math.sin(n * 12.9898 + row * 78.233) * 43758.5453, r = wob - Math.floor(wob);
            b.fillStyle = `rgba(${110 + r * 60}, ${190 + r * 50}, ${120 + r * 30}, ${0.5 + r * 0.45})`;
            b.beginPath(); b.arc(x + (r - 0.5) * 3, y + (r - 0.5) * 3, 2.6 + r * 2, 0, 6.2832); b.fill();
          }
        }
      })();
      // One lap of the grid takes as long as one round of the six example photos, so the two stay
      // in step: the drone flies row by row, and each time the screen shows a result it is marked
      // where the drone is. A detection gets a line from the drone out to the plant, a marker and
      // a risk radius sized by the number of sacs; a clear photo leaves a small green dot.
      const SACS = [6, 2, 3, 0, 0, 0];                                  // per example, in the order shown
      const path = [];
      for (let y = 280, k = 0; y <= 850; y += 190, k++) { const a = [380, y], b2 = [1440, y]; path.push(...(k % 2 ? [b2, a] : [a, b2])); }
      const seg = path.slice(1).map((p, i) => Math.hypot(p[0] - path[i][0], p[1] - path[i][1]));
      const total = seg.reduce((s2, v) => s2 + v, 0), SPEED = total / (6 * 5.6);
      const at = (d) => { let i = 0; while (i < seg.length - 1 && d > seg[i]) d -= seg[i++]; const t = clamp(d / seg[i], 0, 1); return [path[i][0] + (path[i + 1][0] - path[i][0]) * t, path[i][1] + (path[i + 1][1] - path[i][1]) * t]; };
      let flown = 0, marks = [], wiped = 0, fieldThen = performance.now();
      function visit(i, resultDelay) {                                  // called when the screen changes photo
        if (i === 0 && flown > 0) wiped = performance.now();
        setTimeout(() => {
          const q = at(Math.min(flown, total)), sacs = SACS[i], side = marks.length % 2 ? 1 : -1;
          const p = sacs ? [clamp(q[0] + 90 * side, 420, 1400), q[1] + 80 * side] : q;
          marks.push({ from: q, p, sacs, r: 40 + sacs * 9, born: performance.now() });
        }, resultDelay);
      }
      function drawField(now) {
        if (!sceneOn) return;
        const dt = Math.min(0.05, (now - fieldThen) / 1000); fieldThen = now;
        if (wiped && now - wiped > 900) { wiped = 0; marks = marks.filter((m) => m.born > now - 900); flown = 0; }
        flown = Math.min(flown + SPEED * dt, total);
        const pos = at(flown);
        fc.clearRect(0, 0, FW, FH);
        fc.drawImage(base, 0, 0);
        fc.globalAlpha = wiped ? clamp(1 - (now - wiped) / 800, 0, 1) : 1;
        // risk radius under everything else
        for (const f of marks) {
          const age = (now - f.born) / 1000 - 0.5;
          if (!f.sacs || age < 0) continue;
          const grow = 1 - Math.pow(1 - clamp(age / 2.2, 0, 1), 3), R = f.r * grow;
          const g = fc.createRadialGradient(f.p[0], f.p[1], 0, f.p[0], f.p[1], R);
          g.addColorStop(0, "rgba(255, 59, 48, 0.6)"); g.addColorStop(0.7, "rgba(255, 59, 48, 0.28)"); g.addColorStop(1, "rgba(255, 59, 48, 0.06)");
          fc.fillStyle = g; fc.beginPath(); fc.arc(f.p[0], f.p[1], R, 0, 6.2832); fc.fill();
          fc.strokeStyle = "rgba(255, 99, 88, 0.95)"; fc.lineWidth = 3; fc.setLineDash([12, 9]); fc.stroke(); fc.setLineDash([]);
          const ping = (age % 2.4) / 2.4;                               // a ring that keeps going out
          fc.strokeStyle = `rgba(255, 99, 88, ${0.6 * (1 - ping)})`; fc.lineWidth = 3;
          fc.beginPath(); fc.arc(f.p[0], f.p[1], R * (0.2 + ping * 1.15), 0, 6.2832); fc.stroke();
        }
        // the grid flown so far
        fc.strokeStyle = "rgba(214, 232, 108, 0.9)"; fc.lineWidth = 4; fc.setLineDash([16, 11]);
        fc.beginPath(); fc.moveTo(path[0][0], path[0][1]);
        let left = flown;
        for (let i = 0; i < seg.length && left > 0; i++) { const t = Math.min(1, left / seg[i]); fc.lineTo(path[i][0] + (path[i + 1][0] - path[i][0]) * t, path[i][1] + (path[i + 1][1] - path[i][1]) * t); left -= seg[i]; }
        fc.stroke(); fc.setLineDash([]);
        // the line from the flight path out to each detected plant, then its marker
        for (const f of marks) {
          const age = (now - f.born) / 1000;
          if (f.sacs && age < 2.6) {                                // the line reaches the plant, then fades away
            const reach = 1 - Math.pow(1 - clamp(age / 0.6, 0, 1), 3), seen = clamp((2.6 - age) / 1.4, 0, 1);
            const tip = [f.from[0] + (f.p[0] - f.from[0]) * reach, f.from[1] + (f.p[1] - f.from[1]) * reach];
            fc.strokeStyle = `rgba(255, 90, 79, ${seen})`; fc.lineWidth = 4;
            fc.beginPath(); fc.moveTo(f.from[0], f.from[1]); fc.lineTo(tip[0], tip[1]); fc.stroke();
            fc.fillStyle = `rgba(255, 90, 79, ${seen})`; fc.beginPath(); fc.arc(f.from[0], f.from[1], 5, 0, 6.2832); fc.fill();
          }
          const pop = clamp((age - (f.sacs ? 0.4 : 0)) / 0.35, 0, 1);
          if (pop <= 0) continue;
          fc.strokeStyle = "#fff"; fc.lineWidth = 3; fc.fillStyle = f.sacs ? "#ff3b30" : "#2f9a66";
          fc.beginPath(); fc.arc(f.p[0], f.p[1], (f.sacs ? 6 + 9 * pop : 4 + 5 * pop), 0, 6.2832); fc.fill(); fc.stroke();
        }
        // the drone
        const glow = fc.createRadialGradient(pos[0], pos[1], 0, pos[0], pos[1], 46);
        glow.addColorStop(0, "rgba(232, 244, 150, 0.9)"); glow.addColorStop(0.25, "rgba(214, 232, 108, 0.35)"); glow.addColorStop(1, "rgba(214, 232, 108, 0)");
        fc.fillStyle = glow; fc.beginPath(); fc.arc(pos[0], pos[1], 46, 0, 6.2832); fc.fill();
        fc.strokeStyle = "rgba(232, 244, 150, 0.8)"; fc.lineWidth = 2; fc.strokeRect(pos[0] - 34, pos[1] - 24, 68, 48);
        fc.globalAlpha = 1;
        requestAnimationFrame(drawField);
      }
      requestAnimationFrame(drawField);
      new IntersectionObserver(([e]) => { if (e.isIntersecting) { fieldThen = performance.now(); requestAnimationFrame(drawField); } }).observe(scene);
      visit(0, 1900 + 1600);

      // ----- The screen in the opening slowly shuffles through the examples -----
      // Boxes are the model's own output for each photo (scripts would give the same on re-run).
      const SHOTS = [{"src": "male-1", "name": "sacs, close-up", "say": "Pollen detected: 2 sacs in 1 cluster", "g": [[368, 425, 231, 377]], "m": [[368, 425, 231, 265], [427, 693, 81, 109]]}, {"src": "male-3", "name": "small sacs", "say": "Pollen detected: 3 sacs in 2 clusters", "g": [[428, 651, 67, 65], [343, 891, 42, 86]], "m": [[428, 651, 67, 65], [345, 891, 40, 35], [343, 946, 42, 31]]}, {"src": "female-1", "name": "female, no sacs", "say": "No pollen sacs found", "g": [], "m": []}, {"src": "female-2", "name": "female, no sacs", "say": "No pollen sacs found", "g": [], "m": []}, {"src": "miss-1", "name": "a known miss", "say": "No pollen sacs found", "g": [], "m": []}];
      const reel = $("reel"), NS = "http://www.w3.org/2000/svg";
      const slides = [reel.querySelector(".slide")];
      for (const shot of SHOTS) {
        const slide = document.createElement("div");
        slide.className = "slide";
        const img = new Image(); img.alt = ""; img.loading = "lazy"; img.src = `../samples/${shot.src}.jpg`;
        const svg = document.createElementNS(NS, "svg");
        svg.setAttribute("viewBox", "0 0 960 1280"); svg.setAttribute("preserveAspectRatio", "xMidYMid slice");
        const rect = (b, cls, k) => {
          const r = document.createElementNS(NS, "rect");
          r.setAttribute("class", cls); r.style.setProperty("--k", k);
          r.setAttribute("x", b[0]); r.setAttribute("y", b[1]); r.setAttribute("width", b[2]); r.setAttribute("height", b[3]);
          svg.append(r);
        };
        shot.m.forEach((b, k) => rect(b, "m", k));
        shot.g.forEach((b) => rect(b, "g", 0));
        const beam = document.createElement("i"); beam.className = "beam";
        const say = document.createElement("div"); say.className = "say" + (shot.g.length ? "" : " none"); say.textContent = shot.say;
        const name = document.createElement("span"); name.className = "name hud"; name.textContent = "Example: " + shot.name;
        slide.append(img, svg, beam, say, name);
        reel.append(slide);
        slides.push(slide);
      }
      let showing = 0;
      setInterval(() => {
        if (!sceneOn || document.hidden) return;
        slides[showing].classList.remove("on");
        showing = (showing + 1) % slides.length;
        slides[showing].style.removeProperty("--t0");
        slides[showing].classList.add("on");
        visit(showing, 500 + 1600);
      }, 5600);

      if (!fine) return;

      // ----- Pointer: the screen tilts and shifts a little, for depth -----
      const cut = $("cut");
      let cx = 0, cy = 0, running = false;
      function depth() {
        const gx = px - 0.5, gy = py - 0.5;
        cx += (gx - cx) * 0.07; cy += (gy - cy) * 0.07;
        cut.style.transform = `translate(-50%, -52%) translate3d(${cx * 40}px, ${cy * 26}px, 0) rotateY(${cx * 12}deg) rotateX(${cy * -9}deg)`;
        if (sceneOn && Math.abs(gx - cx) + Math.abs(gy - cy) > 0.002) requestAnimationFrame(depth); else running = false;
      }
      scene.addEventListener("pointermove", (e) => {
        const r = scene.getBoundingClientRect();
        px = (e.clientX - r.left) / r.width; py = (e.clientY - r.top) / r.height;
        if (!running) { running = true; requestAnimationFrame(depth); }
      });
      scene.addEventListener("pointerleave", () => { px = 0.5; py = 0.5; if (!running) { running = true; requestAnimationFrame(depth); } });

      // ----- The result card leans toward the pointer -----
      const card = $("result");
      let rx = 0, ry = 0, trx = 0, tryy = 0, leaning = false;
      function lean() {
        rx += (trx - rx) * 0.12; ry += (tryy - ry) * 0.12;
        card.style.transform = `rotateX(${rx}deg) rotateY(${ry}deg)`;
        if (Math.abs(trx - rx) + Math.abs(tryy - ry) > 0.01) requestAnimationFrame(lean); else leaning = false;
      }
      const kick = () => { if (!leaning) { leaning = true; requestAnimationFrame(lean); } };
      card.addEventListener("pointermove", (e) => {
        const r = card.getBoundingClientRect(), u = (e.clientX - r.left) / r.width, v = (e.clientY - r.top) / r.height;
        tryy = (u - 0.5) * 5; trx = (0.5 - v) * 4;
        card.style.setProperty("--gx", u * 100 + "%"); card.style.setProperty("--gy", v * 100 + "%");
        card.classList.add("lit");
        kick();
      });
      card.addEventListener("pointerleave", () => { trx = 0; tryy = 0; card.classList.remove("lit"); kick(); });

      // ----- Main buttons pull slightly toward the pointer -----
      document.querySelectorAll(".magnet").forEach((el) => {
        el.addEventListener("pointermove", (e) => {
          const r = el.getBoundingClientRect();
          el.style.translate = `${(e.clientX - r.left - r.width / 2) * 0.22}px ${(e.clientY - r.top - r.height / 2) * 0.3}px`;
        });
        el.addEventListener("pointerleave", () => { el.style.translate = "0 0"; });
      });
    })();
