    // Page behaviour that is only about presentation. The detector below does not depend on it.
    (function () {
      const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
      const verdict = document.getElementById("verdict");
      const overlay = document.getElementById("overlay");
      const scan = document.getElementById("scan");
      const liveBtn = document.getElementById("liveBtn");
      const samples = [...document.querySelectorAll(".sample")];

      // Mark which example is showing; any other source clears the mark.
      const mark = (button) => samples.forEach((b) => b.classList.toggle("sel", b === button));
      samples.forEach((b) => b.addEventListener("click", () => mark(b)));
      document.getElementById("fileInput").addEventListener("change", () => mark(null));
      liveBtn.addEventListener("click", () => mark(null));
      addEventListener("drop", () => mark(null));
      addEventListener("paste", () => mark(null));

      // When the detector is ready, check one example so the page opens on a real result.
      const first = samples[1];
      let opened = false;
      const ready = new MutationObserver(() => {
        if (opened || first.disabled) return;
        opened = true;
        ready.disconnect();
        if (document.getElementById("photo").classList.contains("hidden") && !liveBtn.classList.contains("active")) first.click();
      });
      ready.observe(first, { attributes: true, attributeFilter: ["disabled"] });

      // The one piece of motion: when a photo's result arrives, the outlines are revealed top to
      // bottom behind a scan line. Not used for the live camera, where results change every frame.
      if (still || !overlay.animate) return;
      let last = "";
      new MutationObserver(() => {
        const now = verdict.className + "|" + verdict.textContent;
        if (now === last) return;
        last = now;
        if (liveBtn.classList.contains("active")) return;
        if (!/found|clear|error/.test(verdict.className) || !/^(Pollen detected|Possible pollen|No pollen)/.test(verdict.textContent)) return;
        const timing = { duration: 620, easing: "cubic-bezier(0.23, 1, 0.32, 1)" };
        overlay.animate([{ clipPath: "inset(0 0 100% 0)" }, { clipPath: "inset(0 0 0 0)" }], timing);
        scan.animate([{ top: "0%", opacity: 1 }, { top: "100%", opacity: 1, offset: 0.9 }, { top: "100%", opacity: 0 }], timing);
      }).observe(verdict, { attributes: true, childList: true, characterData: true, subtree: true });
    })();
