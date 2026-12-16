(() => {
  "use strict";

  const root = document.getElementById("method-app");
  const trace = window.afterMethodTrace;
  if (!root || !trace) return;

  const stages = [
    { key: "observed", title: "Observed attention", symbol: window.afterMath("raw-row"), color: [70, 87, 161], unit: "Probability" },
    { key: "mask", title: "Soft mask", symbol: window.afterMath("soft-mask"), color: [151, 87, 39], unit: "Multiplier" },
    { key: "controlled", title: "Controlled attention", symbol: window.afterMath("controlled-row"), color: [130, 72, 128], unit: "Probability" }
  ];
  const { steps, tokens } = trace;
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  let head = "13";
  let step = 64;
  let playing = !motion.matches;
  let inView = false;
  let timer;

  for (const data of Object.values(trace.heads)) {
    for (const { key } of stages) {
      const bytes = Uint8Array.from(atob(data[key]), (char) => char.charCodeAt(0));
      const view = new DataView(bytes.buffer);
      data[key] = Float32Array.from({length: bytes.length / 4}, (_, i) => view.getFloat32(i * 4, true));
    }
  }

  root.innerHTML = `
    <figure class="method-figure" aria-label="Animated adaptive attention control from Figure 2">
      <div class="method-bar">
        <div>
          <div class="method-micro">Figure 2 · Qwen3-TTS inference</div>
          <h3>Attention control at one speech step</h3>
        </div>
        <div class="method-heads" role="group" aria-label="Attention head in layer four">
          <button type="button" data-head="1">L4H1</button>
          <button type="button" data-head="13">L4H13</button>
        </div>
      </div>
      <div class="method-stage-grid">
        ${stages.map(({key, title, symbol, unit, color}) => `
          <div class="method-stage" data-stage="${key}" style="--signal:rgb(${color.join(",")})">
            <div class="method-stage-head"><b>${title}</b><i aria-hidden="true">${symbol}</i></div>
            <div class="method-history">
              <canvas width="${tokens}" height="${steps}" role="img" aria-label="${title} history, text positions left to right and speech steps top to bottom"></canvas>
              <span class="method-cursor" aria-hidden="true"></span>
            </div>
            <div class="method-slice-label"></div>
            <div class="method-slice"><svg viewBox="0 0 360 48" preserveAspectRatio="none" aria-hidden="true">
              <path class="method-fill"></path><path class="method-line"></path>
            </svg></div>
            <div class="method-stage-foot"><span>1</span><span>Text position</span><span>${tokens}</span></div>
            <span class="method-sr">${unit} by text position for the current speech step.</span>
          </div>`).join("")}
      </div>
      <div class="method-readout"><span>${window.afterMath("down")} Speech steps</span><span class="method-state"></span></div>
      <div class="method-controls">
        <button class="method-play" type="button"></button>
        <button class="method-restart" type="button" aria-label="Replay attention from step 1" title="Replay from step 1">↺</button>
        <span class="method-step">Speech step <strong></strong></span>
        <input class="method-slider" type="range" min="1" max="${steps}" value="64" step="1" aria-label="Speech step">
        <button class="method-anchor" type="button" title="Show the step illustrated in Figure 2">Step 64</button>
      </div>
    </figure>
    <p class="method-caption">Figure 2 in the paper shows step 64.</p>
    <details class="method-details after-disclosure">
      <summary>Method Essentials</summary>
      <div class="method-math">
<section class="method-math-part"><h4>Online position and soft attention control</h4><p>A candidate path can stay in place or advance by at most one text token per speech step in Qwen3-TTS (12.5 Hz) and CosyVoice3 (25 Hz). At the lower frame rate of VoxCPM2 and dots.tts (6.25 Hz), each step covers a longer stretch of speech, so a path can advance by up to two tokens. The online endpoint ${window.afterMath("method-8")} maximizes the current Viterbi score across text positions.</p><p>Write ${window.afterMath("method-9")}. The threshold ${window.afterMath("method-10")} sets a plateau, where attention ratios are preserved. The strength ${window.afterMath("method-11")} sets the minimum multiplier, ${window.afterMath("method-12")}.</p><div class="method-equation">${window.afterMath("method-13")}</div><div class="method-equation">${window.afterMath("method-14")}</div><p>${window.afterMath("method-15")} is the observed probability within the text keys. The controlled text row sums to one. In full self-attention, the head redistributes its original total mass on text according to this row.</p></section>
      </div>
    </details>`;

  const $ = (selector) => root.querySelector(selector);
  const stageNodes = [...root.querySelectorAll(".method-stage")];
  const headButtons = [...root.querySelectorAll("[data-head]")];
  const playButton = $(".method-play");
  const slider = $(".method-slider");
  const stepLabel = $(".method-step strong");
  const backgrounds = new Map();

  // Use a common square-root intensity scale for both probability maps.
  // The mask is a multiplier, shown on a linear scale.
  function buildHistory(key, color) {
    const cacheKey = head + key;
    if (backgrounds.has(cacheKey)) return backgrounds.get(cacheKey);
    const canvas = document.createElement("canvas");
    canvas.width = tokens;
    canvas.height = steps;
    const context = canvas.getContext("2d");
    const pixels = context.createImageData(tokens, steps);
    const values = trace.heads[head][key];
    const base = [249, 249, 253];
    for (let i = 0; i < values.length; i++) {
      const intensity = key === "mask" ? values[i] : Math.sqrt(values[i]);
      for (let channel = 0; channel < 3; channel++) {
        pixels.data[i * 4 + channel] = base[channel] + (color[channel] - base[channel]) * intensity;
      }
      pixels.data[i * 4 + 3] = 255;
    }
    context.putImageData(pixels, 0, 0);
    backgrounds.set(cacheKey, canvas);
    return canvas;
  }

  function render() {
    const current = trace.heads[head];
    const token = current.state[step - 1];
    $(".method-state").textContent = `Inferred text position  ${token} / ${tokens}`;
    stepLabel.textContent = `${step} / ${steps}`;
    slider.value = String(step);
    slider.setAttribute("aria-valuetext", `Speech step ${step} of ${steps}, inferred text position ${token}`);
    const start = (step - 1) * tokens;
    const end = step * tokens;
    const probabilityCeiling = Math.max(...current.observed.subarray(start, end), ...current.controlled.subarray(start, end));
    for (let i = 0; i < stages.length; i++) {
      const { key, color, title } = stages[i];
      const node = stageNodes[i];
      const canvas = node.querySelector("canvas");
      const context = canvas.getContext("2d");
      context.clearRect(0, 0, tokens, steps);
      context.drawImage(buildHistory(key, color), 0, 0, tokens, step, 0, 0, tokens, step);
      node.querySelector(".method-cursor").style.top = (100 * (step - 0.5) / steps) + "%";
      const values = current[key].subarray(start, end);
      const ceiling = key === "mask" ? 1 : probabilityCeiling;
      node.querySelector(".method-slice-label").textContent = key === "mask" ? "Weight · 0–1" : `Mass · 0–${(100 * ceiling).toFixed(0)}%`;
      const points = [];
      values.forEach((value, t) => {
        const y = (46 - 43 * value / ceiling).toFixed(2);
        points.push(`${t === 0 ? "M" : "L"} ${t * 10} ${y} H ${(t + 1) * 10}`);
      });
      const line = points.join(" ");
      node.querySelector(".method-line").setAttribute("d", line);
      node.querySelector(".method-fill").setAttribute("d", line + " V 48 H 0 Z");
      const peak = Math.max(...values);
      canvas.setAttribute("aria-label", `${title}, L4H${head}, through step ${step}. Current peak ${peak.toFixed(2)} at token ${values.indexOf(peak) + 1}.`);
    }
    for (const button of headButtons) button.setAttribute("aria-pressed", String(button.dataset.head === head));
  }

  function updateTimer() {
    window.clearInterval(timer);
    playButton.textContent = playing ? "Ⅱ  Pause" : "▶  Play";
    playButton.setAttribute("aria-label", playing ? "Pause attention replay" : "Play attention replay");
    if (playing && inView && !document.hidden) {
      timer = window.setInterval(() => {
        step = step % steps + 1;
        render();
      }, 160);
    }
  }

  playButton.addEventListener("click", () => {
    playing = !playing;
    updateTimer();
  });
  $(".method-restart").addEventListener("click", () => {
    step = 1;
    playing = true;
    render();
    updateTimer();
  });
  $(".method-anchor").addEventListener("click", () => {
    step = 64;
    playing = false;
    render();
    updateTimer();
  });
  slider.addEventListener("input", () => {
    step = Number(slider.value);
    playing = false;
    render();
    updateTimer();
  });
  for (const button of headButtons) button.addEventListener("click", () => {
    head = button.dataset.head;
    render();
  });
  motion.addEventListener("change", () => {
    if (motion.matches) {
      playing = false;
      updateTimer();
    }
  });
  document.addEventListener("visibilitychange", updateTimer);
  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    updateTimer();
  }).observe($(".method-figure"));
  render();
  updateTimer();
})();
