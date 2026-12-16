(() => {
  const root = document.querySelector("#alignment-app");
  const recordings = window.AFTER_ALIGNMENT;
  if (!root || !recordings?.length) return;

  const calibrated = "Four encoders track changes in the heads’ context vectors. A causal LSTM uses these features, the Viterbi positions, their changes and their spread to correct the mean position.";
  const configs = [
    ["mfa", "MFA", "Montreal Forced Aligner", ""],
    ["forced", "Qwen Aligner", "Qwen3-ForcedAligner", ""],
    ["absolute", "Absolute · 0", "Predicting text position directly from head activations",
      "The absolute baseline estimates text position from the four heads’ context vectors and their changes, without using Viterbi positions."],
    ["online-0", "Calibrated · 0", "Correcting the HMM estimate of text position", calibrated],
    ["online-1", "Calibrated +1", "Correcting the HMM estimate of text position", calibrated],
    ["online-2", "Calibrated +2", "Correcting the HMM estimate of text position", calibrated],
    ["offline", "Calibrated · offline", "Correcting the HMM estimate with the whole utterance",
      "A bidirectional LSTM reads the four heads’ context vectors and HMM position estimates across the recording. It predicts a correction to their mean position at each speech step."]
  ];
  root.innerHTML = `<div class="al-player">
    <div class="al-top"><div class="al-model-group"><label class="al-model">Backbone <select aria-label="Alignment backbone"></select></label><span class="al-rate"></span></div><label class="al-pick">Example <select aria-label="Alignment example"></select></label></div>
    <div class="al-studio">
      <div class="al-body-head"><h3 class="al-heading"></h3><span class="al-mode"></span></div>
      <p class="al-description section-lead"></p>
      <div class="al-wave-area">
        <svg class="al-wave" aria-hidden="true" preserveAspectRatio="none" viewBox="0 0 960 62"><defs><clipPath id="al-wave-mask"><rect x="0" y="0" height="62" width="0"/></clipPath></defs><path class="al-signal"/><path class="al-signal-played" clip-path="url(#al-wave-mask)"/></svg>
        <div class="al-wave-needle"></div>
        <input type="range" class="al-seek" aria-label="Seek alignment audio" min="0" step=".001" value="0">
      </div>
      <div class="al-transport"><button type="button" class="al-play" aria-label="Play alignment audio"></button>
      <span class="al-time"><b>0.00</b> / <span>0.00 s</span></span>
      <label class="al-speed">Speed <select aria-label="Alignment playback speed"><option value="0.5">50%</option><option value="0.75">75%</option><option value="1" selected>100%</option><option value="1.25">125%</option></select></label></div>
      <div class="al-tabs" role="tablist" aria-label="Alignment methods"></div>
      <div class="al-panel" role="tabpanel" id="al-readout">
        <div class="al-units" aria-label="Transcript with time-aligned text"></div>
        <div class="al-matrix" aria-label="Alignment tracks on a shared audio clock">
          <div class="al-grid-head"><span>Method</span><span>Boundary timeline</span><span title="Mean absolute error of start and end times relative to MFA, in milliseconds">MAE ${afterMath("down")} <small>(ms)</small></span></div>
          <div class="al-tracks"></div>
          <div class="al-grid-axis"><div class="al-ticks"></div></div>
        </div>
        <details class="al-inspector"><summary>Inspect a boundary</summary>
        <p class="al-inspect-word"></p><dl class="al-endpoints"><div><dt>Start</dt><dd></dd></div><div><dt>End</dt><dd></dd></div></dl></details>
      </div>
    </div>
    <div class="al-error" role="status"></div>
    <audio class="al-audio" preload="metadata"></audio>
  </div>
    <details class="method-details after-disclosure">
      <summary>Method Essentials</summary>
      <div class="method-math">
<section class="method-math-part"><h4>From position to time</h4><p>Viterbi decoding gives each head a text position. Offline decoding uses the whole utterance. Online decoding looks ahead by zero, one or two speech frames. The calibrator combines these positions with each head’s weighted value vector before the output projection to learn a correction ${window.afterMath("method-16")} to their mean ${window.afterMath("method-17")}. Each calibrator has fewer than one million parameters. We train it from scratch on recorded and generated speech using MFA boundaries as targets.</p><p>The coordinate gives each spoken unit and each gap its own interval, so it can track progress through a pause. In the figure, the correction moves the estimated position from the second word into the silence that follows it.</p><p><img class="al-calibration-figure" src="media/alignment/calibration-figure.png" width="1644" height="697" alt="The calibrator shifts the HMM estimate from 3.71 inside word 2 to 4.25 in the following gap. During training, MFA boundaries provide the reference trajectory."></p><div class="method-equation">${window.afterMath("method-18")}</div><p>Here ${window.afterMath("method-19")} counts English words or Chinese characters. Interpolated crossings at ${window.afterMath("method-20")} and ${window.afterMath("method-21")} give the start and end of unit ${window.afterMath("method-22")}.</p></section>
      </div>
    </details>`;
  const get = name => root.querySelector(name);
  const select = get(".al-pick select");
  const audio = get("audio");
  const tabs = get(".al-tabs");
  const units = get(".al-units");
  const lanes = get(".al-tracks");
  const laneViews = new Map();
  const seek = get(".al-seek");
  const play = get(".al-play");
  const durationLabel = get(".al-time span");
  const currentLabel = get(".al-time b");
  const trajectory = document.createElementNS("http://www.w3.org/2000/svg","svg");
  trajectory.setAttribute("viewBox","0 0 1000 58");
  trajectory.setAttribute("preserveAspectRatio","none");
  trajectory.setAttribute("aria-hidden","true");
  trajectory.setAttribute("class","al-trajectory");
  trajectory.innerHTML = '<path d="" fill="none" vector-effect="non-scaling-stroke"/>';
  const curve = trajectory.firstElementChild;
  let clip, arm, track, online, lookahead, wordNodes, methods, step, frameEnds, inspected, animation = 0;
  const backbone = get(".al-model select");

  for (const record of recordings) {
    const source = record.generated ? "Generated · " + Object.values(record.backbones)[0].name : "Recorded";
    const option = new Option([record.language.toUpperCase(), source, record.text].join(" · "), record.id);
    option.title = record.text;
    select.add(option);
  }

  function playIcon(isPaused) {
    play.innerHTML = isPaused ? '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M4 2.8 13 8l-9 5.2z"/></svg>' : '<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M3.5 3h3v10h-3zm6 0h3v10h-3z"/></svg>';
    play.setAttribute("aria-label", isPaused ? "Play alignment audio" : "Pause alignment audio");
  }
  function selectArm(key) {
    arm = key;
    track = methods[key];
    online = track.spans[0].length === 4 && key !== "offline";
    tabs.querySelectorAll("button").forEach(b => b.setAttribute("aria-selected",String(b.dataset.arm === key)));
    const config = configs.find(row => row[0] === key);
    const heading = get(".al-heading");
    heading.textContent = config[2];
    if (external(key)) {
      const cite = document.createElement("a");
      cite.href = key === "mfa" ? "#ref-mfa" : "#ref-qwen-aligner";
      const number = key === "mfa" ? 5 : 6;
      cite.textContent = "[" + number + "]";
      cite.setAttribute("aria-label", "Reference " + number);
      const superscript = document.createElement("sup");
      superscript.className = "cite";
      superscript.append(cite);
      heading.append(superscript);
    }
    lookahead = key.startsWith("online-") ? Number(key.slice(-1)) : 0;
    get(".al-mode").textContent = online
      ? (lookahead ? lookahead + (lookahead === 1 ? " step" : " steps") + " · " : "") + Math.round(lookahead * step * 1000) + " ms lookahead"
      : "";
    get(".al-description").textContent = config[3];
    get(".al-panel").setAttribute("aria-labelledby","al-tab-"+key);
    get(".al-panel").dataset.family = external(key) ? "external" : "internal";
    for (const [laneKey, view] of laneViews) {
      const selected = laneKey === key;
      view.row.classList.toggle("is-selected",selected);
      view.label.setAttribute("aria-pressed",String(selected));
    }
    inspected = null;
    units.replaceChildren();

    wordNodes = track.units.map((word, i) => {
      const unit = document.createElement("button");
      unit.type = "button"; unit.textContent = word;
      unit.setAttribute("aria-label","Inspect "+word+", unit "+(i+1));
      const inspect = () => {
        inspected = i; get(".al-inspector").open = true; update();
      };
      unit.addEventListener("click",inspect);
      unit.addEventListener("focus",inspect);
      unit.title = track.units[i] + " · " + track.spans[i][0].toFixed(3) + "–" + track.spans[i][1].toFixed(3) + " s";
      units.append(unit);
      return unit;
    });
    trajectory.remove();
    if (track.positions) laneViews.get(key).rail.append(trajectory);
    update();
  }
  function update() {
    const t = Math.min(audio.currentTime || 0, clip.duration);
    const ratio = t / clip.duration;
    const clock = ratio * 100 + "%";
    currentLabel.textContent = t.toFixed(2);
    seek.value = t;
    seek.setAttribute("aria-valuetext", t.toFixed(2) + " seconds");
    get(".al-wave-needle").style.left = clock;
    for (const [key, view] of laneViews) {
      view.needle.style.left = clock;
      view.area.setAttribute("aria-valuenow",t.toFixed(3));
      const incremental = isOnline(key);
      if (!incremental) continue;
      methods[key].spans.forEach(([start,end], i) => {
        const bar = view.bars[i];
        const phase = t + 1e-6 < start ? "pending" : t < end ? "active" : "complete";
        if (phase === bar.dataset.phase && phase !== "active") return;
        bar.dataset.phase = phase;
        bar.hidden = phase === "pending";
        if (!bar.hidden) bar.style.width = 100 * Math.max(0, Math.min(t, end) - start) / clip.duration + "%";
      });
    }
    get("#al-wave-mask rect").setAttribute("width",String(ratio*960));
    let current = 0;
    track.spans.forEach(([start, end], i) => {
      wordNodes[i].dataset.state = t < start ? "pending" : t < end ? "active" : "complete";
      if (t >= start) current = i;
    });
    const focus = inspected ?? current;
    get(".al-inspect-word").textContent = track.units[focus];
    get(".al-endpoints").querySelectorAll("dd").forEach((field, i) => {
      field.textContent = track.spans[focus][i].toFixed(3) + " s";
    });
    if (track.positions) {
      const points = ["M0 57"];
      track.positions.forEach((pos, i) => {
        const frameTime = frameEnds[i];
        if (!online || (frameEnds[i + lookahead] ?? clip.duration) <= t + 1e-6) {
          const x = 1000 * frameTime / clip.duration;
          const y = 56 - 53 * pos / (2 * track.units.length + 1);
          points.push("L"+x.toFixed(2)+" "+y.toFixed(2));
        }
      });
      curve.setAttribute("d",points.join(" "));
    }
  }
  function startFrame() {
    cancelAnimationFrame(animation);
    const frame = () => { update(); if (!audio.paused) animation = requestAnimationFrame(frame); };
    frame();
  }
  function changeRecording() {
    audio.pause();
    clip = recordings.find(r => r.id === select.value);
    const selectedModel = backbone.value;
    backbone.replaceChildren(...Object.entries(clip.backbones).map(([key, model]) => new Option(model.name, key)));
    if (clip.backbones[selectedModel]) backbone.value = selectedModel;
    backbone.disabled = backbone.options.length === 1;
    audio.src = clip.audio;
    audio.load();
    get(".al-error").textContent = "";
    audio.playbackRate = Number(get(".al-speed select").value);
    durationLabel.textContent = clip.duration.toFixed(2)+" s";
    seek.max = clip.duration;

    const max = Math.max(...clip.waveform);
    let wavePath = "";
    clip.waveform.forEach((p,i) => {
      const h = 28*p/max;
      wavePath += `M${i*3+1.5} ${(31-h).toFixed(2)}v${(h*2).toFixed(2)} `;
    });
    get(".al-signal").setAttribute("d",wavePath);
    get(".al-signal-played").setAttribute("d",wavePath);
    get(".al-ticks").replaceChildren(...[0,.25,.5,.75,1].map(f => {
      const tick=document.createElement("span"); tick.textContent=(clip.duration*f).toFixed(1)+" s"; return tick;
    }));
    changeBackbone();
    playIcon(true);
  }
  function external(key) { return key === "mfa" || key === "forced"; }
  function isOnline(key) { return key !== "offline" && !external(key); }

  function renderLanes() {
    lanes.replaceChildren();
    laneViews.clear();
    for (const [key,name] of configs.filter(c => methods[c[0]])) {
      const row = document.createElement("div");
      row.className = "al-track-row"; row.dataset.track = key;
      row.dataset.family = external(key) ? "external" : "internal";
      row.innerHTML = '<button class="al-track-label" type="button"></button><div class="al-rail-area" role="slider" tabindex="0" aria-valuemin="0"><div class="al-rail"></div><div class="al-rail-needle"></div></div><span class="al-score"></span>';
      const label = row.querySelector("button");
      label.textContent = name; label.setAttribute("aria-label","Inspect "+name+" track");
      const area = row.querySelector(".al-rail-area");
      area.setAttribute("aria-label","Seek "+name+" timeline");
      area.setAttribute("aria-valuemax",String(clip.duration));
      const rail = row.querySelector(".al-rail");
      const bars = methods[key].spans.map(([start,end],i) => {
        const mark = document.createElement("i");
        mark.title = methods[key].units[i]+" · "+start.toFixed(3)+"–"+end.toFixed(3)+" s";
        mark.hidden = isOnline(key);
        mark.style.left = (100*start/clip.duration)+"%";
        mark.style.width = (100*(end-start)/clip.duration)+"%";
        const text = document.createElement("span"); text.textContent = methods[key].units[i];
        mark.append(text); rail.append(mark); return mark;
      });
      const score = row.querySelector(".al-score");
      score.textContent = key === "mfa" ? "Ref." : methods[key].boundaryMAEms?.toFixed(2) ?? "—";
      score.title = key === "mfa" ? "MFA reference boundaries" : "Full-utterance boundary MAE in milliseconds";
      row.addEventListener("click",() => { if (arm!==key) selectArm(key); });
      label.addEventListener("focus",() => { if(arm!==key) selectArm(key); });
      bindTimeline(area,key);
      lanes.append(row);
      laneViews.set(key,{row,label,area,rail,bars,needle:row.querySelector(".al-rail-needle")});
    }
  }
  function changeBackbone() {
    const model = clip.backbones[backbone.value];
    methods = {...clip.methods, ...model.methods};
    step = model.step;
    frameEnds = model.frameEnds;
    get(".al-rate").textContent = (1 / step) + " Hz · " + Math.round(step * 1000) + " ms hop";
    const previous = arm;
    tabs.replaceChildren();
    for (const [key, label] of configs.filter(c => methods[c[0]])) {
      const b = document.createElement("button");
      b.id = "al-tab-"+key; b.type = "button"; b.dataset.arm = key;
      b.dataset.family = external(key) ? "external" : "internal";
      b.textContent = label;
      b.setAttribute("aria-label", label);
      b.setAttribute("role","tab"); b.setAttribute("aria-controls","al-readout");
      b.addEventListener("click",() => selectArm(key));
      b.addEventListener("focus",() => { if (arm!==key) selectArm(key); });
      b.addEventListener("keydown",e => {
        const buttons = [...tabs.children]; const i = buttons.indexOf(b);
        let next;
        if(e.key==="ArrowRight") next=(i+1)%buttons.length;
        else if(e.key==="ArrowLeft") next=(i-1+buttons.length)%buttons.length;
        else if(e.key==="Home") next=0;
        else if(e.key==="End") next=buttons.length-1;
        else return;
        e.preventDefault(); buttons[next].focus();
      });
      tabs.append(b);
    }
    renderLanes();
    selectArm(methods[previous] ? previous : "online-0");
  }
  play.addEventListener("click",async () => {
    if (!audio.paused) return audio.pause();
    if(audio.ended) audio.currentTime = 0;
    try { await audio.play(); }
    catch { get(".al-error").textContent = "The audio file could not be played."; }
  });
  seek.addEventListener("input",() => { audio.currentTime = Number(seek.value); update(); });
  function bindTimeline(timeline,key) {
    let initialX, dragging = false;
    function seekPointer(event) {
      if (!audio.readyState) return;
      const box = timeline.getBoundingClientRect();
      const fraction = Math.max(0,Math.min(1,(event.clientX-box.left)/box.width));
      audio.currentTime = fraction * clip.duration;
      update();
    }
    timeline.addEventListener("pointerdown", e => {
      if (e.button !== 0) return;
      if (arm!==key) selectArm(key);
      initialX = e.clientX; dragging = false; timeline.setPointerCapture(e.pointerId);
    });
    timeline.addEventListener("pointermove", e => {
      if (!timeline.hasPointerCapture(e.pointerId)) return;
      if (Math.abs(e.clientX-initialX)>2) dragging = true;
      if (dragging) seekPointer(e);
    });
    timeline.addEventListener("pointerup", e => {
      if (!timeline.hasPointerCapture(e.pointerId)) return;
      if (dragging) seekPointer(e);
      timeline.releasePointerCapture(e.pointerId);
    });
    timeline.addEventListener("keydown",e => {
      if (arm!==key) selectArm(key);
      let target;
      if (e.key==="ArrowRight") target=audio.currentTime+step;
      else if(e.key==="ArrowLeft") target=audio.currentTime-step;
      else if(e.key==="Home") target=0;
      else if(e.key==="End") target=clip.duration;
      else if(e.key==="Enter" || e.key===" ") { e.preventDefault(); return; }
      else return;
      e.preventDefault();
      audio.currentTime=Math.min(clip.duration,Math.max(0,target));
      update();
    });
  }
  audio.addEventListener("play",() => { playIcon(false); startFrame(); });
  for (const event of ["timeupdate","seeked","loadedmetadata","ended"]) audio.addEventListener(event,update);
  audio.addEventListener("pause",() => { playIcon(true); if (clip) update(); });
  audio.addEventListener("error",() => { get(".al-error").textContent = "Audio unavailable for this example."; });
  get(".al-speed select").addEventListener("change",e => { audio.playbackRate = Number(e.target.value); });
  select.addEventListener("change",changeRecording);
  backbone.addEventListener("change",changeBackbone);
  changeRecording();
})();
