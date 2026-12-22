/* The gallery is embedded locally so all controls also work from file://. */
(() => {
  const root = document.getElementById("listening-app");
  const gallery = window.AFTER_LISTENING;
  if (!root || !gallery) return;

  const configs = new Map();
  for (const [lang, items] of Object.entries(gallery)) {
    for (const item of items) {
      const key = item.config || item.model;
      if (!configs.has(key)) configs.set(key, {
        key, name: item.model, mode: item.mode || "Full-text", en: [], zh: []
      });
      configs.get(key)[lang].push(item);
    }
  }
  const models = Array.from(configs.values());
  if (!models.length) return;
  let current = 0;
  let language = models[0].zh.length ? "zh" : "en";
  const memory = new Map();
  let active = 0;
  const escape = value => String(value).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[c]);
  const model = () => models[current];
  const items = () => model()[language];
  const memoryKey = () => model().key + "/" + language;
  const sampleIndex = () => memory.get(memoryKey()) || 0;
  const sample = () => items()[sampleIndex()];
  const sampleName = item => item.title || item.target;
  const rate = candidate => (100 * candidate.errors / candidate.units).toFixed(2) + "%";
  const metric = () => language === "en" ? "WER" : "CER";
  const unit = () => language === "en" ? "words" : "characters";

  const timingFor = () => window.AFTER_LISTENING_TIMINGS?.[`${language}/${sample().config}/${sample().index}`];
  let trackingPlayer = null;
  let timer = 0;
  let paintedIndex = -1;
  let paintedNodes = [];

  function clearWords() {
    paintedNodes.forEach(el => el.classList.remove("ls-current-unit"));
    paintedNodes = [];
    paintedIndex = -1;
  }

  function resetClock() {
    cancelAnimationFrame(timer);
    trackingPlayer = null;
    clearWords();
  }

  function syncWords() {
    const player = trackingPlayer;
    if (!player?.isConnected) return;
    const prompt = player.closest(".ls-prompt") !== null;
    const timing = timingFor();
    const spans = prompt ? timing?.prompt.times : timing?.outputs[sample().candidates[active].method]?.times;
    const now = player.currentTime * 1000;
    const index = player.ended ? -1 : (spans?.findIndex(([a,b]) => a <= now && now < b) ?? -1);
    if (index === paintedIndex) return;
    clearWords();
    if (index < 0) return;
    paintedIndex = index;
    paintedNodes = [...root.querySelectorAll(`[data-ls-${prompt ? "prompt" : "spoken"}="${index}"]`)];
    paintedNodes.forEach(el => el.classList.add("ls-current-unit"));
  }

  function tick() {
    syncWords();
    if (trackingPlayer?.isConnected && !trackingPlayer.paused) timer = requestAnimationFrame(tick);
  }

  function track(player) {
    if (trackingPlayer !== player) {
      resetClock();
      trackingPlayer = player;
    }
    syncWords();
  }

  function originalText(text, offsets, attributes) {
    if (!offsets) return escape(text);
    const chars = Array.from(text);
    const parts = [];
    let end = 0;
    offsets.forEach(([a,b], i) => {
      parts.push(escape(chars.slice(end, a).join("")), `<span ${attributes(i)}>${escape(chars.slice(a, b).join(""))}</span>`);
      end = b;
    });
    return parts.join("") + escape(chars.slice(end).join(""));
  }

  function transcript(candidate) {
    const space = language === "en" ? " " : "";
    const targetAttributes = [];
    const asrAttributes = [];
    let spokenIndex = 0;
    const markup = candidate.diff.map(([op, ref, hyp]) => {
      // Model timings run over all recognized units. Only exact matches
      // receive playback emphasis; edit annotations stay static.
      ref.forEach((_, i) => {
        const mapped = op === "equal" ? `data-ls-spoken="${spokenIndex+i}"` : "";
        targetAttributes.push(`${mapped} data-ls-ref-op="${op}"`);
      });
      const a = escape(ref.join(space));
      const b = hyp.map(word => {
        const mapped = op === "equal" ? `data-ls-spoken="${spokenIndex}"` : "";
        asrAttributes.push(`${mapped} data-ls-asr-op="${op}"`);
        spokenIndex++;
        return `<span ${mapped}>${escape(word)}</span>`;
      }).join(space);
      if (op === "equal") return b;
      if (op === "delete") return `<del class="ls-del" title="Missing from ASR transcript">${a}</del>`;
      if (op === "insert") return `<ins class="ls-ins" title="Extra in ASR transcript">${b}</ins>`;
      return `<span class="ls-sub" title="Substitution in the ASR transcript"><del>${a}</del><span aria-label="replaced by"> ${afterMath("right")} </span><ins>${b}</ins></span>`;
    }).join(space);
    return { markup, targetAttributes, asrAttributes };
  }

  function showCandidate() {
    const ex = sample();
    const c = ex.candidates[active];
    resetClock();
    const timing = timingFor();
    const scored = transcript(c);
    const original = root.querySelector(".ls-target p");
    original.innerHTML = originalText(ex.target, timing?.targetOffsets, i => scored.targetAttributes[i]);
    const panel = root.querySelector(".ls-inspect");
    const player = root.querySelector(".ls-output");
    player.pause();
    player.src = c.audio;
    player.setAttribute("aria-label", `${c.method} synthesis, ${ex.title}`);
    root.querySelectorAll(".ls-method").forEach((button, index) => {
      button.setAttribute("aria-pressed", String(index === active));
    });
    const counts = { delete: 0, insert: 0, replace: 0 };
    for (const [op, ref, hyp] of c.diff) {
      if (op !== "equal") counts[op] += Math.max(ref.length, hyp.length);
    }
    panel.innerHTML = `
      <div class="ls-transcript-head"><strong>Scored transcript</strong>
        <span>${escape(c.provider)} · ${c.errors} / ${c.units} ${unit()}</span></div>
      <p class="ls-diff" lang="${language}">${scored.markup}</p>
      <div class="ls-legend" aria-label="Edits relative to the target">
        <span><del class="ls-del">Missing</del> ${counts.delete}</span>
        <span><ins class="ls-ins">Extra</ins> ${counts.insert}</span>
        <span><span class="ls-sub">Replaced</span> ${counts.replace}</span>
      </div>
      <details class="ls-asr"><summary>Both ASR transcripts</summary>
        <p class="ls-agreement">${c.agreement ? "Scoring sequences agree." : "Scoring sequences differ."}</p>
        <p><b>${escape(c.provider)} · ${rate(c)} ${metric()}</b><br><span lang="${language}">${originalText(c.transcript, timing?.outputs[c.method]?.offsets, i => scored.asrAttributes[i])}</span></p>
        <p><b>${escape(c.otherProvider)} · ${rate({...c,errors:c.otherErrors})} ${metric()}</b><br><span lang="${language}">${escape(c.otherTranscript)}</span></p>
      </details>`;
    const prompt = root.querySelector(".ls-prompt audio");
    if (prompt && !prompt.paused) {
      track(prompt);
      timer = requestAnimationFrame(tick);
    }
  }

  // The edge copies keep the previous and next configuration visible at both ends.
  const wheelModels = models.length > 1 ? [models.at(-1), ...models, models[0]] : models;
  const pad = models.length > 1 ? 1 : 0;
  const physicalModel = position => (position - pad + models.length) % models.length;

  root.innerHTML = `<div class="ls-toolbar">
    <div class="ls-wheel-wrap"><div class="ls-toolbar-label">
      <span id="ls-wheel-label">Backbone</span>
      <button type="button" class="ls-list-toggle" aria-label="Show all backbone configurations" aria-haspopup="dialog">
        <svg viewBox="0 0 20 20" width="15" height="15" aria-hidden="true"><path d="M6.5 5h10M6.5 10h10M6.5 15h10" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M3 4h1.5v2H3zm0 5h1.5v2H3zm0 5h1.5v2H3z" fill="currentColor"/></svg>All
      </button></div>
      <div class="ls-drum"><div class="ls-wheel" role="listbox" tabindex="0" aria-labelledby="ls-wheel-label">
        ${wheelModels.map((m, pos) => {
          const duplicate = pos < pad || pos >= models.length + pad;
          return `<div id="ls-wheel-${pos}" class="ls-wheel-item" data-position="${pos}" ${duplicate ? 'aria-hidden="true"' : 'role="option" aria-selected="false"'}>
            <span>${escape(m.name)}</span><small>${escape(m.mode)}</small></div>`;
        }).join("")}
      </div></div></div>
    <div class="ls-language-wrap"><span class="ls-field-label" id="ls-language-label">Language</span>
      <div class="ls-languages" role="group" aria-labelledby="ls-language-label">
        <button type="button" data-lang="zh">中文</button><button type="button" data-lang="en">English</button>
      </div>
    </div>
    <label class="ls-picker"><span class="ls-field-label">Example</span><select aria-label="Listening example"></select></label>
  </div>
  <div class="ls-body"></div>
  <p class="ls-protocol">Each example uses the lower edit count from two ASR transcripts, scored on English words or Chinese characters. Matches follow Qwen3-ForcedAligner<sup class="cite"><a aria-label="Reference 6" href="#ref-qwen-aligner">[6]</a></sup> timestamps during playback. ASR can mishear speech. See the <a href="#show-synthesis">ACI 2 results</a> for corpus scores.</p>
  <dialog class="ls-list" aria-labelledby="ls-list-title">
    <div class="ls-list-head"><h4 id="ls-list-title">Choose a backbone</h4><button type="button" class="ls-close" aria-label="Close backbone list">×</button></div>
    <div class="ls-list-options"></div>
  </dialog>`;
  const wheel = root.querySelector(".ls-wheel");
  const list = root.querySelector(".ls-list");
  const picker = root.querySelector(".ls-picker select");
  const slots = [...wheel.children];
  const slotHeight = () => slots[0].getBoundingClientRect().height;
  const rowFor = index => index + pad;
  const wheelTop = position => position * slotHeight();
  const wrap = index => (index + models.length) % models.length;
  const lists = root.querySelector(".ls-list-options");
  for (const mode of new Set(models.map(m => m.mode))) {
    const group = document.createElement("div");
    group.className = "ls-list-group";
    const heading = document.createElement("h5");
    heading.textContent = mode + " input";
    group.append(heading);
    models.forEach((m, index) => {
      if (m.mode !== mode) return;
      const option = document.createElement("button");
      option.type = "button";
      option.dataset.config = m.key;
      option.dataset.modelIndex = index;
      option.textContent = m.name;
      group.append(option);
    });
    lists.append(group);
  }

  function renderExample() {
    const ex = sample();
    root.querySelectorAll("audio").forEach(player => player.pause());
    root.querySelector(".ls-body").innerHTML = `
      <div class="ls-target"><div class="ls-meta"><h4>Target text</h4><span>Seed ${ex.seed}</span></div><p lang="${language}">${escape(ex.target)}</p></div>
      <div class="ls-prompt"><div><h4>Voice prompt</h4><p lang="${language}">${originalText(ex.promptText, timingFor()?.prompt.offsets, i => `data-ls-prompt="${i}"`)}</p></div>
        <audio controls preload="metadata" src="${escape(ex.prompt)}" aria-label="Voice prompt"></audio></div>
      <div class="ls-methods" style="--methods:${ex.candidates.length}" role="group" aria-label="Decoding strategy and per-example error rate">
        ${ex.candidates.map((c,i) => {
          const ref = {ACI: 1, LACI: 2}[c.method];
          const citation = ref ? `<sup class="ls-citation cite"><a href="#ref-${c.method.toLowerCase()}" aria-label="${c.method} reference">[${ref}]</a></sup>` : "";
          return `<div class="ls-choice"><button class="ls-method" type="button" data-method="${i}" aria-pressed="${active===i}"><b>${escape(c.method)}</b><span>${rate(c)} ${metric()}</span></button>${citation}</div>`;
        }).join("")}
      </div>
      <audio class="ls-output" controls preload="metadata"></audio>
      <div class="ls-inspect"></div>`;
    showCandidate();
  }

  function renderSelection() {
    if (!items().length) language = language === "en" ? "zh" : "en";
    for (const button of root.querySelectorAll("[data-lang]")) {
      button.disabled = !model()[button.dataset.lang].length;
      button.setAttribute("aria-pressed", String(button.dataset.lang === language));
    }
    picker.replaceChildren(...items().map((item, i) => new Option(
      (i + 1) + " / " + items().length + " · " + sampleName(item), i
    )));
    picker.value = String(sampleIndex());
    active = 0;
    renderExample();
  }

  function highlight() {
    wheel.setAttribute("aria-activedescendant", "ls-wheel-" + rowFor(current));
    slots.forEach((slot, pos) => {
      const selected = pos === rowFor(current);
      slot.classList.toggle("ls-centered", selected);
      if (slot.hasAttribute("role")) slot.setAttribute("aria-selected", String(selected));
    });
    for (const option of lists.querySelectorAll("button")) {
      option.setAttribute("aria-pressed", String(option.dataset.config === model().key));
    }
  }

  function chooseModel(index) {
    if (current !== index) {
      current = index;
      highlight();
      renderSelection();
    }
    wheel.scrollTop = wheelTop(rowFor(index));
  }

  // Direct navigation keeps one wheel detent per gesture; touch and scrollbar
  // physics use the native snap container and settle on the nearest center.
  let settleTimer;
  function settleWheel() {
    clearTimeout(settleTimer);
    const position = Math.round(wheel.scrollTop / slotHeight());
    chooseModel(physicalModel(position));
  }
  wheel.addEventListener("scroll", () => {
    clearTimeout(settleTimer);
    settleTimer = setTimeout(settleWheel, 110);
  });
  wheel.addEventListener("scrollend", settleWheel);
  let lastWheel = -Infinity;
  let wheelSum = 0;
  let wheelDirection = 0;
  wheel.addEventListener("wheel", event => {
    if (event.ctrlKey || !event.deltaY || Math.abs(event.deltaX) > Math.abs(event.deltaY)) return;
    event.preventDefault();
    const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? wheel.clientHeight : 1);
    const direction = Math.sign(delta);
    if (direction !== wheelDirection) { wheelSum = 0; lastWheel = -Infinity; }
    wheelDirection = direction;
    if (performance.now() - lastWheel < 150) return;
    wheelSum += delta;
    if (Math.abs(wheelSum) >= 15) {
      chooseModel(wrap(current + direction));
      wheelSum = 0;
      lastWheel = performance.now();
    }
  }, {passive:false});

  function openList() {
    if (list.open) return;
    list.showModal();
    lists.querySelector('[aria-pressed="true"]').focus();
  }
  wheel.addEventListener("keydown", event => {
    let index;
    switch (event.key) {
      case "ArrowDown": index = wrap(current + 1); break;
      case "ArrowUp": index = wrap(current - 1); break;
      case "Home": index = 0; break;
      case "End": index = models.length - 1; break;
      case "Enter": case " ": event.preventDefault(); openList(); return;
      default: return;
    }
    event.preventDefault();
    chooseModel(index);
  });
  wheel.addEventListener("contextmenu", event => { event.preventDefault(); openList(); });
  wheel.addEventListener("dblclick", event => { event.preventDefault(); openList(); });
  root.querySelector(".ls-list-toggle").addEventListener("click", openList);
  root.querySelector(".ls-close").addEventListener("click", () => list.close());
  list.addEventListener("click", event => {
    if (event.target !== list) return;
    const box = list.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) list.close();
  });
  root.addEventListener("click", event => {
    const slot = event.target.closest(".ls-wheel-item");
    if (slot) {
      if (event.detail < 2) chooseModel(physicalModel(Number(slot.dataset.position)));
      wheel.focus({preventScroll:true});
      return;
    }
    const button = event.target.closest("button");
    if (!button) return;
    if (button.dataset.modelIndex !== undefined) {
      chooseModel(Number(button.dataset.modelIndex));
      list.close();
      wheel.focus({preventScroll:true});
    } else if (button.dataset.lang && button.dataset.lang !== language) {
      language = button.dataset.lang;
      renderSelection();
    } else if (button.dataset.method !== undefined && Number(button.dataset.method) !== active) {
      active = Number(button.dataset.method);
      showCandidate();
    }
  });
  picker.addEventListener("change", () => {
    memory.set(memoryKey(), Number(picker.value));
    active = 0;
    renderExample();
  });
  root.addEventListener("play", event => {
    if (event.target.tagName !== "AUDIO") return;
    track(event.target);
    cancelAnimationFrame(timer);
    timer = requestAnimationFrame(tick);
    document.querySelectorAll("audio").forEach(player => {
      if (player !== event.target) player.pause();
    });
  }, true);
  for (const name of ["seeking", "seeked", "timeupdate", "pause", "ended"]) {
    root.addEventListener(name, event => {
      if (event.target.tagName !== "AUDIO") return;
      if (name === "seeking") track(event.target);
      if (trackingPlayer === event.target) syncWords();
    }, true);
  }
  highlight();
  renderSelection();
  wheel.scrollTop = wheelTop(rowFor(current));
})();
