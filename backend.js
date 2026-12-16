(() => {
  "use strict";

  const app = document.getElementById("backend-app");
  if (!app) return;
  const math = window.afterMath;

  const stages = {
    base: {
      short: "Split heads", title: "Compute ordinary attention for uncontrolled heads",
      text: "Uncontrolled heads run fused attention once. For each selected head, the kernel accumulates the contribution from non-text keys in tiles."
    },
    ordinary: { short: "Attention", title: "Compute ordinary attention", text: "Each head attends to the visible keys without a control mask." },
    observe: {
      short: "Observe", title: "Read the text logits of the selected heads",
      text: "For each selected head, gather the query and its visible text keys. Softmax over these logits gives the observed text-attention row."
    },
    bias: {
      short: "Build bias", title: "Turn the inferred position into a text-key bias",
      text: "Each head updates its own Viterbi scores and selects a fitted reference. The resulting soft mask becomes an additive logit bias. A normalization term preserves the total attention mass on text."
    },
    tile: {
      short: "Reweight", title: "Reweight the text contribution",
      text: "The kernel applies the bias to the visible text logits and accumulates their weighted values. The non-text contribution stays unchanged."
    },
    write: {
      short: "Write outputs", title: "Merge the text and non-text contributions",
      text: "Online softmax rescales the two partial sums to produce each selected head’s output. The updated HMM scores carry forward."
    },
    state: {
      short: "Update state", title: "Use the prompt observation to update the HMM",
      text: "The visible text logits contribute to the head’s alignment history. This prompt query supplies context for later decoding."
    },
    keep: {
      short: "Return", title: "Return the prompt’s ordinary outputs",
      text: "Prompt queries establish alignment history. The soft mask applies only to decoding."
    },
    skip: {
      short: "Return", title: "Return the ordinary outputs immediately",
      text: "With no visible target-text keys, this query supplies no text observation. The layer returns ordinary outputs and the previous HMM scores."
    }
  };
  const routes = {
    decode: { label: "Decoding query", steps: ["base", "observe", "bias", "tile", "write"] },
    prompt: { label: "Prompt query", steps: ["ordinary", "observe", "state", "keep"] },
    empty: { label: "No visible text", steps: ["ordinary", "skip"] }
  };

  function headRow(selected) {
    return '<div class="bk-head-row" data-selected="' + selected + '">' +
      '<span class="bk-head-dot" aria-hidden="true"></span><span>' +
      (selected ? "Selected head" : "Other head") + '</span>' +
      '<span class="bk-vector" aria-hidden="true">' + '<i></i>'.repeat(6) + '</span></div>';
  }

  const keyTiles = Array.from({length: 4}, (_, i) => {
    const kind = i < 2 ? "text" : "other";
    return '<div class="bk-tile" data-kind="' + kind + '" style="--tile:' + i + '">' +
      '<i></i><i></i><i></i></div>';
  }).join("");

  app.innerHTML = `
    <p class="bk-lead section-lead">ACI 2 redistributes attention within the visible text while preserving its total mass. The fused kernel can therefore scan the speech history once and reuse its contribution when combining it with the reweighted text.</p>
    <figure class="bk-figure" aria-label="Schematic of fused attention control for one query">
      <div class="bk-top"><div><p class="bk-eyebrow">One query · one layer</p><h4>Fused attention control</h4></div>
        <label class="bk-mode-label">Query condition<select class="bk-mode">${Object.entries(routes).map(([value, r]) => '<option value="' + value + '">' + r.label + '</option>').join("")}</select></label>
      </div>
      <div class="bk-diagram">
        <div class="bk-lane bk-keys"><h5>Visible keys</h5>
          <div class="bk-key-labels"><span class="bk-text-label">Text</span><span class="bk-other-label">Other keys</span></div>
          <div class="bk-key-bank" aria-hidden="true">${keyTiles}</div>
          <div class="bk-lane-note bk-access-note"></div>
        </div>
        <div class="bk-lane bk-feedback"><h5>Alignment feedback</h5>
          <div class="bk-state-box"><span>HMM state</span><span class="bk-state-status"></span></div>
          <div class="bk-bias-box"><span>Text bias</span><span class="bk-bias-status"></span></div>
        </div>
        <div class="bk-lane bk-heads"><h5>Output vectors</h5>
          ${headRow(false)}${headRow(true)}${headRow(true)}${headRow(false)}
          <div class="bk-head-note"></div>
        </div>
      </div>
      <div class="bk-instruction"><h5></h5><p></p></div>
      <div class="bk-controls"><button class="bk-play" type="button"></button><div class="bk-stages" role="group" aria-label="Inspect an algorithm step"></div></div>
      <figcaption>Each row represents a head and each key tile represents a group of positions.</figcaption>
    </figure>
    <details class="bk-details after-disclosure"><summary>Method Essentials</summary>
      <div class="bk-algorithm"><h4>ACI 2 attention with fused attention control</h4>
        <p><b>Inputs.</b> ${math("backend-qkv")}, selected heads ${math("backend-heads")}, visible text keys ${math("backend-keys")}, the fitted HMMs and previous scores ${math("backend-prior")}.</p>
        <ol>
          <li>If ${math("backend-empty")} or ${math("backend-no-heads")}, return ordinary attention and unchanged scores. Otherwise compute ordinary attention once for the uncontrolled heads.</li>
          <li>For each selected head ${math("backend-head")}, accumulate non-text keys and values in tiles with online softmax. Compute ${math("backend-logit")} for ${math("backend-text-range")}, then obtain the text-only distribution ${math("backend-probs")}.</li>
          <li>Score candidate states using ${math("backend-emission")}. Update the Viterbi scores, select ${math("backend-endpoint")} and construct the soft mask ${math("soft-mask")} from the fitted reference at this position.</li>
          <li>Initialize the bias vector ${math("backend-bias-row")} to zero. At text keys, use the following correction, where LSE denotes log-sum-exp.
            <div class="bk-equation">${math("backend-bias")}</div></li>
          <li>For decoding, accumulate the biased text contribution and merge it with the non-text contribution by online softmax rescaling. This computes the following output without rescanning the speech history.
            <div class="bk-equation">${math("backend-apply")}</div></li>
          <li>Return the assembled outputs ${math("backend-output")} and the updated scores ${math("backend-next")}. Process observations from multiple queries in temporal order.</li>
        </ol>
        <p>With grouped-query attention, each query head reads its associated key and value head. The tiled kernel maintains a running maximum, normalization sum and weighted value accumulator. This is the online softmax computation used in FlashAttention<sup class="cite"><a aria-label="Reference 4" href="#ref-flash">[4]</a></sup>.</p>
      </div>
    </details>`;

  const select = app.querySelector(".bk-mode");
  const figure = app.querySelector(".bk-figure");
  const stepsBar = app.querySelector(".bk-stages");
  const play = app.querySelector(".bk-play");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  let route = routes.decode;
  let index = 0;
  let playing = !motion.matches;
  let visible = false;
  let timer;

  function render() {
    const phase = route.steps[index];
    const stage = stages[phase];
    figure.dataset.phase = phase;
    figure.dataset.route = select.value;
    app.querySelector(".bk-instruction h5").textContent = stage.title;
    app.querySelector(".bk-instruction p").textContent = stage.text;
    app.querySelector(".bk-state-status").textContent = (["bias","tile","write","state","keep"].includes(phase) ? "Updated" : "Previous");
    app.querySelector(".bk-bias-status").textContent = ["bias","tile","write"].includes(phase) ? "On text keys" : "Inactive";
    app.querySelector(".bk-text-label").textContent = select.value === "empty" ? "Other keys" : "Text";
    app.querySelector(".bk-other-label").textContent = select.value === "empty" ? "" : "Other keys";
    const access = {
      ordinary: "All visible keys", base: "Accumulate non-text keys", observe: "Read selected text logits", bias: "Assign bias on text keys",
      tile: "Reweight visible text", write: "Selected outputs written", state: "Read the prompt observation",
      keep: "All original outputs", skip: "No target-text positions"
    };
    app.querySelector(".bk-access-note").textContent = access[phase];
    app.querySelector(".bk-head-note").textContent = phase === "write" ? "Outputs merged" : select.value === "decode" ? "Uncontrolled heads ready" : "Ordinary outputs";
    for (const [i, button] of [...stepsBar.children].entries()) {
      button.setAttribute("aria-pressed", String(i === index));
    }
    play.textContent = playing ? "Pause" : "Play";
    play.setAttribute("aria-label", (playing ? "Pause" : "Play") + " backend animation");
    figure.classList.toggle("bk-running", playing && visible && !document.hidden);
  }

  function schedule() {
    clearInterval(timer);
    render();
    if (playing && visible && !document.hidden) {
      timer = setInterval(() => { index = (index + 1) % route.steps.length; render(); }, 3600);
    }
  }

  function selectRoute() {
    route = routes[select.value];
    index = 0;
    stepsBar.replaceChildren(...route.steps.map((key, i) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = stages[key].short;
      button.addEventListener("click", () => { index = i; playing = false; schedule(); });
      return button;
    }));
    schedule();
  }
  play.addEventListener("click", () => { playing = !playing; schedule(); });
  select.addEventListener("change", selectRoute);
  document.addEventListener("visibilitychange", schedule);
  motion.addEventListener("change", () => { if (motion.matches) { playing = false; schedule(); } });
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; schedule(); }).observe(figure);
  selectRoute();
})();
