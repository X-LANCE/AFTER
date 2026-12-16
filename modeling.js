(() => {
  "use strict";
  const app = document.getElementById("modeling-app");
  const data = window.AFTER_MODELING;
  if (!app || !data) return;

  for (const model of data.models) {
    for (const head of model.heads) {
      for (const field of ["observed", "reference"]) {
        const bytes = Uint8Array.from(atob(head[field]), c => c.charCodeAt(0));
        head[field] = new Float32Array(bytes.buffer);
      }
    }
  }

  const svgNS = "http://www.w3.org/2000/svg";
  function svg(tag, attributes, text) {
    const node = document.createElementNS(svgNS, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function tickLabel(value) {
    return value === 1 ? "1.0" : String(Number(value.toFixed(2)));
  }
  // Draw discrete text-token bins. Each colored band's height is its weighted component.
  function profile(graph, obs, part) {
    const maximum = 1, n = obs.length;
    const W = 320, left = 30, right = 4, top = 7, base = 104;
    const dx = (W-left-right)/n;
    const x = t => left + t*dx;
    const y = p => base - (base-top)*p/maximum;
    const fitted = Array.from(obs, (_, i) => part[0][i] + part[1][i] + part[2][i]);
    const frag = document.createDocumentFragment();
    for (const val of [0, maximum / 2, maximum]) {
      frag.append(svg("line", {x1:left, x2:W-right, y1:y(val), y2:y(val), class:"mod-grid"}));
      frag.append(svg("text",{x:left-5,y:y(val)+3,"text-anchor":"end"}, tickLabel(val)));
    }
    const cumulative = new Float64Array(n);
    const classes = ["mod-area-moving","mod-area-left","mod-area-right"];
    for (let k=0;k<3;k++) {
      const path = [];
      for (let j=0;j<n;j++) {
        const height=y(cumulative[j]+part[k][j]);
        path.push(`${j===0?"M":"L"}${x(j)},${height} L${x(j+1)},${height}`);
      }
      for (let j=n-1;j>=0;j--) path.push(`L${x(j+1)},${y(cumulative[j])} L${x(j)},${y(cumulative[j])}`);
      frag.append(svg("path",{d:path.join(" ")+" Z", class:classes[k]}));
      for (let j=0;j<n;j++) cumulative[j] += part[k][j];
    }
    const bars=[],line=[];
    for (let j=0;j<n;j++) {
      bars.push(`M${x(j+.5)},${base} V${y(obs[j])}`);
      line.push(`${j===0?"M":"L"}${x(j)},${y(fitted[j])} H${x(j+1)}`);
    }
    frag.append(svg("path",{d:bars.join(" "),class:"mod-obs-path"}));
    frag.append(svg("path",{d:line.join(" "),class:"mod-fit-path"}));
    for (const t of [1,Math.round(n/2),n]) frag.append(svg("text",{x:x(t-.5),y:122,"text-anchor":"middle"},String(t)));
    graph.replaceChildren(frag);
  }


  function heatmap(canvas, model, head) {
    const n=model.tokens.length;
    canvas.width=n;
    canvas.height=model.steps;
    const ctx=canvas.getContext("2d");
    const pixels=ctx.createImageData(n,model.steps);
    for (let step=0;step<model.steps;step++) {
      for (let key=0;key<n;key++) {
        const idx=step*n+key, a=Math.sqrt(Math.min(1,head.observed[idx]));
        for (let c=0;c<3;c++) {
          const low=[247,248,252][c], high=[49,62,123][c];
          pixels.data[4*idx+c]=key>=model.visible[step]?[227,229,232][c]:Math.round(low+(high-low)*a);
        }
        pixels.data[4*idx+3]=255;
      }
    }
    ctx.putImageData(pixels,0,0);
  }

  app.innerHTML = `
    <p class="mod-intro section-lead">Modern TTS models trained on large, diverse speech corpora learn attention patterns that a hard alignment window can disrupt. Even as a head tracks the word being spoken, it may still attend to the start or end of the text. To guide decoding more precisely, we first fit a Gaussian mixture hidden Markov model (GMM-HMM) to each head. One component follows the inferred text position, while two capture persistent attention near the text boundaries.</p>
    <div class="mod-comparison" aria-label="Attention models for four speech backbones"></div>
    <details class="method-details after-disclosure">
      <summary>Method Essentials</summary>
      <div class="method-math">
<section class="method-math-part"><h4>Modeling a head’s attention</h4><p>At speech step ${window.afterMath("method-1")}, ${window.afterMath("method-2")} contains the attention probabilities on ${window.afterMath("method-3")} text tokens. For candidate position ${window.afterMath("method-4")}, one Gaussian follows ${window.afterMath("method-5")} and the other two remain near the text endpoints. Their mixture weights sum to one.</p><div class="method-equation">${window.afterMath("method-6")}</div><div class="method-equation">${window.afterMath("method-7")}</div><p>A candidate position scores poorly if its reference distribution puts mass on text tokens that the head barely attends to. Each head’s reference distributions are fitted offline using teacher-forced attention from the frozen TTS model.</p></section>
      </div>
    </details>`;

  const comparison=app.querySelector(".mod-comparison");

  function panelContents(panel,model) {
    const n=model.tokens.length;
    panel.innerHTML=`<div class="mod-detail-top"><p class="mod-utterance" aria-label="Utterance with inferred text positions"></p>
      <label class="mod-control"><span>Speech step <output class="mod-step"></output></span><input class="mod-range" type="range" min="1" max="${model.steps}" aria-label="${model.name} speech step"></label></div>
      <div class="mod-plots">
        <div class="mod-speech-axis" aria-hidden="true"><span class="mod-axis-title">Speech step</span><span class="mod-first-step">1</span><span class="mod-last-step">${model.steps}</span></div>
      </div><div class="mod-legend" aria-label="Probability plot legend">
      <span><i class="mod-observed"></i>Observed attention</span><span><i class="mod-fit"></i>Fitted mixture</span>
      <span><i class="mod-moving"></i>Moving</span><span><i class="mod-left"></i>Left edge</span><span><i class="mod-right"></i>Right edge</span></div>
      <p class="mod-fit-caption"><span class="mod-equation">${afterMath("mixture")}</span> The fitted line sums the three colored contributions. Moving width is measured in text tokens.</p>
      <p class="mod-caption">Drag a heatmap vertically to inspect one speech step. The diamond marks the fitted text position. All probability profiles use the same 0–1 scale.${model.streaming?" Gray cells mark text keys that are still hidden.":""}</p>`;
    const sentence=panel.querySelector(".mod-utterance");
    const words=model.tokens.slice(0,model.transcriptLength).map((token,i)=>{
      const t=i===0?token.trimStart():token;
      if (t.startsWith(" ")) sentence.append(" ");
      const span=document.createElement("span"); span.textContent=t.trimStart();
      sentence.append(span);return span;
    });
    const slider=panel.querySelector(".mod-range");
    const output=panel.querySelector(".mod-step");
    const cards=model.heads.map((head,i)=>{
      const card=document.createElement("div");
      card.className="mod-head";
      const dominantEdge=head.weights[1]>head.weights[2]?"Left-edge sink":"Right-edge sink";
      const description=i<3
        ? `Moving width · ${head.movingWidth.toFixed(2)}`
        : `${dominantEdge} · ${pct(Math.max(...head.weights.slice(1)))}`;
      card.innerHTML=`<div class="mod-headtitle"><h4>${head.name}</h4><span>${description}</span></div>
        <div class="mod-map" title="Drag vertically to change the speech step"><canvas role="img" aria-label="${head.name} attention, speech steps 1 through ${model.steps} from top to bottom and ${n} text keys from left to right"></canvas><i class="mod-cursor"></i><i class="mod-state-mark"></i></div>
        <div class="mod-row-meta"><span>Fitted position</span><strong></strong></div>
        <svg class="mod-profile" viewBox="0 0 320 130" role="img" aria-label="Observed and fitted token probabilities for ${head.name}"></svg><div class="mod-token-axis">Text token</div>
        <div class="mod-weight"><span>Mixture</span><div>${head.weights.map((w,k)=>`<i class="mod-${["moving","left","right"][k]}" style="width:${w*100}%"></i>`).join("")}</div></div>
        <dl class="mod-headnote">
          <div><dt>Moving</dt><dd>${pct(head.weights[0])}</dd></div>
          <div><dt>Left</dt><dd>${pct(head.weights[1])}</dd></div>
          <div><dt>Right</dt><dd>${pct(head.weights[2])}</dd></div>
        </dl>`;
      panel.querySelector(".mod-plots").append(card);
      const map=card.querySelector(".mod-map");
      heatmap(map.querySelector("canvas"),model,head);
      function scrub(e) {
        const rect=map.getBoundingClientRect();
        draw(Math.max(0,Math.min(model.steps-1,Math.floor((e.clientY-rect.top)*model.steps/rect.height))));
      }
      map.addEventListener("pointerdown",e=>{if(e.button===0){map.setPointerCapture(e.pointerId);scrub(e);}});
      map.addEventListener("pointermove",e=>{if(map.hasPointerCapture(e.pointerId)) scrub(e);});
      return card;
    });
    function draw(s) {
      slider.value=s+1;output.textContent=`${s+1} / ${model.steps}`;
      slider.setAttribute("aria-valuetext",`Speech step ${s+1} of ${model.steps}`);
      const positions=new Set(model.heads.map(h=>h.path[s]));
      words.forEach((word,i)=>word.classList.toggle("mod-active-token",positions.has(i)));
      model.heads.forEach((h,i)=>{
        const z=h.path[s], card=cards[i], index=h.lookup[s]*3*n;
        const part=[0,1,2].map(k=>h.reference.subarray(index+k*n,index+(k+1)*n));
        const top=(s+.5)/model.steps*100+"%";
        card.querySelector(".mod-cursor").style.top=top;
        Object.assign(card.querySelector(".mod-state-mark").style,{top,left:(z+.5)/n*100+"%"});
        const text=z<model.transcriptLength?model.tokens[z].trim():model.id==="dots"?"[ (template key)":"template key";
        card.querySelector(".mod-row-meta strong").textContent=`${z+1} · ${text}`;
        profile(card.querySelector(".mod-profile"),h.observed.subarray(s*n,(s+1)*n),part);
      });
    }
    slider.addEventListener("input",()=>draw(Number(slider.value)-1));
    draw(Math.min(model.steps-1, Math.floor(model.steps*.67)));
  }

  function pct(weight) {
    if (weight<.0005) return "&lt;0.1%";
    if (weight>.9995) return "&gt;99.9%";
    return (weight*100).toFixed(1)+"%";
  }

  for (const model of data.models) {
    const row = document.createElement("details");
    row.className = "mod-model-row after-disclosure";
    row.dataset.model = model.id;
    row.name = "attention-model";
    row.open = model === data.models[0];
    const button = document.createElement("summary");
    button.className = "mod-model-toggle";
    button.id = "mod-toggle-" + model.id;
    button.setAttribute("aria-controls", "mod-panel-" + model.id);
    button.innerHTML=`<span class="mod-row-label"><span class="mod-model-name">${model.name}</span><span class="mod-layout">${model.streaming?"Streaming text":"Full text"}</span></span><span class="mod-thumbs" aria-hidden="true"></span><span class="mod-chevron" aria-hidden="true">⌄</span>`;
    for(const h of model.heads) {
      const canvas=document.createElement("canvas");canvas.className="mod-thumb";heatmap(canvas,model,h);
      button.querySelector(".mod-thumbs").append(canvas);
    }
    const panel=document.createElement("div");panel.id="mod-panel-"+model.id;panel.className="mod-panel";
    panel.setAttribute("role","region");panel.setAttribute("aria-labelledby",button.id);
    row.append(button,panel);comparison.append(row);
    panelContents(panel, model);
  }

  function openLinkedModel() {
    const target = document.getElementById(location.hash.slice(1));
    const row = target?.closest(".mod-model-row");
    if (row && comparison.contains(row)) row.open = true;
  }
  openLinkedModel();
  window.addEventListener("hashchange", openLinkedModel);
})();
