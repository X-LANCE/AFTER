for (const disclosure of document.querySelectorAll("details.after-disclosure")) {
  const summary = disclosure.querySelector("summary");
  const frame = document.createElement("div");
  frame.className = "disclosure-frame";
  frame.append(summary.nextElementSibling);
  disclosure.append(frame);

  // A closing panel remains visible briefly. Only the open content accepts input.
  const sync = () => { frame.inert = !disclosure.open; };
  sync();
  disclosure.addEventListener("toggle", sync);
}
