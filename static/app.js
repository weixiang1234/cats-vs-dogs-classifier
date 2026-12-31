"use strict";

const zone = document.querySelector("#drop-zone");
const promptView = document.querySelector("#prompt");
const result = document.querySelector("#result");
const busy = document.querySelector("#busy");
const error = document.querySelector("#error");
const preview = document.querySelector("#preview");
const prediction = document.querySelector("#prediction");
const input = document.querySelector("#file");
const choose = document.querySelector("#choose");
const examples = document.querySelectorAll(".examples button");

function show(view) {
  for (const section of [promptView, busy, result]) {
    section.hidden = section !== view;
  }
  for (const button of examples) button.disabled = view === busy;
}

function reset() {
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.removeAttribute("src");
  error.textContent = "";
  show(promptView);
}

function percentage(score) {
  if (score >= 0.9995) return ">99.9%";
  if (score < 0.0005) return "<0.1%";
  return (100 * score).toFixed(1) + "%";
}

function display(photo, { label, scores }) {
  preview.src = URL.createObjectURL(photo);
  prediction.textContent = label === "cat" ? "Cat" : "Dog";
  for (const name of ["cat", "dog"]) {
    const bar = document.getElementById(name);
    bar.value = scores[name];
    bar.classList.toggle("winner", name === label);
    document.getElementById(name + "-score").textContent = percentage(scores[name]);
  }
  show(result);
  prediction.focus({ preventScroll: true });
}

async function classify(photo) {
  if (!photo || !busy.hidden) return;
  reset();
  show(busy);
  try {
    if (typeof photo === "string") {
      const example = await fetch(photo);
      if (!example.ok) throw new Error("Could not load this example.");
      photo = await example.blob();
    }
    if (photo.size > Number(input.dataset.limit)) {
      throw new Error("Choose an image up to 10 MB.");
    }
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: photo,
    });
    if (response.status >= 500) throw new Error("The classifier could not process this photo.");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    display(photo, data);
  } catch (problem) {
    reset();
    error.textContent = problem instanceof TypeError
      ? "Could not reach the local classifier. Check that it’s running."
      : problem.message;
    choose.focus({ preventScroll: true });
  }
}

choose.addEventListener("click", () => input.click());
input.addEventListener("change", () => {
  classify(input.files[0]);
  input.value = "";
});
document.querySelector("#reset").addEventListener("click", () => {
  reset();
  choose.focus();
});
for (const button of examples) {
  button.addEventListener("click", () => classify(button.querySelector("img").src));
}

window.addEventListener("dragover", event => event.preventDefault());
window.addEventListener("drop", event => event.preventDefault());
zone.addEventListener("dragover", () => zone.classList.add("over"));
zone.addEventListener("dragleave", event => {
  if (!zone.contains(event.relatedTarget)) zone.classList.remove("over");
});
zone.addEventListener("drop", event => {
  zone.classList.remove("over");
  const files = event.dataTransfer.files;
  if (!busy.hidden) return;
  if (files.length !== 1) {
    reset();
    error.textContent = "Drop one photo at a time.";
    return;
  }
  classify(files[0]);
});

const details = document.querySelector("#details");
document.querySelector(".about").addEventListener("click", () => details.showModal());
details.querySelector("button").addEventListener("click", () => details.close());
