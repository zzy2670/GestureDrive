"use strict";

document.addEventListener("DOMContentLoaded", () => {
  function play(v) {
    v.muted = true;
    v.play().catch(() => {});
  }
  const observer = "IntersectionObserver" in window ? new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.isIntersecting && entry.target.paused) play(entry.target);
    }
  }) : null;
  for (const v of document.querySelectorAll("video")) {
    play(v);
    observer?.observe(v);
  }
});

const chinese = document.documentElement.lang === "zh-CN";
const split = document.querySelector("#split");
const sort = document.querySelector("#sort");
const tbody = document.querySelector("#results tbody");
const rows = Array.from(tbody.rows);
function compareModels() {
  const column = Number(sort.value);
  const value = row => parseFloat(row.cells[column].textContent);
  const direction = column === 6 ? 1 : -1;
  rows.sort((a, b) => direction * (value(a) - value(b)));
  for (const row of rows) {
    row.hidden = split.value !== "" && row.dataset.split !== split.value;
    tbody.append(row);
  }
}
split.addEventListener("change", compareModels);
sort.addEventListener("change", compareModels);
compareModels();


const votes = document.querySelector(".votes");
const actions = chinese
  ? ["无运动指令", "前进", "后退", "左转", "右转", "急停"]
  : ["No motion", "Forward", "Reverse", "Left", "Right", "Stop"];
function resolveVotes() {
  const active = new Set(Array.from(votes.querySelectorAll("select"), hand => Number(hand.value)));
  active.delete(0);
  const result = active.has(5) ? 5 : active.size === 1 ? [...active][0] : 0;
  const linear = [0, 0.20, -0.20, 0, 0, 0][result];
  const angular = [0, 0, 0, 0.80, -0.80, 0][result];
  const output = votes.querySelector("output");
  output.dataset.command = result;
  output.value = `ID ${result} · ${actions[result]}   ${linear.toFixed(2)} m/s   ${angular.toFixed(2)} rad/s`;
}
votes.addEventListener("change", resolveVotes);
resolveVotes();


const dialog = document.querySelector("dialog");
for (const link of document.querySelectorAll(".expand")) {
  link.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || !dialog.showModal) return;
    event.preventDefault();
    const source = link.querySelector("img");
    const image = dialog.querySelector("img");
    image.src = link.href;
    image.alt = source.alt;
    dialog.showModal();
  });
}
dialog.addEventListener("click", event => {
  if (event.target === dialog) dialog.close();
});
