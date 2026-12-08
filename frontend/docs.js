// API reference: show this gateway's address in the examples, copy buttons, current-section highlight.
"use strict";

const base = window.location.origin;
for (const el of document.querySelectorAll(".base")) el.textContent = base;

for (const pre of document.querySelectorAll("pre.code")) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "copy";
  button.textContent = "Copy";
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(pre.querySelector("code").textContent);
      button.textContent = "Copied";
    } catch {
      button.textContent = "Select and copy";
    }
    setTimeout(() => { button.textContent = "Copy"; }, 1500);
  });
  pre.append(button);
}

// Highlight the table-of-contents entry for the endpoint or section on screen.
const links = new Map(
  [...document.querySelectorAll(".toc a")].map((a) => [a.getAttribute("href").slice(1), a]),
);
const observer = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      for (const a of links.values()) a.classList.remove("is-active");
      links.get(entry.target.id)?.classList.add("is-active");
    }
  },
  { rootMargin: "0px 0px -70% 0px" },
);
for (const id of links.keys()) {
  const el = document.getElementById(id);
  if (el) observer.observe(el);
}
