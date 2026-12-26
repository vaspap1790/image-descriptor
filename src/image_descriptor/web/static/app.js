// Chat page: the photo is sent first, its objects appear, and then the text is requested.

const LONGEST_SIDE = 1280; // The detector works at 640 pixels, so more would only slow the upload.
const LARGEST_FILE = 10 * 1024 * 1024;
const LONGEST_WAIT = 120_000;
const SLOW_AFTER_SECONDS = 8;
const MANY_OBJECTS = 6; // More marks than this are drawn smaller.
const OFFLINE = "I could not reach the server. Check your connection and try again.";

const find = (id) => document.getElementById(id);
const chat = find("chat");
const choose = find("choose");
const file = find("file");
const clear = find("clear");
const calm = matchMedia("(prefers-reduced-motion: reduce)");
let working = false;
let shades = 0;

class ServerError extends Error {}

async function send(address, options) {
  let response;
  try {
    response = await fetch(address, { method: "POST", signal: AbortSignal.timeout(LONGEST_WAIT), ...options });
  } catch (error) {
    throw new ServerError(error.name === "TimeoutError" ? "This took too long. Try again." : OFFLINE);
  }
  const body = await response.json().catch(() => null);
  if (!response.ok || body === null) {
    throw new ServerError(body?.error ?? "The server did not answer properly. Try again in a minute.");
  }
  return body;
}

// Browsers can often open more formats than the server, so a readable photo becomes a small JPEG.
async function prepare(photo) {
  try {
    const picture = await createImageBitmap(photo, { imageOrientation: "from-image" });
    const scale = Math.min(1, LONGEST_SIDE / Math.max(picture.width, picture.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(picture.width * scale));
    canvas.height = Math.max(1, Math.round(picture.height * scale));
    const pen = canvas.getContext("2d");
    pen.fillStyle = "#fff"; // Transparent areas would otherwise turn black.
    pen.fillRect(0, 0, canvas.width, canvas.height);
    pen.drawImage(picture, 0, 0, canvas.width, canvas.height);
    picture.close();
    return await new Promise((resolve) => canvas.toBlob((small) => resolve(small ?? photo), "image/jpeg", 0.9));
  } catch {
    return null;
  }
}

function add(templateId) {
  const message = find(templateId).content.cloneNode(true).firstElementChild;
  chat.append(message);
  return message;
}

function scrollTo(message) {
  message.scrollIntoView({ behavior: calm.matches ? "auto" : "smooth", block: "end" });
}

// The large drop area turns into the bar at the bottom, and back.
async function setEmpty(value) {
  if (document.body.classList.contains("empty") === value) return;
  const change = () => document.body.classList.toggle("empty", value);
  if (!document.startViewTransition || calm.matches || document.hidden) return change();
  await document.startViewTransition(change).updateCallbackDone;
}

function startStatus(reply, words, slowWords) {
  const status = reply.querySelector(".status");
  status.hidden = false;
  status.textContent = words;
  const timer = setTimeout(() => { status.textContent = slowWords; }, SLOW_AFTER_SECONDS * 1000);
  return () => { clearTimeout(timer); status.hidden = true; };
}

const percent = (share) => `${share * 100}%`;

function showMarks(marks, objects) {
  marks.classList.toggle("many", objects.length > MANY_OBJECTS);
  marks.replaceChildren(...objects.map(({ label, box: [left, top, right, bottom] }, index) => {
    const mark = document.createElement("div"), corners = document.createElement("span");
    mark.className = "mark";
    corners.className = "corners";
    mark.dataset.label = label;
    Object.assign(mark.style, {
      left: percent(left), top: percent(top), width: percent(right - left), height: percent(bottom - top),
      animationDelay: `${Math.min(index * 80, 800)}ms`,
    });
    mark.append(corners);
    return mark;
  }));
}

function drawing(name, attributes) {
  const shape = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) shape.setAttribute(key, value);
  return shape;
}

// Darkens the photo everywhere except at the given boxes.
function makeShade(boxes) {
  const id = `holes-${shades += 1}`;
  const holes = drawing("mask", { id });
  holes.append(drawing("rect", { width: "100%", height: "100%", fill: "#fff" }));
  for (const [left, top, right, bottom] of boxes) {
    holes.append(drawing("rect", {
      x: percent(left), y: percent(top), width: percent(right - left), height: percent(bottom - top), rx: 12, fill: "#000",
    }));
  }
  const shade = drawing("svg", { class: "shade" });
  shade.append(holes, drawing("rect", { width: "100%", height: "100%", mask: `url(#${id})` }));
  return shade;
}

// Choosing an object name leaves only that object in the light.
function showObjects(list, photo, objects) {
  const marks = photo.querySelector(".marks");
  const counts = new Map();
  for (const { label } of objects) counts.set(label, (counts.get(label) ?? 0) + 1);
  const point = (label) => {
    photo.classList.toggle("pointing", label !== null);
    if (label === null) return;
    for (const mark of marks.children) mark.classList.toggle("chosen", mark.dataset.label === label);
    photo.querySelector(".shade")?.remove();
    marks.before(makeShade(objects.filter((item) => item.label === label).map((item) => item.box)));
  };
  let pressed = null;
  const names = [...counts].sort((a, b) => b[1] - a[1]).map(([label, count]) => {
    const item = document.createElement("li"), button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    if (count > 1) {
      const number = document.createElement("span");
      number.textContent = count;
      button.append(number);
    }
    button.setAttribute("aria-pressed", "false");
    button.onclick = () => {
      pressed = pressed === label ? null : label;
      for (const other of list.querySelectorAll("button")) {
        other.setAttribute("aria-pressed", String(other === button && pressed !== null));
      }
      point(pressed);
    };
    button.onpointerenter = (event) => { if (event.pointerType === "mouse") point(label); };
    button.onpointerleave = () => point(pressed);
    item.append(button);
    return item;
  });
  list.replaceChildren(...names);
  list.hidden = false;
}

function showText(reply, words) {
  const text = reply.querySelector(".text");
  text.textContent = words;
  text.hidden = false;
}

function offerCopy(reply, words) {
  const copy = reply.querySelector(".copy"), name = copy.querySelector("span");
  copy.hidden = !navigator.clipboard;
  copy.onclick = async () => {
    const copied = await navigator.clipboard.writeText(words).then(() => true, () => false);
    name.textContent = copied ? "Copied" : "Could not copy";
    setTimeout(() => { name.textContent = "Copy"; }, 2000);
  };
}

// Runs one step; if it fails, the reply explains why and offers to repeat only that step.
async function attempt(reply, step) {
  const problem = reply.querySelector(".problem");
  problem.hidden = true;
  setWorking(true);
  try {
    await step();
  } catch (error) {
    if (!(error instanceof ServerError)) console.error(error);
    problem.querySelector("p").textContent = error instanceof ServerError ? error.message : "Something went wrong on this page.";
    problem.querySelector("button").onclick = () => attempt(reply, step);
    problem.hidden = false;
  } finally {
    setWorking(false);
    scrollTo(reply);
  }
}

async function describe(reply, ticket) {
  const stop = startStatus(reply, "Writing the description", "Still writing. The language model is busy.");
  try {
    const { text } = await send("/descriptions", {
      headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ticket }),
    });
    showText(reply, text);
    offerCopy(reply, text);
  } finally {
    stop();
  }
}

async function examine(reply, photo, data) {
  const scan = photo.querySelector(".scan");
  scan.hidden = false;
  const stop = startStatus(reply, "Looking for objects", "Still looking. This free server is slow and may need up to a minute.");
  const form = new FormData();
  form.append("photo", data, "photo.jpg");
  let result;
  try {
    result = await send("/photos", { body: form });
  } finally {
    stop();
    scan.hidden = true;
  }
  if (!result.objects.length) return showText(reply, result.text);
  showMarks(photo.querySelector(".marks"), result.objects);
  showObjects(reply.querySelector(".objects"), photo, result.objects);
  scrollTo(reply);
  await attempt(reply, () => describe(reply, result.ticket));
}

async function refuse(words) {
  await setEmpty(false);
  const reply = add("reply-message");
  const problem = reply.querySelector(".problem");
  problem.querySelector("p").textContent = words;
  problem.querySelector("button").hidden = true;
  problem.hidden = false;
  scrollTo(reply);
}

async function receive(original) {
  if (working || !original) return;
  setWorking(true);
  const data = await prepare(original);
  if (data === null || data.size > LARGEST_FILE) {
    setWorking(false);
    return refuse(data === null
      ? "I cannot open this file. Send a photo in JPEG, PNG or WebP format."
      : "This photo is larger than 10 MB. Send a smaller one.");
  }
  await setEmpty(false);
  const photo = add("photo-message"), picture = photo.querySelector("img");
  picture.src = URL.createObjectURL(data);
  await picture.decode().catch(() => {});
  const reply = add("reply-message");
  scrollTo(reply);
  await attempt(reply, () => examine(reply, photo, data));
}

async function tryExample(address) {
  if (working) return;
  const data = await fetch(address).then((response) => (response.ok ? response.blob() : null)).catch(() => null);
  return data ? receive(data) : refuse(OFFLINE);
}

function setWorking(value) {
  working = value;
  choose.disabled = value;
  clear.disabled = value;
}

choose.onclick = () => file.click();
file.onchange = () => { receive(file.files[0]); file.value = ""; };
find("composer").onsubmit = (event) => event.preventDefault();

for (const example of document.querySelectorAll("#examples button")) {
  example.onclick = () => tryExample(example.querySelector("img").src);
}

clear.onclick = async () => {
  for (const picture of chat.querySelectorAll(".photo img")) URL.revokeObjectURL(picture.src);
  chat.replaceChildren();
  await setEmpty(true);
  window.scrollTo(0, 0);
  choose.focus();
};

addEventListener("paste", (event) => receive(event.clipboardData?.files[0]));
addEventListener("dragover", (event) => { event.preventDefault(); document.body.classList.add("dropping"); });
addEventListener("dragleave", (event) => { if (!event.relatedTarget) document.body.classList.remove("dropping"); });
addEventListener("drop", (event) => {
  event.preventDefault();
  document.body.classList.remove("dropping");
  receive(event.dataTransfer?.files[0]);
});
