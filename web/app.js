"use strict";

const $ = (id) => document.getElementById(id);
const image = $("image"), video = $("video"), overlay = $("overlay"), slider = $("slider");

// Ask once for every box above this score. The slider then only hides or shows them here.
const LOWEST_CONFIDENCE = 0.05;
const BOX_COLOUR = "#ff8c00";

let result = null; // the JSON from the service, without the packed image or clip
let isVideo = false;
let frameNumber = 0;
let running = null; // lets a new upload cancel the one before it
let objectUrl = null;
let uploaded = null; // the file on show, kept for the annotated download
let annotated = null; // its annotated copy, once it has been asked for
let defaultConfidence = null; // the service's own setting, from /health

// ---------- Talking to the service ----------

async function askService(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Could not reach the service. Check that it is running, then try again.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok || body === null) {
    const message = typeof body?.detail === "string" ? body.detail : "";
    throw new Error(message || `Something went wrong (code ${response.status}). Please try again.`);
  }
  return body;
}

async function showModel() {
  try {
    const health = await askService("health");
    $("model").textContent = `Model: ${health.model}, version ${health.version}`;
    $("placeholder").textContent = health.note;
    $("placeholder").hidden = !health.placeholder;
    slider.value = defaultConfidence = health.confidence;
  } catch (error) {
    $("model").textContent = error.message;
  }
  showThreshold();
}

async function analyse(file) {
  running?.abort();
  const request = (running = new AbortController());
  const fileIsVideo = file.type.startsWith("video/") || /\.(mkv|avi|mov|mp4|webm)$/i.test(file.name);

  $("error").hidden = true;
  $("result").hidden = true;
  video.pause();
  const stopClock = showLoading(file.name, fileIsVideo);
  try {
    const form = new FormData();
    form.append("file", file);
    const path = fileIsVideo ? "detect/video?draw=false&" : "detect?";
    const body = await askService(`${path}confidence=${LOWEST_CONFIDENCE}`, {
      method: "POST", body: form, signal: request.signal,
    });
    await showResult(body, file, fileIsVideo);
  } catch (error) {
    if (request.signal.aborted) return; // a newer upload has taken over
    $("error").textContent = error.message;
    $("error").hidden = false;
  } finally {
    stopClock();
    if (running === request) $("loading").hidden = true;
  }
}

function showLoading(name, fileIsVideo) {
  const start = Date.now();
  const hint = fileIsVideo ? " A long clip can take a minute or more." : "";
  const tick = () => {
    const seconds = Math.round((Date.now() - start) / 1000);
    $("loading").textContent = `Looking for obstacles in ${name}… ${seconds} s.${hint}`;
  };
  tick();
  $("loading").hidden = false;
  const timer = setInterval(tick, 1000);
  return () => clearInterval(timer);
}

// ---------- Showing the result ----------

async function showResult(body, file, fileIsVideo) {
  const { annotated_image, plain_video, ...rest } = body;
  const media = fileIsVideo ? await (await fetch(plain_video)).blob() : file;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(media);

  result = rest;
  isVideo = fileIsVideo;
  frameNumber = 0;
  uploaded = file;
  annotated = null;
  resetDownloads();
  image.hidden = isVideo;
  video.hidden = !isVideo;
  $("clip").hidden = !isVideo;
  $("result").hidden = false;
  if (isVideo) {
    image.removeAttribute("src");
    video.src = objectUrl;
    video.play().catch(() => {}); // if the browser blocks autoplay, the play button still works
  } else {
    video.removeAttribute("src");
    image.src = objectUrl;
  }
  update();
}

const above = (boxes, confidence) => boxes.filter((box) => box.score >= confidence);
const visible = (boxes) => above(boxes, Number(slider.value));
const currentBoxes = () => visible(isVideo ? result.frames[frameNumber].boxes : result.boxes);

function showThreshold() {
  $("threshold").textContent = Number(slider.value).toFixed(2);
}

/** Everything that changes with the slider. */
function update() {
  showThreshold();
  if (!result) return;
  if (isVideo) {
    const found = result.frames.filter((frame) => visible(frame.boxes).length > 0).length;
    $("clip").textContent = `Obstacles in ${found} of ${result.frames.length} frames`;
  }
  updateFrame();
  updateJson();
}

/** Everything that changes from one video frame to the next. */
function updateFrame() {
  const boxes = currentBoxes();
  const number = boxes.length === 1 ? "1 obstacle" : `${boxes.length} obstacles`;
  $("count").textContent = isVideo ? `${number} in this frame` : number;
  $("scores").replaceChildren(...boxes.map((box) => {
    const item = document.createElement("li");
    item.textContent = box.score.toFixed(2);
    return item;
  }));
  draw(boxes);
}

/** The service's JSON, keeping only boxes that score at least this much. */
function resultAbove(confidence) {
  if (!isVideo) return { ...result, boxes: above(result.boxes, confidence) };
  const frames = result.frames.map((frame) => ({ ...frame, boxes: above(frame.boxes, confidence) }));
  return { ...result, frames };
}

function updateJson() {
  if (!result || !$("details").open) return;
  $("json").textContent = JSON.stringify(resultAbove(Number(slider.value)), null, 2);
}

function draw(boxes) {
  const sourceWidth = isVideo ? video.videoWidth : image.naturalWidth;
  const sharpness = window.devicePixelRatio || 1;
  overlay.width = overlay.clientWidth * sharpness;
  overlay.height = overlay.clientHeight * sharpness;
  if (!sourceWidth) return; // the image or clip has not loaded yet

  const scale = overlay.width / sourceWidth; // from image pixels to screen pixels
  const pen = overlay.getContext("2d");
  pen.lineWidth = 2 * sharpness;
  pen.font = `${13 * sharpness}px system-ui, sans-serif`;
  pen.textBaseline = "top";
  for (const box of boxes) {
    const x = box.x1 * scale, y = box.y1 * scale;
    pen.strokeStyle = BOX_COLOUR;
    pen.strokeRect(x, y, (box.x2 - box.x1) * scale, (box.y2 - box.y1) * scale);

    const label = box.score.toFixed(2);
    const height = 18 * sharpness;
    const labelY = Math.max(0, y - height);
    pen.fillStyle = BOX_COLOUR;
    pen.fillRect(x, labelY, pen.measureText(label).width + 8 * sharpness, height);
    pen.fillStyle = "#000";
    pen.fillText(label, x + 4 * sharpness, labelY + 3 * sharpness);
  }
}

// ---------- Downloads, always at the service's default confidence ----------

function resetDownloads() {
  $("save-media").textContent = `Download annotated ${isVideo ? "video" : "image"}`;
  $("save-media").disabled = false;
  $("save-error").hidden = true;
  describeDownloads();
}

function describeDownloads() {
  const value = defaultConfidence === null ? "" : ` (${defaultConfidence.toFixed(2)})`;
  const wait = isVideo ? " The video is processed again first, so it takes about as long as before." : "";
  $("save-note").textContent =
    `Downloads use the server's default confidence${value}, not the slider.${wait}`;
}

function save(url, ending) {
  const link = document.createElement("a");
  link.href = url;
  link.download = uploaded.name.replace(/\.[^.]*$/, "") + ending;
  link.click();
}

async function saveMedia() {
  const button = $("save-media");
  const { signal } = running; // a new upload cancels this download
  $("save-error").hidden = true;
  button.disabled = true;
  const start = Date.now();
  const tick = () => {
    button.textContent = `Preparing… ${Math.round((Date.now() - start) / 1000)} s`;
  };
  tick();
  const timer = setInterval(tick, 1000);
  try {
    if (!annotated) {
      const form = new FormData();
      form.append("file", uploaded);
      // No confidence is sent, so the service draws the boxes at its default
      const path = isVideo ? "detect/video" : "detect";
      const body = await askService(path, { method: "POST", body: form, signal });
      const copy = await (await fetch(body.annotated_video ?? body.annotated_image)).blob();
      if (signal.aborted) return;
      annotated = copy;
    }
    const url = URL.createObjectURL(annotated);
    save(url, isVideo ? "-annotated.mp4" : "-annotated.jpg");
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
    resetDownloads();
  } catch (error) {
    if (signal.aborted) return;
    resetDownloads();
    $("save-error").textContent = error.message;
    $("save-error").hidden = false;
  } finally {
    clearInterval(timer);
  }
}

async function saveJson() {
  $("save-error").hidden = true;
  if (defaultConfidence === null) { // /health failed earlier, so ask again
    await showModel();
    describeDownloads();
  }
  if (defaultConfidence === null) {
    $("save-error").textContent = "Could not get the server's default confidence. Please try again.";
    $("save-error").hidden = false;
    return;
  }
  const text = JSON.stringify(resultAbove(defaultConfidence), null, 2);
  const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  save(url, "-boxes.json");
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

// ---------- Keeping boxes in step with the video ----------

function showFrameAt(seconds) {
  if (!result || !isVideo) return;
  const last = result.frames.length - 1;
  // The small extra stops 0.1999 s from being read as the frame before 0.2 s
  frameNumber = Math.min(last, Math.max(0, Math.floor(seconds * result.fps + 0.01)));
  updateFrame();
}

if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
  // The browser tells us exactly which frame it has just shown
  const onFrame = (_, frame) => {
    showFrameAt(frame.mediaTime);
    video.requestVideoFrameCallback(onFrame);
  };
  video.requestVideoFrameCallback(onFrame);
} else {
  const onTick = () => {
    if (!video.paused) showFrameAt(video.currentTime);
    requestAnimationFrame(onTick);
  };
  requestAnimationFrame(onTick);
  video.addEventListener("seeked", () => showFrameAt(video.currentTime));
}

// ---------- Page events ----------

$("file").addEventListener("change", (event) => {
  const [file] = event.target.files;
  if (file) analyse(file);
  event.target.value = ""; // so choosing the same file again still works
});

const drop = $("drop");
for (const name of ["dragenter", "dragover"]) {
  drop.addEventListener(name, (event) => { event.preventDefault(); drop.classList.add("over"); });
}
for (const name of ["dragleave", "drop"]) {
  drop.addEventListener(name, (event) => { event.preventDefault(); drop.classList.remove("over"); });
}
drop.addEventListener("drop", (event) => {
  const [file] = event.dataTransfer.files;
  if (file) analyse(file);
});

slider.addEventListener("input", update);
$("save-media").addEventListener("click", saveMedia);
$("save-json").addEventListener("click", saveJson);
$("details").addEventListener("toggle", updateJson);
new ResizeObserver(() => { if (result) draw(currentBoxes()); }).observe($("stage"));

showModel();
