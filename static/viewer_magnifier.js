"use strict";

function createViewerCamera(stage) {
  let zoom = 1;
  let panX = 0;
  let panY = 0;
  let drag = null;

  function apply() {
    const limit = (zoom - 1) / 2;
    panX = Math.max(-limit, Math.min(limit, panX));
    panY = Math.max(-limit, Math.min(limit, panY));
    stage.style.setProperty("--viewer-zoom", zoom);
    stage.style.setProperty("--viewer-pan-x", `${panX * 100}%`);
    stage.style.setProperty("--viewer-pan-y", `${panY * 100}%`);
    stage.classList.toggle("zoomed", zoom > 1);
  }

  function endDrag() {
    if (!drag) return;
    const { pointerId } = drag;
    drag = null;
    stage.classList.remove("dragging");
    if (stage.hasPointerCapture(pointerId)) stage.releasePointerCapture(pointerId);
  }

  stage.addEventListener("wheel", event => {
    const frame = event.target.closest(".viewer-img-frame");
    if (!frame || !event.deltaY) return;
    event.preventDefault();
    const nextZoom = Math.max(1, Math.min(40, zoom * (event.deltaY < 0 ? 1.2 : 1 / 1.2)));
    if (nextZoom === zoom) return;
    const rect = frame.getBoundingClientRect();
    const x = (event.clientX - rect.left - frame.clientLeft) / frame.clientWidth - 0.5;
    const y = (event.clientY - rect.top - frame.clientTop) / frame.clientHeight - 0.5;
    const ratio = nextZoom / zoom;
    panX = x - (x - panX) * ratio;
    panY = y - (y - panY) * ratio;
    zoom = nextZoom;
    if (zoom === 1) endDrag();
    apply();
  }, { passive: false });

  stage.addEventListener("pointerdown", event => {
    const frame = event.target.closest(".viewer-img-frame");
    if (!frame || drag || event.button !== 0 || zoom === 1) return;
    event.preventDefault();
    drag = { pointerId: event.pointerId, frame, x: event.clientX, y: event.clientY };
    stage.setPointerCapture(event.pointerId);
    stage.classList.add("dragging");
  });

  stage.addEventListener("pointermove", event => {
    if (drag?.pointerId !== event.pointerId) return;
    if (!drag.frame.isConnected) { endDrag(); return; }
    panX += (event.clientX - drag.x) / drag.frame.clientWidth;
    panY += (event.clientY - drag.y) / drag.frame.clientHeight;
    drag.x = event.clientX;
    drag.y = event.clientY;
    apply();
  });

  for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
    stage.addEventListener(name, event => { if (drag?.pointerId === event.pointerId) endDrag(); });
  }
  window.addEventListener("blur", endDrag);

  return {
    reset() {
      endDrag();
      zoom = 1;
      panX = panY = 0;
      apply();
    }
  };
}
const viewerCamera = createViewerCamera(document.getElementById("viewer-stage"));
