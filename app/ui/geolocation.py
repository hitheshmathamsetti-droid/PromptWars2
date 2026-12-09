"""Streamlit Custom Component v2 (CCv2) wrapper for browser navigator.geolocation."""

from __future__ import annotations

from typing import Any

import streamlit as st

_HTML = """
<div class="gps-box" role="status" aria-live="polite">
  <div class="gps-row">
    <span id="gps-status-text" class="gps-status">Requesting browser GPS permission...</span>
    <button id="gps-refresh-btn" type="button" class="gps-btn">Re-acquire GPS</button>
  </div>
</div>
"""

_CSS = """
.gps-box {
  font-family: var(--st-font, sans-serif);
  color: var(--st-text-color, #111827);
  background: var(--st-secondary-background-color, #f3f4f6);
  border: 1px solid var(--st-border-color, #d1d5db);
  border-radius: 0.5rem;
  padding: 0.5rem 0.75rem;
}
.gps-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  flex-wrap: wrap;
}
.gps-status {
  font-size: 0.875rem;
  font-weight: 500;
}
.gps-btn {
  background: var(--st-primary-color, #2563eb);
  color: #ffffff;
  border: none;
  border-radius: 0.375rem;
  padding: 0.35rem 0.7rem;
  font-size: 0.8rem;
  font-weight: 600;
  cursor: pointer;
}
"""

_JS = """
const _watchState = new WeakMap();

export default function (component) {
  const { data, parentElement, setStateValue } = component;
  const statusEl = parentElement.querySelector("#gps-status-text");
  const refreshBtn = parentElement.querySelector("#gps-refresh-btn");
  if (!statusEl || !refreshBtn) return;

  let tracker = _watchState.get(parentElement);
  if (!tracker) {
    tracker = { watchId: null, lastKey: "" };
    _watchState.set(parentElement, tracker);
  }

  const updateStatus = (text) => {
    statusEl.textContent = text;
  };

  if (data && data.coords && typeof data.coords.latitude === "number") {
    const c = data.coords;
    const acc = typeof c.accuracy_m === "number" ? ` (±${Math.round(c.accuracy_m)}m)` : "";
    updateStatus(`Live GPS locked: ${c.latitude.toFixed(5)}, ${c.longitude.toFixed(5)}${acc}`);
  } else if (data && data.error) {
    updateStatus(`GPS unavailable: ${data.error}`);
  }

  const emitCoords = (pos) => {
    const lat = Number(pos.coords.latitude.toFixed(6));
    const lon = Number(pos.coords.longitude.toFixed(6));
    const acc = typeof pos.coords.accuracy === "number" ? Math.round(pos.coords.accuracy) : 0;
    const signature = `${lat},${lon}`;
    updateStatus(`Live GPS locked: ${lat.toFixed(5)}, ${lon.toFixed(5)} (±${acc}m)`);
    if (tracker.lastKey !== signature) {
      tracker.lastKey = signature;
      setStateValue("error", null);
      setStateValue("coords", {
        latitude: lat,
        longitude: lon,
        accuracy_m: acc,
        timestamp_ms: pos.timestamp || Date.now(),
      });
    }
  };

  const emitError = (err) => {
    const msg = err && err.message ? err.message : "Geolocation permission denied or unavailable.";
    updateStatus(`GPS error: ${msg}`);
    setStateValue("error", msg);
  };

  const requestOnce = () => {
    if (!("geolocation" in navigator)) {
      emitError({ message: "navigator.geolocation is not supported in this browser." });
      return;
    }
    updateStatus("Acquiring live browser GPS...");
    navigator.geolocation.getCurrentPosition(emitCoords, emitError, {
      enableHighAccuracy: true,
      timeout: 10000,
      maximumAge: 5000,
    });
  };

  refreshBtn.onclick = () => {
    tracker.lastKey = "";
    requestOnce();
  };

  if ("geolocation" in navigator && tracker.watchId === null) {
    tracker.watchId = navigator.geolocation.watchPosition(emitCoords, emitError, {
      enableHighAccuracy: true,
      timeout: 15000,
      maximumAge: 5000,
    });
  } else if (!("geolocation" in navigator)) {
    emitError({ message: "navigator.geolocation is not supported in this browser." });
  }

  return () => {
    if ("geolocation" in navigator && tracker.watchId !== null) {
      navigator.geolocation.clearWatch(tracker.watchId);
      tracker.watchId = null;
    }
  };
}
"""

_LIVE_GPS_COMPONENT = st.components.v2.component(
    "responder_live_gps",
    html=_HTML,
    css=_CSS,
    js=_JS,
)


def render_live_gps_reader(
    *,
    key: str = "responder_live_gps",
    cached_coords: dict[str, Any] | None = None,
    cached_error: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Mount the CCv2 browser geolocation widget and return (coords_dict, error_str)."""
    result = _LIVE_GPS_COMPONENT(
        key=key,
        data={"coords": cached_coords, "error": cached_error},
        on_coords_change=lambda: None,
        on_error_change=lambda: None,
    )
    coords = getattr(result, "coords", None) or cached_coords
    err = getattr(result, "error", None)
    return coords, err
