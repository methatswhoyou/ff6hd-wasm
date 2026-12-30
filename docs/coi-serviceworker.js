/*! coi-serviceworker — enables Cross-Origin-Opener-Policy & Cross-Origin-Embedder-Policy
 *  on static hosts (such as GitHub Pages) so SharedArrayBuffer / Wasm pthreads work.
 */
if (typeof window === "undefined") {
  self.addEventListener("install", () => self.skipWaiting());
  self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

  self.addEventListener("fetch", (event) => {
    const req = event.request;
    if (req.cache === "only-if-cached" && req.mode !== "same-origin") {
      return;
    }
    event.respondWith(
      fetch(req)
        .then((response) => {
          if (response.status === 0) {
            return response;
          }
          const headers = new Headers(response.headers);
          headers.set("Cross-Origin-Embedder-Policy", "require-corp");
          headers.set("Cross-Origin-Opener-Policy", "same-origin");
          headers.set("Cross-Origin-Resource-Policy", "same-origin");
          return new Response(response.body, {
            status: response.status,
            statusText: response.statusText,
            headers,
          });
        })
        .catch((err) => {
          console.error("[coi-sw] fetch failed:", err);
          return fetch(req);
        })
    );
  });
} else {
  (() => {
    if (window.crossOriginIsolated) {
      sessionStorage.removeItem("coiReloaded");
      return;
    }
    if (!window.isSecureContext || !("serviceWorker" in navigator)) {
      console.warn("[coi-sw] Cross-origin isolation requires HTTPS/localhost and Service Workers.");
      return;
    }
    const alreadyReloaded = sessionStorage.getItem("coiReloaded") === "1";
    const statusEl = document.getElementById("ff6-status");
    if (statusEl) {
      statusEl.textContent = "Enabling multithreaded mode (SharedArrayBuffer)...";
    }
    const swUrl = document.currentScript
      ? document.currentScript.src
      : new URL("coi-serviceworker.js", window.location.href).href;

    const triggerReload = () => {
      if (sessionStorage.getItem("coiReloaded") === "1") return;
      sessionStorage.setItem("coiReloaded", "1");
      window.location.reload();
    };

    navigator.serviceWorker
      .register(swUrl)
      .then((reg) => {
        if (reg.active && !navigator.serviceWorker.controller) {
          triggerReload();
          return;
        }
        if (reg.installing) {
          reg.installing.addEventListener("statechange", (e) => {
            if (e.target.state === "activated") triggerReload();
          });
        } else if (reg.waiting) {
          reg.waiting.addEventListener("statechange", (e) => {
            if (e.target.state === "activated") triggerReload();
          });
        }
        reg.addEventListener("updatefound", () => {
          const nw = reg.installing;
          if (!nw) return;
          nw.addEventListener("statechange", (e) => {
            if (e.target.state === "activated") triggerReload();
          });
        });
      })
      .catch((err) => {
        console.error("[coi-sw] Registration failed:", err);
        if (alreadyReloaded && statusEl) {
          statusEl.textContent = "Cross-origin isolation unavailable (SharedArrayBuffer disabled).";
          statusEl.setAttribute("data-level", "error");
        }
      });

    navigator.serviceWorker.addEventListener("controllerchange", () => {
      if (!window.crossOriginIsolated) {
        triggerReload();
      }
    });
  })();
}
