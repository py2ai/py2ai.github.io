---
layout: post
title: "pywebview Source Tour: How Python Drives Five Native WebView Backends"
description: "Inside pywebview: how guilib.py picks a backend, inject_pywebview mints a per-document bridge token, and api.js posts Python calls over WebView2 and WebKit."
date: 2026-12-24
header-img: "img/post-bg.jpg"
permalink: /pywebview/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/pywebview/r0x0r-pywebview-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python GUI]
keywords: pywebview, Python GUI, WebView2, WKWebView, WebKit2GTK, js_api, JavaScript bridge, desktop app, source code tour
author: "PyShine"
---

Python desktop apps have a distribution problem before they have a design problem. Tkinter looks like 1994, a Qt install drags hundreds of megabytes behind it, and the bundle is the first thing users judge. The interface work has moved to HTML and CSS, which every developer already knows.

pywebview refuses to ship a browser. It opens a native window through the OS toolkit and hands the client area to the webview already on the machine: WebView2 through pythonnet on Windows, WKWebView through PyObjC on macOS, WebKit2GTK on Linux, the Android WebView on Android, QtWebEngine when asked. The package is 47 modules and 14,668 lines, roughly 1,200 of them injected JavaScript.

That is the bargain [electron](/electron/), [tauri](/tauri/) and [wails](/wails/) sell in other languages. Electron ships Chromium and Node with every app; Tauri and Wails put Rust or Go between the page and your logic. pywebview is the thinnest of the four, and that is also its weakness: the engines disagree, so much of the source absorbs their differences.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pywebview/r0x0r-pywebview-overview-architecture.svg" alt="pywebview overview: create_window and start, the guilib backend chooser, the gtk, cocoa and winforms backends, the inject_pywebview bridge, api.js and finish.js, and the local Bottle server" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Two public calls, one backend chooser, three of five backend families, the bridge in <code>util.py</code>, and the scripts it injects per document.</em></p>

Reading the overview from left to right:

- [create_window, L410](https://github.com/r0x0r/pywebview/blob/master/webview/__init__.py#L410) validates the background colour and names windows `master`, then `child_` plus eight hex characters.
- [DEFAULT_HTTP_PORT, L134](https://github.com/r0x0r/pywebview/blob/master/webview/__init__.py#L134) is `42001`, the only fixed port in the package.
- [initialize, L75](https://github.com/r0x0r/pywebview/blob/master/webview/guilib.py#L75) turns `platform.system()` into an ordered backend list and imports the first that loads.
- [class Window, L108](https://github.com/r0x0r/pywebview/blob/master/webview/window.py#L108) takes 33 keyword arguments and owns 14 named events.
- [inject_pywebview, L587](https://github.com/r0x0r/pywebview/blob/master/webview/util.py#L587) builds `window.pywebview` and fires `loaded` only after it exists.
- [js_bridge_call, L849](https://github.com/r0x0r/pywebview/blob/master/webview/util.py#L849) is the Python end of every message: token, origin, five reserved names, then your function on a thread.
- [_jsApiCallback, L49](https://github.com/r0x0r/pywebview/blob/master/webview/js/api.js#L49) is the JavaScript end, a switch on the renderer string.
- [class BottleServer, L91](https://github.com/r0x0r/pywebview/blob/master/webview/http.py#L91) is the optional local server that makes file restrictions disappear.
- [pywebviewready, L9](https://github.com/r0x0r/pywebview/blob/master/webview/js/finish.js#L9) is the only event your page needs, dispatched by nine lines of script.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pywebview/r0x0r-pywebview-architecture.svg" alt="pywebview module detail: create_window and start, the settings dict and Window class, guilib _BACKENDS and initialize, seven backend modules, the util.py bridge functions, five injected scripts, and the server, event, state and DOM support modules" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Module detail: 32 nodes and 41 edges, including the points where each backend calls <code>inject_pywebview</code>.</em></p>

## One function, four platform branches

Backend selection is the part every application depends on and few users ever see. `webview/guilib.py` is 134 lines and does nothing else. The alias at [L12](https://github.com/r0x0r/pywebview/blob/master/webview/guilib.py#L12) lists the accepted names: `qt`, `gtk`, `edgechromium`, `android`, `cocoa`, `winui3`. A second tuple keeps `mshtml` and `cef` in the set only so asking for them logs a warning instead of raising.

The [\_BACKENDS table, L23](https://github.com/r0x0r/pywebview/blob/master/webview/guilib.py#L23) maps all six to the library they need and the exceptions that mean it is missing: `Kivy`, `PyObjC`, `GTK`, `QT`, `pythonnet`, `WinRT`. `_try_import` keeps the first module that imports, logging each failure instead of swallowing it.

Then four branches. Darwin at [L93](https://github.com/r0x0r/pywebview/blob/master/webview/guilib.py#L93) prefers cocoa and falls back to qt, or the reverse when qt was forced. Android is detected by `sys.getandroidapilevel` at [L104](https://github.com/r0x0r/pywebview/blob/master/webview/guilib.py#L104) and has no fallback. Linux and OpenBSD use gtk then qt. Windows at [L118](https://github.com/r0x0r/pywebview/blob/master/webview/guilib.py#L118) defaults to winforms then winui3, but an explicit `gui='winui3'` or `gui='edgechromium'` collapses the list to one entry, because silently getting an unrequested renderer is worse than an exception.

`PYWEBVIEW_GUI` and `KDE_FULL_SESSION` short-circuit the platform switch. The function ends with `guilib.setup_app()`, and `start()` stores `guilib.renderer`. Each backend declares that string near its imports: [winforms.py L164](https://github.com/r0x0r/pywebview/blob/master/webview/platforms/winforms.py#L164) says `edgechromium`, [gtk.py L63](https://github.com/r0x0r/pywebview/blob/master/webview/platforms/gtk.py#L63) says `gtkwebkit2`, cocoa says `wkwebview`, winui3 says `winui3`. The JavaScript never sees a Python class; it sees one of those strings.

## From a Python function to a JavaScript promise: the bridge in six steps

This is the sequence behind every `pywebview.api.do_something()` call.

**Assemble the scripts.** [load_js_files, L1004](https://github.com/r0x0r/pywebview/blob/master/webview/util.py#L1004) globs `webview/js` recursively and hard-fails if `api.js` or `finish.js` is absent, because a half-loaded bridge breaks every page. Ordering comes from [L1099](https://github.com/r0x0r/pywebview/blob/master/webview/util.py#L1099), where `load_order` gives 0 to `api` and 1 to `state`, leaves the rest at 2 and holds `finish.js` back. Each file then goes through Python's `%` formatting: [L1035](https://github.com/r0x0r/pywebview/blob/master/webview/util.py#L1035) supplies `token`, `bridge_token`, `platform` and `uid` to `api.js`.

**Decide who may call.** `inject_pywebview` walks the `js_api` object, recursing into attributes but skipping underscore names and the `native` attribute of a Window. Two guards stop pathological graphs: a set of visited `id()` values and `JS_API_MAX_DEPTH`, which is 10. The survivors freeze into `window._js_api_names`, which the dispatcher enforces.

**Mint a capability.** [L707](https://github.com/r0x0r/pywebview/blob/master/webview/util.py#L707) generates `bridge_token = uuid4().hex`. A navigation invalidates it, so nothing leaks across documents. It is baked into the script text, not read from a global a page could tamper with.

**Build the object.** [api.js L1](https://github.com/r0x0r/pywebview/blob/master/webview/js/api.js#L1) opens with `window.pywebview = { token, _bridgeToken, platform, api }`. `_createApi` loops over the advertised functions at [L29](https://github.com/r0x0r/pywebview/blob/master/webview/js/api.js#L29) and builds a closure per function that returns a `Promise` and files a resolver under a random id. It is a closure, not `new Function`, so the API works under a CSP that forbids `unsafe-eval`.

**Cross the wall.** `_jsApiCallback` switches on the renderer string. `qtwebkit` and `android-webkit` use `window.external.call`. `edgechromium` and `winui3` use `chrome.webview.postMessage` at [L68](https://github.com/r0x0r/pywebview/blob/master/webview/js/api.js#L68). `cocoa` and `gtkwebkit2` use `window.webkit.messageHandlers.jsBridge.postMessage`, and `qtwebengine` waits for a `QWebChannel` with a 100 ms retry. Payloads are JSON from `pywebview.stringify`, which replaces cycles with `[Circular Reference]`.

**Run it and answer.** `js_bridge_call` validates the token with `hmac.compare_digest` at [L872](https://github.com/r0x0r/pywebview/blob/master/webview/util.py#L872), checks the sender's document, then handles five reserved names before user code: `pywebviewMoveWindow`, `pywebviewEventHandler`, `pywebviewAsyncCallback`, `pywebviewStateUpdate`, `pywebviewStateDelete`. Anything else runs on a `Thread` and replies through an expression guarded by `js_api_guard`. On the page the error becomes an `Error` carrying Python's `name` and `stack`, which is how tracebacks survive the round trip.

The reverse direction reuses the machinery. `evaluate_js` at [window.py L488](https://github.com/r0x0r/pywebview/blob/master/webview/window.py#L488) wraps your script in `eval` inside a `try` at [L524](https://github.com/r0x0r/pywebview/blob/master/webview/window.py#L524), so the last expression is returned without a `return` statement. Failures come back tagged `pywebviewJavascriptError420`, which Python pops off and re-raises as `JavascriptException`. The suffix is a namespace marker that avoids collisions with your own keys.

## The handshake that replaces DOMContentLoaded

Search the package for `DOMContentLoaded` and you get nothing. That is deliberate: pywebview cannot rely on the page's parsing events, because on some engines injection happens after the document completes and on others before. The call hangs off each backend's navigation callback instead. GTK fires it inside `if status == webkit.LoadEvent.FINISHED` at [gtk.py L499](https://github.com/r0x0r/pywebview/blob/master/webview/platforms/gtk.py#L499). Cocoa fires it from `didFinishNavigation` at [cocoa.py L628](https://github.com/r0x0r/pywebview/blob/master/webview/platforms/cocoa.py#L628). WebView2 subscribes to `NavigationStarting`, `NavigationCompleted` and `WebMessageReceived` at [edgechromium.py L102](https://github.com/r0x0r/pywebview/blob/master/webview/platforms/edgechromium.py#L102) and injects from `on_navigation_completed`, passing the URL so the origin check has something to compare.

Inside that one call the order is fixed. `before_load` fires first, so a handler can still read or veto the URL. The scripts are concatenated, prefixed with an origin guard and sent through `run_js`. A worker thread then re-checks the token, evaluates the finish script and sets `loaded` at [L679](https://github.com/r0x0r/pywebview/blob/master/webview/util.py#L679). A page listening for `pywebviewready` therefore always runs after `pywebview.api` is populated, in the QtWebEngine branch of `finish.js` and in its default branch.

The event objects are readable. `Event.set` at [event.py L107](https://github.com/r0x0r/pywebview/blob/master/webview/event.py#L107) runs internal hooks in the firing thread, then runs handlers inline when the event is declared blocking (`closing`, `before_load`, `before_show`, `initialized`, `request_sent`) or hands them to a fresh `Thread` at [L121](https://github.com/r0x0r/pywebview/blob/master/webview/event.py#L121). That split is why an async handler is rejected there: the backend waits for a return value, and a coroutine cannot supply one. Returning `False` from `closing` cancels the close.

## Serving local files without opening a port to the world

Most apps start from `html=` or a path on disk, and browsers do not let a file page call a nearby server or keep local storage reliably. The answer is a wsgiref server wrapped in Bottle, bound to `127.0.0.1` on port `0` so the kernel picks at [L149](https://github.com/r0x0r/pywebview/blob/master/webview/http.py#L149). The root is the common path of your local URLs, reduced to its parent directory when that path is a file.

Two details keep it from being a hole. Every request passes a Host-header check at [L65](https://github.com/r0x0r/pywebview/blob/master/webview/http.py#L65) that returns 403 unless the host is `127.0.0.1` or `localhost` with a matching port; without it a page could point DNS at loopback and reach your server as same-origin. Static responses also carry `no-store` and `Pragma: no-cache`, so an edited file is never stale. With `ssl=True` a certificate is generated through `cryptography` and the socket is wrapped in a request thread rather than in `accept()`, with TLS 1.2 as the floor, so a stalled client cannot freeze the accept loop.

## Honest Limits

The backends are not equals: gtk is 1,060 lines, cocoa 1,643, winforms 959, winui3 1,874, qt 1,227, and win32 is 1,269 lines of ctypes for DWM blur, hit-testing and COM folder pickers. The winforms backend reports the renderer name `edgechromium`, which confuses every log line that looks for winforms, and winui3 needs Python 3.11 plus a Windows App Runtime that the extra pins.

The directory name lies a little too. `webview/platforms/` is not a set of interchangeable drivers: `winforms.py` hosts a WebView2 control, `edgechromium.py` owns the WebView2 event wiring, and `webview2core.py` is a 240-line base class they share.

Nothing here removes the runtime requirement. Windows needs the WebView2 runtime, Linux needs WebKit2GTK and PyGObject, macOS needs PyObjC, and a frozen app must still carry `webview/js` or startup fails with the explicit message that `api.js` is missing. The bridge is JSON at both ends, so every call is a serialisation and every DOM handle is an id re-resolved in Python.

Finally, the security model is origin-based and only as strong as `ALLOWED_ORIGINS`. A page from an unlisted origin still receives `window.pywebview`, but without exposed functions, session token or window state, and the bridge answers only DOM events and `evaluate_js` results from it. If you load remote content into a window that also holds a privileged API, the allow list is your only defence, and it is a string comparison.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "pywebview Source Tour: How Python Drives Five Native WebView Backends",
  "description": "Inside pywebview: how guilib.py picks a backend, inject_pywebview mints a per-document bridge token, and api.js posts Python calls over WebView2 and WebKit.",
  "datePublished": "2026-12-24",
  "dateModified": "2026-12-24",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "url": "https://pyshine.com/"},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/pywebview/"},
  "about": {"@type": "SoftwareSourceCode", "name": "pywebview", "codeRepository": "https://github.com/r0x0r/pywebview", "programmingLanguage": ["Python", "JavaScript"]}
}
</script>
