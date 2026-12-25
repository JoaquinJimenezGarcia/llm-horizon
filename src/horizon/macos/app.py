"""macOS Dock app with menu-bar quick-ask (pyobjc)."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
from importlib import resources as importlib_resources
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import objc
import uvicorn
from AppKit import (
    NSApp,
    NSApplication,
    NSApplicationActivationPolicyRegular,
    NSBackingStoreBuffered,
    NSBitmapImageRep,
    NSBezierPath,
    NSButton,
    NSColor,
    NSDeviceRGBColorSpace,
    NSFont,
    NSImage,
    NSImageLeft,
    NSImageSymbolConfiguration,
    NSImageSymbolScaleMedium,
    NSMakeRect,
    NSMenu,
    NSMenuItem,
    NSObject,
    NSPanel,
    NSPopUpButton,
    NSScrollView,
    NSStatusBar,
    NSTerminateNow,
    NSTextField,
    NSTextView,
    NSVariableStatusItemLength,
    NSView,
    NSWindow,
    NSWindowStyleMaskClosable,
    NSWindowStyleMaskMiniaturizable,
    NSWindowStyleMaskResizable,
    NSWindowStyleMaskTitled,
    NSWindowStyleMaskUtilityWindow,
)
from Foundation import NSMakeSize, NSURL, NSURLRequest
from PyObjCTools import AppHelper
from WebKit import WKWebView, WKWebViewConfiguration

from horizon.gui.server import create_app
from horizon.hardware import ollama_models_status, save_local_model
from horizon.quick_ask import quick_ask

# Keep strong refs so Cocoa/PyObjC does not collect status item / menus / panels.
_KEEPALIVE: list[Any] = []

# Menu-bar point size for template glyphs (status items render ~16–18pt).
_STATUS_ICON_PT = 18.0

# Controllable uvicorn server so ⌘Q / Dock Quit can shut it down.
_SERVER: uvicorn.Server | None = None
_SERVER_THREAD: threading.Thread | None = None

# Guaranteed-visible menu-bar label (image alone / single-letter "H" failed in the field).
_STATUS_TITLE = "Ask"
# Autosave / Control Center host key (macOS 26+ Menu Bar allow-list).
_STATUS_AUTOSAVE = "HorizonQuickAskStatusItem"


def _log(msg: str) -> None:
    line = f"[horizon.macos] {msg}"
    print(line, file=sys.stderr, flush=True)
    try:
        log_dir = Path.home() / "Library" / "Logs" / "Horizon"
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / "macos.log").open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:  # noqa: BLE001 — logging must never break the app
        pass


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def _wait_for_server(url: str, timeout: float = 8.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            req = Request(url, method="GET")
            with urlopen(req, timeout=0.5) as resp:  # noqa: S310 — local GUI only
                if resp.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(0.15)
    return False


def _start_server(host: str, port: int) -> None:
    global _SERVER
    app = create_app()
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    _SERVER = server
    server.run()


def _stop_server() -> None:
    """Signal uvicorn to exit so the process can shut down cleanly."""
    global _SERVER
    server = _SERVER
    if server is None:
        return
    _log("stopping GUI HTTP server")
    server.should_exit = True
    # Force-wake the server loop if it is blocked in serve.
    try:
        server.force_exit = True
    except Exception:  # noqa: BLE001
        pass


def _status_resource_paths() -> list[Path]:
    """Resolve menu-bar icon files for editable installs and packaged wheels/.app."""
    names = ("StatusItem.png", "menubar.png")
    found: list[Path] = []
    seen: set[str] = set()

    def _add(path: Path) -> None:
        key = str(path)
        if key not in seen and path.is_file():
            seen.add(key)
            found.append(path)

    # Source / installed package next to this module (works for uv run + .app venv).
    here = Path(__file__).resolve().parent / "resources"
    for name in names:
        _add(here / name)

    # importlib.resources (zip-safe / alternate layouts).
    try:
        pkg = importlib_resources.files("horizon.macos").joinpath("resources")
        for name in names:
            try:
                with importlib_resources.as_file(pkg.joinpath(name)) as path:
                    _add(Path(path))
            except (FileNotFoundError, TypeError, AttributeError):
                continue
    except (ModuleNotFoundError, AttributeError, TypeError):
        pass

    # Horizon.app Contents/Resources (if someone copies the PNG beside the .icns).
    try:
        bundle = NSApp.mainBundle() if NSApp is not None else None
        if bundle is not None:
            res = bundle.resourcePath()
            if res:
                root = Path(str(res))
                for name in names:
                    _add(root / name)
    except Exception:  # noqa: BLE001 — NSApp may not be ready yet
        pass

    return found


def _sf_symbol_status_image() -> NSImage | None:
    """Prefer a system SF Symbol — always present on macOS 13+ and retina-sharp."""
    for symbol in ("sun.horizon", "sun.horizon.fill", "circle.bottomhalf.filled", "circle.fill"):
        image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(
            symbol, "Horizon Quick Ask"
        )
        if image is None:
            continue
        try:
            config = NSImageSymbolConfiguration.configurationWithPointSize_weight_scale_(
                14.0, 0.0, NSImageSymbolScaleMedium  # weight 0 ≈ regular
            )
            configured = image.imageWithSymbolConfiguration_(config)
            if configured is not None:
                image = configured
        except Exception as exc:  # noqa: BLE001 — older AppKit builds
            _log(f"SF Symbol config failed for {symbol}: {exc}")
        image.setTemplate_(True)
        _log(f"status image path=sf_symbol name={symbol}")
        return image
    return None


def _horizon_glyph_image(size: float = _STATUS_ICON_PT) -> NSImage:
    """Bold template glyph drawn into a bitmap (avoid deprecated lockFocus)."""
    scale = 2.0  # retina backing
    px = int(size * scale)
    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None,
        px,
        px,
        8,
        4,
        True,
        False,
        NSDeviceRGBColorSpace,
        0,
        0,
    )
    rep.setSize_(NSMakeSize(size, size))

    from AppKit import NSGraphicsContext

    NSGraphicsContext.saveGraphicsState()
    ctx = NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)
    NSGraphicsContext.setCurrentContext_(ctx)
    ctx.setShouldAntialias_(True)

    NSColor.clearColor().setFill()
    NSBezierPath.fillRect_(NSMakeRect(0, 0, size, size))
    NSColor.blackColor().setStroke()

    y = size * 0.52
    # Horizon line — thick enough to remain visible at 18pt.
    line = NSBezierPath.bezierPath()
    line.setLineWidth_(2.2)
    line.setLineCapStyle_(1)  # round
    line.moveToPoint_((size * 0.12, y))
    line.lineToPoint_((size * 0.88, y))
    line.stroke()

    arc = NSBezierPath.bezierPath()
    arc.setLineWidth_(2.0)
    arc.setLineCapStyle_(1)
    center = (size * 0.5, y)
    radius = size * 0.30
    arc.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_clockwise_(
        center, radius, 0.0, 180.0, True
    )
    arc.stroke()

    NSGraphicsContext.restoreGraphicsState()

    image = NSImage.alloc().initWithSize_(NSMakeSize(size, size))
    image.addRepresentation_(rep)
    image.setTemplate_(True)
    _log("status image path=drawn_glyph")
    return image


def _png_status_image() -> NSImage | None:
    for path in _status_resource_paths():
        image = NSImage.alloc().initWithContentsOfFile_(str(path))
        if image is None:
            continue
        image.setSize_(NSMakeSize(_STATUS_ICON_PT, _STATUS_ICON_PT))
        image.setTemplate_(True)
        _log(f"status image path=png file={path}")
        return image
    return None


def _load_status_image() -> tuple[NSImage | None, str]:
    """Return (image_or_none, glyph_path_label) for the menu-bar status item."""
    for name, loader in (
        ("sf_symbol", _sf_symbol_status_image),
        ("png", _png_status_image),
    ):
        try:
            image = loader()
        except Exception as exc:  # noqa: BLE001
            _log(f"status image loader {name} raised: {exc}")
            continue
        if image is not None:
            return image, name
    try:
        return _horizon_glyph_image(_STATUS_ICON_PT), "drawn_glyph"
    except Exception as exc:  # noqa: BLE001
        _log(f"drawn glyph failed: {exc}")
        return None, "title_only"


class QuickAskPanelController(NSObject):
    """Compact panel: question field + reply view."""

    def init(self):  # noqa: N802 — Cocoa selector
        self = objc.super(QuickAskPanelController, self).init()
        if self is None:
            return None
        self._busy = False
        self._build_panel()
        return self

    def _build_panel(self) -> None:
        width, height = 420.0, 360.0
        style = (
            NSWindowStyleMaskTitled
            | NSWindowStyleMaskClosable
            | NSWindowStyleMaskUtilityWindow
        )
        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, width, height),
            style,
            NSBackingStoreBuffered,
            False,
        )
        panel.setTitle_("Horizon Quick Ask")
        panel.setLevel_(3)  # floating
        panel.setReleasedWhenClosed_(False)
        panel.setHidesOnDeactivate_(False)

        content = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, width, height))

        label = NSTextField.alloc().initWithFrame_(NSMakeRect(14, height - 36, 280, 18))
        label.setStringValue_("Ask anything (reply only · no file edits)")
        label.setBezeled_(False)
        label.setDrawsBackground_(False)
        label.setEditable_(False)
        label.setSelectable_(False)
        label.setFont_(NSFont.systemFontOfSize_(12.0))
        content.addSubview_(label)

        self.modelPopup = NSPopUpButton.alloc().initWithFrame_pullsDown_(
            NSMakeRect(14, height - 68, width - 28, 26),
            False,
        )
        self.modelPopup.addItemWithTitle_("Loading models…")
        self.modelPopup.setTarget_(self)
        self.modelPopup.setAction_("modelChanged:")
        content.addSubview_(self.modelPopup)

        self.input = NSTextField.alloc().initWithFrame_(
            NSMakeRect(14, height - 102, width - 100, 26)
        )
        self.input.setPlaceholderString_("Type a quick question…")
        # Return key submits.
        self.input.setTarget_(self)
        self.input.setAction_("send:")
        content.addSubview_(self.input)

        send = NSButton.alloc().initWithFrame_(
            NSMakeRect(width - 78, height - 104, 64, 28)
        )
        send.setTitle_("Ask")
        send.setBezelStyle_(1)
        send.setTarget_(self)
        send.setAction_("send:")
        send.setKeyEquivalent_("\r")
        content.addSubview_(send)

        scroll = NSScrollView.alloc().initWithFrame_(
            NSMakeRect(14, 42, width - 28, height - 158)
        )
        scroll.setHasVerticalScroller_(True)
        scroll.setBorderType_(1)
        scroll.setAutohidesScrollers_(True)

        self.reply = NSTextView.alloc().initWithFrame_(scroll.contentView().bounds())
        self.reply.setEditable_(False)
        self.reply.setRichText_(False)
        self.reply.setFont_(NSFont.systemFontOfSize_(13.0))
        self.reply.setString_("Answers appear here. No files or projects are modified.")
        scroll.setDocumentView_(self.reply)
        content.addSubview_(scroll)

        show_main = NSButton.alloc().initWithFrame_(NSMakeRect(14, 10, 120, 24))
        show_main.setTitle_("Show Horizon")
        show_main.setBezelStyle_(1)
        show_main.setTarget_(self)
        show_main.setAction_("showMain:")
        content.addSubview_(show_main)

        quit_btn = NSButton.alloc().initWithFrame_(NSMakeRect(width - 70, 10, 56, 24))
        quit_btn.setTitle_("Quit")
        quit_btn.setBezelStyle_(1)
        quit_btn.setTarget_(self)
        quit_btn.setAction_("quitApp:")
        content.addSubview_(quit_btn)

        panel.setContentView_(content)
        self.panel = panel
        self._on_show_main = None
        self._on_quit = None

    def setShowMainHandler_(self, handler) -> None:  # noqa: N802
        self._on_show_main = handler

    def setQuitHandler_(self, handler) -> None:  # noqa: N802
        self._on_quit = handler

    def showMain_(self, _sender) -> None:  # noqa: N802
        if self._on_show_main:
            self._on_show_main()

    def quitApp_(self, _sender) -> None:  # noqa: N802
        if self._on_quit:
            self._on_quit()
        else:
            _stop_server()
            NSApp.terminate_(None)

    def showNearStatusItem_(self, status_item) -> None:  # noqa: N802
        button = status_item.button()
        if button is not None:
            frame = button.window().frame()
            # Position just below the status item.
            x = frame.origin.x - 160
            y = frame.origin.y - self.panel.frame().size.height - 8
            self.panel.setFrameOrigin_((max(12, x), max(40, y)))
        self.panel.makeKeyAndOrderFront_(None)
        NSApp.activateIgnoringOtherApps_(True)
        self.reloadModels()
        self.input.becomeFirstResponder()

    def hide(self) -> None:
        self.panel.orderOut_(None)

    def toggleNearStatusItem_(self, status_item) -> None:  # noqa: N802
        if self.panel.isVisible():
            self.hide()
        else:
            self.showNearStatusItem_(status_item)

    def setReplyText_(self, text: str) -> None:  # noqa: N802
        self.reply.setString_(text)
        self.reply.scrollRangeToVisible_((0, 0))

    def selectedModel(self) -> str:
        title = str(self.modelPopup.titleOfSelectedItem() or "").strip()
        if not title or title in {"Loading models…", "No Ollama models found", "Ollama unreachable"}:
            return ""
        return title

    def reloadModels(self) -> None:
        def worker() -> None:
            status = ollama_models_status()
            AppHelper.callAfter(self._applyModels_, status)

        threading.Thread(target=worker, daemon=True).start()

    def _applyModels_(self, status) -> None:  # noqa: N802
        models = list(status.get("models") or [])
        selected = str(status.get("selected") or "")
        self.modelPopup.removeAllItems()
        if not models:
            label = "Ollama unreachable" if not status.get("ok") else "No Ollama models found"
            self.modelPopup.addItemWithTitle_(label)
            return
        for name in models:
            self.modelPopup.addItemWithTitle_(str(name))
        if selected:
            self.modelPopup.selectItemWithTitle_(selected)

    def modelChanged_(self, _sender) -> None:  # noqa: N802
        model = self.selectedModel()
        if model:
            save_local_model(model)

    def send_(self, _sender) -> None:  # noqa: N802
        if self._busy:
            return
        question = str(self.input.stringValue() or "").strip()
        if not question:
            self.setReplyText_("Type a question first.")
            return
        model = self.selectedModel()
        if model:
            save_local_model(model)
        self._busy = True
        self.setReplyText_("Thinking…")
        self.input.setEnabled_(False)
        self.modelPopup.setEnabled_(False)

        def worker() -> None:
            result = quick_ask(question, local_model=model or None)
            if result.success:
                header = f"[{result.provider}"
                if result.escalated:
                    header += " · cloud"
                header += f" · {model or 'local'}]\n\n"
                text = header + result.answer
            else:
                text = f"Error ({result.provider}): {result.answer}"
            AppHelper.callAfter(self._finishWithText_, text)

        threading.Thread(target=worker, daemon=True).start()

    def _finishWithText_(self, text: str) -> None:  # noqa: N802
        self.setReplyText_(text)
        self.input.setEnabled_(True)
        self.modelPopup.setEnabled_(True)
        self._busy = False


class HorizonAppDelegate(NSObject):
    mainWindow = objc.ivar()
    webView = objc.ivar()
    statusItem = objc.ivar()
    statusButton = objc.ivar()
    statusImage = objc.ivar()
    askController = objc.ivar()
    guiURL = objc.ivar()
    mainMenu = objc.ivar()
    _statusAlertShown = objc.ivar()

    def applicationDidFinishLaunching_(self, _notification) -> None:  # noqa: N802
        # Activation policy MUST be Regular (or Accessory) before status items stick.
        policy = NSApp.setActivationPolicy_(NSApplicationActivationPolicyRegular)
        _log(f"activationPolicy set Regular (result={policy})")
        bid = None
        try:
            bid = NSApp.mainBundle().bundleIdentifier()
        except Exception:  # noqa: BLE001
            pass
        if not bid:
            try:
                from Foundation import NSDictionary

                for parent in Path(__file__).resolve().parents:
                    if parent.name.endswith(".app"):
                        plist = NSDictionary.dictionaryWithContentsOfFile_(
                            str(parent / "Contents" / "Info.plist")
                        )
                        if plist is not None:
                            bid = plist.objectForKey_("CFBundleIdentifier")
                        break
            except Exception:  # noqa: BLE001
                pass
        _log(f"effective bundleIdentifier={bid!r}")
        self._statusAlertShown = False
        self._setup_main_menu()
        self._setup_status_item()
        self.askController = QuickAskPanelController.alloc().init()
        self.askController.setShowMainHandler_(lambda: self.showMainWindow_(None))
        self.askController.setQuitHandler_(lambda: self.quitHorizon_(None))
        _KEEPALIVE.append(self.askController)
        self._open_main_window()
        NSApp.activateIgnoringOtherApps_(True)
        # macOS 26 Control Center hosts status items asynchronously — verify after settle.
        AppHelper.callLater(0.6, self._verify_status_item_visibility)
        AppHelper.callLater(2.0, self._verify_status_item_visibility)
        _log("applicationDidFinishLaunching complete")

    def _setup_main_menu(self) -> None:
        """Install an application menu so ⌘Q / Dock Quit reach terminate:."""
        menubar = NSMenu.alloc().init()
        app_item = NSMenuItem.alloc().init()
        menubar.addItem_(app_item)

        app_menu = NSMenu.alloc().initWithTitle_("Horizon")
        quit_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "Quit Horizon",
            "quitHorizon:",
            "q",
        )
        quit_item.setTarget_(self)
        app_menu.addItem_(quit_item)
        app_item.setSubmenu_(app_menu)

        # Edit menu keeps common shortcuts available while the webview is focused.
        edit_item = NSMenuItem.alloc().init()
        menubar.addItem_(edit_item)
        edit_menu = NSMenu.alloc().initWithTitle_("Edit")
        for title, action, key in (
            ("Cut", "cut:", "x"),
            ("Copy", "copy:", "c"),
            ("Paste", "paste:", "v"),
            ("Select All", "selectAll:", "a"),
        ):
            edit_menu.addItem_(
                NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, key)
            )
        edit_item.setSubmenu_(edit_menu)

        # Window menu with Show Horizon.
        window_item = NSMenuItem.alloc().init()
        menubar.addItem_(window_item)
        window_menu = NSMenu.alloc().initWithTitle_("Window")
        show_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "Show Horizon",
            "showMainWindow:",
            "",
        )
        show_item.setTarget_(self)
        window_menu.addItem_(show_item)
        quick_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "Quick Ask",
            "openQuickAsk:",
            "",
        )
        quick_item.setTarget_(self)
        window_menu.addItem_(quick_item)
        window_item.setSubmenu_(window_menu)

        NSApp.setMainMenu_(menubar)
        self.mainMenu = menubar
        _KEEPALIVE.extend([menubar, app_menu, edit_menu, window_menu, quit_item])
        _log("main menu installed (Quit Horizon ⌘Q)")

    def _setup_status_item(self) -> None:
        """Create a menu-bar extra that MUST stay retained on self forever."""
        try:
            # Must run on the AppKit main thread (applicationDidFinishLaunching).
            bar = NSStatusBar.systemStatusBar()
            # Variable length so the always-on title ("Ask") gets real width.
            item = bar.statusItemWithLength_(NSVariableStatusItemLength)

            # Retain immediately — PyObjC will GC the proxy if we only keep a local.
            self.statusItem = item
            _KEEPALIVE.append(item)

            try:
                item.setHighlightMode_(True)
            except Exception:  # noqa: BLE001 — modern button API may omit this
                pass
            try:
                item.setVisible_(True)
            except Exception:  # noqa: BLE001
                pass
            try:
                item.setAutosaveName_(_STATUS_AUTOSAVE)
            except Exception:  # noqa: BLE001
                pass

            # Prefer a readable title; image is optional and has failed to paint
            # alone on macOS 26. Load image but do not depend on it for visibility.
            image, path_label = _load_status_image()
            self.statusImage = image
            if image is not None:
                _KEEPALIVE.append(image)

            button = item.button()
            self.statusButton = button
            if button is not None:
                _KEEPALIVE.append(button)

            if button is None:
                _log("statusItem.button() is None; using legacy setTitle_/setImage_")
                try:
                    item.setTitle_(_STATUS_TITLE)
                    if image is not None:
                        item.setImage_(image)
                except Exception as exc:  # noqa: BLE001
                    _log(f"legacy status item setup failed: {exc}")
            else:
                # TITLE-FIRST, unmistakable label near Wi‑Fi / Control Center.
                button.setTitle_(_STATUS_TITLE)
                if image is not None:
                    try:
                        # Keep template glyph as a secondary cue; title must remain.
                        button.setImage_(image)
                        button.setImagePosition_(NSImageLeft)
                    except Exception as exc:  # noqa: BLE001
                        _log(f"status image attach failed (title still set): {exc}")
                # Re-assert title after image (some AppKit builds clear it).
                button.setTitle_(_STATUS_TITLE)
                button.setToolTip_("Horizon — click for Quick Ask")
                button.setTarget_(self)
                button.setAction_("statusItemClicked:")
                try:
                    button.setEnabled_(True)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    button.setAppearsDisabled_(False)
                except Exception:  # noqa: BLE001
                    pass

            # Force a concrete width so "Ask" cannot collapse to an empty slot.
            item.setLength_(56.0)

            # Final visibility push (macOS 26 Control Center can flip this).
            try:
                item.setVisible_(True)
            except Exception:  # noqa: BLE001
                pass

            title_now = ""
            if button is not None:
                title_now = str(button.title() or "")
            visible = "?"
            try:
                visible = bool(item.isVisible())
            except Exception:  # noqa: BLE001
                pass
            _log(
                f"STATUS ITEM CREATED path={path_label} title={title_now!r} "
                f"length={item.length()} visible={visible} "
                f"retained=self.statusItem+statusButton+_KEEPALIVE"
            )
            if title_now != _STATUS_TITLE:
                _log(
                    f"WARNING: expected title {_STATUS_TITLE!r} but button.title="
                    f"{title_now!r}"
                )
        except Exception as exc:  # noqa: BLE001
            _log(f"STATUS ITEM SETUP FAILED: {exc!r}")
            raise

    def _verify_status_item_visibility(self) -> None:
        """Detect macOS 26 Control Center / Menu Bar allow-list blocking.

        AppKit often reports isVisible=True and even a non-nil screen for a
        *proxy* window while Control Center never hosts the real icon. Cross-check
        with NSWindow visibility / occlusion bits when available.
        """
        item = self.statusItem
        if item is None:
            _log("STATUS VERIFY FAIL: self.statusItem is None (GC'd?)")
            self._alert_status_item_blocked(
                "The menu bar item was released. Please relaunch Horizon.app."
            )
            return

        button = self.statusButton if self.statusButton is not None else item.button()
        title = str(button.title() or "") if button is not None else ""
        try:
            if button is not None:
                # Re-assert on every verify — Tahoe / CC can blank the label.
                button.setTitle_(_STATUS_TITLE)
                title = str(button.title() or "")
                item.setVisible_(True)
        except Exception:  # noqa: BLE001
            pass

        visible = "?"
        try:
            visible = bool(item.isVisible())
        except Exception:  # noqa: BLE001
            pass

        win = button.window() if button is not None else None
        frame = win.frame() if win is not None else None
        screen = win.screen() if win is not None else None
        win_visible = None
        occluded = None
        try:
            if win is not None:
                win_visible = bool(win.isVisible())
                # NSWindowOcclusionStateVisible == 1 << 1 on modern macOS.
                occluded = (int(win.occlusionState()) & 2) == 0
        except Exception:  # noqa: BLE001
            pass

        # Tahoe blocked proxy: window exists but screen is nil, frame sits at y<0,
        # or the window reports not visible / fully occluded while "isVisible" lies.
        blocked = False
        reason = ""
        if win is None:
            blocked = True
            reason = "status button has no window"
        elif screen is None:
            blocked = True
            reason = (
                "status window has no screen — macOS Menu Bar permission / "
                "Control Center is blocking this app (System Settings → Menu Bar)"
            )
        elif frame is not None and float(frame.origin.y) < 0:
            blocked = True
            reason = f"status window off-screen frame={frame}"
        elif win_visible is False:
            blocked = True
            reason = "status NSWindow.isVisible is False (Control Center not hosting)"
        elif occluded is True:
            blocked = True
            reason = "status window fully occluded (likely Menu Bar allow-list block)"
        elif frame is not None and float(frame.size.height) < 28:
            # Pre-notch proxy height ~22 vs real hosted slot ~33.
            blocked = True
            reason = f"status window height {frame.size.height} looks like a Tahoe proxy"

        bid = None
        bundle_path = None
        try:
            main_bundle = NSApp.mainBundle()
            bid = main_bundle.bundleIdentifier()
            bundle_path = str(main_bundle.bundlePath() or "")
        except Exception:  # noqa: BLE001
            pass
        # Embedded Python can make bundleIdentifier() return None even inside a
        # proper .app — recover from path / Info.plist when possible.
        if not bid:
            try:
                from Foundation import NSBundle, NSDictionary

                app_root = None
                if bundle_path and bundle_path.endswith(".app"):
                    app_root = bundle_path
                else:
                    # Walk up from this source file or executable toward *.app.
                    here = Path(__file__).resolve()
                    for parent in here.parents:
                        if parent.name.endswith(".app"):
                            app_root = str(parent)
                            break
                if app_root:
                    plist = NSDictionary.dictionaryWithContentsOfFile_(
                        f"{app_root}/Contents/Info.plist"
                    )
                    if plist is not None:
                        bid = plist.objectForKey_("CFBundleIdentifier")
                    if not bid:
                        bid = NSBundle.bundleWithPath_(app_root).bundleIdentifier()
            except Exception as exc:  # noqa: BLE001
                _log(f"bundle id recovery failed: {exc!r}")

        _log(
            f"STATUS VERIFY title={title!r} visible={visible} win_visible={win_visible} "
            f"occluded={occluded} frame={frame} screen={screen is not None} "
            f"bid={bid!r} bundlePath={bundle_path!r} blocked={blocked} {reason}"
        )

        if blocked:
            self._alert_status_item_blocked(reason)
        else:
            _log("STATUS VERIFY OK — item should be visible near Control Center / Wi‑Fi")

    def _alert_status_item_blocked(self, reason: str) -> None:
        if self._statusAlertShown:
            return
        self._statusAlertShown = True
        _log(f"STATUS ITEM BLOCKED — showing alert. reason={reason}")
        try:
            from AppKit import NSAlert, NSAlertFirstButtonReturn, NSWorkspace
            from Foundation import NSURL

            alert = NSAlert.alloc().init()
            alert.setMessageText_("Horizon menu bar icon is hidden")
            alert.setInformativeText_(
                "macOS is blocking Horizon's menu bar item (common on macOS 26).\n\n"
                "Fix:\n"
                "1. Open System Settings → Menu Bar\n"
                "2. Find Horizon (or python) and turn it ON under "
                "“Allow in the Menu Bar”\n"
                "3. If it still fails: scroll to Reset Control Center…, "
                "then reopen Horizon.app\n\n"
                f"Detail: {reason}"
            )
            alert.addButtonWithTitle_("Open Menu Bar Settings")
            alert.addButtonWithTitle_("OK")
            response = alert.runModal()
            if response == NSAlertFirstButtonReturn:
                NSWorkspace.sharedWorkspace().openURL_(
                    NSURL.URLWithString_(
                        "x-apple.systempreferences:com.apple.ControlCenter-Settings.extension"
                    )
                )
        except Exception as exc:  # noqa: BLE001
            _log(f"blocked-status alert failed: {exc!r}")

    def statusItemClicked_(self, _sender) -> None:  # noqa: N802
        _log("status item clicked → Quick Ask")
        self.openQuickAsk_(None)

    def openQuickAsk_(self, _sender) -> None:  # noqa: N802
        self.askController.toggleNearStatusItem_(self.statusItem)

    def showMainWindow_(self, _sender) -> None:  # noqa: N802
        if self.mainWindow is not None:
            self.mainWindow.makeKeyAndOrderFront_(None)
            NSApp.activateIgnoringOtherApps_(True)

    def quitHorizon_(self, _sender) -> None:  # noqa: N802
        """⌘Q / menu Quit / panel Quit — stop HTTP server then terminate."""
        _log("quitHorizon: stopping server and terminating")
        _stop_server()
        NSApp.terminate_(None)

    def _open_main_window(self) -> None:
        frame = NSMakeRect(120, 80, 1100, 780)
        style = (
            NSWindowStyleMaskTitled
            | NSWindowStyleMaskClosable
            | NSWindowStyleMaskMiniaturizable
            | NSWindowStyleMaskResizable
        )
        window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            frame, style, NSBackingStoreBuffered, False
        )
        window.setTitle_("Horizon")
        window.setReleasedWhenClosed_(False)

        config = WKWebViewConfiguration.alloc().init()
        web = WKWebView.alloc().initWithFrame_configuration_(
            window.contentView().bounds(), config
        )
        web.setAutoresizingMask_(18)  # width + height flexible
        url = NSURL.URLWithString_(self.guiURL)
        web.loadRequest_(NSURLRequest.requestWithURL_(url))
        window.setContentView_(web)

        self.webView = web
        self.mainWindow = window
        _KEEPALIVE.extend([window, web])
        window.makeKeyAndOrderFront_(None)

    def applicationShouldHandleReopen_hasVisibleWindows_(  # noqa: N802
        self, _app, has_visible_windows
    ):
        if not has_visible_windows:
            self.showMainWindow_(None)
        return True

    def applicationShouldTerminateAfterLastWindowClosed_(self, _sender) -> bool:  # noqa: N802
        # Keep running for the menu-bar quick-ask panel; ⌘Q still fully quits.
        return False

    def applicationShouldTerminate_(self, _sender) -> int:  # noqa: N802
        _log("applicationShouldTerminate → stop server, allow terminate")
        _stop_server()
        return NSTerminateNow

    def applicationWillTerminate_(self, _notification) -> None:  # noqa: N802
        _log("applicationWillTerminate")
        _stop_server()


def run_macos_app(*, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the GUI server, Dock window, and menu-bar quick-ask."""
    global _SERVER_THREAD

    app = NSApplication.sharedApplication()
    # Set policy before the run loop / status item (required for reliable extras).
    early = app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    bid = None
    try:
        bid = app.mainBundle().bundleIdentifier()
    except Exception:  # noqa: BLE001
        pass
    if not bid:
        # Embedded libpython often yields None; Info.plist still has the real id.
        try:
            from Foundation import NSDictionary

            for parent in Path(__file__).resolve().parents:
                if parent.name.endswith(".app"):
                    plist = NSDictionary.dictionaryWithContentsOfFile_(
                        str(parent / "Contents" / "Info.plist")
                    )
                    if plist is not None:
                        bid = plist.objectForKey_("CFBundleIdentifier")
                    break
        except Exception:  # noqa: BLE001
            pass
    _log(
        f"run_macos_app: early activationPolicy Regular (result={early}) "
        f"bundleIdentifier={bid!r}"
    )
    if not bid:
        _log(
            "WARNING: no CFBundleIdentifier (likely bare `uv run horizon app`). "
            "On macOS 26+, prefer: open /Applications/Horizon.app"
        )

    if not _port_free(host, port):
        # Reuse an already-running local server when possible.
        _log(f"port {port} busy — reusing existing server if healthy")
    else:
        thread = threading.Thread(
            target=_start_server,
            args=(host, port),
            daemon=True,
            name="horizon-gui",
        )
        _SERVER_THREAD = thread
        thread.start()

    url = f"http://{host}:{port}/"
    health = f"http://{host}:{port}/api/health"
    if not _wait_for_server(health):
        raise RuntimeError(
            f"Horizon GUI server did not start at {url}. "
            "Is the port free, and is the package installed?"
        )

    delegate = HorizonAppDelegate.alloc().init()
    delegate.guiURL = url
    app.setDelegate_(delegate)
    _KEEPALIVE.append(delegate)

    try:
        AppHelper.runEventLoop()
    finally:
        _stop_server()
        _log("event loop exited")
        # Last resort: wedged non-daemon leftovers must not hang the process.
        if _SERVER_THREAD is not None and _SERVER_THREAD.is_alive():
            time.sleep(0.5)
            if _SERVER_THREAD.is_alive():
                _log("server thread still alive after stop — os._exit(0)")
                os._exit(0)
