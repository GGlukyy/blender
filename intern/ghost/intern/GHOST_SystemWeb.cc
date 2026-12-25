/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup GHOST
 */

#include <atomic>
#include <cstring>

#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include "GHOST_EventButton.hh"
#include "GHOST_EventCursor.hh"
#include "GHOST_EventKey.hh"
#include "GHOST_EventTrackpad.hh"
#include <cstdlib>
#include <mutex>
#include <string>

#include "GHOST_EventWheel.hh"
#include "GHOST_SystemWeb.hh"
#include "GHOST_TimerManager.hh"
#include "GHOST_WindowManager.hh"

#define WEB_CANVAS "#canvas"

/* --- Static trampolines ----------------------------------------------------- */

/* Clipboard. Blender calls these synchronously from its (worker) thread, but the async Clipboard API
 * lives on the page's main thread. So: an in-process copy (Blender -> Blender always works), mirrored
 * to navigator.clipboard on put (best effort), and filled from the page's `paste` event
 * (demo/src/main.js -> blender_web_set_clipboard) for text copied elsewhere. */
static std::mutex g_web_clip_mutex;
static std::string g_web_clip;

extern "C" EMSCRIPTEN_KEEPALIVE void blender_web_set_clipboard(const char *text)
{
  std::lock_guard<std::mutex> lock(g_web_clip_mutex);
  g_web_clip = text ? text : "";
}

char *GHOST_SystemWeb::getClipboard(bool /*selection*/) const
{
  std::lock_guard<std::mutex> lock(g_web_clip_mutex);
  if (g_web_clip.empty()) {
    return nullptr;
  }
  char *buf = static_cast<char *>(malloc(g_web_clip.size() + 1));
  memcpy(buf, g_web_clip.c_str(), g_web_clip.size() + 1);
  return buf;
}

void GHOST_SystemWeb::putClipboard(const char *buffer, bool /*selection*/) const
{
  if (!buffer) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(g_web_clip_mutex);
    g_web_clip = buffer;
  }
  char *copy = strdup(buffer); /* freed on the main thread below */
  MAIN_THREAD_ASYNC_EM_ASM(
      {
        const t = UTF8ToString($0);
        _free($0);
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(t).catch(() => {});
        }
      },
      copy);
}

/* T8: two-finger touch navigation (demo/src/touch.js). One synthetic mouse drag can carry either
 * pan (Shift+MMB) or zoom (Ctrl+MMB), never both, so a pinch-while-panning had to pick one. Touch
 * now sends pan + pinch deltas here instead; processEvents() turns them into trackpad events
 * (Scroll -> MOUSEPAN, Magnify -> MOUSEZOOM), the same way the Mac trackpad reaches Blender, so
 * pan and zoom are applied together in every editor (one-shot operators per event).
 * Called on the page's main thread: only accumulate here, the Blender thread pushes the events. */
static std::mutex g_tnav_mutex;
static float g_tnav_x = 0.0f, g_tnav_y = 0.0f, g_tnav_dx = 0.0f, g_tnav_dy = 0.0f, g_tnav_mag = 0.0f;
static bool g_tnav_dirty = false, g_tnav_shift = false, g_tnav_end = false;
/* H89: the gesture runs. Every event is a complete operator, so nobody sets RV3D_NAVIGATING: volumes in EEVEE dropped their
 * history in every frame (noise), Solid did not use its faster drawing. DRWContext::is_navigating() asks here. */
static std::atomic<bool> g_tnav_active = false;
extern "C" int blender_web_touch_nav_active()
{
  return g_tnav_active.load(std::memory_order_relaxed);
}
/* The fingers are up. */
extern "C" EMSCRIPTEN_KEEPALIVE void blender_web_touch_nav_end()
{
  std::lock_guard<std::mutex> lock(g_tnav_mutex);
  g_tnav_end = true;
}

/* `shift`: the 3D View maps plain trackpad pan to orbit, Shift + pan to move (stock keymap). */
extern "C" EMSCRIPTEN_KEEPALIVE void blender_web_touch_nav(
    float x, float y, float pan_dx, float pan_dy, float magnify, int shift)
{
  std::lock_guard<std::mutex> lock(g_tnav_mutex);
  g_tnav_shift = shift != 0;
  g_tnav_x = x;
  g_tnav_y = y;
  g_tnav_dx += pan_dx;
  g_tnav_dy += pan_dy;
  g_tnav_mag += magnify;
  g_tnav_dirty = true;
}

/* Apple Pencil / stylus data. DOM MouseEvents carry no pressure, so the page (demo/src/touch.js penXY) packs the
 * sample of the PointerEvent into the otherwise unused screenX/screenY of the synthetic event it is made from:
 * screenX = -1000000 - pressure * 4095, screenY = (256 + tilt_x * 255) + (256 + tilt_y * 255) * 512. In the event
 * itself (not in shared memory), because many events are read in one frame. */
static GHOST_TabletData web_tablet_data(const EmscriptenMouseEvent *e)
{
  const int pressure = -1000000 - int(e->screenX);
  if (pressure < 0 || pressure > 4095) {
    return GHOST_TABLET_DATA_NONE;
  }
  const int tilt = int(e->screenY);
  GHOST_TabletData td;
  td.Active = GHOST_kTabletModeStylus;
  td.Pressure = pressure / 4095.0f;
  td.Xtilt = ((tilt & 511) - 256) / 255.0f;
  td.Ytilt = ((tilt >> 9) - 256) / 255.0f;
  return td;
}

/* Continuous grab (drag a value / G R S past the canvas edge): the browser cannot warp the cursor,
 * so while Blender asks for a Wrap/Hide grab we hold a Pointer Lock and integrate `movementX/Y`
 * into an unbounded cursor position (what the X11 backend reports: wrapped position + accum).
 * If the lock is refused (iPad, no user gesture) nothing changes: absolute coordinates as before. */
static bool g_web_pointer_locked = false;

static bool web_pointerlock_cb(int /*type*/, const EmscriptenPointerlockChangeEvent *e, void * /*user*/)
{
  g_web_pointer_locked = e->isActive;
  return false;
}

void ghost_web_set_pointer_lock(bool lock)
{
  if (lock) {
    emscripten_request_pointerlock(WEB_CANVAS, false);
  }
  else {
    emscripten_exit_pointerlock();
  }
}

static bool web_mouse_cb(int type, const EmscriptenMouseEvent *e, void *user)
{
  return static_cast<GHOST_SystemWeb *>(user)->handleMouse(type, e);
}
static bool web_wheel_cb(int /*type*/, const EmscriptenWheelEvent *e, void *user)
{
  return static_cast<GHOST_SystemWeb *>(user)->handleWheel(e);
}
static bool web_key_cb(int type, const EmscriptenKeyboardEvent *e, void *user)
{
  return static_cast<GHOST_SystemWeb *>(user)->handleKey(type, e);
}
static bool web_resize_cb(int /*type*/, const EmscriptenUiEvent * /*e*/, void *user)
{
  return static_cast<GHOST_SystemWeb *>(user)->handleResize();
}

/* --- Key mapping ------------------------------------------------------------ */

static GHOST_TKey web_key_from_code(const char *code)
{
  /* `code` is the PHYSICAL key (KeyboardEvent.code). */
  if (strncmp(code, "Key", 3) == 0 && code[3] >= 'A' && code[3] <= 'Z' && code[4] == '\0') {
    return GHOST_TKey(int(GHOST_kKeyA) + (code[3] - 'A'));
  }
  if (strncmp(code, "Digit", 5) == 0 && code[5] >= '0' && code[5] <= '9' && code[6] == '\0') {
    return GHOST_TKey(int(GHOST_kKey0) + (code[5] - '0'));
  }
  if (strncmp(code, "Numpad", 6) == 0 && code[6] >= '0' && code[6] <= '9' && code[7] == '\0') {
    return GHOST_TKey(int(GHOST_kKeyNumpad0) + (code[6] - '0'));
  }
  if (code[0] == 'F' && code[1] >= '1' && code[1] <= '9') {
    int num = atoi(code + 1);
    if (num >= 1 && num <= 24) {
      return GHOST_TKey(int(GHOST_kKeyF1) + num - 1);
    }
  }
  struct {
    const char *code;
    GHOST_TKey key;
  } table[] = {
      {"Space", GHOST_kKeySpace},
      {"Enter", GHOST_kKeyEnter},
      {"NumpadEnter", GHOST_kKeyNumpadEnter},
      {"Escape", GHOST_kKeyEsc},
      {"Tab", GHOST_kKeyTab},
      {"Backspace", GHOST_kKeyBackSpace},
      {"Delete", GHOST_kKeyDelete},
      {"Insert", GHOST_kKeyInsert},
      {"Home", GHOST_kKeyHome},
      {"End", GHOST_kKeyEnd},
      {"PageUp", GHOST_kKeyUpPage},
      {"PageDown", GHOST_kKeyDownPage},
      {"ArrowLeft", GHOST_kKeyLeftArrow},
      {"ArrowRight", GHOST_kKeyRightArrow},
      {"ArrowUp", GHOST_kKeyUpArrow},
      {"ArrowDown", GHOST_kKeyDownArrow},
      {"ShiftLeft", GHOST_kKeyLeftShift},
      {"ShiftRight", GHOST_kKeyRightShift},
      {"ControlLeft", GHOST_kKeyLeftControl},
      {"ControlRight", GHOST_kKeyRightControl},
      {"AltLeft", GHOST_kKeyLeftAlt},
      {"AltRight", GHOST_kKeyRightAlt},
      {"MetaLeft", GHOST_kKeyLeftOS},
      {"MetaRight", GHOST_kKeyRightOS},
      {"Minus", GHOST_kKeyMinus},
      {"Equal", GHOST_kKeyEqual},
      {"BracketLeft", GHOST_kKeyLeftBracket},
      {"BracketRight", GHOST_kKeyRightBracket},
      {"Backslash", GHOST_kKeyBackslash},
      {"Semicolon", GHOST_kKeySemicolon},
      {"Quote", GHOST_kKeyQuote},
      {"Backquote", GHOST_kKeyAccentGrave},
      {"Comma", GHOST_kKeyComma},
      {"Period", GHOST_kKeyPeriod},
      {"Slash", GHOST_kKeySlash},
      {"CapsLock", GHOST_kKeyCapsLock},
      {"NumpadAdd", GHOST_kKeyNumpadPlus},
      {"NumpadSubtract", GHOST_kKeyNumpadMinus},
      {"NumpadMultiply", GHOST_kKeyNumpadAsterisk},
      {"NumpadDivide", GHOST_kKeyNumpadSlash},
      {"NumpadDecimal", GHOST_kKeyNumpadPeriod},
  };
  for (const auto &entry : table) {
    if (strcmp(code, entry.code) == 0) {
      return entry.key;
    }
  }
  return GHOST_kKeyUnknown;
}

/* --- System ------------------------------------------------------------------ */

/* Backing-store scale (page `?dpr=1.5|2`, default 1): window size, mouse coordinates and the native
 * pixel size are in device pixels = CSS px * dpr, so the UI keeps its size but renders sharper. */
static double web_dpr()
{
  static double v = 0.0;
  if (v == 0.0) {
    v = MAIN_THREAD_EM_ASM_DOUBLE({ return window.__DPR__ || 1; });
    if (!(v >= 1.0 && v <= 3.0)) {
      v = 1.0;
    }
  }
  return v;
}

GHOST_SystemWeb::GHOST_SystemWeb() : GHOST_System() {}

GHOST_TSuccess GHOST_SystemWeb::init()
{
  GHOST_TSuccess success = GHOST_System::init();
  if (!success) {
    return GHOST_kFailure;
  }

  /* Canvas size: authoritative from the page (set once by the harness). */
  double w = 0, h = 0;
  if (emscripten_get_element_css_size(WEB_CANVAS, &w, &h) == EMSCRIPTEN_RESULT_SUCCESS && w > 0) {
    canvas_w_ = uint32_t(w * web_dpr() + 0.5);
    canvas_h_ = uint32_t(h * web_dpr() + 0.5);
  }

  /* Input callbacks, delivered on this (the Blender main) thread whenever it
   * yields to its event loop. */
  emscripten_set_mousedown_callback(WEB_CANVAS, this, false, web_mouse_cb);
  emscripten_set_mouseup_callback(WEB_CANVAS, this, false, web_mouse_cb);
  emscripten_set_mousemove_callback(WEB_CANVAS, this, false, web_mouse_cb);
  emscripten_set_pointerlockchange_callback(
      EMSCRIPTEN_EVENT_TARGET_DOCUMENT, this, false, web_pointerlock_cb);
  emscripten_set_wheel_callback(WEB_CANVAS, this, false, web_wheel_cb);
  emscripten_set_keydown_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, this, false, web_key_cb);
  emscripten_set_keyup_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, this, false, web_key_cb);
  emscripten_set_resize_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, this, false, web_resize_cb);
  return GHOST_kSuccess;
}

uint64_t GHOST_SystemWeb::getMilliSeconds() const
{
  return uint64_t(emscripten_get_now());
}

bool GHOST_SystemWeb::processEvents(bool /*waitForEvent*/)
{
  /* html5 callbacks have already pushed into the event queue (they run when the
   * main-loop iteration yields). Fire timers too. */
  bool has_event = false;
  if (timer_manager_) {
    has_event |= timer_manager_->fireTimers(getMilliSeconds());
  }
  has_event |= processTouchNav();
  has_event |= (event_manager_->getNumEvents() > 0);
  return has_event;
}

/* T8: drain blender_web_touch_nav() into trackpad events (CSS px -> device px, whole units, the
 * rest carried to the next frame). Pan first, then zoom, both at the gesture centroid. */
bool GHOST_SystemWeb::processTouchNav()
{
  static float rest_dx = 0.0f, rest_dy = 0.0f, rest_mag = 0.0f;
  static uint64_t last_t = 0;
  float x, y, dx, dy, mag;
  bool shift;
  {
    std::lock_guard<std::mutex> lock(g_tnav_mutex);
    if (!g_tnav_dirty) {
      /* Lifted, or the fingers rest: one more draw at full quality. */
      if (g_tnav_active && window_ && (g_tnav_end || getMilliSeconds() - last_t > 400)) {
        g_tnav_active = g_tnav_end = false;
        const float dpr = float(web_dpr());
        pushEvent(std::make_unique<GHOST_EventTrackpad>(getMilliSeconds(),
                                                        window_,
                                                        GHOST_kTrackpadEventMagnify,
                                                        int32_t(g_tnav_x * dpr),
                                                        int32_t(g_tnav_y * dpr),
                                                        0,
                                                        0,
                                                        false));
        return true;
      }
      g_tnav_end = false;
      return false;
    }
    g_tnav_active = true;
    x = g_tnav_x;
    y = g_tnav_y;
    dx = g_tnav_dx;
    dy = g_tnav_dy;
    mag = g_tnav_mag;
    shift = g_tnav_shift;
    g_tnav_dx = g_tnav_dy = g_tnav_mag = 0.0f;
    g_tnav_dirty = false;
  }
  if (window_ == nullptr) {
    return false;
  }
  const uint64_t t = getMilliSeconds();
  if (t - last_t > 250) {
    /* New gesture: drop the sub-unit rest of the previous one. */
    rest_dx = rest_dy = rest_mag = 0.0f;
  }
  last_t = t;
  const float dpr = float(web_dpr());
  const int32_t px = int32_t(x * dpr), py = int32_t(y * dpr);
  if (!g_web_pointer_locked) {
    cursor_x_ = px;
    cursor_y_ = py;
  }
  rest_dx += dx * dpr;
  rest_dy += dy * dpr;
  /* H88: 1/64 of the JS unit (event deltas are whole numbers; whole units = 0.8% zoom steps, a slow
   * pinch then changes the view only in every 5th frame). The zoom operators divide by 125 * 64. */
  rest_mag += mag * 64.0f;
  const int32_t idx = int32_t(rest_dx), idy = int32_t(rest_dy), imag = int32_t(rest_mag);
  rest_dx -= float(idx);
  rest_dy -= float(idy);
  rest_mag -= float(imag);
  bool pushed = false;
  if (idx != 0 || idy != 0) {
    /* A held Shift (key bar sticky Shift) stays held; otherwise press it just around the pan. */
    const bool tap_shift = shift && !modifiers_.get(GHOST_kModifierKeyLeftShift);
    if (tap_shift) {
      modifiers_.set(GHOST_kModifierKeyLeftShift, true);
      pushEvent(std::make_unique<GHOST_EventKey>(
          t, GHOST_kEventKeyDown, window_, GHOST_kKeyLeftShift, false));
    }
    /* Inverted = "natural": the content follows the fingers. */
    pushEvent(std::make_unique<GHOST_EventTrackpad>(
        t, window_, GHOST_kTrackpadEventScroll, px, py, idx, idy, true));
    if (tap_shift) {
      modifiers_.set(GHOST_kModifierKeyLeftShift, false);
      pushEvent(std::make_unique<GHOST_EventKey>(
          t, GHOST_kEventKeyUp, window_, GHOST_kKeyLeftShift, false));
    }
    pushed = true;
  }
  if (imag != 0) {
    pushEvent(std::make_unique<GHOST_EventTrackpad>(
        t, window_, GHOST_kTrackpadEventMagnify, px, py, imag, 0, false));
    pushed = true;
  }
  return pushed;
}

GHOST_IWindow *GHOST_SystemWeb::createWindow(const char *title,
                                             int32_t /*left*/,
                                             int32_t /*top*/,
                                             uint32_t /*width*/,
                                             uint32_t /*height*/,
                                             GHOST_TWindowState state,
                                             GHOST_GPUSettings gpu_settings,
                                             const bool /*exclusive*/,
                                             const bool /*is_dialog*/,
                                             const GHOST_IWindow * /*parent_window*/)
{
  if (window_ != nullptr) {
    /* Single-window platform: additional windows (preferences, etc.) are not
     * supported; return null so WM falls back to opening in the main window. */
    return nullptr;
  }
  const GHOST_ContextParams context_params = GHOST_CONTEXT_PARAMS_FROM_GPU_SETTINGS(gpu_settings);
  window_ = new GHOST_WindowWeb(title, canvas_w_, canvas_h_, state, context_params);
  window_->set_native_pixel_size(float(web_dpr()));
  /* Register with the window manager so validWindow() passes — otherwise every
   * GHOST event is dropped as "invalid window" in wm_window's event handler. */
  window_manager_->addWindow(window_);
  window_manager_->setActiveWindow(window_);
  pushEvent(std::unique_ptr<const GHOST_IEvent>(
      new GHOST_Event(getMilliSeconds(), GHOST_kEventWindowSize, window_)));
  return window_;
}

/* --- Event handlers ----------------------------------------------------------- */

bool GHOST_SystemWeb::handleMouse(int event_type, const EmscriptenMouseEvent *e)
{
  if (window_ == nullptr) {
    return false;
  }
  const uint64_t t = getMilliSeconds();
  if (g_web_pointer_locked && event_type == EMSCRIPTEN_EVENT_MOUSEMOVE) {
    cursor_x_ += int32_t(e->movementX * web_dpr());
    cursor_y_ += int32_t(e->movementY * web_dpr());
  }
  else if (!g_web_pointer_locked) {
    cursor_x_ = int32_t(e->targetX * web_dpr());
    cursor_y_ = int32_t(e->targetY * web_dpr());
  }

  if (event_type != EMSCRIPTEN_EVENT_MOUSEMOVE) {
    /* The modifiers belong to this click: a difference to the keys sent so far (Cmd + click, flags of synthetic touch
     * events, a key up lost with the focus) goes into the queue right before it. Blender must not ask for the live
     * state when it reads the click, the key may be up again by then (see wm_window.cc). */
    const struct {
      GHOST_TModifierKey mod;
      GHOST_TKey key;
      bool down;
    } states[] = {{GHOST_kModifierKeyLeftShift, GHOST_kKeyLeftShift, bool(e->shiftKey)},
                  {GHOST_kModifierKeyLeftControl, GHOST_kKeyLeftControl, e->ctrlKey || e->metaKey},
                  {GHOST_kModifierKeyLeftAlt, GHOST_kKeyLeftAlt, bool(e->altKey)}};
    for (const auto &state : states) {
      if (modifiers_.get(state.mod) != state.down) {
        modifiers_.set(state.mod, state.down);
        pushEvent(std::make_unique<GHOST_EventKey>(
            t, state.down ? GHOST_kEventKeyDown : GHOST_kEventKeyUp, window_, state.key, false));
      }
    }
  }

  switch (event_type) {
    case EMSCRIPTEN_EVENT_MOUSEMOVE:
      sent_x_ = cursor_x_;
      sent_y_ = cursor_y_;
      pushEvent(std::unique_ptr<const GHOST_IEvent>(new GHOST_EventCursor(
          t, GHOST_kEventCursorMove, window_, cursor_x_, cursor_y_, web_tablet_data(e))));
      return true;
    case EMSCRIPTEN_EVENT_MOUSEDOWN:
    case EMSCRIPTEN_EVENT_MOUSEUP: {
      GHOST_TButton button = (e->button == 0) ? GHOST_kButtonMaskLeft :
                             (e->button == 1) ? GHOST_kButtonMaskMiddle :
                                                GHOST_kButtonMaskRight;
      const bool down = (event_type == EMSCRIPTEN_EVENT_MOUSEDOWN);
      buttons_.set(button, down);
      if (cursor_x_ != sent_x_ || cursor_y_ != sent_y_) {
        /* A click without a move before it (trackpad tap after switching windows). */
        sent_x_ = cursor_x_;
        sent_y_ = cursor_y_;
        pushEvent(std::make_unique<GHOST_EventCursor>(
            t, GHOST_kEventCursorMove, window_, cursor_x_, cursor_y_, web_tablet_data(e)));
      }
      pushEvent(std::unique_ptr<const GHOST_IEvent>(new GHOST_EventButton(t,
                                      down ? GHOST_kEventButtonDown : GHOST_kEventButtonUp,
                                      window_,
                                      button,
                                      web_tablet_data(e))));
      return true;
    }
    default:
      return false;
  }
}

bool GHOST_SystemWeb::handleWheel(const EmscriptenWheelEvent *e)
{
  if (window_ == nullptr || e->deltaY == 0.0) {
    return false;
  }
  const int32_t value = (e->deltaY > 0) ? -1 : 1;
  pushEvent(std::unique_ptr<const GHOST_IEvent>(new GHOST_EventWheel(getMilliSeconds(), window_, GHOST_kEventWheelAxisVertical, value)));
  return true;
}

bool GHOST_SystemWeb::handleKey(int event_type, const EmscriptenKeyboardEvent *e)
{
  if (window_ == nullptr) {
    return false;
  }
  const GHOST_TKey key = web_key_from_code(e->code);
  const bool down = (event_type == EMSCRIPTEN_EVENT_KEYDOWN);

  /* Printable glyph: `key` holding exactly one UTF-8 sequence (ř, š, €, ...). Accepting the whole
   * sequence (not just ASCII) keeps non-ASCII text typed on the iPad from being dropped. */
  char utf8[6] = {0};
  if (down) {
    const uint8_t lead = uint8_t(e->key[0]);
    const size_t len = (lead == 0) ? 0 : (lead < 0x80) ? 1 : (lead >= 0xF0) ? 4 : (lead >= 0xE0) ? 3 : (lead >= 0xC0) ? 2 : 0;
    if (len != 0 && strlen(e->key) == len) {
      memcpy(utf8, e->key, len);
    }
  }
  /* First half of an accent (Czech ˇ + C): not the key's US meaning, the text comes from the page (kbd-input). */
  if (strcmp(e->key, "Dead") == 0) {
    return false;
  }
  /* A key with no known `code` (iOS soft keyboard, non-US layouts) is still text input: let it
   * through as EVT_UNKNOWNKEY carrying only the UTF-8. */
  if (key == GHOST_kKeyUnknown && utf8[0] == '\0') {
    return false;
  }

  switch (key) {
    case GHOST_kKeyLeftShift:
    case GHOST_kKeyRightShift:
      modifiers_.set(GHOST_kModifierKeyLeftShift, down);
      break;
    case GHOST_kKeyLeftControl:
    case GHOST_kKeyRightControl:
      modifiers_.set(GHOST_kModifierKeyLeftControl, down);
      break;
    case GHOST_kKeyLeftAlt:
    case GHOST_kKeyRightAlt:
      modifiers_.set(GHOST_kModifierKeyLeftAlt, down);
      break;
    default:
      break;
  }

  if (getenv("GHOST_LOG_KEYS")) {
    fprintf(stderr,
            "GHOST_KEY %s code='%s' key='%s' ghost=%d utf8='%s'\n",
            down ? "dn" : "up",
            e->code,
            e->key,
            int(key),
            utf8);
    fflush(stderr);
  }
  pushEvent(std::unique_ptr<const GHOST_IEvent>(new GHOST_EventKey(getMilliSeconds(),
                               down ? GHOST_kEventKeyDown : GHOST_kEventKeyUp,
                               window_,
                               key,
                               e->repeat,
                               utf8)));
  if (key == GHOST_kKeyUnknown) {
    /* No code means no matching key-up either: release it right away. */
    pushEvent(std::unique_ptr<const GHOST_IEvent>(new GHOST_EventKey(
        getMilliSeconds(), GHOST_kEventKeyUp, window_, key, false, "")));
  }
  /* Let the browser keep F5/F11/devtools shortcuts etc. only when unhandled. */
  return true;
}

bool GHOST_SystemWeb::handleResize()
{
  double w = 0, h = 0;
  if (emscripten_get_element_css_size(WEB_CANVAS, &w, &h) != EMSCRIPTEN_RESULT_SUCCESS || w <= 0) {
    return false;
  }
  canvas_w_ = uint32_t(w * web_dpr() + 0.5);
  canvas_h_ = uint32_t(h * web_dpr() + 0.5);
  if (window_) {
    window_->resize(canvas_w_, canvas_h_);
    pushEvent(std::unique_ptr<const GHOST_IEvent>(new GHOST_Event(getMilliSeconds(), GHOST_kEventWindowSize, window_)));
  }
  return true;
}
