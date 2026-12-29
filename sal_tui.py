"""
SAL 9000 terminal interface (Textual).

  SPACE  start listening; press again to send. While SAL is thinking or
         speaking, SPACE interrupts her and starts listening again.
  ESC    hush SAL immediately without listening
  C      clear the conversation and start fresh (or say "clear the chat")
  Q      quit

Run with the venv_rocm environment, in a roomy terminal window.
"""
import faulthandler
import math
import sys
import threading

from rich.text import Text
from textual.app import App, ComposeResult
from textual.widgets import Footer, RichLog, Static

from sal_core import SalEngine

# --- SAL's colors: the blue-cyan of her eye, with pink as the accent ---
BG = "#04070D"
PANEL = "#08111C"
CYAN = "#00E5FF"
CYAN_SOFT = "#00B8D4"
CYAN_MID = "#128CA3"
CYAN_DEEP = "#0A4A5A"
PINK = "#FF5FA8"
PINK_SOFT = "#FF8FC4"
PINK_DIM = "#9E3A6B"
TEXT = "#CDEFF7"


def render_eye(radius, ring, glow, iris, core, core_scale):
    """Draw a round camera eye out of block characters."""
    r = radius
    lines = []
    for y in range(-r - 1, r + 2):
        line = Text(justify="center")
        for x in range(-2 * (r + 1), 2 * (r + 1) + 1):
            d = math.hypot(x / 2, y)  # characters are about twice as tall as wide
            if r - 1.0 < d <= r:
                line.append("█", style=ring)
            elif r < d <= r + 0.9:
                line.append("░", style=glow)
            elif d <= r * core_scale:
                line.append("█", style=core)
            elif d <= r * 0.72:
                line.append("▓", style=iris)
            else:
                line.append(" ")
        lines.append(line)
    return Text("\n").join(lines)


def title_text():
    t = Text(justify="center")
    t.append("S A L", style=f"bold {CYAN}")
    t.append("   9 0 0 0", style=f"bold {PINK}")
    t.append("\nL O C A L   V O I C E   I N T E R F A C E", style=PINK_DIM)
    return t


class SalApp(App):
    CSS = f"""
    Screen {{ background: {BG}; color: {TEXT}; }}
    #title {{ width: 100%; height: 3; content-align: center middle; text-align: center; }}
    #eye {{ width: 100%; height: 17; content-align: center middle; text-align: center; }}
    #status {{ width: 100%; height: 1; text-align: center; }}
    #stats {{ width: 100%; height: 1; text-align: center; color: {CYAN_MID}; }}
    #convo {{ height: 1fr; margin: 1 4 0 4; border: round {CYAN_MID}; background: {PANEL}; padding: 0 1; }}
    Footer {{ background: {PANEL}; }}
    """

    BINDINGS = [
        ("space", "toggle_talk", "Talk / Send / Interrupt"),
        ("escape", "hush", "Hush"),
        ("c", "clear_chat", "Clear"),
        ("q", "quit", "Quit"),
    ]

    def __init__(self):
        super().__init__()
        self.engine = SalEngine(self._engine_callback)
        self.frame = 0
        self.smooth = 0.0
        self.load_note = "Starting..."
        self.stats = {}
        self.first_sal_line = True

    def compose(self) -> ComposeResult:
        yield Static(title_text(), id="title")
        yield Static("", id="eye")
        yield Static("", id="status")
        yield Static("", id="stats")
        yield RichLog(id="convo", wrap=True, markup=False, highlight=False)
        yield Footer()

    def on_mount(self):
        self.convo = self.query_one("#convo", RichLog)
        self.convo.can_focus = False  # keep Space for talking, not scrolling
        self.set_interval(0.1, self.tick)
        self.run_worker(self.engine.load, thread=True)

    # ---------- engine -> screen ----------
    def _engine_callback(self, kind, payload):
        if threading.current_thread() is threading.main_thread():
            self.on_engine_event(kind, payload)
        else:
            self.call_from_thread(self.on_engine_event, kind, payload)

    def on_engine_event(self, kind, payload):
        if kind == "status":
            self.load_note = payload
        elif kind == "heard":
            self.first_sal_line = True
            self.convo.write(Text.assemble(("You  › ", f"bold {PINK}"),
                                           (payload, TEXT)))
        elif kind == "sal":
            prefix = "SAL  › " if self.first_sal_line else "       "
            self.first_sal_line = False
            self.convo.write(Text.assemble((prefix, f"bold {CYAN}"),
                                           (payload, TEXT)))
        elif kind == "stat":
            name, seconds = payload
            self.stats[name] = seconds
        elif kind == "notice":
            self.convo.write(Text(f"  {payload}", style=CYAN_MID))
        elif kind == "error":
            self.convo.write(Text(f"  ! {payload}", style=f"bold {PINK}"))
        elif kind == "clear":
            self.convo.clear()
            self.first_sal_line = True
        elif kind == "ready":
            self.load_note = ""

    # ---------- keys ----------
    def action_toggle_talk(self):
        self.engine.toggle_talk()

    def action_clear_chat(self):
        self.engine.reset_conversation()

    def action_hush(self):
        self.engine.interrupt()

    def action_quit(self):
        self.engine.shutdown()
        self.exit()

    # ---------- animation ----------
    def tick(self):
        self.frame += 1
        state = self.engine.state
        pulse = 0.5 + 0.5 * math.sin(self.frame / 3)
        level = min(1.0, self.engine.level * 8)
        self.smooth = 0.6 * self.smooth + 0.4 * level

        if state == "loading":
            ring, glow, iris, core = CYAN_DEEP, "#0A2A33", CYAN_DEEP, CYAN_MID
            scale = 0.22 + 0.06 * pulse
        elif state == "idle":
            ring, glow, iris, core = CYAN_MID, "#0A3A47", "#0E6A80", CYAN_SOFT
            scale = 0.30 + 0.03 * pulse
        elif state == "listening":
            ring, glow, iris, core = CYAN, "#0E7A8F", CYAN_SOFT, "#E0FBFF"
            scale = 0.28 + 0.30 * self.smooth
        elif state == "thinking":
            alt = (self.frame // 4) % 2 == 0
            ring, glow, iris, core = (PINK if alt else CYAN), PINK_DIM, CYAN_MID, PINK
            scale = 0.30 + 0.15 * pulse
        else:  # speaking
            ring, glow, iris, core = CYAN, PINK_DIM, PINK_SOFT, PINK
            scale = 0.32 + 0.14 * pulse

        radius = 7 if self.size.height >= 38 else 4
        self.query_one("#eye", Static).styles.height = 2 * radius + 3
        self.query_one("#eye", Static).update(
            render_eye(radius, ring, glow, iris, core, scale))

        status = Text(justify="center")
        if state == "loading":
            status.append("◌ ", style=CYAN_MID)
            status.append(self.load_note or "Starting...", style=CYAN_MID)
        elif state == "idle":
            status.append("● ", style=CYAN)
            status.append("STANDBY", style=f"bold {CYAN}")
            status.append("  ·  press SPACE to speak", style=CYAN_MID)
        elif state == "listening":
            bars = "█" * int(self.smooth * 20)
            status.append("● ", style=PINK)
            status.append("LISTENING", style=f"bold {PINK}")
            status.append("  ·  press SPACE when finished  ", style=CYAN_MID)
            status.append(bars, style=CYAN)
        elif state == "thinking":
            dots = "." * (1 + (self.frame // 3) % 3)
            status.append("● ", style=PINK)
            status.append("THINKING" + dots, style=f"bold {PINK}")
        else:
            status.append("● ", style=PINK)
            status.append("SPEAKING", style=f"bold {PINK}")
            status.append("  ·  SPACE interrupts  ·  ESC hushes", style=CYAN_MID)
        self.query_one("#status", Static).update(status)

        if self.stats:
            self.query_one("#stats", Static).update(
                "  ·  ".join(f"{k} {v:.1f}s" for k, v in self.stats.items()))


if __name__ == "__main__":
    # If the program dies inside the GPU or driver, Python cannot print an
    # error on screen. This writes the details to a file instead.
    crash_log = open("sal_crash.log", "w")
    faulthandler.enable(file=crash_log)
    try:
        SalApp().run()
    finally:
        # Always switch off mouse tracking so the terminal stays usable
        sys.stdout.write("\x1b[?1000l\x1b[?1002l\x1b[?1003l"
                         "\x1b[?1006l\x1b[?1015l\x1b[?25h")
        sys.stdout.flush()
