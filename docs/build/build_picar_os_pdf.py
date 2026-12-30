"""Generate docs/PiCar_OS_Documentation.pdf.

Run:  python3 docs/build/build_picar_os_pdf.py

Version, line counts and test counts are read from the code at build time so the
PDF cannot drift from the repository. Prose mirrors README.md - edit both together.
"""
import os
import re
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak, CondPageBreak
)
from reportlab.lib.enums import TA_CENTER

ROOT = Path(__file__).resolve().parents[2]
OUT = str(ROOT / "docs" / "PiCar_OS_Documentation.pdf")

# ── Fonts (DejaVu covers → ≤ ≥ ± and box drawing; Helvetica does not) ──
# apt package fonts-dejavu, or point DEJAVU_DIR at a folder with the five .ttf files
_FD = os.environ.get("DEJAVU_DIR", "/usr/share/fonts/truetype/dejavu").rstrip("/") + "/"
for _name, _file in [("DejaVuSans", "DejaVuSans.ttf"), ("DejaVuSans-Bold", "DejaVuSans-Bold.ttf"),
                     ("DejaVuSans-Oblique", "DejaVuSans-Oblique.ttf"),
                     ("DejaVuSans-BoldOblique", "DejaVuSans-BoldOblique.ttf"),
                     ("DejaVuSansMono", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(_name, _FD + _file))
addMapping("DejaVuSans", 0, 0, "DejaVuSans")
addMapping("DejaVuSans", 1, 0, "DejaVuSans-Bold")
addMapping("DejaVuSans", 0, 1, "DejaVuSans-Oblique")
addMapping("DejaVuSans", 1, 1, "DejaVuSans-BoldOblique")
addMapping("DejaVuSans-Bold", 1, 0, "DejaVuSans-Bold")

# ── Facts read from the repository ──────────────────────────────────
def _lines(p: Path) -> int:
    return len(p.read_text(encoding="utf-8").splitlines())

VERSION = re.search(r'__version__\s*=\s*"([^"]+)"',
                    (ROOT / "picar_os" / "__init__.py").read_text()).group(1)
PY_FILES = sorted((ROOT / "picar_os").glob("*.py"))
RG_FILES = sorted((ROOT / "picar_os" / "routeguard").glob("*.py"))
WEB_FILES = [ROOT / "web" / n for n in ("app.js", "style.css", "index.html", "scene.js")]
PY_LINES = sum(_lines(p) for p in PY_FILES + RG_FILES)
ALL_LINES = PY_LINES + sum(_lines(p) for p in WEB_FILES)
# test functions, in classes and at module level (pytest reports more: parametrised tests run several times)
TESTS = {p.name: len(re.findall(r"^\s*def test_", p.read_text(encoding="utf-8"), re.M))
         for p in sorted((ROOT / "tests").glob("test_*.py"))}
N_TESTS = sum(TESTS.values())
LN = {p.name: _lines(p) for p in PY_FILES + WEB_FILES}
RG_LINES = sum(_lines(p) for p in RG_FILES)
DATE = "December 2026"

# ── Colour palette ─────────────────────────────────────────────────
NAVY    = colors.HexColor("#0d1f3c")
BLUE    = colors.HexColor("#1762d8")
LTBLUE  = colors.HexColor("#dce9fb")
GREY    = colors.HexColor("#546080")
LTGREY  = colors.HexColor("#f2f5fb")
MIDGREY = colors.HexColor("#cdd4e6")
WHITE   = colors.white
BLACK   = colors.HexColor("#17202e")
GREEN   = colors.HexColor("#1a7a35")
LTGREEN = colors.HexColor("#d4f0de")
ORANGE  = colors.HexColor("#b06c10")
LTORANGE= colors.HexColor("#fef3e2")
CODEBG  = colors.HexColor("#ebeff8")

# ── Styles ──────────────────────────────────────────────────────────
base = getSampleStyleSheet()
W = A4[0] - 4*cm   # usable text width

def style(name, **kw):
    defaults = dict(fontName="DejaVuSans", fontSize=10, leading=15, textColor=BLACK)
    defaults.update(kw)
    s = ParagraphStyle(name, **defaults)
    return s

S = {
    "title":    style("title",    fontName="DejaVuSans-Bold", fontSize=28,
                      leading=34, textColor=NAVY, spaceAfter=6),
    "subtitle": style("subtitle", fontName="DejaVuSans", fontSize=14,
                      leading=20, textColor=GREY, spaceAfter=4),
    "version":  style("version",  fontName="DejaVuSans", fontSize=10,
                      textColor=GREY, spaceAfter=20),
    "h1":       style("h1",       fontName="DejaVuSans-Bold", fontSize=18,
                      leading=24, textColor=NAVY, spaceBefore=18, spaceAfter=6),
    "h2":       style("h2",       fontName="DejaVuSans-Bold", fontSize=13,
                      leading=18, textColor=NAVY, spaceBefore=14, spaceAfter=4),
    "h3":       style("h3",       fontName="DejaVuSans-Bold", fontSize=10.5,
                      leading=15, textColor=BLACK, spaceBefore=10, spaceAfter=3),
    "body":     style("body",     fontSize=9.5, leading=14, spaceAfter=6),
    "bodyg":    style("bodyg",    fontSize=9.5, leading=14, textColor=GREY, spaceAfter=6),
    "bullet":   style("bullet",   fontSize=9.5, leading=13, leftIndent=14,
                      bulletIndent=4, spaceAfter=3),
    "code":     style("code",     fontName="DejaVuSansMono", fontSize=8.5,
                      leading=12, backColor=CODEBG, leftIndent=8, rightIndent=8,
                      spaceBefore=4, spaceAfter=4),
    "note":     style("note",     fontSize=9, leading=13, textColor=GREY,
                      leftIndent=10, borderPadding=(6,8,6,8),
                      borderWidth=0, spaceAfter=6),
    "toc_h1":   style("toc_h1",   fontName="DejaVuSans-Bold", fontSize=10,
                      leading=14, textColor=NAVY, leftIndent=0),
    "toc_h2":   style("toc_h2",   fontSize=9.5, leading=13,
                      textColor=GREY, leftIndent=14),
}

# ── Helpers ─────────────────────────────────────────────────────────
def HR():
    return HRFlowable(width="100%", thickness=0.5, color=MIDGREY,
                      spaceAfter=10, spaceBefore=4)

def P(text, s="body"):
    return Paragraph(text, S[s])

def B(text):
    return Paragraph(f"• {text}", S["bullet"])

def Code(text):
    # escape first, then add markup - the old order escaped our own <br/> tags
    esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(esc.replace(" ", "&nbsp;").replace("\n", "<br/>"), S["code"])

def note(text, color=LTBLUE, border=BLUE):
    tbl = Table([[Paragraph(text, S["note"])]], colWidths=[W])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), color),
        ("LEFTPADDING",  (0,0), (-1,-1), 10),
        ("RIGHTPADDING", (0,0), (-1,-1), 10),
        ("TOPPADDING",   (0,0), (-1,-1), 7),
        ("BOTTOMPADDING",(0,0), (-1,-1), 7),
        ("LINEAFTER",    (0,0), (0,-1), 3, border),
        ("ROUNDEDCORNERS", [4]),
    ]))
    return tbl

def header_rule(title, tag=""):
    tag_str = (f'<font color="#{BLUE.hexval()[2:]}" size="8"><b>{tag}</b></font>  '
               if tag else "")
    # CondPageBreak keeps a heading from being stranded at the bottom of a page
    return [CondPageBreak(5*cm), Spacer(1, 4), HR(), P(tag_str + title, "h1")]

def section_title(title):
    return [CondPageBreak(3.5*cm), P(title, "h2")]

def mk_table(headers, rows, col_widths=None, stripe=True):
    hdr = [Paragraph(f"<b>{h}</b>", ParagraphStyle(
               "th", fontName="DejaVuSans-Bold", fontSize=8.5,
               textColor=GREY, leading=12)) for h in headers]
    data = [hdr]
    for row in rows:
        data.append([Paragraph(str(c), ParagraphStyle(
                        "td", fontName="DejaVuSans", fontSize=8.5,
                        leading=12, textColor=BLACK)) for c in row])
    if col_widths is None:
        col_widths = [W / len(headers)] * len(headers)
    t = Table(data, colWidths=col_widths, repeatRows=1)
    style_cmds = [
        ("BACKGROUND",    (0,0), (-1,0), LTGREY),
        ("TEXTCOLOR",     (0,0), (-1,0), GREY),
        ("FONTNAME",      (0,0), (-1,0), "DejaVuSans-Bold"),
        ("FONTSIZE",      (0,0), (-1,0), 8),
        ("TOPPADDING",    (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ("LEFTPADDING",   (0,0), (-1,-1), 7),
        ("RIGHTPADDING",  (0,0), (-1,-1), 7),
        ("GRID",          (0,0), (-1,-1), 0.4, MIDGREY),
        ("VALIGN",        (0,0), (-1,-1), "TOP"),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [WHITE, LTGREY] if stripe else [WHITE]),
    ]
    t.setStyle(TableStyle(style_cmds))
    return t


# ── Build story ─────────────────────────────────────────────────────
story = []

# ─── Cover page ────
story += [
    Spacer(1, 2.5*cm),
    P("PiCar OS", "title"),
    P("Autonomous-driving stack, AI agent and phone app", "subtitle"),
    P("for the SunFounder PiCar-X v2.0 on Raspberry Pi 5", "subtitle"),
    Spacer(1, 0.4*cm),
    P(f"Version {VERSION}  ·  {DATE}", "version"),
    HR(),
    Spacer(1, 0.3*cm),
    P("PiCar OS is a complete operating layer for the PiCar-X that lets you talk to "
      "the car, see what it perceives, give it a GPS destination, and watch it explain "
      "its decisions. It runs a Claude (or Azure OpenAI) AI agent as the deliberative "
      "brain, with deterministic safety layers that cannot be overridden by any agent.",
      "body"),
    P("Related documents: <b>docs/RESEARCH.md</b> (design rationale and literature) and "
      "<b>docs/RouteGuard_Complete_Project_Proposal.pdf</b> (the ASE-M-2 course project that "
      "builds on this stack with its own IMX500 detector).", "bodyg"),
    Spacer(1, 0.6*cm),
]

# Stats grid
stats_data = [
    [Paragraph(f"<b>{ALL_LINES:,}</b><br/><font size='8' color='#808080'>lines of code</font>", ParagraphStyle("sv", fontName="DejaVuSans-Bold", fontSize=15, leading=19, alignment=TA_CENTER)),
     Paragraph(f"<b>{PY_LINES:,}</b><br/><font size='8' color='#808080'>Python lines</font>", ParagraphStyle("sv", fontName="DejaVuSans-Bold", fontSize=15, leading=19, alignment=TA_CENTER)),
     Paragraph("<b>8</b><br/><font size='8' color='#808080'>specialist agents</font>", ParagraphStyle("sv", fontName="DejaVuSans-Bold", fontSize=15, leading=19, alignment=TA_CENTER)),
     Paragraph("<b>5</b><br/><font size='8' color='#808080'>autopilot modes</font>", ParagraphStyle("sv", fontName="DejaVuSans-Bold", fontSize=15, leading=19, alignment=TA_CENTER)),
     Paragraph(f"<b>{N_TESTS}</b><br/><font size='8' color='#808080'>unit tests</font>", ParagraphStyle("sv", fontName="DejaVuSans-Bold", fontSize=15, leading=19, alignment=TA_CENTER)),
     Paragraph("<b>20 Hz</b><br/><font size='8' color='#808080'>control loop</font>", ParagraphStyle("sv", fontName="DejaVuSans-Bold", fontSize=15, leading=19, alignment=TA_CENTER))],
]
stat_tbl = Table(stats_data, colWidths=[W/6]*6)
stat_tbl.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,-1), LTBLUE),
    ("BOX",        (0,0), (-1,-1), 0.5, MIDGREY),
    ("INNERGRID",  (0,0), (-1,-1), 0.5, MIDGREY),
    ("TOPPADDING",    (0,0), (-1,-1), 10),
    ("BOTTOMPADDING", (0,0), (-1,-1), 10),
    ("ALIGN",      (0,0), (-1,-1), "CENTER"),
    ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
]))
story += [stat_tbl, Spacer(1, 0.6*cm)]

story.append(PageBreak())

# ─── 1. Architecture ───
story += header_rule("Architecture", "OVERVIEW")
story += [
    P("PiCar OS is structured as three layers: a phone web app, an AI agent layer "
      "on the Pi, and a reactive safety/hardware layer. The AI agent is the "
      "deliberative layer — it reasons, talks, and issues tool calls. All motion "
      "commands, regardless of source, pass through the same 20 Hz safety stack.",
      "body"),
    Spacer(1, 0.2*cm),
]
arch_text = (
    "phone (browser / home-screen PWA)\n"
    "  Drive · Autopilot · AI chat & voice · Map (GPS) · Garage\n"
    "          ↕  MJPEG + JSON  (HTTP :8080 / HTTPS :8443)  ↕\n"
    "──────────────────────────────────────────────────────────────\n"
    "AI agent (Claude / Azure OpenAI / offline)\n"
    "  tools: look · drive(≤5 s) · set_autopilot · navigate_to · say …\n"
    "Behaviours — Manual · Explore · Line · Lane · Follow · Navigate · VLA · RouteGuard\n"
    "Safety (brain.py, 20 Hz):\n"
    "  traffic rules → collision → edge → E-STOP · watchdogs · sensor health\n"
    "Perception — SSD-MobileNet (IMX500) · lane · face/colour · thermal governor\n"
    "Sensors — front + rear camera · ultrasonic · grayscale · battery · GPS\n"
    "Voice — push-to-talk (Vosk, offline) · Piper TTS · espeak fallback\n"
    "──────────────────────────────────────────────────────────────"
)
story.append(Code(arch_text))

# ─── 2. Quick Start ───
story += header_rule("Quick Start", "SETUP")
story += section_title("Running the car")
story.append(Code("./run.sh                 # real car\n"
                  "./run.sh --simulate      # simulated sensors and GPS — no hardware needed\n"
                  "./run.sh --simulate --port 8090   # UI development on alternate port"))
story += [
    P("On your phone (same Wi-Fi as the Pi), open:", "body"),
]
story.append(mk_table(
    ["Address", "Use it for"],
    [["http://&lt;pi-ip&gt;:8080", "Everything except items below"],
     ["https://&lt;pi-ip&gt;:8443", "Voice on the phone, phone GPS and compass. Accept the self-signed certificate warning once."]],
    [5*cm, W-5*cm]
))
story += [
    Spacer(1, 0.2*cm),
    note("Use <b>Add to Home Screen</b> to install as a full-screen app. "
         "At startup the Pi logs both addresses."),
    Spacer(1, 0.1*cm),
]
story += section_title("Boot service")
story.append(Code("./install_service.sh                 # install systemd unit\n"
                  "journalctl -u picar-os -f            # follow logs\n"
                  "sudo systemctl stop picar-os         # stop before SunFounder examples"))
story.append(note("<b>Note:</b> Only one program can use the camera and motors at a time. "
                  "Stop picar-os before running SunFounder's own examples.", LTORANGE, ORANGE))
story += section_title("Optional PIN")
story.append(Code("PICAR_OS_PIN=<pin> ./run.sh            # 6 or more digits"))
story.append(P("Without a PIN anyone on your Wi-Fi can drive the car. With one, every control action needs it, except "
               "turning the E-stop on. 5 different wrong PINs from one address lock it out for 60 s. The app only "
               "answers requests addressed to an IP address or a local host name; allow others with "
               "PICAR_OS_ALLOWED_HOSTS (see README.md).", "bodyg"))

# ─── 3. AI Agent ───
story += header_rule("AI Agent", "INTELLIGENCE")
story.append(P(
    "PiCar talks in the first person, sees through its camera, and acts through tools. "
    "Every motion it requests passes through the same safety layers as a human driver's input.",
    "body"))
story += section_title("With an Anthropic API key")
story.append(P("PiCar runs on Claude (<b>claude-opus-5-5</b>). Add the key in <b>AI → key icon</b>; "
               "stored only on the Pi in <font face='DejaVuSansMono' size='9'>data/secrets.json</font> "
               "(mode 600) or via ANTHROPIC_API_KEY.", "body"))
for b in [
    "Thinking effort defaults to <b>low</b> for quick spoken replies — adjustable in AI sheet or Garage › Settings.",
    "Server-side refusal fallback (<font face='DejaVuSansMono' size='9'>fallbacks: \"default\"</font>) is enabled.",
    "It can see (look sends a camera frame), drive in short steps, run autopilot modes, navigate to saved places, take photos, and remember things across sessions.",
]:
    story.append(B(b))
story += section_title("Without a key — offline command parser")
story.append(P("Still understands:", "bodyg"))
story.append(Code("explore · follow me · follow the red ball · follow the line\n"
                  "go forward 2 seconds · turn left · back up · look left\n"
                  "what do you see · where am I · save this spot as home · go home\n"
                  "take a photo · battery · faster/slower · stop"))
story += section_title("Ways to talk to it")
story.append(mk_table(
    ["Where", "How"],
    [["Near the car", "Turn on voice input and output (Garage › Settings), press Talk and say \"explore the room\". Recognition runs offline on the USB microphone, muted while the car speaks. Voice is off by default; always-on \"hey car\" listening is a separate opt-in."],
     ["Phone", "Tap the mic in the AI tab or Ask PiCar on the Drive tab (HTTPS address required)."],
     ["Typing", "Type in the AI tab, or tap a quick-prompt chip."]],
    [3*cm, W-3*cm]
))

# ─── 4. Agent Team ───
story += section_title("Agent team")
story.append(mk_table(
    ["Agent", "Job", "Runs on"],
    [
        ["Driver", "Talks with you, plans and delegates", "Azure OpenAI gpt-6.1-terra (picar-vla), or Claude, or offline"],
        ["Perception", "Objects, people, signs, lanes, scene descriptions, OCR", "SSD-MobileNet on the IMX500 (Pi CPU fallback) + Azure Vision"],
        ["Navigator", "GPS, saved places, place search, walking routes, missions", "Phone/USB GPS + Azure Maps"],
        ["Voice", "Push-to-talk (optional \"hey car\" wake word), speech recognition, speaking", "Vosk (offline) + Azure Speech, Piper fallback"],
        ["Safety", "Collision, edge, traffic and E-stop layers", "Deterministic code at 20 Hz — no agent can override"],
        ["Energy", "Battery level, charging, protection", "Battery monitor on Pi"],
        ["Scout", "Explores autonomously, photographs new things, reports back", "Explore autopilot + Azure Vision (or on-car detector)"],
        ["Pilot (VLA)", "Drives to goals it can see (\"drive to the door\")", "Azure OpenAI or Claude as the action model, safety layers on top"],
    ],
    [2.4*cm, 5.8*cm, W-8.2*cm]
))

# ─── 5. Azure ───
story += header_rule("Azure Integration", "CLOUD")
story.append(P("Works with an Azure for Students subscription. The Driver agent runs on "
               "Azure OpenAI gpt-6.1-terra. Azure's AI services provide speech, vision and maps.", "body"))
story += section_title("Services")
story.append(mk_table(
    ["Service", "What PiCar uses it for", "Fallback"],
    [
        ["Azure AI Speech",
         "Natural neural voice (en-US-GuyNeural, en-IN-PrabhatNeural). After you press Talk (or say the optional wake word), Azure transcribes the command, which is far more accurate.",
         "Piper / espeak voice, Vosk recognition"],
        ["Azure AI Vision (Image Analysis 4.0)",
         "Scene captions, details, objects, reading signs (OCR) for 'what do you see', 'read the sign' and Scout.",
         "On-car SSD-MobileNet object list"],
        ["Azure Maps",
         "Search places near the car, walking routes along real paths (travelMode: walking), thinned into ~8 m waypoints.",
         "Saved places and straight-line waypoints"],
        ["Azure OpenAI",
         "Driver agent brain — same tools and safety layers as Claude driver (azure_brain.py), v1 Chat Completions with function calling and camera images.",
         "Claude (Anthropic key) or offline parser"],
    ],
    [3.6*cm, 6.4*cm, W-10*cm]
))
story += section_title("Provisioned resources (2026-12-03)")
story.append(mk_table(
    ["Resource", "Name", "Region / SKU"],
    [
        ["Resource group", "rg-picar-os", "France Central"],
        ["Azure AI services (Speech, Vision, OpenAI)", "picar-os-ai-042c", "France Central, S0"],
        ["Model deployment (Driver, VLA pilot, RouteGuard mode B)", "picar-vla = gpt-6.1-terra", "100 K tokens/min, the only deployment"],
        ["Azure Maps", "picar-os-maps-042c", "Global, Gen2; place search not yet re-tested on it"],
    ],
    [4.8*cm, 5.4*cm, W-10.2*cm]
))
story.append(Spacer(1, 0.2*cm))
story.append(note("Keys are stored only on the Pi (<font face='DejaVuSansMono' size='9'>data/secrets.json</font>, mode 600). "
                  "The API never returns them to the phone. Environment variables AZURE_AI_KEY, "
                  "AZURE_VISION_KEY and AZURE_MAPS_KEY also work."))
story.append(note("<b>Deprecation:</b> Azure AI Vision Image Analysis 4.0 retires 25 Sep 2028. "
                  "PiCar falls back to the on-car detector. "
                  "To delete all Azure resources: <font face='DejaVuSansMono' size='9'>az group delete -n rg-picar-os</font>",
                  LTORANGE, ORANGE))
story.append(P("Choose the brain in <b>Garage › Cloud › AI brain</b>: "
               "Auto, Azure, Claude or Offline.", "body"))

# ─── 6. Autopilot modes ───
story += header_rule("Autopilot Modes", "AUTONOMOUS DRIVING")
story.append(mk_table(
    ["Mode", "Behaviour"],
    [
        ["Explore", "Roams. Turns away below the avoid distance; backs up and turns inside the stopping distance."],
        ["Line Follow", "Follows dark tape with the 3 floor grayscale sensors. Calibrate them first in Garage › Calibrate."],
        ["Lane Keep", "Follows a dark lane line with the camera (tilted down), using a PID controller on offset and angle."],
        ["Follow Face / Colour", "Tracks the target with pan and tilt, steers toward it and maintains the set follow distance."],
        ["Navigate", "Drives through GPS waypoints, with obstacle avoidance taking over when something is in the way."],
        ["VLA pilot", "Drives to a goal given in plain words, using a hosted vision-language model (about 1 step per second). No fresh plan means stop. Demo-grade."],
        ["RouteGuard mission", "Courier run from Station A to Station B for the course project. See docs/ROUTEGUARD.md."],
    ],
    [4*cm, W-4*cm]
))
story.append(note("<b>Traffic rules</b> (autopilot only): stops for 2.5 s at a stop sign then proceeds; "
                  "yields to a person standing ahead. Uses COCO model — treat as a demo, not a certified system."))

# ─── 7. Safety layers ───
story += header_rule("Safety Layers", "SAFETY")
story.append(P("Applied in order on every 20 Hz tick, for every mode including the AI. "
               "Of layers 1–4, the later one wins. Layers 5 and 6 run alongside them.", "bodyg"))
story.append(mk_table(
    ["Layer", "Name", "Description"],
    [
        ["1", "Traffic rules", "Stop signs and pedestrian detection. Active in autopilot modes only."],
        ["2", "Collision guard", "Forward motion blocked inside danger + 0.3×speed cm (RSS-inspired). Brakes when time-to-collision < 0.7 s."],
        ["3", "Edge guard", "If grayscale sensors see 'air', car backs off. Take Air sample in Calibrate tab first."],
        ["4", "Emergency stop", "Red button in UI, or Space on keyboard. Also cancels the AI agent. Overrides everything."],
        ["5", "Watchdogs", "Manual driving stops if no joystick update for 0.6 s. AI moves limited to 5 s each."],
        ["6", "Sensor health", "No ultrasonic reading: only Manual may move forward, capped at 30%. Object detector silent (traffic rules on) or front camera frozen for 2 s: autopilot capped at 20% with a warning."],
    ],
    [1.6*cm, 3.5*cm, W-5.1*cm]
))
story.append(P("Each intervention is shown on screen with a reason, logged under "
               "Autopilot › Decisions, optionally spoken, and reported back to the AI agent.", "bodyg"))
story.append(note("<b>Motor fail-safe:</b> the Robot HAT keeps the motors at their last speed if software stops, so the "
                  "motor controller is reset when the control loop freezes (1.5 s while moving, 8 s at any time), when "
                  "PiCar OS exits for any reason, and when the Pi boots. A systemd watchdog covers a frozen process. "
                  "Run ./install_service.sh to install it; stop the motors by hand with python3 tools/motor_stop.py."))

# ─── 8. Battery ───
story += header_rule("Battery & Power", "POWER MANAGEMENT")
story.append(mk_table(
    ["Feature", "How it works"],
    [
        ["Charge level (%)", "Pack voltage (Robot HAT ADC A4, ×3 divider) converted with a 2S Li-ion discharge curve. PiCar learns voltage dip per % of motor speed and corrects for it."],
        ["Time left / to full", "Measured from trend over last 10 min, or modelled from the 14.8 Wh pack until enough history exists (shown with ≈)."],
        ["Charging detection", "Inferred from voltage: plugging in USB-C makes voltage jump ~0.1 V then climb. Flattening near 8.4 V means full. Each event is announced aloud."],
        ["Charge mode", "Auto on charger detect when nobody is driving. Motors stop, servos centre, vision pauses. Full-screen ring shows % and time to full."],
        ["Battery protection", "Below 20% → spoken warning. At 8% → autopilot blocked, speed capped at 40%. Optionally drives to saved place 'charger' or 'home' by GPS."],
        ["History", "Charge-level chart for last 2 h or 24 h with charging periods shaded. Saved to data/battery_history.json, survives restarts."],
    ],
    [4*cm, W-4*cm]
))
story.append(note("<b>Pack:</b> 2 × 18650 Li-ion, 2000 mAh, 14.8 Wh, 8.4 V full. "
                  "Charge via USB-C on Robot HAT. Red LED lights while charging; "
                  "switch must be on to see progress in the app."))

# ─── 9. GPS ───
story += header_rule("GPS Navigation", "NAVIGATION")
for b in [
    "<b>Phone as GPS:</b> on the Map tab, turn on <i>Share this phone's GPS</i> (HTTPS address). If phone rides on the car, enable <i>Phone is mounted on the car</i> for heading.",
    "<b>USB GPS module</b> (e.g. u-blox NEO-6M/M8N): plug it in. gps_source = auto detects NMEA on /dev/ttyUSB*, /dev/ttyACM* and the Robot HAT's UART port (/dev/ttyAMA0).",
    "<b>Heading without a compass:</b> learned by comparing the commanded path with the GPS path; it needs about 4 m of driving first.",
    "<b>Missions:</b> tap the map to add waypoints, then Go. Use Save spot to name places, then say 'go home' or tap Go.",
    "<b>Accuracy:</b> GPS is accurate to a few metres, outdoors only. Navigate refuses fixes worse than ±25 m; a waypoint is reached within 4 m (adjustable).",
    "<b>Simulation:</b> ./run.sh --simulate starts a simulated GPS at Stanford that moves with the car's commands.",
]:
    story.append(B(b))

# ─── 10. Module reference ───
story += header_rule("Module Reference", "CODEBASE")

story += section_title("Python package — picar_os/")
story.append(mk_table(
    ["File", "Lines", "Description"],
    [
        ["agent.py",        f"{LN['agent.py']:,}",  "Claude tool-use agent, offline intent parser, memory, conversation log"],
        ["server.py",       f"{LN['server.py']:,}",  "Flask API server, HTTP :8080 and HTTPS :8443 (self-signed cert in data/tls/)"],
        ["speech.py",       f"{LN['speech.py']:,}",  "Piper/espeak speech queue, Vosk offline listener (push-to-talk, optional 'hey car')"],
        ["brain.py",        f"{LN['brain.py']:,}",  "20 Hz control loop: sense → behave → safety layers → act; battery policy; telemetry"],
        ["modes.py",        f"{LN['modes.py']:,}",  "All autopilot behaviours + PID + GPS navigation + AI manoeuvres"],
        ["battery.py",      f"{LN['battery.py']:,}",  "State of charge, load-sag learning, charging/full detection, estimates, history"],
        ["gps.py",          f"{LN['gps.py']:,}",  "Geodesy, NMEA parser, phone/serial/sim sources, saved places, missions"],
        ["azure.py",        f"{LN['azure.py']:,}",  "Azure Speech (TTS/STT), Vision (Image Analysis 4.0), Maps (geocode, walking routes)"],
        ["perception.py",   f"{LN['perception.py']:,}",  "SSD-MobileNet detector, lane detector, face/colour tracking, thermal governor"],
        ["hardware.py",     f"{LN['hardware.py']:,}",  "Picarx wrapper: I2C lock, change-only writes, sonar thread, calibration"],
        ["fusion.py",       f"{LN['fusion.py']:,}",  "EKF pose estimate: commanded motion + GPS + compass, chi-square GPS gating. Tested, not yet wired into the brain"],
        ["camera.py",       f"{LN['camera.py']:,}",  "Picamera2 capture by sensor model (front IMX500, rear OV5647 on demand), stall recovery; MJPEG only while watched"],
        ["vla.py",          f"{LN['vla.py']:,}",  "VLA pilot: camera + instruction → action chunks (Azure OpenAI / Claude), episode recording"],
        ["teleop_recorder.py", f"{LN['teleop_recorder.py']:,}",  "Records hand-driven episodes (frames, sensors, commands) as training data"],
        ["gpsheading.py",   f"{LN['gpsheading.py']:,}",  "Heading learned from GPS and commanded motion, without a compass"],
        ["floorcal.py",     f"{LN['floorcal.py']:,}",  "Floor-sensor calibration: samples, line and edge thresholds, undo"],
        ["failsafe.py",     f"{LN['failsafe.py']:,}",  "Motor fail-safe: control-loop watchdog and motor controller reset"],
        ["routeguard/",     f"{RG_LINES:,}",  "Course project: contract, tracker, mission, rules, cloud client, inspector, PiCar OS mode"],
        ["settings.py",     f"{LN['settings.py']:,}",  "Validated, persisted settings (data/settings.json)"],
        ["azure_brain.py",  f"{LN['azure_brain.py']:,}",  "Driver agent on Azure OpenAI — same tools as Claude driver, v1 Chat Completions"],
        ["mapping.py",      f"{LN['mapping.py']:,}",  "Sonar occupancy grid (log-odds, \"miniature lidar\"). Tested, not yet wired into the brain"],
        ["scout.py",        f"{LN['scout.py']:,}",  "Scout agent: autonomous exploration with observations, photos and spoken report"],
        ["vision.py",       f"{LN['vision.py']:,}",  "Face (Haar cascade) and colour (HSV) detectors"],
        ["system.py",       f"{LN['system.py']:,}",  "Pi health (temperature, throttle), photos, power"],
        ["secrets.py",      f"{LN['secrets.py']:,}",   "API keys in data/secrets.json (mode 600) — never returned by the API"],
        ["__init__.py",     f"{LN['__init__.py']:,}",    f"Version string (__version__ = '{VERSION}')"],
        ["__main__.py",     f"{LN['__main__.py']:,}",    "Entry point: python3 -m picar_os"],
    ],
    [3.7*cm, 1.4*cm, W-5.1*cm]
))
story += section_title("Web app — web/")
story.append(mk_table(
    ["File", "Lines", "Description"],
    [
        ["app.js",       f"{LN['app.js']:,}", "Mobile client: Drive tab, Autopilot, AI chat, Garage settings, polling loop"],
        ["style.css",    f"{LN['style.css']:,}",   "Mobile-first CSS; dark-mode aware"],
        ["index.html",   f"{LN['index.html']:,}",   "PWA shell: tab structure, SVG icon sprites, manifest link"],
        ["scene.js",     f"{LN['scene.js']:,}",   "AR overlay and top-down scene renderer"],
        ["manifest.json","—",     "PWA manifest for Add to Home Screen"],
        ["icon.svg",     "—",     "App icon"],
    ],
    [3*cm, 1.4*cm, W-4.4*cm]
))
story += section_title("Other files")
story.append(mk_table(
    ["Path", "Description"],
    [
        ["models/haarcascade_frontalface_default.xml", "Haar cascade for face detection"],
        ["data/settings.json",    "Persisted settings (auto-created)"],
        ["data/secrets.json",     "API keys — mode 600, never served by the API"],
        ["data/battery_history.json", "Battery charge history, survives restarts"],
        ["data/tls/cert.pem, key.pem", "Self-signed cert for HTTPS :8443"],
        ["docs/RESEARCH.md",      "Literature and design rationale"],
        ["docs/ARCHITECTURE.md, docs/ROUTEGUARD.md", "System architecture; RouteGuard runbook, API and safety rules"],
        ["docs/RELEASE_CHECKLIST.md", "On-car checks to run after updating"],
        ["tests/", f"{N_TESTS} hardware-free test functions in {len(TESTS)} files (cloud and model calls mocked)"],
        ["training/, cloud/, evaluation/", "RouteGuard dataset and training tools, gateway and fusion model, Q1–Q5 evaluation"],
        ["ros/", "ROS 2 Jazzy bridge over the local HTTP API"],
        ["docs/RouteGuard_Complete_Project_Proposal.pdf", "ASE-M-2 course project proposal (built by docs/build/build_routeguard_pdf.py)"],
        ["docs/ASE_M100_project_work.pdf", "Course brief: project requirements and grading"],
        ["picar-os.service",      "systemd unit file"],
        ["install_service.sh",    "Installs the systemd units, including the motor fail-safe"],
        ["services.sh",           "start | stop | restart | status | logs for PiCar OS and the ROS bridge"],
        ["run.sh",                "Launch script"],
        ["requirements.txt",      "Python packages with tested version bounds (cameras, motors and voice come from the system and SunFounder)"],
    ],
    [5.5*cm, W-5.5*cm]
))
story += section_title("Hardware notes")
for b in [
    "<b>Cooling:</b> Pi 5 needs a fan or heatsink. Perception runs at 3 Hz, or 8 Hz while autopilot or the AI needs vision. The thermal governor caps it at 4 Hz above 78 °C, and above 83 °C drops to 1 Hz and pauses object detection. Fit the official Active Cooler for full vision.",
    "<b>Camera:</b> Raspberry Pi AI Camera (Sony IMX500), facing forward. Object detection runs on the sensor itself (stock SSD-MobileNetV2), with the Pi CPU as fallback. RouteGuard loads its own YOLO11n network there instead.",
    "<b>Rear camera:</b> an OV5647 facing backwards. It runs only while someone watches it; the Drive view switches to it when reversing.",
    "<b>Battery switch:</b> if battery reads 0 V the app shows OFF. Motors, servos, speaker amplifier and ultrasonic sensor won't work on USB power alone.",
    "<b>Calibration:</b> Garage › Calibrate (servo trims, motor direction, floor sensors). Writes /opt/picar-x/picar-x.conf — the same file SunFounder's scripts use.",
]:
    story.append(B(b))

# ─── 11. REST API ───
story += header_rule("REST API", "HTTP API")
story.append(P("Served on HTTP :8080 and HTTPS :8443. Phone microphone, GPS and compass require HTTPS. "
               "Control requests must be JSON from the app's own origin and at most 1 MiB.", "bodyg"))
story.append(mk_table(
    ["Method", "Path", "Purpose"],
    [
        ["GET",      "/api/state",                 "Telemetry, perception, GPS, mission, agent and voice status, events"],
        ["POST",     "/api/mode",                  '{"mode": "manual|avoid|line|lane|follow_face|follow_color|navigate"}'],
        ["POST",     "/api/drive",                 "Manual drive command (joystick inputs)"],
        ["POST",     "/api/look",                  "Pan/tilt camera to specified angles"],
        ["POST",     "/api/estop",                 "Emergency stop — overrides everything"],
        ["POST",     "/api/agent/message",         '{"text": "...", "source": "chat"}; read replies from GET /api/agent/log?since='],
        ["POST",     "/api/gps",                   '{"lat": ..., "lon": ..., "accuracy": ...}'],
        ["POST",     "/api/compass",               '{"heading": ...}'],
        ["GET/POST", "/api/mission",               "Waypoints for the Navigate mode"],
        ["GET/POST", "/api/places",                'Saved named places (e.g. "home", "charger")'],
        ["GET/POST", "/api/settings",              "Validated settings (read / write)"],
        ["GET",      "/api/battery",               "Charge level, state, estimates, 24 h history"],
        ["GET/POST", "/api/cloud",                 "Azure configuration — keys are write-only"],
        ["POST",     "/api/cloud/test",            '{"service": "speech|vision|maps"}'],
        ["GET",      "/api/agents",                "Status of every agent in the team"],
        ["GET/POST", "/api/scout",                 '{"action": "start", "minutes": 3} / {"action": "stop"}'],
        ["GET/POST", "/api/vla",                   'VLA pilot: {"action": "start", "instruction": "drive to the door"} / {"action": "stop"}'],
        ["GET/POST", "/api/routeguard/…",          "RouteGuard mission: status, start, stop, mode, token, events (docs/ROUTEGUARD.md)"],
        ["GET",      "/api/maps/search?q=",        "Azure Maps place search near the car"],
        ["POST",     "/api/maps/route",            "Walking route via Azure Maps → appended to mission"],
        ["POST",     "/api/battery/charge_mode",   '{"on": true} — enter/exit charge mode'],
        ["POST",     "/api/battery/return_home",   'Drive to saved place "charger" or "home" by GPS'],
        ["GET",      "/stream.mjpg",               "MJPEG camera stream — active only while a client is watching; ?cam=rear for the rear camera"],
        ["GET",      "/snapshot.jpg",              "Single camera JPEG snapshot"],
    ],
    [2.3*cm, 4.6*cm, W-6.9*cm]
))

# ─── 12. Development ───
story += header_rule("Development", "DEVELOPMENT")
story.append(Code("# Run the hardware-free tests (cloud and model calls are mocked)\n"
                  "python3 -m venv --system-site-packages ~/.venvs/picar-test\n"
                  "~/.venvs/picar-test/bin/pip install -r requirements-dev.txt\n"
                  "~/.venvs/picar-test/bin/python -m pytest\n\n"
                  "# UI development without hardware\n"
                  "./run.sh --simulate --port 8090 --https-port 0"))
story.append(note("<b>Dependencies:</b> requirements.txt "
                  "(install with <font face='DejaVuSansMono' size='9'>pip3 install --user --break-system-packages -r requirements.txt</font>). "
                  "The rest comes from Raspberry Pi OS and SunFounder's installers: picamera2, opencv, "
                  "tflite-runtime, vosk, sounddevice, piper-tts."))

# ── Build PDF ───────────────────────────────────────────────────────
def on_page(canvas, doc):
    canvas.saveState()
    # Header bar
    canvas.setFillColor(NAVY)
    canvas.rect(0, A4[1]-0.7*cm, A4[0], 0.7*cm, fill=1, stroke=0)
    canvas.setFont("DejaVuSans-Bold", 8)
    canvas.setFillColor(WHITE)
    canvas.drawString(2*cm, A4[1]-0.46*cm, "PiCar OS — Project Documentation")
    # Footer
    canvas.setFillColor(GREY)
    canvas.setFont("DejaVuSans", 7.5)
    canvas.drawString(2*cm, 0.5*cm, f"PiCar OS v{VERSION}  ·  {DATE}  ·  Raspberry Pi 5 / SunFounder PiCar-X v2.0")
    canvas.drawRightString(A4[0]-2*cm, 0.5*cm, f"Page {doc.page}")
    canvas.setStrokeColor(MIDGREY)
    canvas.setLineWidth(0.3)
    canvas.line(2*cm, 0.9*cm, A4[0]-2*cm, 0.9*cm)
    canvas.restoreState()

doc = SimpleDocTemplate(
    OUT,
    pagesize=A4,
    topMargin=1.4*cm,
    bottomMargin=1.6*cm,
    leftMargin=2*cm,
    rightMargin=2*cm,
    title="PiCar OS — Project Documentation",
    author="PiCar OS",
    subject="Autonomous-driving stack for SunFounder PiCar-X v2.0",
)
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print(f"PDF written to {OUT}")
