"""Generate docs/RouteGuard_Complete_Project_Proposal.pdf (revision 4).

Run:  python3 docs/build/build_routeguard_pdf.py

Revision 4 follows the ASE-M-2 brief (docs/ASE_M100_project_work.pdf) and adds, at the
team's request:
  * pedestrians are both toy figures and consenting real people,
  * concrete parameter values with their rationale and tuning method (section 9),
  * the cloud decision comparison as a full Part 2 of the project (section 10).
Frame-based timings are derived from FPS, the IMX500 inference rate measured on the car.
Corrected 30 December 2026, plan unchanged: PiCar OS is version 1.0.0 (its internal builds were
called 3.0.0) and mode B uses the picar-vla deployment (gpt-6.1-terra; gpt-5.4-mini was deleted).
Earlier revisions, and revision 4 as first issued, are in docs/archive/.
"""
import math
import os
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[2]
OUT = str(ROOT / "docs" / "RouteGuard_Complete_Project_Proposal.pdf")
DATE = "12 November 2026"
CORRECTED = "30 December 2026"

# IMX500 on-sensor inference rate measured on this car (see section 9).
FPS = 23.0
FPS_SOURCE = ("NanoDet-Plus 416 × 416, the stock IMX500 detector closest to YOLO11n, ran at 23 inferences per "
              "second (SSD-MobileNetV2 320 × 320: 26 per second); uploading the network to the camera took 32–45 s "
              "before the first detection")


def frames(seconds: float) -> int:
    """Frames at the measured rate for a time window, at least 1."""
    return max(1, round(seconds * FPS))


def ms(n_frames: int) -> str:
    return f"{1000 * n_frames / FPS:.0f} ms"


# ── Fonts: Carlito (metric-compatible with Calibri, as in revision 1) ──
# apt package fonts-crosextra-carlito, or point CARLITO_DIR at a folder with the four .ttf files
CF = os.environ.get("CARLITO_DIR", "/usr/share/fonts/truetype/crosextra").rstrip("/") + "/"
for n, f in [("Carlito", "Carlito-Regular.ttf"), ("Carlito-Bold", "Carlito-Bold.ttf"),
             ("Carlito-Italic", "Carlito-Italic.ttf"), ("Carlito-BoldItalic", "Carlito-BoldItalic.ttf")]:
    pdfmetrics.registerFont(TTFont(n, CF + f))
addMapping("Carlito", 0, 0, "Carlito"); addMapping("Carlito", 1, 0, "Carlito-Bold")
addMapping("Carlito", 0, 1, "Carlito-Italic"); addMapping("Carlito", 1, 1, "Carlito-BoldItalic")

INK = colors.HexColor("#1b1b1b")
HEAD = colors.HexColor("#dde6ef")
STRIPE = colors.HexColor("#f5f7f9")
RULE = colors.HexColor("#c4ccd4")
BOXF = colors.HexColor("#e8eef5")
BOXS = colors.HexColor("#8a9bb0")
BOX2 = colors.HexColor("#f3efe6")
BOX2S = colors.HexColor("#b19a6e")
ACC = colors.HexColor("#4b6584")

W = A4[0] - 2 * 2.5 * cm


def st(name, **kw):
    d = dict(fontName="Carlito", fontSize=11, leading=14.5, textColor=INK, spaceAfter=5)
    d.update(kw)
    return ParagraphStyle(name, **d)


S = {
    "title": st("title", fontSize=30, leading=34, spaceAfter=6),
    "sub": st("sub", fontName="Carlito-Italic", fontSize=14, leading=18, spaceAfter=8),
    "h1": st("h1", fontName="Carlito-Bold", fontSize=19, leading=23, spaceBefore=4, spaceAfter=8),
    "h2": st("h2", fontName="Carlito-Bold", fontSize=12.5, leading=16, spaceBefore=8, spaceAfter=2),
    "body": st("body"),
    "small": st("small", fontSize=9.5, leading=12),
    "td": st("td", fontSize=9.5, leading=12, spaceAfter=0),
    "th": st("th", fontName="Carlito-Bold", fontSize=9.5, leading=12, spaceAfter=0),
    "bul": st("bul", leftIndent=18, bulletIndent=4, spaceAfter=2),
    "ref": st("ref", fontName="Carlito-Bold", fontSize=10, leading=12, spaceAfter=0, spaceBefore=3),
    "url": st("url", fontSize=8, leading=10, spaceAfter=1),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def H1(t):
    # sections flow on; a new page only when little room is left, so no page holds a few stray lines
    return [CondPageBreak(9 * cm), Spacer(1, 10), P(t, "h1")]


def H2(t):
    return [CondPageBreak(2.5 * cm), P(t, "h2")]


def bullets(items):
    return [Paragraph(t, S["bul"], bulletText="•") for t in items]


def table(head, rows, widths):
    data = [[Paragraph(h, S["th"]) for h in head]]
    data += [[Paragraph(c, S["td"]) for c in r] for r in rows]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEAD), ("GRID", (0, 0), (-1, -1), 0.5, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, STRIPE])]))
    return [t, Spacer(1, 8)]


# ── System diagram: Part 1 (on the car) and Part 2 (cloud) ─────────
def diagram():
    d = Drawing(W, 112)

    def box(x, y, w, h, l1, l2, part2=False):
        d.add(Rect(x, y, w, h, rx=8, ry=8, fillColor=BOX2 if part2 else BOXF,
                   strokeColor=BOX2S if part2 else BOXS, strokeWidth=0.8))
        d.add(String(x + w / 2, y + h / 2 + 2, l1, fontName="Carlito-Bold", fontSize=9.5, textAnchor="middle"))
        d.add(String(x + w / 2, y + h / 2 - 9, l2, fontName="Carlito", fontSize=9.5, textAnchor="middle"))

    def arrow(x1, y1, x2, y2, c=ACC):
        d.add(Line(x1, y1, x2, y2, strokeColor=c, strokeWidth=1))
        a = math.atan2(y2 - y1, x2 - x1)
        d.add(Polygon([x2, y2, x2 - 6 * math.cos(a - 0.4), y2 - 6 * math.sin(a - 0.4),
                       x2 - 6 * math.cos(a + 0.4), y2 - 6 * math.sin(a + 0.4)], fillColor=c, strokeColor=c))

    bw, bh = 82, 38
    gap = (W - 5 * bw) / 4
    x = [i * (bw + gap) for i in range(5)]
    y = 4
    box(x[0], y, bw, bh, "IMX500 camera", "YOLO11n, INT8")
    box(x[1], y, bw, bh, "Track filter", "k-of-n, cooldowns")
    box(x[2], y, bw, bh, "Decision mode", "A: local rules")
    box(x[3], y, bw, bh, "Safety layers", "PiCar OS, 20 Hz")
    box(x[4], y, bw, bh, "Motors", "steer, drive")
    for i in range(4):
        arrow(x[i] + bw, y + bh / 2, x[i + 1], y + bh / 2)
    box(x[2] - bw / 2 - 6, 70, bw, bh, "B External", "AI API", part2=True)
    box(x[2] + bw / 2 + 6, 70, bw, bh, "C Custom fusion", "API, Azure ML", part2=True)
    arrow(x[2] + 14, y + bh, x[2] - 6, 70, BOX2S)
    arrow(x[2] + bw - 14, y + bh, x[2] + bw + 6, 70, BOX2S)
    d.add(String(x[0], 94, "Part 1: on the car, offline", fontName="Carlito-Italic", fontSize=9, fillColor=ACC))
    d.add(String(x[0], 82, "Part 2: cloud decisions at events", fontName="Carlito-Italic", fontSize=9,
                 fillColor=BOX2S))
    return d


story = []

# ── Cover ───────────────────────────────────────────────────────────
story += [
    P("AI Powered RouteGuard", "title"),
    P("Project proposal · revision 4: on-camera detection and cloud AI decisions for a PiCar-X courier robot",
      "sub"),
    P("RouteGuard is an object detection project for the Raspberry Pi AI Camera, in two parts. "
      "<b>Part 1</b> (the course core): we train YOLO11n on images we record ourselves to detect pedestrians "
      "(toy figures and consenting team members), barriers, parcels, two station markers and a junction marker, "
      "quantize it and deploy it on the Sony IMX500. Decisions are made over several frames, so the courier car "
      "yields, stops at a junction and recognises its destination reliably, fully offline. <b>Part 2</b>: at "
      "junctions and ambiguous events we compare the local rules with an external AI API and with a fusion model "
      "we train and serve from Azure, under the same safety layers."),
]
story += table(["Proposal detail", "Description"], [
    ["Course", "ASE-M-2 Artificial Intelligence and Software Development (Prof. Dr. Thomas Ewender), "
               "Winter Term 2026/27"],
    ["Task", "Object detection, six classes, deployed on the IMX500 (core requirement)"],
    ["Model", "YOLO11n (Ultralytics), fine-tuned from COCO weights; YOLOv8n as fallback"],
    ["Dataset", "Recorded and labeled by the team: at least 300 images, target 1,200, YOLO format; the same "
                "images calibrate the INT8 quantization"],
    ["Hardware", "SunFounder PiCar-X v2.0, Raspberry Pi 5 (8 GB), 32 GB microSD, Raspberry Pi AI Camera "
                 "(IMX500), all confirmed on the car"],
    ["Software base", "PiCar OS 1.0.0 on the same car: hardware wrapper, calibration, 20 Hz safety layers"],
    ["Cloud comparison", "Mode A local rules vs B external AI API vs C custom fusion API on Azure ML"],
    ["Demo", "Mode A offline on a desk and a tabletop route; modes B and C live when the room has network, "
             "otherwise from recorded replays; dry run in the demo room"],
    ["Status and date", f"Revised proposal for instructor review | {DATE}. Replaces revisions 1–3. "
                        f"Corrected {CORRECTED}: PiCar OS version number and mode B model"],
], [0.24, 0.76])
story += [diagram(), Spacer(1, 2),
          P("Blue: Part 1, on the car and offline. Sand: Part 2, called only at junction and ambiguous events "
            "while the car is stopped. Every decision passes the PiCar OS safety layers.", "small")]

# ── 1 Motivation ────────────────────────────────────────────────────
story += H1("1 Motivation and concept")
story += H2("Problem")
story.append(P("A line-following robot can react to a distance threshold, but it cannot tell a parcel from a "
               "pedestrian, recognise a junction, or know that it has reached the right station. A camera "
               "detector adds that context. Two practical problems come with it: single-frame detections "
               "flicker, and the detector must be quantized to run on an on-sensor accelerator, which costs "
               "accuracy. A further question is whether higher-level AI, local or in the cloud, makes better "
               "decisions than hand-written rules once detections are reliable."))
story += H2("Concept")
story.append(P("The car delivers a small parcel from Station A to Station B along a taped route. The IMX500 "
               "detects route objects at camera frame rate. A track filter on the Pi confirms each object over "
               "several frames, and a state machine turns confirmed tracks into actions: yield to a pedestrian, "
               "wait at a barrier, stop and look at a junction, and stop at the destination marker. At junction "
               "and ambiguous events the decision can come from the local rules (mode A), an external AI API "
               "(mode B) or our own fusion model in the cloud (mode C). The PiCar OS safety layers stay "
               "underneath, so an ultrasonic stop never depends on any model."))
story += H2("Questions the project answers")
story += bullets([
    "<b>Q1 Quantization:</b> how much mAP does INT8 quantization for the IMX500 cost on our validation set?",
    "<b>Q2 Decisions over time:</b> how many false and missed events does multi-frame confirmation remove "
    "compared with acting on single frames?",
    "<b>Q3 Precision or recall:</b> which matters more for each class, and which threshold follows from the "
    "precision/recall curve?",
    "<b>Q4 Toy and real pedestrians:</b> does one pedestrian class detect both toy figures and people equally well?",
    "<b>Q5 Decision modes:</b> how do local rules, an external AI API and a custom fusion model compare in action "
    "quality, latency and cost on the same events?",
])
story.append(P("Each question is answered with measurements in the presentation; none of the answers is assumed "
               "in advance."))

# ── 2 Course requirements ───────────────────────────────────────────
story += H1("2 Course requirements and how RouteGuard meets them")
story.append(P("The table follows the ASE-M-2 brief [6] point by point. Part 2 goes beyond the brief and uses the "
               "same detector; Part 1 alone meets every requirement."))
story += table(["Course requirement", "How RouteGuard meets it", "Section"], [
    ["Build an object detection network and deploy it on the IMX500",
     "Six-class YOLO11n detector, exported for the IMX500 and run on the sensor of the car's AI Camera", "6"],
    ["Use YOLOv8n, YOLO11n or a Sony notebook model", "YOLO11n; YOLOv8n if export problems appear", "6"],
    ["Collect at least part of the dataset yourself",
     "All labeled images are recorded by the team with the car's own camera; only the starting weights are public", "5"],
    ["Testable in a desktop environment: small physical objects, or human features",
     "Both: toy figures, small boxes, toy barriers and printed markers, plus team members as pedestrians; desk "
     "mode with the wheels lifted and a tabletop route", "3"],
    ["At least 300 labeled images, also used as quantization calibration images",
     "300–500 image pilot, growing to 1,200; own training images are the calibration set", "5, 6"],
    ["Standard annotation format", "YOLO txt labels with a dataset YAML", "5"],
    ["Decisions over time: smoothing, states, cooldown",
     "k-of-n track confirmation, a state machine with entry and exit conditions, and cooldowns", "7, 9"],
    ["Justify the confidence threshold with the precision/recall curve",
     "Per-class PR curves; recall first for hazards, precision first for markers; F-beta optimum", "8, 9"],
    ["Train on the workstation, Kaggle or Colab, not on the RasPi",
     "Detector on the course Linux workstation, Kaggle or Colab; fusion model on Azure ML", "6, 10"],
    ["Deliverables and presentation contents", "Listed one to one", "13"],
], [0.32, 0.56, 0.12])
story += H2("Grading criteria")
story += table(["Criterion", "How we prepare for it"], [
    ["Presentation quality: structure, clarity, visuals, timing",
     "Follows the course's seven-part outline; visuals are PR curves, a float vs quantized table, the state "
     "diagram, the mode comparison, sample detections and a short demo video; timed rehearsal in week 8"],
    ["Depth of discussion and reflection",
     "Constraints and limitations, the precision vs recall decision per class, toy vs real pedestrians, local vs "
     "cloud decisions, and what we would do differently, all backed by measured results"],
    ["Project: technical functionality and creativity",
     "An on-sensor detector that controls a real robot mission, plus a controlled comparison of local and cloud "
     "decision systems on the same events"],
    ["Quality of the demo: runs live and works in the demo room",
     "Mode A runs offline; images recorded in the demo room; dry run there; desk mode and replays as fallback"],
], [0.34, 0.66])

# ── 3 Scope ─────────────────────────────────────────────────────────
story += H1("3 Scope, desktop testability and demo")
story += H2("Desktop setup")
story += bullets([
    "<b>Desk mode:</b> the car stands on a block with its wheels lifted. Objects are placed and moved in front of "
    "the camera, or a team member walks past; the console shows boxes, confirmed tracks, the current state and the "
    "action, and the wheels respond. This tests detection and decision logic without driving.",
    "<b>Tabletop route:</b> a taped loop of about 2 m with Station A, Station B and one junction, on a table or a "
    "bounded floor area. The car drives at low speed.",
    "<b>Objects:</b> LEGO or Playmobil figures and consenting team members as pedestrians, small cardboard boxes as "
    "parcels, toy barriers or LEGO walls as barriers, and printed station and junction markers.",
])
story += H2("Demo")
story.append(P("The demo mission in mode A: the operator selects Station B, the car leaves Station A, yields to a toy "
               "pedestrian and then to a team member stepping onto the route, waits at a barrier until it is "
               "removed, stops at the junction, and stops at Station B. Mode A runs offline, so it does not depend "
               "on the room's network. Modes B and C are shown live at the junction if the room has network; "
               "otherwise we show the same events from recorded replays. If floor space is unsuitable, the "
               "scenarios run in desk mode. A recorded video is kept as a backup."))
story += H2("Scope")
story += table(["Included", "Outside the scope"], [
    ["Six-class detector on the IMX500, trained on our own images", "Learned inference on the Pi CPU; training on the Pi"],
    ["Toy figures and consenting team members as pedestrians", "Identifying people (faces, names); anyone who has not consented"],
    ["Temporal decision logic and a mission state machine", "Real roads, unrestricted building navigation, certification"],
    ["Cloud decision comparison at events, with the car stopped", "Continuous cloud control of steering or motor timing"],
    ["Tabletop route, fixed stations, controlled lighting variations", "Obstacle detours or autonomous mapping"],
], [0.5, 0.5])
story += H2("Assumptions")
story.append(P(f"Confirmed on the car on {DATE}: Raspberry Pi 5 Model B with 8 GB RAM, a 32 GB microSD card, the "
               "IMX500 AI Camera detected by rpicam-hello, and Sony's IMX500 model packages installed. PiCar OS "
               "[7] (internal build 3.0.0 then, released as 1.0.0) already runs on this car and provides the hardware wrapper, calibration, phone console "
               "and safety layers. Its CPU detector (SSD-MobileNet) is replaced by the IMX500 detector. Team size "
               "and the course deadline remain to be confirmed. The detailed IMX500 pipeline follows the "
               "instructions the course provides. We will confirm with the instructor that Part 2's cloud "
               "services are acceptable alongside the required on-sensor deployment."))

# ── 4 Classes ───────────────────────────────────────────────────────
story += H1("4 Detection classes and system components")
story += H2("Classes")
story += table(["Class", "Physical object", "Role in the mission", "Cost of an error"], [
    ["pedestrian", "LEGO or Playmobil figure, or a consenting team member", "Yield while on the route",
     "Missed: car drives on (worst case)"],
    ["barrier", "Toy barrier or LEGO wall", "Wait until removed, then request help", "Missed: car relies on sonar only"],
    ["parcel", "Small cardboard box", "Obstacle on the route; logged", "Missed: as barrier, less likely to matter"],
    ["station_a", "Printed marker A", "Start position check", "False: wrong start state"],
    ["station_b", "Printed marker B", "Destination: stop and report arrival", "False: mission ends early"],
    ["junction", "Printed junction marker", "Stop, look left and right, decide", "False: unnecessary stop"],
], [0.14, 0.26, 0.30, 0.30])
story.append(P("Toy figures and people share one <i>pedestrian</i> class because the car must react to both in "
               "the same way. COCO's pretrained person class gives the model a strong start on real people; toy "
               "figures need our own images. Each pedestrian label carries a <i>source</i> tag (toy or person) so "
               "recall is reported for both (Q4). Empty scenes and distractors (other toys, cables, cups, chair "
               "legs) are recorded as negatives."))
story += H2("Components")
story += table(["Component", "What it does"], [
    ["IMX500 detector", "Runs YOLO11n on the camera sensor; the Pi receives boxes, classes and scores in the frame metadata."],
    ["Track filter", "Matches detections across frames and confirms or drops tracks (sections 7 and 9)."],
    ["Mission state machine", "Turns confirmed tracks, line state and range into actions (section 7)."],
    ["Decision modes", "A local rules; B external AI API; C custom fusion API. Called only at junction and ambiguous events (section 10)."],
    ["Line following", "Three grayscale channels follow the tape at a bounded low speed; route loss stops the car."],
    ["PiCar OS safety layers", "Collision guard (stopping distance and time-to-collision), edge guard, emergency stop "
                               "and watchdogs; they override every decision."],
    ["CornerWatch", "At a junction: stop, pan left and right, require no confirmed hazard, then ask the decision mode."],
    ["YieldSense", "Waits while a pedestrian track is confirmed in the route region and for a cooldown after it leaves."],
    ["StopLine Inspector", "Logs every event with image, time, tracks, sensor values, state, mode and model versions."],
    ["Operator console", "PiCar OS phone app: start mission, select mode, show detections and state, emergency stop."],
], [0.26, 0.74])

# ── 5 Dataset ───────────────────────────────────────────────────────
story += H1("5 Dataset and annotation")
story += H2("Collection plan")
story.append(P("All images are recorded with the car's own AI Camera at the car's viewing height, so training "
               "images match what the deployed model sees. Recording starts in the demo room under demo "
               "conditions (background, light, distance), as the course recommends, and also covers mixed "
               "backgrounds: models trained on plain backgrounds were the most common failure last term. Real "
               "pedestrians are recorded only with team members who have signed a short consent note."))
story += table(["Stage", "Images", "Purpose"], [
    ["Pilot", "400", "Above the course minimum of 300; first training run; first IMX500 export end to end"],
    ["Bootstrap", "+ 400", "Train, find the gaps (missed classes, distances, lighting), record more"],
    ["Final", "+ 400 = 1,200", "Final training, validation and frozen test split; about 150 boxes per class or more"],
], [0.18, 0.18, 0.64])
story += H2("Balance and variation")
story += bullets([
    "Pedestrian boxes: about half toy figures and half team members, so Q4 can be answered.",
    "Distances from about 10 cm to 2 m; at car height, people are mostly legs and lower body.",
    "Several backgrounds (demo room, desk, floor, cluttered shelf), lighting levels and times of day.",
    "Partial occlusion, several objects in one image, objects at the image edge, about 10 percent empty scenes.",
    "Images recorded while driving (motion blur) as well as standing still.",
])
story += H2("Annotation, quality control and splits")
story.append(P("Boxes are labeled in YOLO txt format with a dataset YAML; box proposals come from SAM [8] or an early "
               "model, and every box is checked by a person. A second team member reviews a 10 percent sample; "
               "disagreements are recorded and resolved. Adjacent video frames are thinned to at most two per "
               "second so near-duplicates do not inflate the dataset. The split is 70 / 15 / 15 percent "
               "(train / validation / test) by recording session and scene, so the same scene and the same person "
               "never appear in two splits. The test split is frozen before the final evaluation. The quantization "
               "calibration set is drawn from the training split."))

# ── 6 Model ─────────────────────────────────────────────────────────
story += H1("6 Training, quantization and IMX500 deployment")
story += H2("Training")
story.append(P("YOLO11n is one of the two Ultralytics models that can be exported to the IMX500; YOLOv8n is the "
               "fallback. [4] We use two-stage training as the course recommends: start from COCO-pretrained "
               "weights, then fine-tune on our own images. The exact hyperparameters and how they are chosen are in "
               "section 9. Training runs on the course Linux workstation, Kaggle or Colab, never on the Raspberry Pi."))
story += H2("Quantization and export")
story.append(P("IMX500 export is INT8 post-training quantization only, built on Sony's Model Compression Toolkit. "
               "[4, 5] Our own training images are passed as the calibration data (the export's data= argument), so "
               "the quantization ranges match the demo scenes. The export produces packerOut.zip and labels.txt; "
               "imx500-package on the Raspberry Pi turns them into an .rpk file that Picamera2's IMX500 helper loads "
               "onto the camera. Detections come back in each frame's metadata. [3]"))
story += H2("Float vs quantized evaluation")
story.append(P("Both models are evaluated on the same validation set. The presentation reports mAP@0.5 and "
               "mAP@0.5:0.95 for each, per-class precision and recall at the chosen thresholds, and examples the "
               "quantized model misses but the float model finds."))
story += table(["Model", "mAP@0.5", "mAP@0.5:0.95", "Notes"], [
    ["YOLO11n float (PyTorch)", "measured", "measured", "Upper bound"],
    ["YOLO11n INT8 on the IMX500", "measured", "measured", "Deployed model; difference is the quantization cost"],
], [0.30, 0.15, 0.17, 0.38])
story += H2("Checks from last term")
story += bullets([
    "Boxes in the wrong place: check the demo flags for box normalization and coordinate order.",
    "Check the colour order (RGB or BGR) wherever we process frames ourselves.",
    "Run the whole pipeline end to end with the pilot model in week 2, before the full dataset exists.",
])

# ── 7 Decisions over time ───────────────────────────────────────────
K, N, M = 3, 5, 8
story += H1("7 System logic: decisions over time")
story += H2("Track filter")
story.append(P(f"Detections of the same class are matched across frames by box overlap (IoU ≥ 0.3). A track is "
               f"<b>confirmed</b> after it appears in {K} of the last {N} frames and <b>dropped</b> after {M} missed "
               f"frames ({ms(M)} at {FPS:.0f} fps). Only confirmed tracks change the car's state, so a detection "
               "that blinks out for one or two frames does not make the car start or stop. Section 9 explains "
               "these values and how they are tuned."))
story += H2("Mission state machine")
story += table(["State", "Entered when", "Behaviour", "Left when"], [
    ["SELF_CHECK", "Mission starts", "Check sensors, calibration, IMX500 model loaded and producing detections, "
                                     "network (modes B, C)", "All checks pass (else FAULT)"],
    ["FOLLOW_ROUTE", "Checks pass, or a wait ends", "Follow the tape at 15 % speed", "A confirmed track or route loss"],
    ["YIELD", "Confirmed pedestrian in the route region", "Stop", "Pedestrian absent for 1.5 s"],
    ["BLOCKED", "Confirmed barrier or parcel on the route", "Stop and wait", "Object gone for 1.5 s; after 20 s, REQUEST_HELP"],
    ["JUNCTION", "Confirmed junction marker with box height ≥ 20 % of the image",
     "Stop, pan left and right, ask the selected decision mode", "Allowed action received; marker ignored for 5 s"],
    ["WAIT_FOR_AI", "Mode B or C asked at a junction", "Stay stopped", "Valid response within 3 s, else REQUEST_HELP"],
    ["ARRIVED", "Station B confirmed for 1 s with box height ≥ 25 %", "Stop, announce, log", "Operator ends the mission"],
    ["FAULT / REQUEST_HELP", "Sensor or detector failure, route lost, or a wait times out", "Stop and notify the operator",
     "Operator action"],
], [0.17, 0.27, 0.29, 0.27])
story += H2("Safety underneath")
story.append(P("No decision can make the car faster or closer than the safety layers allow. PiCar OS blocks forward "
               "motion inside danger_distance + 0.3 × speed cm and brakes when time-to-collision falls below 0.7 s. "
               "These are uncalibrated defaults. We measure command-to-stop distance on the demo surface at the "
               "speeds we use and set the threshold from d_stop ≥ v × t_local + d_brake + margin (section 9). A "
               "software stop cannot guarantee power removal if the Pi freezes, so the battery switch stays within "
               "reach. Tests start with the wheels lifted, then on a bounded area away from edges and stairs. People "
               "in the scenarios only step in front of a car moving at 15 % speed. The Pi 5 on this car idled at "
               "82–86 °C without a fan; an active cooler is fitted before trials."))

# ── 8 Threshold ─────────────────────────────────────────────────────
story += H1("8 Confidence threshold: precision or recall?")
story.append(P("The answer differs by class, so RouteGuard uses per-class thresholds chosen on the validation PR "
               "curves of the <b>quantized</b> model, because that is the model that runs in the demo."))
story += table(["Classes", "What matters more", "Why", "How the threshold is chosen"], [
    ["pedestrian, barrier, parcel", "Recall",
     "A missed pedestrian means the car drives on. A false alarm only costs a short stop, and the k-of-n filter "
     "removes most single-frame false positives.",
     "Maximise F2 (recall weighted twice), subject to recall ≥ 0.90"],
    ["station_a, station_b, junction", "Precision",
     "A false Station B ends the mission early; a false junction causes an unnecessary stop. A missed marker is "
     "seen again a few frames later as the car approaches.",
     "Maximise F0.5 (precision weighted twice), subject to precision ≥ 0.90"],
], [0.20, 0.13, 0.40, 0.27])
story.append(P("No threshold is set below 0.25, following the course advice not to run the demo with a very low "
               "threshold: the k-of-n filter, not a near-zero threshold, is the tool for recall. The presentation "
               "shows each PR curve with the chosen operating point and the precision and recall at that point on "
               "the test set, for toy and real pedestrians separately. If a constraint cannot be met, we report the "
               "achieved values and the trade-off we chose."))

# ── 9 Parameters ────────────────────────────────────────────────────
story += H1("9 Chosen parameters and how they are tuned")
story.append(P("Every parameter has a starting value chosen from the hardware, the course advice or established "
               "defaults, and a rule for finding the best value on <b>validation</b> data. The test split is never "
               "used for tuning."))
story += H2("Detector training (Ultralytics)")
story += table(["Parameter", "Value", "Why", "Tuning"], [
    ["Start weights", "yolo11n.pt (COCO)", "Two-stage training; COCO already knows people", "Fixed"],
    ["imgsz", "640", "IMX500 export default; keeps distant markers visible", "Fixed (export)"],
    ["epochs / patience", "150 / 30", "Small dataset converges in under 100 epochs; early stopping prevents overfit",
     "Fixed"],
    ["batch", "16", "Fits a T4- or workstation-class GPU at 640 px", "Largest that fits"],
    ["optimizer, lr0", "AdamW, 0.001", "Stable for fine-tuning small datasets", "Grid: 0.0005, 0.001, 0.002"],
    ["cos_lr, warmup", "on, 3 epochs", "Smooth decay; avoids destroying pretrained features early", "Fixed"],
    ["freeze", "0", "Our scenes differ from COCO", "Grid: 0 or 10 (backbone frozen)"],
    ["fliplr", "0.0", "Station markers carry letters; mirroring would teach mirror-invariant letters", "Fixed"],
    ["hsv_v, mosaic, close_mosaic", "0.5, 1.0, 10", "Lighting variation; mosaic for small objects, off for the "
                                                    "last 10 epochs", "Fixed"],
    ["seed, deterministic", "0, true", "Reproducible runs", "Fixed"],
], [0.21, 0.17, 0.42, 0.20])
story.append(P("<b>Choosing the best run:</b> the 3 × 2 grid gives six runs. The best float run by validation "
               "mAP@0.5:0.95 and the runner-up are both quantized; the one with the higher quantized validation "
               "mAP@0.5:0.95 is deployed, because the quantized model is what runs on the car."))
story += H2("Quantization")
story += table(["Parameter", "Value", "Why"], [
    ["Calibration images", "400 from the training split", "Course minimum is 300; covers every class, distance and "
                                                         "lighting condition"],
    ["Precision", "INT8 (required)", "Only option for IMX500 export"],
], [0.25, 0.30, 0.45])
story += H2("Decisions over time")
story.append(P(f"Measured on this car on {DATE}: {FPS_SOURCE}. The table uses <b>{FPS:.0f} fps</b>. YOLO11n at "
               "640 px is likely slower and is measured in week 2; the frame counts are then converted so the time "
               "windows stay the same. Because of the upload time, the model is loaded during SELF_CHECK, before "
               "the mission starts."))
story += table(["Parameter", "Value", "Why", "Tuning"], [
    ["Track match IoU", "0.3", "Boxes move between frames while driving; 0.3 tolerates motion", "Fixed"],
    ["Confirm: k of n", f"{K} of {N} frames ({ms(N)} window)",
     "Rejects one-frame flicker but confirms within a fraction of a second", "Grid: k 2–4, n 4–7"],
    ["Drop after", f"{M} missed frames ({ms(M)})", "Bridges short occlusions without holding stale objects",
     "Grid: 4, 8, 12"],
    ["Yield / blocked cooldown", "1.5 s", "A person leaving the route must stay gone before the car moves",
     "Fixed (safety)"],
    ["Blocked timeout", "20 s", "Long enough to clear a barrier by hand; then REQUEST_HELP", "Fixed"],
    ["Junction trigger, re-arm", "box height ≥ 20 %, 5 s", "Stop close to the marker; do not retrigger on it",
     "Box height: 15–30 %"],
    ["Arrival confirm", "1 s and box height ≥ 25 %", "Arrival must be certain; a false arrival ends the mission",
     "Fixed"],
], [0.21, 0.22, 0.37, 0.20])
story.append(P("<b>Choosing the best values:</b> the k, n, drop and junction values are searched on validation "
               "recordings of all scenarios. The objective is lexicographic: first, no missed pedestrian or barrier "
               "events; second, the fewest false events per minute; third, the shortest delay from appearance to "
               "confirmation."))
story += H2("Thresholds, driving and safety")
story += table(["Parameter", "Value", "Why"], [
    ["Hazard thresholds", "argmax F2, recall ≥ 0.90, ≥ 0.25", "Recall first (section 8)"],
    ["Marker thresholds", "argmax F0.5, precision ≥ 0.90, ≥ 0.25", "Precision first (section 8)"],
    ["Route speed", "15 % (PiCar OS line_speed)", "Slow enough to stop inside the sonar range; measured in cm/s in week 4"],
    ["Stopping threshold", "v × t_local + d_brake + 5 cm", "Measured worst-case delay and braking distance at 15 % "
                                                         "and 25 %, plus margin; replaces the PiCar OS default"],
    ["Cloud deadline", "3 s", "Car is stopped while waiting; longer waits stall the demo"],
], [0.22, 0.33, 0.45])
story += H2("Fusion model (Part 2, mode C)")
story += table(["Parameter", "Value", "Why", "Tuning"], [
    ["Inputs", "≈ 40 features", "Track scores and boxes, sonar, grayscale, line state, mission state", "Ablations"],
    ["Network", "MLP 64-32, ReLU, dropout 0.2", "Small tabular input; trains from scratch in minutes on CPU",
     "Widths 32–128"],
    ["Training", "AdamW 1e-3, batch 64, ≤ 200 epochs, patience 20", "Standard for small MLPs", "lr grid"],
    ["Loss", "Class-weighted cross-entropy", "Safe-stop actions are rare; FOLLOW_ROUTE must not dominate", "Fixed"],
    ["Abstention", "REQUEST_HELP if max probability < τ", "τ is the lowest value with zero unsafe actions on "
                                                          "validation", "Chosen on validation"],
    ["Validation", "5-fold by recording session", "Few hundred events; sessions must not leak across folds", "Fixed"],
], [0.18, 0.25, 0.37, 0.20])

# ── 10 Part 2 ───────────────────────────────────────────────────────
story += H1("10 Part 2: cloud decision comparison")
story.append(P("Part 2 uses the Part 1 detector and asks whether higher-level AI makes better decisions than the "
               "local rules at junctions and ambiguous events. It is scheduled after the Part 1 core is complete "
               "(section 13) so the course requirements are never at risk."))
story += H2("Three decision modes")
story += table(["Attribute", "A Local rules", "B External AI API", "C Custom fusion API"], [
    ["Engine", "State machine rules", "Existing multimodal provider: the Azure OpenAI gpt-6.1-terra deployment that "
                                      "PiCar OS already uses", "Our fusion MLP on an Azure ML managed online endpoint [9]"],
    ["Inputs", "Tracks, sensors, mission state", "Junction images, tracks, sensor history, mission context",
     "Track and sensor features"],
    ["Training", "None; thresholds tuned on validation", "Provider; outside the project", "Ours, from scratch (section 9)"],
    ["Network", "Not needed", "Required", "Required"],
    ["Costs", "None", "Per request", "Serving hours while deployed, plus gateway"],
    ["Safety", "Same validator and safety layers", "Same validator and safety layers", "Same validator and safety layers"],
], [0.14, 0.24, 0.34, 0.28])
story += H2("API contract")
story += bullets([
    "A thin authenticated gateway (FastAPI on Azure App Service, POST /v1/decision) routes each request to mode B or "
    "C and keeps provider keys off the robot. The robot holds a revocable device credential only. [11]",
    "Request: request_id, mission_epoch, mode, target station, confirmed tracks with detector version, ultrasonic "
    "distance and validity, grayscale values, line state, event type; for mode B also the junction images.",
    "Response: matching request_id and mission_epoch, one allow-listed action, confidence, reason code, evidence "
    "references, model version, server time.",
    "Allowed actions only: FOLLOW_ROUTE, STOP, WAIT_AND_RECHECK, SCAN_LEFT, SCAN_RIGHT, REACQUIRE_ROUTE, ARRIVED, "
    "REQUEST_HELP. The cloud never sets speed, steering or motor timing.",
    "The Pi rejects late (over 3 s, measured with its monotonic clock), duplicate, wrong-epoch, malformed or "
    "disallowed responses. Mode changes happen only while stopped; no automatic fallback between modes during "
    "evaluation, so failures stay attributable.",
])
story += H2("Comparison method")
story.append(P("All three modes see identical frozen event packets recorded on the route (replay), then run live "
               "missions in randomised mode order under matched conditions. Measures: macro F1 and per-action recall "
               "against labeled safe actions, unsafe suggestions and local rejections, decision latency p50 and p95, "
               "timeout rate, mission success, and cost per mission. Replay ablations remove images, remove sensor "
               "fields, or replace the fusion model with rules. Test events are never used to tune prompts or models."))
story += H2("Azure resources and cost")
story.append(P("The Azure for Students subscription and resource group that PiCar OS already uses are sufficient. "
               "Mode B uses the existing gpt-6.1-terra deployment (picar-vla). Mode C needs an Azure ML workspace, a CPU "
               "endpoint (an MLP needs no GPU) and the gateway. Cost is estimated as serving hours × rate + API "
               "usage + storage and gateway, recorded per mission. Managed endpoints cost money while idle, so they "
               "are created only for test windows and deleted afterwards. [10] No paid resource is created before "
               "week 4."))

# ── 11 Evaluation ───────────────────────────────────────────────────
story += H1("11 Evaluation plan")
story += table(["Level", "Measures"], [
    ["Detector", "Per-class precision, recall, mAP@0.5 and mAP@0.5:0.95 for the float and the quantized model; PR "
                 "curves; class confusion; pedestrian recall for toy figures and people separately; failure cases."],
    ["Decisions over time", "False events per minute and missed events with and without the track filter, on the same "
                            "recordings; delay from an object appearing to a confirmed track."],
    ["Scenarios", "At least 10 trials each: toy pedestrian crosses, person steps onto the route, barrier placed and "
                  "removed, junction, arrival, empty route (no false stops). Success rate with denominators."],
    ["Decision modes", "Section 10: action quality, latency, timeouts, mission success and cost for modes A, B and C."],
    ["Mission and demo", "At least 9 successful deliveries out of 10 nominal trials in mode A, with no collisions, on "
                         "the tabletop route in demo-room conditions. A target to be measured, not a promise."],
    ["Runtime", "IMX500 inference rate, Pi CPU load and temperature compared with PiCar OS's CPU detector, "
                "detection-to-action latency."],
], [0.22, 0.78])
story.append(P("Repeated runs on the same route are not independent environments, so every figure is reported with "
               "its number of trials. Low collision counts on a tabletop route do not establish real-world safety."))

# ── 12 Constraints and risks ────────────────────────────────────────
story += H1("12 Constraints, limitations and risks")
story += H2("Known constraints")
story += bullets([
    "<b>Sensing:</b> one forward ultrasonic beam (about ±15°) and a camera with a limited field of view; nothing "
    "covers the sides or rear.",
    "<b>Quantization:</b> INT8 on the IMX500 costs some accuracy, especially on small, distant markers.",
    "<b>Scale:</b> toy figures and people differ hugely in size at car height; one class must cover both.",
    "<b>Data:</b> about 1,200 images of one toy-scale scene; the model will not generalise to unseen rooms.",
    "<b>Cloud:</b> modes B and C add latency and need network; they are advisory and never time-critical.",
    "<b>Safety:</b> an educational prototype on a toy car, not a certified system.",
])
story += H2("Risks")
story += table(["Risk", "Mitigation"], [
    ["Demo-room conditions differ from training data", "Record in the demo room from the start; dry run before the demo"],
    ["Too little data for small or rare classes", "Bootstrap from the gaps; report per-class results honestly"],
    ["Large quantization loss", "Own images as calibration set; choose the run by quantized mAP; report the gap"],
    ["IMX500 export or box-format errors", "End-to-end export in week 2; check box flags and RGB or BGR order"],
    ["No network in the demo room", "Mode A is offline; modes B and C shown from recorded replays"],
    ["Cloud cost or quota", "Endpoints only during test windows; budget alerts; delete after use"],
    ["Privacy of people in images", "Consent notes; no faces needed; images with faces are blurred before sharing"],
    ["Robot does not stop in time", "Calibrated stopping distance, 15 % speed, wheels-lifted tests, switch in reach"],
    ["Evaluation leakage", "Split by session, scene and person; freeze the test split; report all failed runs"],
    ["Time runs out", "Part 1 is complete by week 5; Part 2 shrinks to mode B only if needed"],
], [0.38, 0.62])

# ── 13 Plan and deliverables ────────────────────────────────────────
story += H1("13 Work plan, deliverables and presentation")
story.append(P("Eight weeks, mapped to the course deadline once it is confirmed. Weeks 1–5 complete Part 1 (the "
               "course project); Part 2 starts in week 4 in parallel and finishes in week 7."))
story += table(["Week", "Work", "Exit evidence"], [
    ["1", "Car setup and calibration; stock IMX500 model via Picamera2; props, markers, consent notes; demo-room "
          "photos", "Stock detector on the IMX500"],
    ["2", "Record and label the 400-image pilot; first YOLO11n fine-tune; export and run on the IMX500; measure its "
          "frame rate", "Own model running on the car"],
    ["3", "Bootstrap data; training grid; float vs quantized evaluation; PR curves and thresholds",
     "Versioned dataset, mAP table, thresholds"],
    ["4", "Track filter, state machine, desk mode, tabletop route, stopping distance. Part 2: gateway and mode B",
     "Mission in desk mode and on the route; mode B on a stopped car"],
    ["5", "Part 1 scenario trials and frozen test evaluation; record event sequences for Part 2",
     "Part 1 results; event dataset"],
    ["6", "Part 2: train the fusion model; deploy mode C; integrate all three modes", "Mission in each mode"],
    ["7", "Part 2: replay comparison, live missions, ablations, injected failures", "Comparison tables, cost report"],
    ["8", "Dry run in the demo room, presentation, AI tool statement, documentation, rehearsal", "Submission and demo"],
], [0.08, 0.62, 0.30])
story += H2("Deliverables (as listed in the course brief)")
story += bullets([
    "Trained model and deployment files for the IMX500: packerOut.zip, labels.txt and the .rpk package, plus the "
    "float checkpoint.",
    "Source code and documentation (GitHub or ZIP): IMX500 reader, track filter, state machine, logging, training "
    "and export scripts, dataset with YAML and split manifests; for Part 2 the gateway, fusion model and Azure "
    "serving package.",
    "Statement on AI tool use: which tools we used and for what. Every team member can explain the system and code.",
    "Presentation (PPT or PDF) as outlined below, and the system demo after a dry run in the demo room.",
])
story += H2("Presentation outline (the seven parts the brief requires)")
story += table(["Part", "Content"], [
    ["1 Motivation and concept", "Why a courier robot needs detection; the two-part concept and the system diagram"],
    ["2 Dataset and training setup", "Classes, props and people, recording plan, numbers per class, labeling, "
                                     "splits, training parameters"],
    ["3 Technical pipeline", "Training → INT8 → IMX500 package → Picamera2 → track filter → state machine → decision "
                             "mode → safety"],
    ["4 Evaluation and results", "Detector metrics, temporal-filter results, scenarios, the A/B/C comparison"],
    ["5 Float vs quantized and the threshold", "mAP table, PR curves with operating points, precision vs recall"],
    ["6 Constraints and limitations", "Sensing, quantization, scale, data, cloud, safety"],
    ["7 Improvements and outlook", "What we would do differently, based on the results"],
], [0.32, 0.68])

# ── 14 Responsible operation + references ───────────────────────────
story += H1("14 Responsible operation and references")
story += H2("People in the images")
story.append(P("Only team members who sign a short consent note appear as pedestrians. The car films from about "
               "10 cm high, so most images show legs and lower bodies; faces are not needed and are blurred in any "
               "image we share or submit. Images are stored in the team's private repository and deleted after "
               "grading unless every person agrees otherwise. Mode B sends junction images to the provider; the "
               "provider's retention terms are documented before use, and images containing people are not sent."))
story += H2("AI tool use and evidence")
story.append(P("We record which AI tools assisted coding, labeling, writing or debugging and what we checked "
               "ourselves; this record becomes the course's AI tool statement. Model and provider versions are "
               "stored with every result, and results are reported only when run logs support them. Credentials "
               "stay outside source control."))
story += H2("References")
refs = [
    ("SunFounder PiCar-X documentation", "Hardware, Python examples, ultrasonic sensing, line tracking, camera control.",
     "https://docs.sunfounder.com/projects/picar-x-v20/en/latest/"),
    ("SunFounder PiCar-X calibration", "Floor-line and cliff calibration procedure.",
     "https://docs.sunfounder.com/projects/picar-x-v20/en/latest/python/python_calibrate.html"),
    ("Raspberry Pi AI Camera documentation", "IMX500 on-sensor inference, imx500-package (.rpk), Picamera2 IMX500 helper.",
     "https://www.raspberrypi.com/documentation/accessories/ai-camera.html"),
    ("Ultralytics: Sony IMX500 export", "YOLOv8n and YOLO11n export with format=\"imx\", INT8 quantization, "
     "calibration data, output files.", "https://docs.ultralytics.com/integrations/sony-imx500/"),
    ("Sony Model Compression Toolkit", "Quantization library used for IMX500 export.",
     "https://github.com/sony/model_optimization"),
    ("ASE-M-2 project examples and requirements", "Course brief, Prof. Dr. Thomas Ewender, Winter Term 2026/27.",
     "docs/ASE_M100_project_work.pdf"),
    ("PiCar OS 1.0.0 documentation", "Software base on the same car: safety layers, hardware wrapper, calibration, Azure.",
     "docs/PiCar_OS_Documentation.pdf and docs/RESEARCH.md"),
    ("Kirillov et al., Segment Anything", "ICCV 2023; used for box proposals during labeling.",
     "https://arxiv.org/abs/2304.02643"),
    ("Microsoft Learn: managed online endpoints", "Deploying a custom model with scoring code (mode C).",
     "https://learn.microsoft.com/en-us/azure/machine-learning/how-to-deploy-managed-online-endpoints"),
    ("Microsoft Learn: online endpoint costs", "Costs of provisioned deployments and removing unused ones.",
     "https://learn.microsoft.com/en-us/azure/machine-learning/how-to-view-online-endpoints-costs?view=azureml-api-2"),
    ("Microsoft Learn: online endpoint authentication", "Key and token authentication for scoring.",
     "https://learn.microsoft.com/en-us/azure/machine-learning/how-to-authenticate-online-endpoint?view=azureml-api-2"),
]
for i, (t, d, u) in enumerate(refs, 1):
    story += [P(f"[{i}] {t}", "ref"), P(d, "small"), P(u, "url")]
story.append(Spacer(1, 6))
story.append(P("Parameter values are starting points chosen as described in section 9; the deployed values are the "
               "ones the tuning rules select on validation data, and the presentation reports both.", "small"))


def on_page(c, doc):
    c.saveState()
    c.setFont("Carlito-Bold", 8.5)
    c.setFillColor(INK)
    c.drawString(2.5 * cm, A4[1] - 1.5 * cm, "ROUTEGUARD  |  PROJECT PROPOSAL  ·  REVISION 4")
    c.setFont("Carlito", 8.5)
    c.drawString(2.5 * cm, 1.4 * cm, "ASE-M-2  |  Winter Term 2026/27")
    c.setFont("Carlito", 10)
    c.drawRightString(A4[0] - 2.5 * cm, 1.4 * cm, f"On-camera detection and cloud AI decisions    {doc.page}")
    c.restoreState()


doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2.5 * cm, rightMargin=2.5 * cm,
                        topMargin=2.1 * cm, bottomMargin=2.2 * cm,
                        title="AI Powered RouteGuard - Project Proposal (revision 4)",
                        author="RouteGuard team", subject="ASE-M-2 project proposal")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print(f"PDF written to {OUT}")
