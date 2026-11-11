#!/usr/bin/env python3
"""Build PDF realign report for Abhishek (no HTML dependency).

Writes:
  outputs/pamap2/meetings/hand8_pure_realign/PAMAP2_hand8_realign_report.pdf
  docs/pamap2/PAMAP2_hand8_realign_report.pdf  (copy for git)
"""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

REPO = Path(__file__).resolve().parents[1]
GALLERY = REPO / "outputs/pamap2/meetings/hand8_pure_realign"
OUT_PDF = GALLERY / "PAMAP2_hand8_realign_report.pdf"
DOCS_PDF = REPO / "docs/pamap2/PAMAP2_hand8_realign_report.pdf"


class Report(FPDF):
    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, f"PAMAP2 hand/8-class realign · page {self.page_no()}", align="C")


def _ascii(text: str) -> str:
    return (
        text.replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00d7", "x")
        .replace("\u2248", "~")
    )


def _h(pdf: Report, text: str, size: int = 14) -> None:
    pdf.set_font("Helvetica", "B", size)
    pdf.set_text_color(20, 20, 20)
    pdf.multi_cell(0, size * 0.55, _ascii(text))
    pdf.ln(2)


def _p(pdf: Report, text: str, size: int = 10) -> None:
    pdf.set_font("Helvetica", "", size)
    pdf.set_text_color(30, 30, 30)
    pdf.multi_cell(0, 5, _ascii(text))
    pdf.ln(1)


def _bullet(pdf: Report, text: str) -> None:
    _p(pdf, f"- {text}")


def build() -> Path:
    GALLERY.mkdir(parents=True, exist_ok=True)
    pdf = Report(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    _h(pdf, "PAMAP2 cross-axial SNN — realign report", 16)
    _p(pdf, "To: Abhishek  |  From: Tom  |  Date: 2026-11-11")
    _p(
        pdf,
        "Purpose: confirm the stack matches your guidance (wrist IMU, 8-class keep-list, "
        "pure windows, persistent gravity pen) before any 5-fold. GIFs are in a separate zip.",
    )

    _h(pdf, "1. What changed (realign)")
    for line in [
        "Sensor: hand / wrist IMU (PAMAP2 cols 4–6, ±16 g), not chest.",
        "Classes: your activity_keep only — lying, sitting, standing, walking, ascending stairs, descending stairs, vacuum cleaning, ironing (K=8).",
        "Windows: pure 10 s windows only (as you confirmed).",
        "Encoder viz/model: persistent pen tip every sample so still frames keep the gravity coordinate (no disappearing dot).",
        "Deferred: full 5-fold / LOSO until this stack is stable; 30 Hz + deeper shared Conv next.",
    ]:
        _bullet(pdf, line)

    _h(pdf, "2. Performance scores after the update")
    _p(
        pdf,
        "Honest answer: there are not yet meaningful recognition scores on the realigned "
        "(hand / 8-class / pure) stack. We stopped the old chest×12-class train and only "
        "ran a wiring smoke of 3 optimizer steps on hand/8-class RAW — that is not a trained model.",
    )
    _p(pdf, "Smoke check only (NOT a performance claim):")
    for line in [
        "Setup: hand IMU, 8 classes, raw accel (g), pure windows, 3 Adam steps.",
        "Held-out subject 105 (capped eval): fixed-8 macro-F1 ≈ 0.017; walking F1 = 0.00.",
        "Interpretation: untrained / barely-started network; do not use these numbers as results.",
    ]:
        _bullet(pdf, line)

    _p(pdf, "Legacy numbers (OLD protocol — chest IMU, 12 classes — for context only, not after this update):")
    for line in [
        "Radial-log standing/loco checkpoint on held-out 105: fixed-12 macro-F1 ≈ 0.49 (walking F1 = 0; Nordic attractor).",
        "Earlier RAW Colab run on that same old chest/12-class setup: fixed-12 macro-F1 ≈ 0.67 on 105.",
        "Those figures are not comparable to the new 8-class wrist protocol until we finish a real train on it.",
    ]:
        _bullet(pdf, line)

    _p(
        pdf,
        "Data support after realign (pure hand windows): 1869 windows across subjects 101–108. "
        "Walking is scarce under pure+hand (hand NaNs); e.g. subject 105 has 3 walking windows vs ~29 on chest. "
        "Subject 109 has no keep-list activities in this Protocol cut.",
    )

    _h(pdf, '3. What “Raw Colab arm” means (plain English)')
    _p(
        pdf,
        "Sorry that phrase was jargon. Breaking it into three words:",
    )
    for line in [
        "Colab = Google Colab, the cloud notebook with an NVIDIA GPU where we ran one of the trainings.",
        "Arm = one side of a two-way A/B experiment (same model, same windows, same schedule; only one thing changes).",
        "Raw = feed the accelerometer to the encoder as plain g values (gravity kept), without the radial-log filter transform.",
    ]:
        _bullet(pdf, line)
    _p(
        pdf,
        "So “Raw Colab arm” = the Colab-trained copy of our SNN that used raw acceleration. "
        "The other arm used radial-log preprocessing instead. Same architecture; preprocess was the only intentional difference. "
        "It is not a different model family, and it was on the old chest / 12-class setup — not the new wrist / 8-class realign.",
    )

    _h(pdf, "4. Window / gallery status")
    for line in [
        "Pure 10 s windows: yes (Abhishek-approved).",
        "Gallery: separate X/Y/Z accel charts + B&W plane GIFs per activity (subject 105 examples).",
        "Still activities (lying/sitting/standing): occupancy lit every frame (persistent tip).",
        "PDF is the main report; GIFs ship in a separate zip so inboxes that block HTML still work.",
    ]:
        _bullet(pdf, line)

    # Figures
    pdf.add_page()
    _h(pdf, "5. Example figures (subject 105)")
    standing = GALLERY / "axis_xyz" / "s105_standing_X.png"
    walking = GALLERY / "axis_xyz" / "s105_walking_X.png"
    if standing.is_file():
        _p(pdf, "Standing — hand accel X (gravity retained; same 10 s window as the plane GIF):")
        pdf.image(str(standing), w=180)
        pdf.ln(3)
    if walking.is_file():
        _p(pdf, "Walking — hand accel X:")
        pdf.image(str(walking), w=180)
        pdf.ln(3)

    _h(pdf, "6. Next steps")
    for line in [
        "Train a real hand / 8-class / pure RAW run (not a 3-step smoke) and report fixed-8 macro-F1 + per-class F1 on held-out 105.",
        "Then 30 Hz resample + multi-layer shared Conv, still before 5-fold.",
        "Only after that: 5-fold / LOSO under the locked realign protocol.",
    ]:
        _bullet(pdf, line)

    _p(pdf, "Best regards, Tom")

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT_PDF))
    DOCS_PDF.parent.mkdir(parents=True, exist_ok=True)
    DOCS_PDF.write_bytes(OUT_PDF.read_bytes())
    return OUT_PDF


if __name__ == "__main__":
    path = build()
    print(path, "bytes", path.stat().st_size)
