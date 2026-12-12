# PrivacyGuard AI — Project Report

## 1. Abstract

PrivacyGuard AI is an on-device computer-vision prototype designed to reduce
visual privacy risks such as shoulder surfing. The application monitors a live
webcam stream, selects a primary face based on position and relative size, and
evaluates additional faces using head-direction and iris-position landmarks.
When a possible extra viewer remains above a configurable risk threshold, the
system activates a full-screen privacy shield. Temporal filtering reduces
false alarms caused by momentary detections. All frames are processed in
memory and are not stored or transmitted.

## 2. Problem statement

People frequently use laptops in classrooms, offices, cafés and public
transport. Sensitive messages, passwords, personal files and financial
information may be visible to nearby people. Physical privacy filters reduce
viewing angle but cannot understand context. The goal of this project is to
demonstrate a software-based, context-aware response using an ordinary webcam.

## 3. Objectives

- Detect multiple faces from a live webcam.
- Estimate whether an additional viewer is oriented toward the screen.
- Reduce false alarms using time-based confirmation.
- Hide the desktop when a possible risk persists.
- Keep processing local and avoid saving camera frames.
- Provide adjustable sensitivity and an emergency bypass.

## 4. Technology used

| Technology | Purpose |
| --- | --- |
| Python | Application logic and integration |
| OpenCV Contrib | Webcam capture, frame conversion and annotations |
| MediaPipe Face Landmarker | Face detection and 478-point face/iris landmarks |
| Tkinter | Desktop controls and full-screen privacy overlay |
| Pillow | Convert OpenCV images for Tkinter preview |
| `unittest` | Verify privacy trigger and release timing |

## 5. System workflow

```text
Webcam frame
     ↓
MediaPipe face landmarks
     ↓
Primary-face selection
     ↓
Extra-face head and iris scoring
     ↓
Time-smoothed privacy state machine
     ↓
Safe preview or full-screen privacy shield
```

## 6. Main modules

### Camera and interface

`main.py` controls the webcam, user interface, preview, event log and module
coordination.

### Attention detector

`privacyguard/detector.py` converts face landmarks into bounding boxes,
head-direction scores, gaze scores and a combined risk value.

### Risk engine

`privacyguard/risk_engine.py` requires risk to remain present before protection
starts. It also requires a stable safe view before protection ends.

### Privacy overlay

`privacyguard/overlay.py` creates a borderless, topmost window that spans the
virtual desktop. Pressing `Esc` activates a temporary emergency pause.

## 7. Proposed evaluation

Test in different lighting, face positions and crowd conditions. Record only
numeric outcomes, not participant images.

| Metric | How to calculate it |
| --- | --- |
| Detection rate | Correct peeping alerts ÷ peeping trials |
| False-alarm rate | Incorrect alerts ÷ safe trials |
| Response latency | Shield time − second-viewer appearance time |
| Release latency | Screen-return time − safe-condition start time |
| Processing rate | Analyzed frames per second |

Suggested scenarios:

1. One centred user.
2. Second viewer facing the screen.
3. Person walking behind without looking.
4. User briefly looking away.
5. Low light.
6. User wearing glasses.
7. Multiple monitors.

## 8. Expected limitations

The webcam cannot determine with certainty what a person is reading. Gaze
estimation from a standard RGB camera is approximate. The system does not
perform identity recognition; it treats the most central, relatively large
face as primary. A desktop overlay also lacks the protected privileges of an
operating-system or manufacturer implementation.

## 9. Future improvements

- Consent-based owner face enrolment and verification
- Better 3D head-pose estimation using `solvePnP`
- Personal gaze calibration
- Per-application redaction instead of a full-screen cover
- Windows session locking when the verified owner leaves
- GPU/NPU acceleration and adaptive frame rate
- Signed Windows installer and background tray mode
- Quantitative evaluation on a consented, diverse test group

## 10. Conclusion

PrivacyGuard AI demonstrates how on-device vision can turn a passive webcam
into a real-time privacy assistant. Its strongest design choices are local
processing, time-smoothed decisions, transparent risk wording and an emergency
pause. A production system would require identity verification, deeper
operating-system integration and broader evaluation.
