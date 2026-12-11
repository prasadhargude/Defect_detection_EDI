# Shield Sight Quality Platform

# AI HEAT SHIELD INSPECTION SYSTEM

## Complete UI/UX + Frontend Development Prompt

Build a production-quality, industrial-grade web application for an **AI-powered automated visual inspection system for automotive heat shields manufactured by Fitwel Gasket**.

The application is a software dashboard connected to a computer-vision inspection station. It should allow operators, quality engineers, production managers, and administrators to inspect heat-shield components, visualize AI-detected defects, review inspection results, manage parts and inspection configurations, analyze defect trends, and generate inspection reports.

This is NOT a generic SaaS dashboard.

The design should look like a **modern Industrial AI / Manufacturing Quality Control system**, inspired by real factory HMI/SCADA/vision-inspection interfaces while remaining modern, clean, responsive, and easy to use.

---

# 1. PROJECT CONTEXT

The physical system consists conceptually of:

Camera
→ Controlled lighting
→ Fixed fixture/jig
→ Heat-shield component
→ Image acquisition
→ Image preprocessing/calibration
→ Geometry inspection
→ AI anomaly detection
→ Known defect detection
→ Decision fusion
→ PASS / FAIL / REVIEW
→ Database
→ Dashboard
→ Inspection report

The frontend should represent this complete workflow.

The system uses three inspection techniques:

### A. GEOMETRIC INSPECTION

Technology:

* OpenCV
* Reference image/template
* CAD-derived inspection information where available

Used for:

* Hole presence
* Hole position
* Hole count
* Outer contour
* Orientation
* Feature position
* Dimensional checks
* Geometric deformation
* Required mounting features

### B. ANOMALY DETECTION

Technology:

* PatchCore / Anomalib

Used primarily for:

* Unknown defects
* Unexpected surface abnormalities
* Scratches
* unusual surface patterns
* dents
* stains
* abnormal regions not explicitly represented in the supervised defect dataset

The anomaly model primarily learns from GOOD/DEFECT-FREE parts.

### C. KNOWN DEFECT DETECTION

Technology:

* YOLO11 / lightweight YOLO model

Used for known labeled defects such as:

* Scratch
* Dent
* Crack
* Burr
* Missing clip
* Surface damage
* Other defect classes defined by Fitwel

IMPORTANT:
Do not hard-code these as the final industrial defect list. The UI must make defect classes configurable because the final defect specifications will come from Fitwel Gasket.

---

# 2. PRIMARY UI GOAL

The operator should be able to:

1. Select or automatically identify a heat-shield part.
2. Start an inspection.
3. See the camera/image being inspected.
4. See geometry inspection results.
5. See anomaly detection results.
6. See known defect detection results.
7. See the final fused decision.
8. See exactly WHY the part passed, failed, or requires review.
9. See defect locations highlighted on the image.
10. Review uncertain inspections.
11. Save inspection results.
12. Search inspection history.
13. View analytics.
14. Generate inspection reports.

The UI must communicate information extremely quickly.

A factory operator should understand the result within 1–2 seconds.

---

# 3. DESIGN LANGUAGE

Use an industrial visual language.

The interface should feel:

* Professional
* Technical
* Reliable
* High precision
* Modern
* Clean
* Industrial
* Data-driven

Avoid:

* flashy gradients
* excessive glassmorphism
* cartoon illustrations
* unnecessary animations
* huge rounded cards
* excessive whitespace
* consumer-app styling

Use:

* dark industrial dashboard as the primary theme
* high-contrast typography
* subtle borders
* compact information panels
* technical data tables
* clear status indicators
* inspection imagery as the visual focus

Use color semantically:

GREEN:
PASS / healthy / normal

RED:
FAIL / critical defect

AMBER:
REVIEW / warning / uncertainty

BLUE:
Information / active system state

GRAY:
Inactive / disabled / secondary information

Do not use color as the only indicator. Always pair status colors with text/icons.

---

# 4. APPLICATION LAYOUT

Create a persistent application shell.

Desktop-first because this will primarily run on an industrial PC/monitor.

Layout:

---

## | LOGO | FITWEL AI INSPECTION | System Status       |

| Sidebar |                                         |
|         |                                         |
| Dashboard / Main Content                          |
|         |                                         |
|         |                                         |
-----------------------------------------------------

LEFT SIDEBAR:

1. Dashboard
2. Live Inspection
3. Inspection History
4. Analytics
5. Parts
6. Defect Library
7. Inspection Configurations
8. AI Models
9. Dataset / Training
10. Reports
11. System Health
12. Settings

Bottom of sidebar:

* Current user
* Role
* Logout

---

# 5. TOP BAR

The top bar should contain:

LEFT:

Fitwel Gasket logo/name

"AI HEAT SHIELD INSPECTION"

CENTER/RIGHT:

System status:

● SYSTEM ONLINE

Camera status:

● CAMERA CONNECTED

AI status:

● AI ENGINE READY

Current part:

HS-001

Current model version:

v1.4.2

Current time.

Include a notification icon.

---

# 6. DASHBOARD SCREEN

Create a high-quality industrial overview dashboard.

Header:

"Inspection Overview"

Subheading:

"Real-time quality monitoring for automotive heat-shield components"

Top KPI cards:

TOTAL INSPECTED
1,250

PASSED
1,194

FAILED
56

REVIEW REQUIRED
12

PASS RATE
95.52%

AVERAGE INSPECTION TIME
0.48 s

These should be realistic demo values but clearly marked as mock/demo data.

Do not imply these are actual Fitwel production statistics.

---

## Dashboard main sections

### SECTION 1 — Live Inspection Status

Large card:

"Current Inspection"

Show a large heat-shield image.

Include overlay bounding boxes and inspection regions.

Example:

[Heat Shield Image]

Overlay:

* green boxes for passed geometry regions
* red box around detected defect
* amber region for uncertain anomaly

Below image:

Part:
HS-001

Inspection ID:
INS-2026-000124

Result:
FAIL

Defect:
SCRATCH

Confidence:
97.3%

Anomaly Score:
0.91

Geometry:
PASS

---

### SECTION 2 — Inspection Pipeline

Create a visual pipeline:

IMAGE CAPTURE
↓
PREPROCESSING
↓
GEOMETRY
↓
PATCHCORE
↓
YOLO
↓
FUSION
↓
FINAL RESULT

Each stage should have status:

✓ Complete
✓ Complete
✓ Complete
✓ Complete
✓ Complete
✓ Complete
✕

The pipeline should visually communicate processing progress during a live inspection.

---

### SECTION 3 — Defect Distribution

Create a chart:

Scratch
32%

Dent
21%

Burr
18%

Crack
9%

Missing Feature
8%

Other
12%

Use realistic demo values only.

---

### SECTION 4 — Recent Inspections

Table:

Inspection ID
Part Number
Time
Result
Defect
Confidence
Inspection Time
Operator

Rows should be clickable.

---

# 7. LIVE INSPECTION SCREEN

This is the most important screen.

It should look like a professional industrial vision-inspection interface.

Header:

"LIVE INSPECTION"

Top controls:

PART:
[HS-001 ▼]

CAMERA:
[Camera 01 ▼]

INSPECTION MODE:
[AUTOMATIC]

Buttons:

[START INSPECTION]

[STOP]

[RESET]

---

## Main camera area

Large image viewer occupying approximately 60–70% of screen.

Show heat shield.

Controls:

* Zoom
* Fit image
* Pan
* Reset view
* Toggle overlays
* Toggle anomaly heatmap
* Toggle geometry regions
* Toggle YOLO boxes

---

# 8. IMAGE OVERLAYS

The image viewer should support multiple visualization layers.

### Layer 1 — Original Image

Raw captured image.

### Layer 2 — Geometry Overlay

Show:

* expected holes
* detected holes
* reference contour
* measured points
* inspection ROIs

### Layer 3 — YOLO Detection

Show bounding boxes.

Example:

SCRATCH
97.3%

### Layer 4 — PatchCore Heatmap

Show anomaly heatmap.

The user should be able to toggle:

"Show Anomaly Heatmap"

### Layer 5 — Final Inspection Overlay

Show all critical failed areas.

---

# 9. RIGHT-SIDE INSPECTION PANEL

Show:

## FINAL RESULT

Large:

FAIL

Below:

"1 defect detected"

Then:

### Geometry Inspection

Status:
PASS

Checks:

✓ Hole count
✓ Hole position
✓ Outer contour
✓ Orientation
✓ Mounting features

---

### Anomaly Detection

Status:
ANOMALY DETECTED

Anomaly score:
0.91

Threshold:
0.75

Status:
FAIL

---

### YOLO Detection

Defect:
Scratch

Confidence:
97.3%

Severity:
Moderate

---

# 10. DECISION FUSION

Create a dedicated section:

"Decision Fusion"

Show:

Geometry:
PASS

PatchCore:
FAIL

YOLO:
FAIL

Final:
FAIL

Use a clear visual explanation:

"Final decision: FAIL because a surface anomaly was detected and classified as a scratch."

Do not make this a black-box result.

The operator must understand why the system rejected the component.

---

# 11. PASS SCREEN

When a part passes:

Large green status:

✓ PASS

Text:

"All configured inspection criteria satisfied."

Show:

Geometry:
PASS

Surface:
PASS

Known Defects:
NONE

Anomaly:
NORMAL

Confidence:
99.1%

Inspection Time:
0.42 sec

Button:

[SAVE INSPECTION]

---

# 12. FAIL SCREEN

Large red status:

✕

FAIL

Show:

"Defect detected"

Defect:

SCRATCH

Confidence:

97.3%

Severity:

MODERATE

Location:

Upper-right surface

Include image with red highlighted defect.

Buttons:

[VIEW DETAILS]

[MARK FOR REVIEW]

[GENERATE REPORT]

---

# 13. REVIEW SCREEN

This is an important feature.

If the AI is uncertain:

Large amber status:

⚠ REVIEW REQUIRED

Example:

YOLO confidence:
58%

PatchCore anomaly:
0.61

Geometry:
PASS

Message:

"AI confidence is below the automatic decision threshold. Human verification required."

Buttons:

[ACCEPT AS PASS]

[CONFIRM DEFECT]

[REINSPECT]

The operator can enter:

Review reason

and submit.

This data should be stored for future model improvement.

---

# 14. INSPECTION HISTORY

Create a complete inspection history screen.

Filters:

* Date
* Part number
* Result
* Defect type
* Operator
* Batch
* Model version

Search:

"Search inspection ID / part number"

Table:

Inspection ID
Part
Date/Time
Result
Defect
Confidence
Anomaly Score
Operator
Action

Use status badges.

Clicking a row opens detailed inspection results.

---

# 15. INSPECTION DETAIL PAGE

Show:

Inspection ID

Part number

Batch

Timestamp

Operator

Model version

Camera

Inspection duration

Then:

Large captured image.

Tabs:

1. Original
2. Geometry
3. YOLO
4. PatchCore
5. Final Result

---

## Inspection breakdown

### Geometry

Hole count:
6 / 6

Hole position:
PASS

Contour:
PASS

Dimensions:
PASS

### PatchCore

Anomaly score:
0.91

Threshold:
0.75

Result:
FAIL

### YOLO

Scratch:
97.3%

Location:
Upper-right

Severity:
Moderate

### Final

FAIL

Reason:
Surface scratch detected.

---

# 16. PART MANAGEMENT

Create a "Parts" module.

Display all configured heat shields.

Card/table:

Part Number
Part Name
Material
Thickness
Status
Inspection Profile
Model Version
Last Updated

Example:

HS-001
Heat Shield A
Stainless Steel
1.2 mm
ACTIVE

HS-002
Heat Shield B
Aluminum
0.8 mm
ACTIVE

Again, these are demo examples only.

---

# 17. PART DETAIL

Clicking a part should open:

Part Number

Part Name

Reference image

CAD/reference file

Material

Thickness

Dimensions

Tolerance

Status

---

## Inspection Configuration

Show:

Required holes

Expected hole coordinates

Allowed tolerance

Required mounting features

Required clips

Geometry rules

Surface inspection enabled

YOLO defect classes

PatchCore threshold

Decision threshold

Review threshold

This should make it obvious that the system supports **multiple heat-shield variants through configuration**.

---

# 18. DEFECT LIBRARY

Create a defect management interface.

Defect cards:

SCRATCH
Surface defect

DENT
Surface deformation

CRACK
Structural defect

BURR
Edge defect

MISSING FEATURE
Geometric/assembly defect

Each defect should show:

Description

Severity

Detection method:

YOLO

PatchCore

Geometry

or multiple methods.

Important:

The defect list must be configurable.

Do not imply that these are officially Fitwel-approved defect categories until they are confirmed.

---

# 19. ANALYTICS PAGE

Create an industrial quality analytics dashboard.

KPI:

Total inspections

Pass rate

Fail rate

Review rate

Average inspection time

Defects per 1,000 parts

---

## Charts

### Defects over time

Line chart.

### Defect distribution

Bar chart.

### Pass vs Fail

Donut chart.

### Part-wise failure rate

Bar chart.

### Batch-wise quality

Chart.

### Top defect categories

Ranking.

---

# 20. QUALITY TREND ANALYSIS

Create a section:

"Quality Trend"

Show:

Date
Inspections
Failures
Failure Rate

Allow date range:

Today

7 Days

30 Days

Custom

---

# 21. BATCH ANALYSIS

Allow users to select a batch.

Show:

Batch ID

Production date

Total parts

Passed

Failed

Defect rate

Most common defect

Average inspection time

This is important for manufacturing analytics.

---

# 22. AI MODELS PAGE

Create an "AI Models" section.

Show three models:

### GEOMETRY ENGINE

Technology:
OpenCV

Purpose:
Dimensional and geometric inspection

Status:
ACTIVE

Version:
1.2

---

### ANOMALY MODEL

Technology:
PatchCore

Purpose:
Unknown surface anomaly detection

Status:
ACTIVE

Version:
1.4

Training images:
500 GOOD

---

### DEFECT DETECTOR

Technology:
YOLO11

Purpose:
Known defect detection

Status:
ACTIVE

Version:
2.1

Classes:
Scratch
Dent
Crack
Burr

Again, all values are mock demo values.

---

# 23. MODEL PERFORMANCE

Show:

Precision

Recall

F1 Score

mAP@50

mAP@50–95

AUROC

False Acceptance Rate

False Rejection Rate

Average inference time

Use charts showing model performance.

Clearly label these as model evaluation metrics, not production guarantees.

---

# 24. DATASET MANAGEMENT

Create a dataset page.

Sections:

GOOD SAMPLES

DEFECTIVE SAMPLES

REVIEWED SAMPLES

UNKNOWN ANOMALIES

---

## Dataset statistics

Total images

Good

Defective

Annotated

Unannotated

Reviewed

Training

Validation

Test

---

## Dataset classes

Show:

Scratch — 125

Dent — 82

Crack — 24

Burr — 140

etc.

Use configurable demo data.

---

# 25. ACTIVE LEARNING

Create an important page called:

"Review Queue"

This contains uncertain AI predictions.

Table:

Image

Part

Prediction

Confidence

Anomaly Score

Status

Action

Example:

Image:
Heat shield

Prediction:
Scratch

Confidence:
58%

Anomaly:
0.61

Status:
REVIEW REQUIRED

Buttons:

[PASS]

[DEFECT]

[VIEW]

When the operator confirms a defect, show:

"Added to reviewed dataset"

This represents the continuous-learning workflow.

IMPORTANT:
The UI should NOT pretend that clicking this button automatically retrains the model. It should represent the reviewed sample being added to a retraining dataset unless an actual retraining backend exists.

---

# 26. REPORTS

Create report generation interface.

Filters:

Part

Batch

Date range

Result

Defect

Operator

Buttons:

[GENERATE REPORT]

[EXPORT PDF]

[EXPORT CSV]

---

# 27. REPORT CONTENT

A generated report should contain:

Fitwel AI Inspection System

Inspection summary

Part details

Inspection date

Batch

Result

Inspection image

Defect location

Geometry results

YOLO results

PatchCore results

Decision fusion

Operator review

Model versions

Inspection time

---

# 28. SYSTEM HEALTH

Create an industrial system-health screen.

Show:

Camera:

CONNECTED

Lighting:

ACTIVE

AI Engine:

READY

Backend:

ONLINE

Database:

CONNECTED

Storage:

78%

CPU:

42%

Memory:

61%

GPU:

67%

API:

ONLINE

Use green/amber/red status indicators.

---

# 29. CAMERA STATUS

Create camera monitoring card:

Camera 01

Status:
CONNECTED

Resolution:
1920 × 1080

FPS:
30

Last frame:
0.2 sec ago

Exposure:
Auto/Manual

Brightness:
Normal

Allow configuration controls where appropriate.

---

# 30. SETTINGS

Settings sections:

### Inspection

Default part

Inspection mode

Auto inspection

Review threshold

Fail threshold

### Camera

Resolution

Exposure

FPS

Camera selection

### AI

YOLO threshold

PatchCore threshold

Model version

### Notifications

Failure alerts

Review alerts

System alerts

### Users

User management

Roles

Permissions

---

# 31. USER ROLES

Create role-based UI.

### OPERATOR

Can:

* Run inspection
* View results
* Review uncertain cases
* View basic history

### QUALITY ENGINEER

Can:

* Configure inspections
* View analytics
* Manage defects
* Review model performance
* Generate reports

### ADMIN

Can:

* Manage users
* Manage models
* Configure system
* Manage hardware
* Access all settings

---

# 32. NOTIFICATION SYSTEM

Notifications should include:

"Inspection failed"

"Review required"

"Camera disconnected"

"AI engine unavailable"

"Storage low"

"Model update available"

Use a notification drawer.

---

# 33. MOBILE RESPONSIVENESS

The primary interface is desktop/industrial monitor.

However, the dashboard and analytics should remain responsive for:

* laptop
* tablet
* mobile

The Live Inspection interface should prioritize desktop.

---

# 34. COMPONENT LIBRARY

Build reusable components:

* StatusBadge
* InspectionStatus
* DefectBadge
* ConfidenceBar
* AnomalyScore
* InspectionPipeline
* CameraViewer
* HeatmapOverlay
* BoundingBoxOverlay
* GeometryResult
* DefectCard
* KPI Card
* DataTable
* FilterBar
* DatePicker
* ChartCard
* ModelCard
* PartCard
* ReportCard
* ReviewPanel
* NotificationDrawer
* SystemHealthCard

---

# 35. IMPORTANT IMAGE VIEWER

The image viewer is a core component.

It must support:

* zoom
* pan
* reset
* overlay toggles
* defect bounding boxes
* anomaly heatmap
* geometry markers
* reference overlay
* side-by-side comparison

Add an optional comparison mode:

LEFT:
Reference/golden heat shield

RIGHT:
Captured heat shield

OR:

LEFT:
Original

RIGHT:
AI result

This is particularly useful for demonstrating geometry differences.

---

# 36. REFERENCE / CAD COMPARISON UI

Create a page:

"Reference Inspection"

Show:

REFERENCE

vs

CURRENT IMAGE

Overlay:

Expected contour

Actual contour

Expected holes

Detected holes

Deviation

The interface should clearly identify:

PASS

or

FAIL

---

# 37. DEMO MODE

Create a demo mode for presentations.

The demo should contain predefined examples:

### Demo 1

Good heat shield

Result:
PASS

### Demo 2

Scratch

Result:
FAIL

### Demo 3

Missing hole

Result:
FAIL

### Demo 4

Unknown anomaly

Result:
REVIEW / FAIL

### Demo 5

Geometry deformation

Result:
FAIL

The user should be able to switch between them.

This is extremely useful for the final project demonstration.

---

# 38. REAL-TIME INSPECTION ANIMATION

During inspection show:

1. Capturing image
2. Preprocessing
3. Geometry analysis
4. PatchCore analysis
5. YOLO analysis
6. Decision fusion
7. Final result

Example:

"Analyzing geometry..."

"Running anomaly detection..."

"Running defect detector..."

"Combining inspection results..."

"Inspection complete."

Keep animations subtle and fast.

---

# 39. ERROR STATES

Design proper states for:

### Camera disconnected

"Camera unavailable. Check physical connection."

### AI unavailable

"AI inspection engine unavailable."

### No part detected

"No heat shield detected in inspection region."

### Wrong part

"Unexpected component detected."

### Low confidence

"Manual review required."

### Image quality problem

"Insufficient image quality. Reposition component or check lighting."

### Backend unavailable

"Unable to save inspection."

Do not show technical stack traces to operators.

---

# 40. IMPORTANT INDUSTRIAL SAFETY PRINCIPLE

The UI should NOT claim:

"AI guarantees product safety."

Instead, use:

"Inspection result based on configured inspection criteria."

The system is an inspection aid and must operate according to Fitwel's validated quality specifications.

---

# 41. MOCK DATA

Until the backend is connected, create realistic mock data.

Include:

* multiple heat-shield part numbers
* good inspections
* failed inspections
* review cases
* different defect types
* batches
* operators
* model versions

Clearly structure the frontend so mock data can later be replaced with API calls.

Do NOT hard-code data throughout components.

Create a centralized mock data layer.

---

# 42. API-READY ARCHITECTURE

Design the frontend so it can later connect to FastAPI.

Example endpoints:

GET /api/dashboard

GET /api/parts

GET /api/parts/{partId}

POST /api/inspection/start

POST /api/inspection/{id}/result

GET /api/inspections

GET /api/inspections/{id}

GET /api/analytics

GET /api/models

GET /api/defects

GET /api/review-queue

POST /api/review/{id}

POST /api/reports/generate

GET /api/system-health

The frontend should use a service/API layer rather than calling APIs directly from every UI component.

---

# 43. TECHNOLOGY REQUIREMENTS

Use:

Frontend:

* Next.js
* TypeScript
* Tailwind CSS

UI:

* shadcn/ui or equivalent reusable component system
* Lucide icons

Charts:

* Recharts or another lightweight chart library

Backend-ready:

* REST API architecture

Do not create a fake backend unless explicitly required.

Use clean TypeScript types/interfaces for:

Part
Inspection
Defect
InspectionResult
GeometryResult
AnomalyResult
YOLOResult
Model
Batch
ReviewCase
SystemHealth

---

# 44. IMPORTANT DATA TYPES

Define interfaces conceptually similar to:

Inspection:

* id
* partId
* batchId
* timestamp
* operator
* result
* inspectionTime
* imageUrl
* modelVersion

GeometryResult:

* result
* holeCount
* expectedHoleCount
* dimensionalChecks
* contourScore
* orientation
* failedRegions

AnomalyResult:

* score
* threshold
* result
* heatmapUrl

DefectResult:

* class
* confidence
* boundingBox
* severity
* location

FusionResult:

* geometryStatus
* anomalyStatus
* defectStatus
* finalStatus
* reason

---

# 45. VISUAL STYLE DETAILS

Use a dark industrial theme.

Background:
dark charcoal/navy

Cards:
slightly lighter dark surface

Borders:
subtle gray

Text:
high contrast

Status:

PASS → green

FAIL → red

REVIEW → amber

INFORMATION → blue

Use monospace or semi-monospace typography selectively for:

* inspection IDs
* timestamps
* model versions
* numerical measurements

Main headings should use a modern sans-serif font.

---

# 46. UX PRINCIPLES

The UI should prioritize:

1. Current inspection result
2. Defect location
3. Reason for result
4. Confidence/anomaly information
5. Inspection details
6. Historical information

The operator should NOT have to navigate through multiple screens to discover why a part failed.

---

# 47. DO NOT OVERDESIGN

This is an industrial application.

Avoid:

* excessive gradients
* excessive rounded cards
* huge decorative illustrations
* unnecessary animations
* social-media style UI
* fake AI sparkles
* meaningless 3D graphics

The heat-shield inspection image should be the primary visual element.

---

# 48. LANDING / LOGIN

Create a professional login page.

Title:

FITWEL

AI HEAT SHIELD INSPECTION

Subtitle:

"Intelligent Visual Quality Inspection"

Fields:

Username

Password

Role

Login button

Small system status:

"Inspection Server Online"

---

# 49. SIDEBAR NAVIGATION

Use icons:

Dashboard → LayoutDashboard

Live Inspection → ScanLine

History → History

Analytics → BarChart3

Parts → Boxes

Defects → TriangleAlert

AI Models → BrainCircuit

Dataset → Database

Reports → FileText

System Health → Activity

Settings → Settings

---

# 50. FINAL PRODUCT EXPERIENCE

The application should feel like:

"An industrial AI quality-control operating system."

Not:

"A college project dashboard."

When a user opens it, they should immediately understand:

WHAT PART IS BEING INSPECTED?

WHAT DID THE CAMERA SEE?

WHAT DID THE AI FIND?

WHY DID IT PASS OR FAIL?

HOW CONFIDENT IS THE RESULT?

WHAT SHOULD THE OPERATOR DO?

---

# 51. MOST IMPORTANT IMPLEMENTATION RULE

The frontend must be designed around the following actual system architecture:

CAMERA
→ IMAGE
→ PREPROCESSING
→ GEOMETRY
→ PATCHCORE
→ YOLO
→ FUSION
→ PASS/FAIL/REVIEW
→ DATABASE
→ DASHBOARD

Do not create UI functionality that implies a model exists when it has not been implemented.

For example:

If actual model training/retraining is not connected, the "Retrain Model" button should either be disabled or clearly indicate that it schedules a training job rather than pretending the model has instantly retrained.

---

# 52. FINAL DELIVERABLE

Generate a complete, polished frontend prototype containing:

1. Login
2. Dashboard
3. Live Inspection
4. Inspection Result
5. Inspection History
6. Inspection Detail
7. Parts
8. Part Configuration
9. Defect Library
10. Analytics
11. AI Models
12. Dataset
13. Review Queue / Active Learning
14. Reports
15. System Health
16. Settings
17. Demo Mode

All pages must share the same navigation, design system, typography, colors, components, and data model.

The application must be fully navigable.

Use realistic mock data and inspection images/placeholders for the prototype, but clearly separate mock data from future real API data.

Make the interface visually impressive enough for an engineering project demonstration while maintaining the seriousness and usability of a real manufacturing quality-inspection system.

The central visual focus of the application should always be the **heat-shield inspection image and its AI-generated inspection results**.

The final result should communicate:

**"This is a real industrial AI inspection platform capable of integrating camera-based geometric inspection, anomaly detection, known-defect detection, explainable decision fusion, human review, traceability, and quality analytics."**
# Fitwel AI Heat Shield Inspection — Frontend Prototype

A complete, navigable industrial inspection dashboard with a dark HMI-style design system, mock data layer, and an API-ready service boundary so a FastAPI backend can be plugged in later.

Note on stack: this project runs on TanStack Start (React 19 + TypeScript + Tailwind v4 + shadcn/ui + Lucide + Recharts), not Next.js. Everything requested maps 1:1; only the routing/metadata syntax differs.

No backend is created — all data comes from a centralized mock layer behind a service API.

## Design system

- Dark industrial theme: charcoal-navy background, slightly lighter card surfaces, subtle gray borders, high-contrast text, compact panels, small radii.
- Semantic status tokens: PASS green, FAIL red, REVIEW amber, INFO blue, INACTIVE gray. Status always paired with icon + text label.
- Sans-serif for headings/UI; monospace for inspection IDs, timestamps, model versions, scores and measurements.
- No gradients, glassmorphism, decorative illustrations, or gratuitous motion. The inspection image is the visual focus.

## App shell

- Top bar: Fitwel mark + "AI HEAT SHIELD INSPECTION", system/camera/AI status dots, current part, model version, clock, notification drawer trigger.
- Left sidebar with the 12 sections and specified Lucide icons; user + role + logout pinned at the bottom.
- Role switcher (Operator / Quality Engineer / Admin) gates nav items and destructive actions client-side.
- Desktop-first; dashboard, analytics, history, parts and settings stay responsive down to mobile. Live Inspection is desktop-optimized with a small-screen notice.

## Screens

1. Login — Fitwel branding, username/password/role, "Inspection Server Online" status line.
2. Dashboard — KPI row (total, passed, failed, review, pass rate, avg time), Current Inspection card with overlaid image, pipeline strip, defect distribution chart, recent inspections table with clickable rows.
3. Live Inspection — part/camera/mode selectors, START/STOP/RESET, large image viewer (~65% width), overlay toggles, right-side result panel (final result, geometry checks, anomaly score vs threshold, YOLO detection) and a Decision Fusion block with a plain-language reason sentence.
4. Result states — PASS, FAIL and REVIEW REQUIRED variants of the result panel with their own actions (Save, View Details / Mark for Review / Generate Report, Accept as Pass / Confirm Defect / Reinspect + review-reason input).
5. Inspection History — filter bar (date, part, result, defect, operator, batch, model version) + search + badge table.
6. Inspection Detail — metadata header, image with tabs Original / Geometry / YOLO / PatchCore / Final, and per-stage breakdown.
7. Parts + Part Detail — list/cards and a detail page with reference image, material specs, and a full Inspection Configuration panel (hole rules, tolerances, mounting features, thresholds) showing multi-variant support.
8. Defect Library — configurable defect cards with description, severity, detection method(s), add/edit dialogs; explicit note that classes are provisional pending Fitwel confirmation.
9. Analytics — KPIs, defects-over-time line, defect distribution bar, pass/fail donut, part-wise failure bar, batch quality chart, top-defect ranking, Quality Trend table with Today/7d/30d/Custom, and Batch Analysis panel.
10. AI Models — Geometry Engine / Anomaly Model / Defect Detector cards plus a Model Performance section (precision, recall, F1, mAP@50, mAP@50-95, AUROC, FAR, FRR, inference time) labelled as evaluation metrics.
11. Dataset — sample categories, dataset statistics, per-class counts, split breakdown.
12. Review Queue — uncertain predictions table with PASS / DEFECT / VIEW actions; confirming adds the sample to the retraining dataset (never claims instant retraining; retrain action clearly schedules a job or is disabled).
13. Reports — filters, generate, and a report preview containing the full specified content; export buttons produce a CSV and a print-friendly PDF view.
14. System Health — subsystem status grid, resource gauges (storage/CPU/memory/GPU), and a Camera 01 monitoring card with resolution, FPS, last frame, exposure, brightness.
15. Settings — Inspection, Camera, AI, Notifications, Users sections.
16. Reference Inspection — side-by-side reference vs current with expected/actual contour and hole overlays and deviation readout.
17. Demo Mode — switch between the 5 predefined scenarios (good, scratch, missing hole, unknown anomaly, geometry deformation) which drive the Live Inspection screen.

## Behaviour

- Inspection run animates through the 7 pipeline stages with short status text, then lands on PASS/FAIL/REVIEW from the selected demo scenario.
- Error states rendered as operator-friendly panels for camera disconnected, AI unavailable, no part detected, wrong part, low confidence, image quality, backend unavailable — no stack traces.
- Notification drawer with the specified alert types.
- Wording avoids safety guarantees: results are stated as "based on configured inspection criteria". A visible "Demo data" marker makes clear the figures are not real Fitwel production statistics.

## Technical notes

- `src/types/inspection.ts` — Part, Inspection, Defect, InspectionResult, GeometryResult, AnomalyResult, DefectResult/YOLOResult, FusionResult, Model, Batch, ReviewCase, SystemHealth.
- `src/mocks/*` — centralized mock fixtures (parts, inspections, batches, operators, defects, models, dataset, health). No inline data in components.
- `src/services/api.ts` — async functions mirroring the listed REST endpoints, currently resolving from mocks; swapping in `fetch` later touches only this file. Consumed via TanStack Query.
- Reusable components in `src/components/inspection/` and `src/components/ui-industrial/`: StatusBadge, InspectionStatus, DefectBadge, ConfidenceBar, AnomalyScore, InspectionPipeline, CameraViewer (zoom/pan/reset/overlay toggles/compare mode), HeatmapOverlay, BoundingBoxOverlay, GeometryResult, DefectCard, KpiCard, DataTable, FilterBar, ChartCard, ModelCard, PartCard, ReportCard, ReviewPanel, NotificationDrawer, SystemHealthCard.
- Overlays are SVG/canvas layers positioned over the image with normalized coordinates from the mock data.
- Heat-shield reference and defect imagery generated as project assets; heatmaps and boxes drawn as layers on top.
- One route file per screen under `src/routes/`, each with its own head() metadata; the app shell lives in a layout route.

This project was built with [Lovable](https://lovable.dev).

## Build with Lovable

Continue developing this project in the [Lovable editor](https://lovable.dev/projects/63439d8b-cf8b-4375-a78a-96f38706a280).

- **Ship faster**: describe what you want to build and Lovable handles the code.
- **Stay in sync**: every change made in Lovable is committed straight to this repository.
- **Full ownership**: this code is yours. Push to `main` on GitHub and your changes sync back into Lovable, ready for your next prompt.

## Development

Prefer working locally? You need Node.js and npm — [install with nvm](https://github.com/nvm-sh/nvm#installing-and-updating).

```sh
git clone <this-repository-url>
cd <repository-name>
npm i
npm run dev
```
