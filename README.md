# Construction CV Prototype

This project is a Streamlit-based prototype for construction site video analysis. It supports video upload, frame extraction, YOLO-based object detection, workflow checking, and result display for PT concrete slab construction review.

## Main Functions

- Upload construction site videos
- Extract image frames from videos
- Run YOLO-based object detection
- Display annotated frames and detection summaries
- Generate possible workflow or quality-control warnings
- Support progress tracking and sequencing review

## Project Structure

```text
construction-cv-prototype/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── video_processor.py
│   ├── detector.py
│   ├── workflow_checker.py
│   └── utils.py
├── data/
│   ├── uploads/
│   └── frames/
└── outputs/
    ├── detections/
    └── reports/
```

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Prototype

```bash
streamlit run app.py
```

The first run may download the default YOLO model automatically.

## Notes

This project uses a general pre-trained YOLO model as a baseline object detection model. It may detect common objects such as people, vehicles, trucks, and tools, but it may not reliably detect PT-specific objects such as tendons, ducts, or post-tensioning components without additional training data.

The warning results are review suggestions only. They are not final engineering inspection decisions.
