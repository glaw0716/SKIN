---
title: AI Skin Detection Demo
colorFrom: blue
colorTo: green
sdk: gradio
python_version: "3.10"
app_file: app.py
pinned: false
---

# AI Skin Detection Demo

This project is a Hugging Face Spaces-ready Gradio demo for YOLOv8 skin detection.
Users can upload an image, run inference with the local `best.pt` model, and view
the annotated detection result with bounding boxes.

## Project Files

- `app.py`: Gradio Blocks UI and YOLOv8 inference logic
- `best.pt`: local YOLOv8 model weights
- `requirements.txt`: Python dependencies for the Space

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

## Deploy to Hugging Face Spaces

1. Create a new Gradio Space on Hugging Face.
2. Upload this project folder, including `app.py`, `requirements.txt`, `README.md`, and `best.pt`.
3. Hugging Face Spaces will install dependencies from `requirements.txt` and launch `app.py`.

## Notes

- The app expects `best.pt` to be in the same directory as `app.py`.
- The prediction function is named `predict`.
- The input image uses PIL format and the output shows YOLO-annotated results.
- This demo is for educational purposes only and is not a medical diagnosis tool.
