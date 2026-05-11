from functools import lru_cache
from pathlib import Path
from typing import Optional

import gradio as gr
from PIL import Image
from ultralytics import YOLO


# The YOLOv8 weight file is stored in the project root so Hugging Face Spaces
# can load it directly when the repository is deployed.
MODEL_PATH = Path(__file__).resolve().parent / "best.pt"


@lru_cache(maxsize=1)
def get_model() -> YOLO:
    """
    Load the YOLOv8 model only once and reuse it across requests.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Please place best.pt in the project root."
        )

    return YOLO(MODEL_PATH)


def _result_to_pil(result) -> Image.Image:
    """
    Convert the Ultralytics result object into a PIL image with drawn boxes.
    """
    try:
        plotted = result.plot(pil=True)
        if isinstance(plotted, Image.Image):
            return plotted
    except TypeError:
        # Some Ultralytics versions do not support result.plot(pil=True).
        pass

    plotted = result.plot()

    if hasattr(plotted, "ndim") and plotted.ndim == 3 and plotted.shape[2] == 3:
        # Older plotting output is often returned as a BGR NumPy array.
        plotted = plotted[:, :, ::-1]

    return Image.fromarray(plotted)


def predict(image: Optional[Image.Image]) -> Image.Image:
    """
    Run YOLOv8 inference on a PIL image and return the annotated result image.
    """
    if image is None:
        raise gr.Error("請先上傳圖片，再開始偵測。")

    try:
        model = get_model()

        # Convert to RGB to avoid issues with palette or transparency images.
        if image.mode != "RGB":
            image = image.convert("RGB")

        results = model.predict(source=image, verbose=False)
        return _result_to_pil(results[0])
    except FileNotFoundError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        raise gr.Error(f"偵測失敗：{exc}") from exc


def clear_images():
    """
    Clear both the uploaded image and the detection result.
    """
    return None, None


with gr.Blocks(title="AI Skin Detection Demo") as demo:
    gr.Markdown("# AI Skin Detection Demo")
    gr.Markdown(
        "上傳皮膚圖片後，點擊下方按鈕即可使用本地 `best.pt` YOLOv8 模型進行偵測，"
        "右側會顯示完成框選的結果圖片。"
    )

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(
                type="pil",
                label="圖片上傳區",
                sources=["upload"],
            )

        with gr.Column():
            output_image = gr.Image(
                type="pil",
                label="偵測結果圖片",
                interactive=False,
            )

    with gr.Row():
        detect_button = gr.Button("開始偵測", variant="primary")
        clear_button = gr.Button("清除")

    detect_button.click(
        fn=predict,
        inputs=input_image,
        outputs=output_image,
    )
    clear_button.click(
        fn=clear_images,
        outputs=[input_image, output_image],
    )

    gr.Markdown("**使用提醒：** 此模型僅供教學展示，不作為醫療診斷。")


demo.queue()


if __name__ == "__main__":
    demo.launch()
