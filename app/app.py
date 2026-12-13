"""Demo phân loại rác bằng Gradio.

  pip install -e ".[app]"
  python app/app.py --run outputs/D/seed0 [--threshold 0.5] [--share]

Ảnh được dự đoán vào 1 trong 30 lớp, quy về 3 nhóm theo khoản 1 Điều 75 Luật Bảo vệ môi trường 2020
(hướng dẫn kỹ thuật kèm Công văn 9368/BTNMT-KSONMT). Xác suất đã hiệu chỉnh nhiệt độ trên tập val;
nếu xác suất cao nhất dưới ngưỡng, demo báo "chưa chắc chắn" thay vì khẳng định.
"""

from __future__ import annotations

import argparse

from wastenet.inference import Predictor

GROUP_COLORS = {1: "#2e7d32", 2: "#ef6c00", 3: "#546e7a"}


def build_demo(pred: Predictor):
    import gradio as gr

    def run(image):
        if image is None:
            return None, "Hãy tải lên một ảnh.", None
        res = pred.predict(image, top_k=5)
        labels = {f"{t['vi']} ({t['class']})": t["prob"] for t in res["top"]}
        top = res["top"][0]
        lines = [f"### Nhóm {res['group']}: {res['group_name']}",
                 f"Dự đoán: **{top['vi']}** ({top['class']}), xác suất {top['prob']:.0%}."]
        if res["uncertain"]:
            lines.append(f"⚠️ Xác suất dưới ngưỡng {pred.threshold:.0%}: model **chưa chắc chắn**, hãy xem thêm "
                         "các lựa chọn bên cạnh hoặc chụp lại ảnh rõ hơn.")
        if res["ambiguous"] or res["note"]:
            lines.append(f"Lưu ý: {res['note']}")
        if res["section"]:
            lines.append(f"Căn cứ: mục {res['section']} của hướng dẫn kỹ thuật phân loại chất thải rắn sinh hoạt.")
        return labels, "\n\n".join(lines), pred.gradcam(image)

    with gr.Blocks(title="WasteNet: phân loại rác") as demo:
        gr.Markdown("# WasteNet: phân loại rác sinh hoạt\nTải ảnh một món rác (một vật, nền đơn giản cho kết quả "
                    "tốt nhất).")
        with gr.Row():
            # RGBA: giữ kênh trong suốt để Predictor ghép lên nền trắng như lúc train (mặc định "RGB" của
            # Gradio bỏ kênh alpha, làm lộ màu ẩn, thường là nền đen).
            inp = gr.Image(type="pil", image_mode="RGBA", label="Ảnh")
            with gr.Column():
                out_labels = gr.Label(num_top_classes=5, label="Top 5 lớp")
                out_text = gr.Markdown()
            out_cam = gr.Image(type="pil", label="Grad-CAM: vùng model dựa vào")
        inp.change(run, inp, [out_labels, out_text, out_cam])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="thư mục lần chạy, ví dụ outputs/D/seed0")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--share", action="store_true", help="tạo đường dẫn công khai tạm thời của Gradio")
    args = ap.parse_args()
    demo = build_demo(Predictor(args.run, device=args.device, threshold=args.threshold))
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
