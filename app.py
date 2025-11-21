#!/usr/bin/env python3
import gradio as gr
import torch
import os
import numpy as np
from video_depth_anything.video_depth import VideoDepthAnything
from utils.dc_utils import read_video_frames, save_video

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
}

loaded_model = None
loaded_encoder = None

def load_model(encoder: str):
    global loaded_model, loaded_encoder
    if loaded_model is not None and loaded_encoder == encoder:
        return loaded_model
    checkpoint_path = f'./checkpoints/video_depth_anything_{encoder}.pth'
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    model = VideoDepthAnything(**MODEL_CONFIGS[encoder], metric=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'), strict=True)
    model = model.to(DEVICE).eval()
    loaded_model = model
    loaded_encoder = encoder
    return model

def process_video(video_path: str, encoder: str = 'vits', input_size: int = 518,
                  max_res: int = 1280, grayscale: bool = False,
                  save_npz: bool = False, save_exr: bool = False):
    try:
        print(f"Loading {encoder} model...")
        model = load_model(encoder)
        print("Reading video frames...")
        frames, target_fps = read_video_frames(video_path, process_length=-1, target_fps=-1, max_res=max_res)
        print(f"Estimating depth for {len(frames)} frames...")
        depths, fps = model.infer_video_depth(frames, target_fps, input_size=input_size,
                                              device=DEVICE, fp32=False)
        os.makedirs('./outputs', exist_ok=True)
        print("Saving depth visualization video...")
        depth_vis_path = './outputs/depth_visualization.mp4'
        save_video(depths, depth_vis_path, fps=fps, is_depths=True, grayscale=grayscale)
        print("Saving source video...")
        src_path = './outputs/source_video.mp4'
        save_video(frames, src_path, fps=fps)
        outputs = {
            'depth_visualization': depth_vis_path,
            'source_video': src_path,
            'num_frames': len(frames),
            'fps': fps,
            'device': DEVICE
        }
        if save_npz:
            print("Saving depth as NPZ...")
            depth_npz_path = './outputs/depths.npz'
            np.savez_compressed(depth_npz_path, depths=depths)
            outputs['npz_file'] = depth_npz_path
        if save_exr:
            print("Saving depth as EXR...")
            try:
                import OpenEXR
                import Imath
                depth_exr_dir = './outputs/depths_exr'
                os.makedirs(depth_exr_dir, exist_ok=True)
                for i, depth in enumerate(depths):
                    output_exr = f"{depth_exr_dir}/frame_{i:05d}.exr"
                    header = OpenEXR.Header(depth.shape[1], depth.shape[0])
                    header["channels"] = {
                        "Z": Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
                    }
                    exr_file = OpenEXR.OutputFile(output_exr, header)
                    exr_file.writePixels({"Z": depth.tobytes()})
                    exr_file.close()
                outputs['exr_dir'] = depth_exr_dir
            except ImportError:
                print("OpenEXR not installed, skipping EXR export")
        return depth_vis_path, outputs
    except Exception as e:
        raise gr.Error(f"Error processing video: {str(e)}")

def create_interface():
    with gr.Blocks(title="Video Depth Anything") as demo:
        gr.Markdown("# Video Depth Anything")
        gr.Markdown("Upload a video and estimate depth for each frame using Video Depth Anything")
        with gr.Row():
            with gr.Column():
                input_video = gr.Video(label="Upload Video", format="mp4")
                encoder = gr.Radio(
                    choices=['vits', 'vitb', 'vitl'],
                    value='vits',
                    label='Model Size',
                    info='vits: Fast (28M params) | vitb: Balanced (113M params) | vitl: Accurate (382M params)'
                )
                with gr.Accordion("Advanced Options", open=False):
                    input_size = gr.Slider(minimum=256, maximum=1024, value=518, step=2, label="Input Size")
                    max_res = gr.Slider(minimum=512, maximum=4096, value=1280, step=128, label="Max Resolution")
                    grayscale = gr.Checkbox(label="Grayscale Depth", value=False)
                    save_npz = gr.Checkbox(label="Save NPZ", value=False)
                    save_exr = gr.Checkbox(label="Save EXR", value=False)
                process_btn = gr.Button("Estimate Depth", variant="primary", size="lg")
            with gr.Column():
                depth_video = gr.Video(label="Depth Visualization", format="mp4")
                info_text = gr.Textbox(label="Processing Info", lines=6, interactive=False)
        def process_fn(video, enc, inp_size, max_r, gray, npz, exr):
            if video is None:
                raise gr.Error("Please upload a video first")
            depth_path, outputs = process_video(
                video, encoder=enc, input_size=inp_size, max_res=max_r,
                grayscale=gray, save_npz=npz, save_exr=exr
            )
            info_lines = [
                "Processing Complete",
                f"Device: {outputs['device']}",
                f"Frames: {outputs['num_frames']}",
                f"FPS: {outputs['fps']:.1f}",
            ]
            if 'npz_file' in outputs:
                info_lines.append("NPZ: Saved")
            if 'exr_dir' in outputs:
                info_lines.append(f"EXR: Saved ({outputs['num_frames']} frames)")
            info_text_value = "\n".join(info_lines)
            return depth_path, info_text_value
        process_btn.click(
            fn=process_fn,
            inputs=[input_video, encoder, input_size, max_res, grayscale, save_npz, save_exr],
            outputs=[depth_video, info_text]
        )
    return demo

if __name__ == "__main__":
    demo = create_interface()
    print(f"Starting Gradio app on device: {DEVICE}")
    demo.launch(share=True)
