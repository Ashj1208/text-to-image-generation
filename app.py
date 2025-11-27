import gradio as gr
from diffusers import StableDiffusionXLPipeline
import torch

# Load SDXL Model
pipe = StableDiffusionXLPipeline.from_pretrained(
    "RunDiffusion/Juggernaut-XL-v9",
    torch_dtype=torch.float16
).to("cuda")

def generate_image(prompt, negative, steps, scale):
    image = pipe(
        prompt=prompt,
        negative_prompt=negative,
        num_inference_steps=steps,
        guidance_scale=scale
    ).images[0]
    return image

title = "Text-to-Image Generator (Created by: Ashita Jaiswal)"
description = "Generate high-quality AI Images using SDXL Model."

demo = gr.Interface(
    fn=generate_image,
    inputs=[
        gr.Textbox(label="Enter Prompt"),
        gr.Textbox(label="Negative Prompt (optional)"),
        gr.Slider(10, 60, value=30, label="Inference Steps"),
        gr.Slider(1, 15, value=7.5, label="Guidance Scale")
    ],
    outputs=gr.Image(),
    title=title,
    description=description
)

demo.launch()
