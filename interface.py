import torch
import gradio as gr
import av
import numpy as np
from transformers import ViTImageProcessor
from model import CustomTimesformer
import os

# Set base_path to the directory where the dataset is located
base_path = "/teamspace/studios/this_studio/Data"

# Inference function for Gradio interface, combining multiple views
def predict(video_paths):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
    print("CUDA not available, using CPU")
    model = CustomTimesformer(num_classes_offense=4, num_classes_action=8).to(device)
    if not os.path.exists("/teamspace/studios/this_studio/Data/mode_weights/vars_model.pth"):
        raise FileNotFoundError("Model file 'vars_model.pth' not found. Please train the model first.")
    model.load_state_dict(torch.load("/teamspace/studios/this_studio/Data/mode_weights/vars_model.pth"))

    all_probs_offense = []
    all_probs_action = []
    valid_video_paths = []
    for vp in video_paths[:4]:  # Limit to 2 views
        try:
            container = av.open(vp)
            frames = [frame.to_image() for frame in container.decode(video=0)]
            if len(frames) < 8:
                raise ValueError(f"Video {vp} has only {len(frames)} frames, less than 8")
            indices = np.linspace(0, len(frames)-1, 8, dtype=int)
            selected_frames = [frames[i] for i in indices]
            processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
            inputs = [processor(images=frame, return_tensors="pt")['pixel_values'][0] for frame in selected_frames]
            inputs = torch.stack(inputs).to(device)
            model.eval()
            with torch.no_grad():
                logits_offense, logits_action = model(inputs.unsqueeze(0))
                probs_offense = torch.softmax(logits_offense, dim=1)[0].cpu().numpy()
                probs_action = torch.softmax(logits_action, dim=1)[0].cpu().numpy()
            all_probs_offense.append(probs_offense)
            all_probs_action.append(probs_action)
            valid_video_paths.append(vp)
        except Exception as e:
            print(f"Error processing {vp}: {e}")
            continue

    if not all_probs_offense:
        return valid_video_paths, "No valid videos processed", "No valid videos processed"

    # Average probabilities across all views
    avg_probs_offense = np.mean(all_probs_offense, axis=0)
    avg_probs_action = np.mean(all_probs_action, axis=0)

    offense_classes = ["No offence", "Offence + No card", "Offence + Yellow card", "Offence + Red card"]
    action_classes = ["Standing tackling", "Tackling", "High leg", "Pushing", "Holding", "Elbowing", "Challenge", "Dive"]

    offense_pred = {cls: float(prob) for cls, prob in zip(offense_classes, avg_probs_offense)}
    action_pred = {cls: float(prob) for cls, prob in zip(action_classes, avg_probs_action)}

    # Sort and get top-2 predictions
    offense_top2 = sorted(offense_pred.items(), key=lambda x: x[1], reverse=True)[:2]
    action_top2 = sorted(action_pred.items(), key=lambda x: x[1], reverse=True)[:2]

    # Format predictions
    offense_str = ", ".join([f"{cls}: {prob:.2f}" for cls, prob in offense_top2])
    action_str = ", ".join([f"{cls}: {prob:.2f}" for cls, prob in action_top2])

    return valid_video_paths, offense_str, action_str

def launch_interface():
    with gr.Blocks() as iface:
        gr.Markdown("# Multi View Foul Recognition")
        video_input = gr.File(label="Upload Videos", file_types=[".mp4"], file_count="multiple")
        video_outputs = [gr.Video(label=f"View {i+1}") for i in range(4)]
        offense_output = gr.Textbox(label="Combined Offense/Severity Prediction")
        action_output = gr.Textbox(label="Combined Action Type Prediction")

        def on_upload(video_files):
            if video_files:
                video_paths = [file.name for file in video_files]  # Convert to list of paths
                videos, offense_str, action_str = predict(video_paths)
                # Pad videos to 4
                while len(videos) < 4:
                    videos.append(None)
                return videos + [offense_str, action_str]
            else:
                return [None] * 4 + ["No videos uploaded", "No videos uploaded"]

        video_input.change(
            fn=on_upload,
            inputs=video_input,
            outputs=video_outputs + [offense_output, action_output],
        )

    iface.launch()

if __name__ == "__main__":
    launch_interface()
