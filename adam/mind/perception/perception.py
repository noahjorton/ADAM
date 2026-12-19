"""Earlier CLIP-based visual experiment for light/dark scene classification."""


# Experiment entry point: model and camera are initialized only when executed.
def main():
    # Optional machine-learning and image dependencies are loaded on demand.
    import cv2
    import torch
    from PIL import Image
    from transformers import CLIPProcessor, CLIPModel

    # Model setup: compare the camera image with two simple text concepts.
    model_name = "openai/clip-vit-base-patch32"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    labels = [
        "a bright scene with lots of light",
        "a dark scene with very little light",
    ]

    # Camera setup: this experiment uses the default local webcam.
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("Could not open camera.")

    try:
        # Perception loop: classify each frame and display the strongest concept.
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Could not read camera frame.")
                break

            # Convert OpenCV BGR pixels into the RGB image expected by CLIP.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            inputs = processor(
                text=labels,
                images=image,
                return_tensors="pt",
                padding=True,
            )
            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            # Inference: compare image/text similarities and choose one label.
            with torch.no_grad():
                outputs = model(**inputs)
            probabilities = outputs.logits_per_image.softmax(dim=1)[0]
            light_probability = probabilities[0].item()
            dark_probability = probabilities[1].item()

            if light_probability >= dark_probability:
                perception = "light"
                confidence = light_probability
            else:
                perception = "dark"
                confidence = dark_probability

            # Display the current classification over the camera frame.
            text = f"ADAM sees: {perception} ({confidence:.2f})"
            cv2.putText(
                frame,
                text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 136),
                2,
            )
            cv2.imshow("ADAM Vision", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Resource cleanup: release camera and close the OpenCV window.
        capture.release()
        cv2.destroyAllWindows()


# Script entry point.
if __name__ == "__main__":
    main()
