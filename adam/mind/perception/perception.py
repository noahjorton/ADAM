import cv2
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


MODEL_NAME = "openai/clip-vit-base-patch32"

print("Loading ADAM vision model...")

device = "cuda" if torch.cuda.is_available() else "cpu"

model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
processor = CLIPProcessor.from_pretrained(MODEL_NAME)

labels = [
    "a bright scene with lots of light",
    "a dark scene with very little light"
]

print("Vision model ready.")
print("Opening camera...")


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open camera.")


while True:
    ret, frame = cap.read()

    if not ret:
        print("Could not read camera frame.")
        break

    # OpenCV BGR -> PIL RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)

    # Prepare image + concepts for CLIP
    inputs = processor(
        text=labels,
        images=image,
        return_tensors="pt",
        padding=True
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Ask the vision model what it sees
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

    # Display ADAM's current perception
    text = f"ADAM sees: {perception} ({confidence:.2f})"

    cv2.putText(
        frame,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 136),
        2
    )

    cv2.imshow("ADAM Vision", frame)

    # Q = quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()
