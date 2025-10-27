import cv2
import base64
import time
from google import genai

# 🔑 Replace with your Gemini API key
API_KEY = "enter ur api key here"

# Initialize Gemini client
client = genai.Client(api_key=API_KEY)

# Prompt text for waste classification
PROMPT_TEXT = (
    "You are an AI that classifies a single visible waste object in the provided image "
    "into exactly one of: 'plastic', 'paper_cardboard', or 'organic'. "
    "If none of these categories apply, reply with 'none'. "
    "Reply with ONLY that single word and nothing else."
)

def frame_to_base64_jpeg(frame):
    """Convert OpenCV frame to base64 JPEG for Gemini"""
    _, buf = cv2.imencode('.jpg', frame)
    return base64.b64encode(buf).decode('utf-8')

# Open the camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")
print("📸 Camera started. Press 'q' to quit.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to grab frame")
            continue

        # Convert frame to base64
        b64_image = frame_to_base64_jpeg(frame)

        # Send to Gemini for classification
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    {
                        "role": "user",
                        "parts": [
                            {"text": PROMPT_TEXT},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64_image}}
                        ]
                    }
                ]
            )

            # Correct way to get text from the first candidate
            label = response.candidates[0].content.parts[0].text.strip().lower()
            print("🗑️ Detected:", label)

        except Exception as e:
            print("⚠️ Error reading Gemini response:", e)

        # Wait 5 seconds before next frame or break if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        time.sleep(5)

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("📷 Camera closed.")
