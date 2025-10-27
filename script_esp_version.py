import cv2
import base64
import time
import serial
from google import genai

# ------------------------------
# CONFIG
# ------------------------------
ESP_CAM_URL = "http://192.168.1.100:81/stream"  # replace with your ESP32-CAM IP
GEMINI_API_KEY = "enter ur api key here"
SERIAL_PORT = "COM3"  # replace with your Arduino COM port
BAUD_RATE = 9600

# Mapping of labels to numeric codes
LABELS_MAP = {
    "plastic": 1,
    "paper_cardboard": 2,
    "food_waste": 3,
    "others": 0
}

# ------------------------------
# INITIALIZE CLIENTS
# ------------------------------
client = genai.Client(api_key=GEMINI_API_KEY)
arduino = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
time.sleep(2)  # wait for Arduino to initialize

cap = cv2.VideoCapture(ESP_CAM_URL)
if not cap.isOpened():
    print("❌ Cannot open ESP32-CAM stream")
    exit()

print("📸 Camera started. Press 'q' to quit.")

# ------------------------------
# MAIN LOOP
# ------------------------------
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to grab frame")
            continue

        # Show live feed (optional)
        cv2.imshow("ESP32-CAM Feed", frame)

        # Convert frame to JPEG then to base64
        _, buffer = cv2.imencode(".jpg", frame)
        base64_image = base64.b64encode(buffer).decode("utf-8")

        # Prepare Gemini payload
        prompt_text = (
            "You are an AI model that classifies waste objects into one of the following categories: "
            "plastic, paper_cardboard, or food_waste. Respond with ONLY one of these words. "
            "If it does not clearly belong to one of these categories, respond with 'others'."
        )

        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    {
                        "image": {"mimeType": "image/jpeg", "data": base64_image},
                        "task": "classification",
                        "input": prompt_text
                    }
                ]
            )

            # Extract text safely
            label = response.candidates[0].content.parts[0].text.strip()
            if label not in LABELS_MAP:
                label = "others"

            print(f"🗑️ Detected: {label}")

            # Send numeric code to Arduino
            code = LABELS_MAP[label]
            arduino.write(f"{code}\n".encode("utf-8"))

        except Exception as e:
            print("⚠️ Error reading Gemini response:", e)

        # Repeat every 5 seconds
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        time.sleep(5)

finally:
    cap.release()
    cv2.destroyAllWindows()
    arduino.close()
    print("📷 Camera closed, Arduino disconnected.")
