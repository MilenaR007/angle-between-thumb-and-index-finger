import cv2
import mediapipe as mp
import math
import numpy as np
import gradio as gr

# Initialize MediaPipe modules
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Configure the Hand tracking model globally
hands = mp_hands.Hands(
    static_image_mode=False,     # False for video stream optimization
    max_num_hands=1,             # Track only 1 hand for simplicity
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def process_hand_frame(frame):
    """
    Takes a single frame from the webcam, processes it with MediaPipe,
    draws the landmarks, and calculates the angle.
    """
    # Gradio passes an empty frame if the webcam isn't ready
    if frame is None:
        return None, "No image detected"

    # Gradio already provides the frame in RGB format, so no need to convert from BGR
    # Make a copy of the frame to draw on it
    output_image = frame.copy()
    
    # Process the frame to find hands
    result = hands.process(output_image)
    
    # Default text if no hand is visible
    angle_text = "Hand not detected. Please show your hand to the camera."

    # If hands are found in the frame
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            
            # 1. Draw the red dots and white lines (vector skeleton)
            mp_drawing.draw_landmarks(
                output_image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # 2. Get coordinates for thumb and index finger
            # Landmark 4 is the thumb tip, 8 is the index finger tip
            h, w, c = output_image.shape
            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]

            # Convert normalized coordinates (0.0 - 1.0) to screen pixels
            x1, y1 = int(thumb_tip.x * w), int(thumb_tip.y * h)
            x2, y2 = int(index_tip.x * w), int(index_tip.y * h)

            # 3. Draw a green line between the thumb and index finger
            cv2.line(output_image, (x1, y1), (x2, y2), (0, 255, 0), 3)

            # 4. Calculate the angle using math.atan2
            # Returns radians, so we convert it to degrees
            angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
            
            # Format the output text (just like the console output in your screenshot)
            angle_text = f"Angle between thumb and index tip: {angle:.2f}"
            
            # Optional: Print to server console
            print(angle_text)

            # Overlay the angle on the video feed
            cv2.putText(output_image, f'Angle: {int(angle)} deg', (30, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    return output_image, angle_text

# Set up the Web UI using Gradio
demo = gr.Interface(
    fn=process_hand_frame,
    inputs=gr.Image(sources=["webcam"], type="numpy", label="Your Webcam"),
    outputs=[
        gr.Image(type="numpy", label="Processed Output"),
        gr.Textbox(label="Console Output")
    ],
    title="Real-time Hand Skeleton & Angle Calculation",
    description="Turn on your webcam and show your hand. The app will draw a vector skeleton and calculate the angle between your thumb and index finger."
)

# Run the app
if __name__ == "__main__":
    demo.launch()