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
    static_image_mode=False,     # Optimized for video streams
    max_num_hands=1,             # Track only 1 hand for performance
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def process_hand_frame(frame):
    """
    Takes a single frame from the live webcam stream, processes it,
    draws the landmarks, and calculates the angle.
    """
    if frame is None:
        return None, "Waiting for camera..."

    # Create a copy of the frame to draw on it
    output_image = frame.copy()
    
    # Process the frame to find hands
    result = hands.process(output_image)
    
    # Default text
    angle_text = "Hand not detected. Show your hand."

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            
            # 1. Draw the skeleton
            mp_drawing.draw_landmarks(
                output_image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # 2. Get coordinates for thumb and index finger
            h, w, c = output_image.shape
            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]

            x1, y1 = int(thumb_tip.x * w), int(thumb_tip.y * h)
            x2, y2 = int(index_tip.x * w), int(index_tip.y * h)

            # 3. Draw a green line
            cv2.line(output_image, (x1, y1), (x2, y2), (0, 255, 0), 3)

            # 4. Calculate the angle
            angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
            angle_text = f"Angle between thumb and index tip: {angle:.2f}"
            
            # Print angle on the video feed
            cv2.putText(output_image, f'Angle: {int(angle)} deg', (30, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    return output_image, angle_text

# Set up the Web UI using Gradio with STREAMING enabled
demo = gr.Interface(
    fn=process_hand_frame,
    # streaming=True creates a continuous live video feed
    inputs=gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Live Webcam"),
    outputs=[
        gr.Image(type="numpy", label="Live Processed Output"),
        gr.Textbox(label="Console Output")
    ],
    # live=True tells Gradio to process incoming data constantly
    live=True,
    title="Live Hand Skeleton & Angle",
    description="Allow camera access and show your hand. The stream is processed in real-time."
)

if __name__ == "__main__":
    demo.launch()