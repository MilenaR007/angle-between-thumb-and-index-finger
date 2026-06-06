import cv2
import mediapipe as mp
import math
import numpy as np
import gradio as gr

# Initialize MediaPipe modules
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Configure the Hand tracking model globally to detect up to 2 hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,             # CHANGED: Now detects up to 2 hands
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def process_hand_frame(frame):
    """
    Processes the live webcam stream, tracks up to two hands independently,
    identifies Left/Right hand, and draws dynamic labels above each hand.
    """
    if frame is None:
        return None, "Waiting for camera..."

    # Create a copy of the frame to draw on it
    output_image = frame.copy()
    
    # Process the frame to find hands
    result = hands.process(output_image)
    
    # List to store lines for the console text output box
    console_lines = []

    # Check if any hands and their handedness data were detected
    if result.multi_hand_landmarks and result.multi_handedness:
        
        # Zip allows us to loop through landmarks and Left/Right labels simultaneously
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            
            # CHALLENGE 1 SOLVED: Extract the hand label ('Left' or 'Right')
            hand_label = handedness.classification[0].label
            
            # 1. Draw the vector skeleton for this specific hand
            mp_drawing.draw_landmarks(
                output_image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # 2. Get coordinates for thumb tip (4) and index finger tip (8)
            h, w, c = output_image.shape
            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]

            x1, y1 = int(thumb_tip.x * w), int(thumb_tip.y * h)
            x2, y2 = int(index_tip.x * w), int(index_tip.y * h)

            # 3. Draw a green line between the thumb and index finger
            cv2.line(output_image, (x1, y1), (x2, y2), (0, 255, 0), 3)

            # 4. Calculate the distance (using math.hypot)
            distance = math.hypot(x2 - x1, y2 - y1)
            
            # Add separate line for this hand to the console output
            console_lines.append(f"{hand_label} Hand - Distance: {distance:.2f} px")
            print(f"{hand_label} Hand - Distance: {distance:.2f} px")

            # CHALLENGE 2 SOLVED: Dynamic Text Placement
            # Find the highest point (minimum Y) of this specific hand to place text above it
            y_coordinates = [lm.y for lm in hand_landmarks.landmark]
            min_y = int(min(y_coordinates) * h)
            
            # Use the wrist position (landmark 0) for the X coordinate of the text
            text_x = int(hand_landmarks.landmark[0].x * w) - 40
            text_y = min_y - 20  # Position the text 20 pixels above the highest finger
            
            # Safety check: prevent text from going off the top of the screen
            if text_y < 20: 
                text_y = 30

            # Overlay the distance text right above the specific hand
            cv2.putText(output_image, f'{hand_label}: {int(distance)} px', (text_x, text_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Format the final console output string
    if not console_lines:
        output_text = "No hands detected. Please show your hand(s)."
    else:
        output_text = "\n".join(console_lines)

    return output_image, output_text

# Set up the Web UI using Gradio with STREAMING enabled
demo = gr.Interface(
    fn=process_hand_frame,
    inputs=gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Live Webcam"),
    outputs=[
        gr.Image(type="numpy", label="Live Processed Output"),
        gr.Textbox(label="Console Output")
    ],
    live=True,
    title="Multi-Hand Skeleton & Distance Tracking",
    description="Show one or both hands. The system identifies Left/Right hand and tracks distance independently."
)

if __name__ == "__main__":
    demo.launch()