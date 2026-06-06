---
title: Hand Skeleton
emoji: 🖐️
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
python_version: 3.10.13
---

TRY IT OUT HERE: https://huggingface.co/spaces/josxnowm/angle-between-thumb-and-index-finger

Live Multi-Hand Distance Tracker
This project utilizes MediaPipe and OpenCV to perform real-time hand skeleton tracking directly in your browser via Gradio. The application independently monitors up to two hands, calculates the distance between the thumb and index finger for each, and provides dynamic, real-time feedback.

Key Features:
Dual-Hand Detection: Simultaneously tracks and processes both the left and right hand.

Real-time Distance Calculation: Measures the Euclidean distance between fingertips.

Dynamic UI: Labels and distance metrics follow your hands on the screen.

Web-Ready: Built using Gradio for seamless streaming via webcam.
