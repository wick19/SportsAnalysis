"""
analysis.py

Player–Ball Interaction Analysis Pipeline:
- Counts left/right leg touches
- Estimates player velocity at each touch
- Attempts simple ball rotation direction inference
- Outputs annotated video

Requirements:
- opencv-python
- mediapipe
- ultralytics
- numpy

Place 'processed_video.mp4' (preprocessed & ready) in your working folder.
"""

import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

# ---- Configurable Paths ----
INPUT_VIDEO = "processed_video.mp4"
OUTPUT_VIDEO = "output_annotated.mp4"

# ---- Pose and Ball Detection ----
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, model_complexity=1)
model = YOLO("yolov8n.pt")  # YOLOv8n, public tiny model

# ---- Video Setup ----
cap = cv2.VideoCapture(INPUT_VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_w, frame_h))

# ---- Tracking State ----
prev_left_touch, prev_right_touch = False, False
left_count, right_count = 0, 0
touch_history = []
frame_idx = 0
last_velocity = 0
pixel_to_meter = 0.01  # Adjust for your use case

# ---- Helper Functions ----
def euclidean(pt1, pt2):
    return np.linalg.norm(np.array(pt1) - np.array(pt2))

def draw_info(frame, l_touch, r_touch, velocity, ball_dir):
    cv2.putText(frame, f'Left Leg Touches: {l_touch}', (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.putText(frame, f'Right Leg Touches: {r_touch}', (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
    cv2.putText(frame, f'Player Velocity: {velocity:.2f} m/s', (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)
    cv2.putText(frame, f'Ball Rotation: {ball_dir}', (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

# ---- Main Processing Loop ----
prev_hip = None
prev_ball_center = None
prev_gray = None
ball_direction = "--"

while True:
    ret, frame = cap.read()
    if not ret:
        break
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    left_foot, right_foot, hips_mid = None, None, None

    # --- Pose estimation
    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        left_foot = [landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX].x * frame_w,
                     landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX].y * frame_h]
        right_foot = [landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX].x * frame_w,
                      landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX].y * frame_h]
        hips_mid = [
            0.5 * (landmarks[mp_pose.PoseLandmark.LEFT_HIP].x + landmarks[mp_pose.PoseLandmark.RIGHT_HIP].x) * frame_w,
            0.5 * (landmarks[mp_pose.PoseLandmark.LEFT_HIP].y + landmarks[mp_pose.PoseLandmark.RIGHT_HIP].y) * frame_h
        ]
        cv2.circle(frame, (int(hips_mid[0]), int(hips_mid[1])), 8, (255,0,255), -1)

    # --- Ball Detection (YOLOv8)
    result = model(frame, classes=None, conf=0.3)[0]
    ball_center = None
    if len(result.boxes.xyxy) > 0:
        x1, y1, x2, y2 = result.boxes.xyxy[0].cpu().numpy()
        ball_center = [(x1+x2)/2, (y1+y2)/2]
        cv2.circle(frame, (int(ball_center[0]), int(ball_center[1])), 8, (0,255,255), -1)

    # --- Leg Touch Detection
    if left_foot and right_foot and ball_center:
        d_left = euclidean(left_foot, ball_center)
        d_right = euclidean(right_foot, ball_center)
        THRESH = 50  # Adjust for your video scale
        left_touch = (d_left < THRESH) and (d_left < d_right)
        right_touch = (d_right < THRESH) and (d_right < d_left)
        # Left leg
        if left_touch and not prev_left_touch:
            left_count += 1
            touch_history.append(('left', frame_idx, hips_mid))
            print(f"Left leg touch at frame {frame_idx}")
        prev_left_touch = left_touch
        # Right leg
        if right_touch and not prev_right_touch:
            right_count += 1
            touch_history.append(('right', frame_idx, hips_mid))
            print(f"Right leg touch at frame {frame_idx}")
        prev_right_touch = right_touch

    # --- Player Velocity at Touch
    velocity = last_velocity
    if touch_history and len(touch_history) >= 2:
        if touch_history[-1][1] == frame_idx:
            _, prev_idx, prev_hip = touch_history[-2]
            curr_hip = touch_history[-1][2]
            dist_px = euclidean(curr_hip, prev_hip)
            time_s = (frame_idx - prev_idx) / fps
            if time_s > 0:
                velocity = (dist_px * pixel_to_meter) / time_s
                last_velocity = velocity

    # --- Ball Rotation Direction (Simple Optical Flow)
    ball_dir = ball_direction
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if prev_gray is not None and ball_center and prev_ball_center:
        prev_pts = np.array([[prev_ball_center]], dtype=np.float32)
        next_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, frame_gray, prev_pts, None)
        if status[0][0]:
            flow = next_pts[0][0] - prev_pts[0][0]
            if abs(flow[1]) > 2:
                ball_dir = "FORWARD" if flow[1] < 0 else "BACKWARD"
                ball_direction = ball_dir
    prev_gray = frame_gray
    prev_ball_center = ball_center

    draw_info(frame, left_count, right_count, velocity, ball_dir)

    out.write(frame)
    frame_idx += 1

cap.release()
out.release()

print(f"Analysis complete. Output is saved as {OUTPUT_VIDEO}")