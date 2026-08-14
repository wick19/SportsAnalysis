"""
PlayBall_Analysis.py

What it does:
- Counts left/right leg touches 
- Estimates player velocity at each touch
- Shows Ball rotation direction
- Outputs the Analysised Video

Tech_Stack:
- OpenCV
- MediaPipe
- Ultralytics
- NumPy

InputVideo downlaoded through yt-dlp.
Video processed using FFmpeg set at 30 fps for set->> "ProcessedVideo.mp4".
Place 'ProcessedVideo.mp4' (preprocessed & ready) in your working folder.
"""

import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

# Configurable_Paths
INPUT_VIDEO = "ProcessedVideo.mp4"
OUTPUT_VIDEO = "AnalysisedVideo.mp4"

# Detecting_Pose_Ball
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, model_complexity=1)
model = YOLO("yolov8n.pt")  # Using YOLOv8n simple model

# SettingUp_Video
cap = cv2.VideoCapture(INPUT_VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_w, frame_h)) 

# Tracking
left_count, right_count = 0, 0
touch_history = []
frame_idx = 0
last_velocity = 0
pixel_to_meter = 0.01  # Adjustable

# Adding Touch_Separation_Variables
left_released_frames = 20  # Any number >= min_release to allow first touch
right_released_frames = 20
min_release = 3 # Number of frames for the foot must be away before a new count
THRESH = 45    # Pixel threshold for foot-ball proximity (Adjustable as needed)

# Calculating Euclidean_Distance between the points (pt1 and pt2)
def euclidean(pt1, pt2):
    return np.linalg.norm(np.array(pt1) - np.array(pt2))

def draw_info(frame, l_touch, r_touch, velocity, ball_dir):
    lines = [
        f'Left_Leg_Touch: {l_touch}',
        f'Right_Leg_Touch: {r_touch}',
        f'Player_Velocity: {velocity:.2f} m/s',
        f'Ball_Rotation: {ball_dir}'
    ]
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 1
    thickness = 2
    margin = 55
    line_height = 50
    y_start = margin

    for i, text in enumerate(lines):
        (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        x = frame.shape[1] - text_width - margin
        y = y_start + i * line_height
        color = [(0,255,0), (255,0,0), (255,255,0), (0,255,255)][i]
        cv2.putText(frame, text, (x, y), font, font_scale, color, thickness)

# Processing_Loop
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

    # Estimating_Pose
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

    # Detecting_ball(YOLOv8)
    ball_center = None
    ball_candidates = []
    result = model(frame, classes=None, conf=0.3)[0]
    for box in result.boxes.xyxy.cpu().numpy() if len(result.boxes.xyxy) > 0 else []:
        x1, y1, x2, y2 = box
        cx, cy = (x1+x2)/2, (y1+y2)/2
        area = (x2-x1) * (y2-y1)
        if area > 150:  # Filters out too small/large objects
            ball_candidates.append((cx, cy, area))
    if ball_candidates:
        # Pick the ball closest to the frame center
        ball_center = min(ball_candidates, key=lambda t: abs(t[0]-frame_w/2) + abs(t[1]-frame_h/2))[:2]
        cv2.circle(frame, (int(ball_center[0]), int(ball_center[1])), 8, (0,255,255), -1)

    # Touch_Leg_Count_Logic_Block
    if left_foot and right_foot and ball_center:
        d_left = euclidean(left_foot, ball_center)
        d_right = euclidean(right_foot, ball_center)
        
        # Left_Leg_Touch_Logic_Block
        if d_left < THRESH and d_left < d_right:
            if left_released_frames >= min_release:
                left_count += 1
                touch_history.append(('left', frame_idx, hips_mid))
                print(f"Left leg touch at frame {frame_idx}")
                left_released_frames = 0
        else:
            left_released_frames += 1

        # Right_Leg_Touch_Logic_Block
        if d_right < THRESH and d_right < d_left:
            if right_released_frames >= min_release:
                right_count += 1
                touch_history.append(('right', frame_idx, hips_mid))
                print(f"Right leg touch at frame {frame_idx}")
                right_released_frames = 0
        else:
            right_released_frames += 1

    # Player_Velocity_Ball_Touch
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

    # Ball_Rotation_Direction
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