import cv2 as cv
import numpy as np
import mediapipe as mp


model_path = 'pose_landmarker_full.task'
video_path = ''  # Change

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def to_xy(lm, w, h):
    return np.array([lm.x * w, lm.y * h])

def calculate_angle(a, b, c):
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180:
        angle = 360 - angle
    return angle

def angle_between(v1, v2):
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom == 0:
        return 0
    return np.degrees(np.arccos(np.clip(np.dot(v1, v2) / denom, -1, 1)))

def draw_angle(img, angle, point, color=(0,255,0)):
    x, y = int(point[0]), int(point[1])
    cv.putText(img, str(int(angle)), (x, y),
               cv.FONT_HERSHEY_SIMPLEX, 0.6,
               color, 2, cv.LINE_AA)


def draw_skeleton_only(landmarks, w, h):
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    def pt(i):
        lm = landmarks[i]
        return int(lm.x * w), int(lm.y * h)

    connections = [
        (11,12),
        (11,23), (12,24),
        (23,24),
        (11,13), (13,15),
        (12,14), (14,16),
        (23,25), (25,27),
        (24,26), (26,28),
    ]

    for a, b in connections:
        cv.line(canvas, pt(a), pt(b), (0,255,0), 2)

    for i in [11,12,13,14,15,16,23,24,25,26,27,28]:
        cv.circle(canvas, pt(i), 4, (0,0,255), -1)

    return canvas


options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO
)

cap = cv.VideoCapture(video_path)

with PoseLandmarker.create_from_options(options) as landmarker:
    global_time = 0
    FRAME_TIME = 33

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Restarting video...")
            cap.release()
            cap = cv.VideoCapture(video_path)
            continue

        h, w, _ = frame.shape

        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = global_time
        global_time += FRAME_TIME
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.pose_landmarks:
            pose_landmarks = result.pose_landmarks[0]

            # Landmarks
            r_shoulder = to_xy(pose_landmarks[12], w, h)
            l_shoulder = to_xy(pose_landmarks[11], w, h)
            r_elbow = to_xy(pose_landmarks[14], w, h)
            l_elbow = to_xy(pose_landmarks[13], w, h)
            r_wrist = to_xy(pose_landmarks[16], w, h)
            l_wrist = to_xy(pose_landmarks[15], w, h)
            r_hip = to_xy(pose_landmarks[24], w, h)
            l_hip = to_xy(pose_landmarks[23], w, h)
            r_knee = to_xy(pose_landmarks[26], w, h)
            l_knee = to_xy(pose_landmarks[25], w, h)
            r_ankle = to_xy(pose_landmarks[28], w, h)
            l_ankle = to_xy(pose_landmarks[27], w, h)
            r_foot = to_xy(pose_landmarks[32], w, h)
            l_foot = to_xy(pose_landmarks[31], w, h)

            # Angles
            r_elbow_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)
            l_elbow_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)

            r_knee_angle = calculate_angle(r_hip, r_knee, r_ankle)
            l_knee_angle = calculate_angle(l_hip, l_knee, l_ankle)

            r_toe_angle = calculate_angle(r_foot, r_ankle, r_knee)
            l_toe_angle = calculate_angle(l_foot, l_ankle, l_knee)

            shoulder_vec = r_shoulder - l_shoulder
            hip_vec = r_hip - l_hip
            shoulder_sep = angle_between(shoulder_vec, hip_vec)

            shoulder_mid = (r_shoulder + l_shoulder) / 2
            hip_mid = (r_hip + l_hip) / 2
            vertical_point = hip_mid + np.array([0, -100])
            trunk_angle = calculate_angle(vertical_point, hip_mid, shoulder_mid)

           # Main Video
            draw_angle(frame, r_elbow_angle, r_elbow)
            draw_angle(frame, l_elbow_angle, l_elbow)
            draw_angle(frame, r_knee_angle, r_knee)
            draw_angle(frame, l_knee_angle, l_knee)
            draw_angle(frame, r_toe_angle, r_ankle)
            draw_angle(frame, l_toe_angle, l_ankle)
            draw_angle(frame, trunk_angle, hip_mid, (0,0,255))

            # Dashboard
            angles_text = [
                f"R Elbow: {int(r_elbow_angle)}",
                f"L Elbow: {int(l_elbow_angle)}",
                f"R Knee: {int(r_knee_angle)}",
                f"L Knee: {int(l_knee_angle)}",
                f"R Toe: {int(r_toe_angle)}",
                f"L Toe: {int(l_toe_angle)}",
                f"Shoulder Sep: {int(shoulder_sep)}",
                f"Trunk Lean: {int(trunk_angle)}"
            ]

            for i, text in enumerate(angles_text):
                cv.putText(frame, text, (10, 30 + i * 25),
                           cv.FONT_HERSHEY_SIMPLEX, 0.6,
                           (255,255,255), 2, cv.LINE_AA)

            skeleton = draw_skeleton_only(pose_landmarks, w, h)

            draw_angle(skeleton, r_knee_angle, r_knee)
            draw_angle(skeleton, l_knee_angle, l_knee)
            draw_angle(skeleton, r_elbow_angle, r_elbow)
            draw_angle(skeleton, l_elbow_angle, l_elbow)
            draw_angle(skeleton, trunk_angle, hip_mid, (0,0,255))

            for i, text in enumerate(angles_text):
                cv.putText(skeleton, text, (10, 20 + i * 20),
                           cv.FONT_HERSHEY_SIMPLEX, 0.5,
                           (255,255,255), 1, cv.LINE_AA)

            skeleton_small = cv.resize(skeleton, (w//2, h//2))

            cv.imshow("Skeleton + Data", skeleton_small)

        cv.imshow("Discus Analysis", frame)

        if cv.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv.destroyAllWindows()