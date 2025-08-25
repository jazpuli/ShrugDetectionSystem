import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

SHRUG_THRESHOLD = 20
MIN_PEAK_DISTANCE = 15
WARMUP_FRAMES = 25
LINGER_FRAMES = 5
VIDEO_NAMES = ["video1", "video2", "video3"]

def compute_baseline(series, warmup=WARMUP_FRAMES):
    return np.median(series[:warmup])

def process_video(path, face_detector, pose_detector):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    head_bboxes = []
    shoulder_points = []
    left_y, right_y = [], []

    for _ in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Head detection
        det = face_detector.process(rgb).detections
        if det:
            bb = det[0].location_data.relative_bounding_box
            x1, y1 = int(bb.xmin * w), int(bb.ymin * h)
            x2, y2 = int((bb.xmin + bb.width) * w), int((bb.ymin + bb.height) * h)
            head_bboxes.append((x1, y1, x2, y2))
        else:
            head_bboxes.append(None)

        # Shoulder landmarks
        res = pose_detector.process(rgb)
        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            ls = lm[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER]
            rs = lm[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER]
            xL, yL = int(ls.x * w), int(ls.y * h)
            xR, yR = int(rs.x * w), int(rs.y * h)
            shoulder_points.append(((xL, yL), (xR, yR)))
            left_y.append(ls.y * h)
            right_y.append(rs.y * h)
        else:
            shoulder_points.append(((None, None), (None, None)))
            left_y.append(np.nan)
            right_y.append(np.nan)
    cap.release()

    left_series = pd.Series(left_y).interpolate().fillna(method='bfill')
    right_series = pd.Series(right_y).interpolate().fillna(method='bfill')
    avg_y = (left_series + right_series) / 2
    baseline = compute_baseline(avg_y.values)
    rise = baseline - avg_y.values

    angles = []
    for (xL, yL), (xR, yR) in shoulder_points:
        if xL is None:
            angles.append(np.nan)
        else:
            slope = (yR - yL) / ((xR - xL) + 1e-6)
            angles.append(np.degrees(np.arctan(slope)))

    # Detect shrugs
    peaks, _ = find_peaks(rise,
                          height=SHRUG_THRESHOLD,
                          distance=MIN_PEAK_DISTANCE)

    # Shrug text display
    text_frames = np.zeros(total_frames, dtype=bool)
    for p in peaks:
        end = min(total_frames, p + LINGER_FRAMES)
        text_frames[p:end] = True

    # Save metrics
    metrics = np.vstack([rise, angles]).T
    metrics_file = f"{os.path.splitext(os.path.basename(path))[0]}_metrics.csv"
    np.savetxt(metrics_file,
               metrics,
               delimiter=',',
               header='displacement,angle',
               comments='')
    print(f"Metrics saved: {metrics_file}")

    cap = cv2.VideoCapture(path)
    out_file = f"out_{os.path.basename(path)}"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_file, fourcc, fps, (w, h))

    cv2.namedWindow('Shrug Detection', cv2.WINDOW_NORMAL)
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Head box
        hb = head_bboxes[idx]
        if hb:
            cv2.rectangle(frame, (hb[0], hb[1]), (hb[2], hb[3]), (255, 0, 0), 2)
        # Shoulder line
        (xL, yL), (xR, yR) = shoulder_points[idx]
        if xL is not None:
            color = (0, 0, 255) if idx in peaks else (0, 255, 0)
            cv2.line(frame, (xL, yL), (xR, yR), color, 2)
        # SHRUG text
        if text_frames[idx]:
            cv2.putText(frame,
                        'SHRUG',
                        (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        2,
                        (0, 0, 255),
                        4)
        # Display
        cv2.imshow('Shrug Detection', frame)
        out.write(frame)
        idx += 1
        if cv2.waitKey(int(1000/fps)) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Annotated video saved: {out_file}\n")


def main():
    face_detector = mp.solutions.face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.5
    )
    pose_detector = mp.solutions.pose.Pose(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    for name in VIDEO_NAMES:
        file = name + '.mp4'
        if os.path.isfile(file):
            print(f"Processing {file}...")
            process_video(file, face_detector, pose_detector)
        else:
            print(f"File not found: {file}, skipping.")

if __name__ == '__main__':
    main()
