import cv2
import mediapipe as mp
import csv
from pathlib import Path
import time

# ========= CONFIG =========
SRC_DIR = Path("./")
DST_DIR = Path("./feets")

DST_DIR.mkdir(exist_ok=True)

mp_holistic = mp.solutions.holistic

# ========= HELPERS =========
def flatten_landmarks(landmarks, count):
    if landmarks is None:
        return [0.0] * (count * 3)
    out = []
    for lm in landmarks.landmark:
        out.extend([lm.x, lm.y, lm.z])
    return out


def process_video(video_path, out_csv):
    if out_csv.exists():
        return None  # skip

    cap = cv2.VideoCapture(str(video_path))

    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    start = time.time()
    frame_id = 0

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)

        # header
        header = ["frame"]
        for i in range(33):
            header += [f"pose_{i}_x", f"pose_{i}_y", f"pose_{i}_z"]
        for i in range(21):
            header += [f"lh_{i}_x", f"lh_{i}_y", f"lh_{i}_z"]
        for i in range(21):
            header += [f"rh_{i}_x", f"rh_{i}_y", f"rh_{i}_z"]

        writer.writerow(header)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_id += 1

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)

            row = [frame_id]
            row += flatten_landmarks(results.pose_landmarks, 33)
            row += flatten_landmarks(results.left_hand_landmarks, 21)
            row += flatten_landmarks(results.right_hand_landmarks, 21)

            writer.writerow(row)

    end = time.time()

    cap.release()
    holistic.close()

    duration = end - start
    fps = frame_id / duration if duration > 0 else 0

    return frame_id, duration, fps


# ========= MAIN =========
total_frames = 0
total_time = 0
processed_videos = 0

for group_dir in sorted(SRC_DIR.glob("Group_*")):
    print(f"\n=== {group_dir.name} ===")

    for person_dir in group_dir.iterdir():
        if not person_dir.is_dir():
            continue

        for phrase_dir in person_dir.iterdir():
            if not phrase_dir.is_dir():
                continue

            relative = phrase_dir.relative_to(SRC_DIR)
            target_dir = DST_DIR / relative
            target_dir.mkdir(parents=True, exist_ok=True)

            for video_file in phrase_dir.glob("*.mp4"):
                out_csv = target_dir / (video_file.stem + ".csv")

                if out_csv.exists():
                    continue

                print(f"\nProcessing: {video_file}")

                stats = process_video(video_file, out_csv)

                if stats is None:
                    continue

                frames, duration, fps = stats

                total_frames += frames
                total_time += duration
                processed_videos += 1

                print(f"Frames: {frames} | Time: {duration:.2f}s | FPS: {fps:.2f}")

# ========= SUMMARY =========
if total_time > 0:
    overall_fps = total_frames / total_time
else:
    overall_fps = 0

print("\n=== FINAL STATS ===")
print(f"Videos processed: {processed_videos}")
print(f"Total frames: {total_frames}")
print(f"Total time: {total_time:.2f}s")
