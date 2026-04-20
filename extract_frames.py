import cv2
import os

def extract_frames(video_path, output_folder, step=30):
    # step=30 means "save 1 frame every 30 frames" (approx 1 per second)

    if not os.path.exists(video_path):
        print(f"ERROR: Cannot find {video_path}")
        return

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    cap = cv2.VideoCapture(video_path)
    count = 0
    saved = 0

    print("Starting extraction... this might take a minute.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if count % step == 0:
            filename = os.path.join(output_folder, f"frame_{count:04d}.jpg")
            cv2.imwrite(filename, frame)
            saved += 1
            if saved % 10 == 0:
                print(f"Saved {saved} frames...", end="\r")

        count += 1

    cap.release()
    print(f"\nDone! Saved {saved} images to '{output_folder}'")

if __name__ == "__main__":
    # Make sure you have a video named 'test_video.mp4' !
    extract_frames("test_video.mov", "frames", step=30)