import argparse
import os

import cv2


def extract_frames(video_path, output_folder, frame_interval=1):
	"""Save every ``frame_interval``-th frame from a video as a JPEG."""
	if frame_interval < 1:
		raise ValueError("frame_interval must be at least 1")

	os.makedirs(output_folder, exist_ok=True)
	capture = cv2.VideoCapture(video_path)
	if not capture.isOpened():
		print("Error: Cannot open video.")
		capture.release()
		return

	frame_count = 0
	saved_count = 0
	try:
		while True:
			success, frame = capture.read()
			if not success:
				break

			if frame_count % frame_interval == 0:
				filename = os.path.join(
					output_folder, f"frame_{saved_count:05d}.jpg"
				)
				if cv2.imwrite(filename, frame):
					saved_count += 1
				else:
					print(f"Error: Could not write frame to {filename}")

			frame_count += 1
	finally:
		capture.release()

	print("Total frames:", frame_count)
	print("Saved frames:", saved_count)


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Extract frames from a video")
	parser.add_argument("--video", required=True, help="Input video path")
	parser.add_argument("--output", required=True, help="Output folder")
	parser.add_argument(
		"--interval", type=int, default=1,
		help="Save one frame every N frames (default: 1)",
	)
	args = parser.parse_args()

	if args.interval < 1:
		parser.error("Interval must be at least 1")

	extract_frames(args.video, args.output, args.interval)
