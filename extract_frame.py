"""
Pull a single frame out of a video and save it as a PNG.

Handy for eyeballing focus and lighting, or for grabbing a calibration
frame to measure the pixel size against a stage micrometer.

Usage:
    python extract_frame.py VIDEO [--time SECONDS] [--out FILE]
"""

import argparse

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", help="path to the video file")
    parser.add_argument("--time", type=float, default=0.0,
                        help="timestamp to grab, in seconds (default: 0)")
    parser.add_argument("--out", default="frame.png",
                        help="output PNG path (default: frame.png)")
    args = parser.parse_args()

    video = cv2.VideoCapture(args.video)
    video.set(cv2.CAP_PROP_POS_MSEC, args.time * 1000)

    success, frame = video.read()
    video.release()

    if not success:
        raise SystemExit(f"Could not read a frame at {args.time} s from {args.video}")

    cv2.imwrite(args.out, frame)
    print(f"Saved {args.out} (frame at {args.time} s)")


if __name__ == "__main__":
    main()
