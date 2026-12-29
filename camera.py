"""Run a drone detector on one Raspberry Pi CSI camera."""
import argparse
from time import perf_counter


def run(camera, model, args):
    """Measure the capture loop after three warm-up frames."""
    import cv2

    def detect():
        """Picamera2's RGB888 stream has the BGR byte order YOLO expects."""
        frame = camera.capture_array()
        return model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                             device="cpu", verbose=False, rect=False)[0]

    for _ in range(3):
        detect()

    start = perf_counter()
    frames = hits = 0
    while True:
        result = detect()
        frames += 1
        hits += int(len(result.boxes) > 0)
        if args.show:
            cv2.imshow("Drone detector", result.plot())
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        elapsed = perf_counter() - start
        if elapsed >= 2:
            print(f"{frames / elapsed:.1f} FPS | drone in {hits}/{frames} frames", flush=True)
            frames = hits = 0
            start = perf_counter()


def main():
    """Open the selected CSI camera and release it on exit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="best_ncnn_model")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    from picamera2 import Picamera2
    from ultralytics import YOLO

    model = YOLO(args.model, task="detect")
    with Picamera2(args.camera) as camera:
        config = camera.create_video_configuration(main={"size": (1280, 960), "format": "RGB888"})
        camera.configure(config)
        camera.start()
        try:
            run(camera, model, args)
        except KeyboardInterrupt:
            pass
        finally:
            camera.stop()


if __name__ == "__main__":
    main()
