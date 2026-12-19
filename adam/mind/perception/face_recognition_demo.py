"""Camera demonstration for ADAM's Buffalo_L face recognizer.

Press E to enroll the single visible face under a name.
Press Q to quit.
"""


# Demo entry point: optional camera/model dependencies load only when run.
def main():
    # Local dependencies and recognizer are created at runtime, not import time.
    import cv2

    from adam.mind.perception.face_recognition import FaceRecognizer

    recognizer = FaceRecognizer()
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        recognizer.close()
        camera.release()
        raise RuntimeError("Could not open camera")

    print("ADAM face recognition ready. Press E to enroll; Q to quit.")

    try:
        # Camera loop: recognize each frame and draw temporary display overlays.
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read camera frame.")
                break

            # Keep original pixels for embeddings; never enroll the drawn overlay.
            raw_frame = frame.copy()
            matches = recognizer.recognize(raw_frame)

            # Display section: show each detected face and its current match.
            for match in matches:
                x1, y1, x2, y2 = match.bbox
                label = (
                    f"{match.name} ({match.similarity:.2f})"
                    if match.recognized
                    else "Unknown"
                )
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 80), 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 220, 80),
                    2,
                )

            cv2.imshow("ADAM - Buffalo_L", frame)
            key = cv2.waitKey(1) & 0xFF

            # User controls: quit or attach an operator-supplied label.
            if key == ord("q"):
                break
            if key == ord("e"):
                if len(matches) != 1:
                    print("Enrollment requires exactly one visible face.")
                    continue
                name = input("Name for this face: ").strip()
                try:
                    identity_id = recognizer.enroll(raw_frame, name)
                    print(f"Enrolled {name} as {identity_id}")
                except (ValueError, IndexError) as error:
                    print(f"Enrollment failed: {error}")
    finally:
        # Resource cleanup: close camera, display windows, and SQLite connection.
        camera.release()
        cv2.destroyAllWindows()
        recognizer.close()


# Script entry point.
if __name__ == "__main__":
    main()
