"""Camera demonstration for ADAM's Buffalo_L face recognizer.

Press E to enroll the single visible face under a name.
Press Q to quit.
"""
import cv2

from adam.mind.perception.face_recognition import FaceRecognizer


def main():
    recognizer = FaceRecognizer()
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        recognizer.close()
        raise RuntimeError("Could not open camera")

    print("ADAM face recognition ready. Press E to enroll; Q to quit.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read camera frame.")
                break

            # Keep the unmodified camera frame for enrollment; display overlays
            # must not become part of the stored face embedding.
            raw_frame = frame.copy()
            matches = recognizer.recognize(raw_frame)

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
        camera.release()
        cv2.destroyAllWindows()
        recognizer.close()


if __name__ == "__main__":
    main()
