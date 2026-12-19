"""Experimental face-mesh visualization using MediaPipe and Open3D."""


# Experiment entry point: keep camera/model initialization out of module import.
def main():
    # Optional computer-vision dependencies are loaded only when the demo runs.
    import cv2
    import mediapipe as mp
    import numpy as np
    import open3d as o3d

    # Landmark model and mesh topology.
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
    )
    connections = mp.solutions.face_mesh.FACEMESH_TESSELATION
    line_indices = np.array([[edge[0], edge[1]] for edge in connections])

    # Camera and visualization state.
    capture = cv2.VideoCapture(0)
    visualizer = None
    mesh_lines = None
    initialized = False
    smoothed_points = None
    alpha = 0.5  # 0 = maximum smoothing; 1 = no smoothing.

    try:
        # Frame loop: detect landmarks, smooth motion, and update the 3D mesh.
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                points = np.array(
                    [[point.x, point.y, point.z] for point in landmarks]
                )

                # Exponential smoothing reduces frame-to-frame landmark jitter.
                if smoothed_points is None:
                    smoothed_points = points.copy()
                else:
                    smoothed_points = (
                        alpha * points + (1 - alpha) * smoothed_points
                    )

                # Create the Open3D window once, then update its geometry.
                if not initialized:
                    visualizer = o3d.visualization.Visualizer()
                    visualizer.create_window(window_name="ADAM's Face")
                    mesh_lines = o3d.geometry.LineSet()
                    mesh_lines.points = o3d.utility.Vector3dVector(
                        smoothed_points
                    )
                    mesh_lines.lines = o3d.utility.Vector2iVector(
                        line_indices
                    )
                    visualizer.add_geometry(mesh_lines)
                    initialized = True
                else:
                    mesh_lines.points = o3d.utility.Vector3dVector(
                        smoothed_points
                    )
                    visualizer.update_geometry(mesh_lines)

            # Display the camera image and service the 3D visualization window.
            cv2.imshow("Your Face", frame)
            if initialized:
                visualizer.poll_events()
                visualizer.update_renderer()

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Resource cleanup: release camera, windows, and MediaPipe graph.
        capture.release()
        cv2.destroyAllWindows()
        if initialized:
            visualizer.destroy_window()
        face_mesh.close()


# Script entry point.
if __name__ == "__main__":
    main()
