import cv2
import mediapipe as mp
import open3d as o3d
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
connections = mp.solutions.face_mesh.FACEMESH_TESSELATION

cap = cv2.VideoCapture(0)

vis = None
lineset = None
initialized = False
smoothed_points = None
alpha = 0.5  # smoothing factor, 0 = very slow, 1 = no smoothing

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark
        points = np.array([[p.x, p.y, p.z] for p in lm])

        # Initialize smoothed points
        if smoothed_points is None:
            smoothed_points = points.copy()
        else:
            # Exponential smoothing
            smoothed_points = alpha * points + (1 - alpha) * smoothed_points

        line_indices = np.array([[c[0], c[1]] for c in connections])

        if not initialized:
            vis = o3d.visualization.Visualizer()
            vis.create_window(window_name="ADAM's Face")

            lineset = o3d.geometry.LineSet()
            lineset.points = o3d.utility.Vector3dVector(smoothed_points)
            lineset.lines = o3d.utility.Vector2iVector(line_indices)
            vis.add_geometry(lineset)
            initialized = True
        else:
            lineset.points = o3d.utility.Vector3dVector(smoothed_points)
            vis.update_geometry(lineset)
            vis.poll_events()
            vis.update_renderer()

    cv2.imshow("Your Face", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
if initialized:
    vis.destroy_window()
