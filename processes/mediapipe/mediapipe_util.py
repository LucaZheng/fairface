# --- Imports ---
import numpy as np
import cv2
import mediapipe as mp

# --- Functions ---
def return_mask(image, draw_landmarks=False):
    """
    返回人脸mask，draw_landmarks=True时在mask上画所有landmarks点（仅用于调试）。
    """
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=False) as face_mesh:
        results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if results.multi_face_landmarks:
            for landmarks in results.multi_face_landmarks:
                points = [(int(p.x * w), int(p.y * h)) for p in landmarks.landmark]
                hull = cv2.convexHull(np.array(points))
                cv2.fillConvexPoly(mask, hull, 255)
                if draw_landmarks:
                    for x, y in points:
                        cv2.circle(mask, (x, y), 1, 20, -1)
    return mask

def return_face_feature_areas(image, face_landmarks):
    """
    返回每个facial region的独立mask, dict: {region_name: mask}
    依赖constant.FACE_MESH_REGION_INDICES: {region_name: [indices]}
    """
    h, w = image.shape[:2]
    from processes.constant import FACE_MESH_REGION_INDICES
    region_masks = {}
    # 兼容单人脸和多脸
    if hasattr(face_landmarks, 'landmark'):
        landmarks_list = [face_landmarks]
    else:
        landmarks_list = face_landmarks
    for landmarks in landmarks_list:
        for region_name, indices in FACE_MESH_REGION_INDICES.items():
            mask = np.zeros((h, w), dtype=np.uint8)
            pts = [(int(landmarks.landmark[i].x * w), int(landmarks.landmark[i].y * h)) for i in indices]
            face_feature = np.array(pts, np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [face_feature], 255)
            region_masks[region_name] = mask
    return region_masks

def mediapipe_init():
    mp_face_detection = mp.solutions.face_detection
    mp_drawing = mp.solutions.drawing_utils
    return mp_face_detection, mp_drawing

