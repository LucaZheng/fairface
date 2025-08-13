import cv2
import mediapipe as mp
import numpy as np
from processes.mediapipe.mediapipe_util import mediapipe_init, return_face_feature_areas
from processes.constant import FACE_MESH_REGION_INDICES

class FaceProcessor:
    """人脸检测和处理类：负责人脸检测、裁剪和特征提取"""
    
    def __init__(self, face_detection_confidence=0.9, max_num_faces=1):
        """
        初始化人脸处理器
        
        参数:
            face_detection_confidence: 人脸检测置信度
            max_num_faces: 每帧检测的最大人脸数量
        """
        self.face_detection_confidence = face_detection_confidence
        self.max_num_faces = max_num_faces
        
        # 初始化MediaPipe
        self.mp_face_detection, self.mp_drawing = mediapipe_init()
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1, 
            min_detection_confidence=face_detection_confidence
        )
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False, 
            max_num_faces=1, 
            refine_landmarks=False
        )
        
    def detect_faces(self, frame):
        """
        检测帧中的人脸
        
        参数:
            frame: 输入图像帧
        
        返回:
            results: MediaPipe检测结果
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.face_detection.process(rgb)
        
    def get_best_faces(self, frame, results, max_faces=None):
        """
        获取距离中心最近的几个人脸
        
        参数:
            frame: 输入图像帧
            results: MediaPipe检测结果
            max_faces: 最大人脸数量，不指定则使用初始化时的设置
            
        返回:
            processed_faces: 列表，包含每个人脸的信息字典
        """
        if max_faces is None:
            max_faces = self.max_num_faces
            
        if not results.detections:
            return []
            
        ih, iw, _ = frame.shape
        bboxes = [d.location_data.relative_bounding_box for d in results.detections]
        
        # 计算每个人脸到图像中心的距离
        centers = np.array([
            [bbox.xmin * iw + bbox.width * iw / 2, bbox.ymin * ih + bbox.height * ih / 2]
            for bbox in bboxes
        ])
        frame_center = np.array([iw / 2, ih / 2])
        dists = np.linalg.norm(centers - frame_center, axis=1)
        
        # 选择最近的几个人脸
        indices = np.argsort(dists)[:max_faces]
        
        processed_faces = []
        for i in indices:
            bbox = bboxes[i]
            x, y, w, h = int(bbox.xmin * iw), int(bbox.ymin * ih), int(bbox.width * iw), int(bbox.height * ih)
            
            # 计算方形裁剪区域
            cx = int(x + w / 2)
            cy = int(y + h * 0.5)
            box_size = int(max(w, h) * 1.4)
            x1_square = max(cx - box_size // 2, 0)
            y1_square = max(cy - box_size // 2, 0)
            x2_square = min(cx + box_size // 2, iw)
            y2_square = min(cy + box_size // 2, ih)
            
            # 裁剪人脸
            face_crop_square = frame[y1_square:y2_square, x1_square:x2_square]
            if face_crop_square.size == 0:
                print(f"[WARNING] Empty face crop for detection {i}: coordinates out of bounds")
                continue
                
            # 添加到结果列表
            processed_faces.append({
                'crop': face_crop_square,
                'bbox': (x1_square, y1_square, x2_square, y2_square),
                'index': i,
                'original_bbox': bbox
            })
            
        return processed_faces
        
    def extract_face_features(self, face_crop):
        """
        从人脸裁剪图像中提取特征
        
        参数:
            face_crop: 人脸裁剪图像
            
        返回:
            face_landmarks: 人脸特征点
            region_points: 区域特征点字典
        """
        face_crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        h, w = face_crop_rgb.shape[:2]
        results = self.face_mesh.process(face_crop_rgb)
        
        if not results.multi_face_landmarks:
            return None, None
            
        face_landmarks = results.multi_face_landmarks[0]
        region_points = {}
        
        # 提取特征区域点
        for landmarks in results.multi_face_landmarks:
            for region_name, indices in FACE_MESH_REGION_INDICES.items():
                pts = [(int(landmarks.landmark[i].x * w), int(landmarks.landmark[i].y * h)) 
                      for i in indices]
                region_points[region_name] = pts
                
        return face_landmarks, region_points
        
    def get_region_masks(self, face_crop_rgb, face_landmarks):
        """
        获取人脸区域的蒙版
        
        参数:
            face_crop_rgb: RGB格式的人脸裁剪图像
            face_landmarks: 人脸特征点
            
        返回:
            region_masks: 区域蒙版字典
        """
        return return_face_feature_areas(face_crop_rgb, face_landmarks)
        
    def release(self):
        """释放资源"""
        if hasattr(self, 'face_detection'):
            self.face_detection.close()
        if hasattr(self, 'face_mesh'):
            self.face_mesh.close()
            
    def __enter__(self):
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
