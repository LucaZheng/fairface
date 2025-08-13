import warnings
warnings.filterwarnings('ignore')
# others
import numpy as np
from scipy.special import softmax
import cv2
from collections import deque, Counter
# torch
import torch
# dff
from .deep_feature_factorization import dff
from .utils.image import preprocess_image
from .utils.image import show_factorization_on_image

# 人脸检测状态类
class FaceState:
    def __init__(self):
        self.last_face_center = None  # 上一帧人脸中心点位置 (相对坐标)
        self.no_face_frames = 0  # 连续没有检测到人脸的帧数

# 创建全局状态实例
_face_state = FaceState()

def check_face_change(face_bbox=None, frame_shape=None, displacement_threshold=0.15, no_face_threshold=5):
    """检查是否换人（通过人脸位置突变或人脸消失检测）
    
    Args:
        face_bbox: 人脸检测框，包含xmin, ymin, width, height (相对坐标)，没有检测到人脸时为None
        frame_shape: 视频帧的形状 (h, w, c)
        displacement_threshold: 人脸移动距离阈值，相对于画面宽度的比例
        no_face_threshold: 认为换人的无人脸帧数阈值
        
    Returns:
        bool: 是否检测到换人
        str: 换人原因描述（用于调试）
    """
    global _face_state
    
    # 没有检测到人脸的情况
    if face_bbox is None:
        _face_state.no_face_frames += 1
        if _face_state.no_face_frames > no_face_threshold:
            _face_state.last_face_center = None
            return True, f"Face lost for {_face_state.no_face_frames} frames"
        return False, ""
    
    # 检测到人脸，计算中心点
    ih, iw = frame_shape[:2]
    cx = int((face_bbox.xmin + face_bbox.width/2) * iw)
    cy = int((face_bbox.ymin + face_bbox.height/2) * ih)
    curr_center = np.array([cx/iw, cy/ih])  # 转换为相对坐标(0-1范围)
    
    # 检查是否发生瞬移
    if _face_state.last_face_center is not None:
        displacement = np.linalg.norm(curr_center - _face_state.last_face_center)
        if displacement > displacement_threshold:
            _face_state.last_face_center = curr_center  # 更新参考位置
            _face_state.no_face_frames = 0  # 重置计数器
            return True, f"Sudden movement detected (d={displacement:.2f})"
    
    # 更新状态
    _face_state.last_face_center = curr_center
    _face_state.no_face_frames = 0
    return False, ""

def reset_color_history(region_color_buffers, region_main_colors, main_color_history=None, frame_learn=20):
    """重置所有颜色相关的历史记录
    
    Args:
        region_color_buffers: 区域颜色缓存字典
        region_main_colors: 区域主色字典
        main_color_history: 主色历史记录字典
        frame_learn: 颜色学习帧数
    
    Returns:
        tuple: (新的color_buffers, 新的main_colors, 新的color_history)
    """
    if region_color_buffers is None:
        return None, None, None
        
    new_buffers = {name: deque(maxlen=frame_learn) for name in region_color_buffers.keys()}
    new_colors = {name: None for name in region_main_colors.keys()}
    new_history = {name: [] for name in region_color_buffers.keys()} if main_color_history else None
    
    return new_buffers, new_colors, new_history

# 固定的颜色映射
fixed_colors = {
        0: (255, 255, 255),  # White
        1: (0, 0, 255),      # Black
        2: (0, 255, 255),    # Latino_Hispanic
        3: (255, 0, 0),      # East Asian
        4: (0, 255, 0),      # Southeast Asian
        5: (255, 255, 0),    # Indian
        6: (255, 0, 255),    # Middle Eastern
    }

# preprocess img
def get_image(img_source):
    """优化的图像预处理函数
    
    Args:
        img_source: 输入图像(uint8 BGR/RGB)
        
    Returns:
        tuple: (原图, 归一化图像, 模型输入tensor)
    """
    img = img_source
    # 使用cv2.normalize替代手动除法，性能更好
    rgb_img_float = cv2.normalize(img, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    
    # 预处理为模型输入
    input_tensor = preprocess_image(rgb_img_float,
                                  mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225])
    
    return img, rgb_img_float, input_tensor


# Combine same class prob together 
def merge_explanations_by_class(explanations, component_to_class, n_classes):
    merged = np.zeros((n_classes, *explanations.shape[1:]), dtype=np.float32)
    for comp_idx, class_idx in enumerate(component_to_class):
        merged[class_idx] += explanations[comp_idx]
    return merged

def draw_legend_on_frame(frame, concept_labels, origin=(10, 30), font_scale=0.6, font_thickness=1):
    x, y = origin
    for item in concept_labels:
        label = item['label']
        color = item['color']
        bgr_color = tuple(int(c) for c in color)

        # Draw color box
        cv2.rectangle(frame, (x, y - 10), (x + 20, y + 10), bgr_color, -1)
        # Draw label text
        color = bgr_color

        text_color = (0, 0, 0) 
        # 黑边
        cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        # 白字
        cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        y += 30

# deep feature factorization
def visualize_image(model, dff, img_source, labels, device, n_components=5, concept_explaination=0.8, image_weight=0.3, region_fill_mode=False, region_fill_threshold=0.6, draw_region_lines=False, region_masks=None, region_points=None, region_main_colors=None):
    # Load and preprocess image
    img, rgb_img_float, input_tensor = get_image(img_source)
    input_tensor = input_tensor.to(device)

    # Fairface Model Prediction
    with torch.no_grad():
        outputs = model(input_tensor)
        race_logits = outputs[:, :7]
        # 在GPU上完成softmax
        race_probs = torch.softmax(race_logits, dim=1)
        # 一次性传输回CPU
        race_probs = race_probs.cpu().numpy().squeeze()
        pred_idx = int(np.argmax(race_probs))
        pred_label = f"Confidence: {np.round(race_probs[pred_idx] * 100, 1)}%\nPredicted Race: {labels[pred_idx]}"

    # DFF outputs concepts and explanations
    _, batch_explanations, concept_outputs = dff(input_tensor, n_components)
    # 将数据转到GPU上进行softmax
    concept_outputs = torch.from_numpy(concept_outputs).to(device)
    concept_outputs = torch.softmax(concept_outputs, dim=-1)
    # 一次性传回CPU
    concept_outputs = concept_outputs.cpu().numpy()
    concept_classes = np.argmax(concept_outputs[:, :7], axis=1)

    used_class_idxs = []
    concept_labels = []
    for cls in concept_classes:
        if cls not in used_class_idxs:
            used_class_idxs.append(cls)
            concept_labels.append({
                "label": f"{labels[cls]}",
                "color": fixed_colors[cls],
                "class_idx": cls
            })
  
    # 对每个 explanation 热力图做空间筛查，只保留强度大于阈值的像素
    explanations = batch_explanations[0][:len(concept_classes)]
    # 预分配数组以提高性能
    filtered_explanations = np.zeros((len(explanations), *explanations[0].shape), dtype=np.float32)
    
    # 获取 mediapipe 脸部 mask（只保留脸部区域）
    from processes.mediapipe.mediapipe_util import return_mask
    face_mask = return_mask(img)
    face_mask_bin = (face_mask == 255)
    
    # 计算阈值比例
    threshold_ratio = concept_explaination - 0.6 if region_fill_mode else concept_explaination
    threshold_ratio = max(0.2, threshold_ratio) if region_fill_mode else threshold_ratio
    
    # 使用向量化操作处理所有explanations
    for idx, exp in enumerate(explanations):
        max_val = np.max(exp)
        mask = exp >= (threshold_ratio * max_val)
        filtered_explanations[idx] = np.where(mask & face_mask_bin, exp, 0)

    # -------- region整块填色功能，可选 --------
    # for filters:
    # concept magnitude filter will be set by concept_explanation - 0.6 as default
    # and region will only be filled if concept score(classified possibility > 0.6)
    if region_fill_mode:
        if region_masks is None:
            raise ValueError("region_masks must be provided when region_fill_mode is True")
        base_img = img.copy()
        region_vis = base_img.copy()
        # 合成所有region的union区域
        all_region_mask = np.zeros(region_vis.shape[:2], dtype=bool)
        for region_mask in region_masks.values():
            all_region_mask |= (region_mask == 255)

        # 集成buffer和主色判断
        # 全局变量建议在主程序初始化：
        # region_color_buffers = {name: deque(maxlen=100) for name in region_masks.keys()}
        # region_main_colors = {name: None for name in region_masks.keys()}
        # frame_count = 0
        # 这里假定主程序每帧调用本函数后会更新buffer和main_colors
        # 这里只负责渲染

        # 统计每帧最佳颜色
        best_concept_colors = {}
        for region_name, region_mask in region_masks.items():
            region_mask_bin = (region_mask == 255)
            region_pixels = np.sum(region_mask_bin)
            if region_pixels == 0:
                best_concept_colors[region_name] = None
                continue
            best_concept = -1
            best_ratio = 0
            for idx, filtered in enumerate(filtered_explanations):
                concept_pixels = np.sum((filtered > 0) & region_mask_bin)
                ratio = concept_pixels / region_pixels
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_concept = idx
            if best_ratio >= region_fill_threshold and best_concept >= 0:
                color = fixed_colors[concept_classes[best_concept]]
                best_concept_colors[region_name] = color
            else:
                best_concept_colors[region_name] = None

        # 渲染区域，优先用主色
        # 使用传入的 region_main_colors 参数，而不是动态导入
        if 'region_main_colors' not in locals() or region_main_colors is None:
            region_main_colors = {name: None for name in region_masks.keys()}

        for region_name, region_mask in region_masks.items():
            region_mask_bin = (region_mask == 255)
            main_color = region_main_colors.get(region_name, None)
            if main_color == 'uncertain':
                # 黑白信号色（棋盘格）
                idxs = np.indices(region_vis[..., 0].shape)
                chess = ((idxs[0] // 8 + idxs[1] // 8) % 2) * 255
                for c in range(3):
                    region_vis[..., c][region_mask_bin] = chess[region_mask_bin]
            elif main_color is not None:
                color = main_color
                for c in range(3):
                    region_vis[..., c][region_mask_bin] = (
                        color[c] * image_weight + base_img[..., c][region_mask_bin] * (1 - image_weight)
                    )
            elif best_concept_colors[region_name] is not None:
                color = best_concept_colors[region_name]
                for c in range(3):
                    region_vis[..., c][region_mask_bin] = (
                        color[c] * image_weight + base_img[..., c][region_mask_bin] * (1 - image_weight)
                    )

        # 非union区域强制为base_img
        region_vis[~all_region_mask] = base_img[~all_region_mask]
        # 可选：画region轮廓线
        if draw_region_lines:
            if region_points is None:
                raise ValueError("region_points must be provided when draw_region_lines is True")
            for pts in region_points.values():
                if len(pts) > 1:
                    cv2.polylines(region_vis, [np.array(pts, np.int32)], isClosed=True, color=(255,255,255), thickness=2)
        region_vis = np.clip(region_vis, 0, 255).astype(np.uint8)
        visualization_resized = cv2.resize(region_vis, (img.shape[1], img.shape[0]))
        # 返回best_concept_colors，主程序可用来统计buffer
        return visualization_resized, pred_label, concept_labels, best_concept_colors

    # Visualize
    visualization = show_factorization_on_image(
        rgb_img_float,
        filtered_explanations,
        colors=[fixed_colors[cls] for cls in concept_classes],
        image_weight=image_weight,
        concept_labels=None
    )
    visualization_resized = cv2.resize(visualization, (img.shape[1], img.shape[0]))
    

    # 合并所有 concept 区域为一个 mask（只要有 concept 就为1，否则为0）
    concept_mask = np.sum(filtered_explanations, axis=0)
    concept_mask = (concept_mask > 0).astype(np.uint8)

    return visualization_resized, pred_label, concept_labels, concept_mask

