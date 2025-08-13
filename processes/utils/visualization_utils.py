import cv2
import numpy as np

def draw_face_box(frame, coords, color=(33, 222, 255), thickness=2):
    """
    在图像上绘制人脸检测框
    
    参数:
        frame: 要绘制的图像
        coords: 坐标元组 (x1, y1, x2, y2)
        color: 框的颜色，默认为#FFDE21 (BGR格式)
        thickness: 框的线宽
    """
    x1, y1, x2, y2 = coords
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    return frame

def draw_label(frame, label_text, position, font_scale=0.6, bg_color=(33, 222, 255), text_color=(0, 0, 0)):
    """
    在图像上绘制带背景的标签文本
    
    参数:
        frame: 要绘制的图像
        label_text: 要显示的文本，可以包含换行符
        position: 标签左上角位置 (x, y)
        font_scale: 字体大小
        bg_color: 背景颜色
        text_color: 文本颜色
    """
    if not label_text:
        return frame
        
    x, y = position
    lines = label_text.split('\n')
    
    for idx_line, line in enumerate(lines):
        y_offset = y - 10 - (len(lines) * 12) + idx_line * 22
        (text_w, text_h), baseline = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        
        # 绘制背景
        cv2.rectangle(frame, (x, y_offset - text_h - 4), 
                     (x + text_w, y_offset + baseline + 4), bg_color, -1)
        
        # 绘制文本
        cv2.putText(frame, line, (x, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                   font_scale, text_color, 1, cv2.LINE_AA)
    
    return frame

def create_blended_image(face_crop, visualization, image_weight=0.8):
    """
    将原始图像与可视化图像混合
    
    参数:
        face_crop: 原始人脸图像
        visualization: 可视化图像
        image_weight: 原始图像的权重 (0-1)
    
    返回:
        blended: 混合后的图像
    """
    # 归一化处理
    face_crop_float = cv2.normalize(face_crop, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    visualization_float = cv2.normalize(visualization, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    
    # 混合图像
    blended = visualization_float * (1 - image_weight) + face_crop_float * image_weight
    
    # 转回uint8格式
    return (blended * 255).astype(np.uint8)

def apply_region_colors(visualization_float, region_masks, region_main_colors):
    """
    在可视化图像上应用区域主色
    
    参数:
        visualization_float: 归一化的可视化图像 (0-1范围)
        region_masks: 区域蒙版字典
        region_main_colors: 区域主色字典
    
    返回:
        visualization_float: 更新后的可视化图像
    """
    for region_name, fixed_color in region_main_colors.items():
        if fixed_color not in [None, 'uncertain']:
            try:
                region_mask = region_masks[region_name]
                color_array = np.array(fixed_color, dtype=np.float32) / 255.0
                mask = (region_mask == 255)
                visualization_float[mask] = color_array
            except Exception as e:
                print(f"[WARNING] Error applying fixed color for {region_name}: {e}")
    
    return visualization_float

def process_visualization(visualization, face_crop_square, region_masks=None, region_main_colors=None, image_weight=0.8):
    """
    处理DFF可视化结果，应用区域颜色并与原始图像混合
    
    参数:
        visualization: DFF生成的可视化图像
        face_crop_square: 原始人脸图像
        region_masks: 区域蒙版字典
        region_main_colors: 区域主色字典
        image_weight: 原始图像的权重
    
    返回:
        blended: 最终混合后的图像
    """
    # 归一化处理
    visualization_float = cv2.normalize(visualization, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    face_crop_float = cv2.normalize(face_crop_square, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    
    # 如果提供了区域蒙版和颜色，应用区域颜色
    if region_masks is not None and region_main_colors is not None:
        visualization_float = apply_region_colors(visualization_float, region_masks, region_main_colors)
    
    # 混合图像
    blended = visualization_float * (1 - image_weight) + face_crop_float * image_weight
    
    # 转回uint8格式
    return (blended * 255).astype(np.uint8)
    
def process_raw_dff_visualization(visualization, face_crop_square, concept_mask, alpha=0.3):
    """
    处理原始DFF可视化结果（非区域模式）
    
    参数:
        visualization: DFF生成的可视化图像
        face_crop_square: 原始人脸图像
        concept_mask: 概念掩码
        alpha: 混合透明度
        
    返回:
        blended: 混合后的图像
    """
    # 归一化处理
    face_crop_float = cv2.normalize(face_crop_square, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    visualization_float = cv2.normalize(visualization, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    
    # 创建三通道掩码
    concept_mask_3c = np.stack([concept_mask]*3, axis=-1)
    
    # 混合图像
    blended = face_crop_float.copy()
    blended[concept_mask_3c == 1] = (
        visualization_float[concept_mask_3c == 1] * alpha + face_crop_float[concept_mask_3c == 1] * (1 - alpha)
    )
    
    # 转回uint8格式
    return (blended * 255).astype(np.uint8)
