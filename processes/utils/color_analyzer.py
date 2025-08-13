from collections import deque, Counter

class ColorAnalyzer:
    """用于分析和管理面部区域颜色的类"""
    
    def __init__(self, frame_learn=20, total_frame_learn=100):
        """
        初始化颜色分析器
        
        参数:
            frame_learn: 每个区域学习颜色的帧数
            total_frame_learn: 总学习帧数，用于统计主色
        """
        self.frame_learn = frame_learn
        self.total_frame_learn = total_frame_learn
        self.region_color_buffers = None
        self.region_main_colors = None
        self.main_color_history = None
        self.face_frame_count = 0
        
    def initialize_buffers(self, region_names):
        """
        初始化区域颜色缓冲区
        
        参数:
            region_names: 区域名称列表
        """
        self.region_color_buffers = {name: deque(maxlen=self.frame_learn) for name in region_names}
        self.region_main_colors = {name: None for name in region_names}
        self.main_color_history = {name: deque(maxlen=self.total_frame_learn) for name in region_names}
        self.face_frame_count = 0
        
    def record_colors(self, best_concept_colors):
        """
        记录当前帧的区域颜色
        
        参数:
            best_concept_colors: 每个区域的最佳颜色字典
        """
        if best_concept_colors is None or self.region_color_buffers is None:
            return
            
        for region_name, color in best_concept_colors.items():
            if region_name in self.region_color_buffers:
                self.region_color_buffers[region_name].append(tuple(color) if color is not None else None)
                
    def update_face_frame_count(self):
        """增加当前人脸的帧计数并返回"""
        self.face_frame_count += 1
        return self.face_frame_count
        
    def analyze_color_distribution(self):
        """
        分析颜色分布并更新主色
        
        返回:
            是否有任何区域的主色被更新
        """
        if self.face_frame_count < self.total_frame_learn:
            return False
            
        unfixed_regions = [name for name, color in self.region_main_colors.items() 
                          if color in [None, 'uncertain']]
        
        if not unfixed_regions:
            return False
            
        print(f"[INFO] Face frames: {self.face_frame_count}, analyzing color distribution for unfixed regions...")
        updated = False
        
        for region_name in unfixed_regions:
            buffer = self.region_color_buffers[region_name]
            color_counts = Counter([c for c in buffer if c is not None])
            total = sum(color_counts.values())
            
            if total > self.frame_learn * 0.5:  # 确保有足够的样本
                main_color, count = color_counts.most_common(1)[0]
                # 降低阈值到50%，因为颜色可能会有自然变化
                if count / total >= 0.5:
                    print(f"[INFO] Fixed {region_name} color: {main_color} (frequency: {count/total:.2f})")
                    self.region_main_colors[region_name] = main_color
                    updated = True
                else:
                    print(f"[INFO] No dominant color for {region_name} (max frequency: {count/total:.2f})")
                    self.region_main_colors[region_name] = 'uncertain'
            else:
                print(f"[INFO] Not enough samples for {region_name} ({total} < {self.frame_learn * 0.5})")
                self.region_main_colors[region_name] = 'uncertain'
                
        return updated
        
    def reset(self):
        """重置颜色分析器，用于新的人脸"""
        self.face_frame_count = 0
        if self.region_color_buffers is not None:
            for buffer in self.region_color_buffers.values():
                buffer.clear()
        if self.main_color_history is not None:
            for history in self.main_color_history.values():
                history.clear()
        if self.region_main_colors is not None:
            self.region_main_colors = {name: None for name in self.region_main_colors.keys()}
