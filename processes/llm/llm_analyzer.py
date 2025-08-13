import datetime
import json
from collections import Counter

def analyze_regions_with_llm(color_analyzer, fixed_colors, race_labels, llm_processor, label):
    """
    使用LLM分析面部区域颜色并生成报告
    
    参数:
        color_analyzer: 颜色分析器实例
        fixed_colors: 固定颜色字典
        race_labels: 种族标签字典
        llm_processor: LLM处理器实例
        label: 模型预测的标签文本
        
    返回:
        summary: 分析结果摘要
    """
    # 检查是否所有颜色都已固定
    region_main_colors = color_analyzer.region_main_colors
    if any(color in [None, 'uncertain'] for color in region_main_colors.values()):
        return None
    
    # 获取颜色到种族的映射
    color_to_race = {tuple(color): race for race, color in fixed_colors.items()}
    
    # 按照指定顺序输出每个区域的种族
    region_order = [
        'LEFT_EYE_AREA', 'RIGHT_EYE_AREA', 'MOUTH', 'NOSE',
        'PHILTRAL_REGION', 'JAW', 'FOREHEAD', 'LEFT_CHEEK', 'RIGHT_CHEEK'
    ]
    
    # 统计每个种族的特征数量
    race_counts = Counter()
    region_results = {}  # 存储每个区域的种族结果
    total_valid_regions = 0
    
    for region in region_order:
        region_color = region_main_colors.get(region)
        if region_color != 'uncertain' and region_color is not None:
            race_idx = color_to_race.get(tuple(region_color))
            if race_idx is not None:  # 确保找到了对应的种族
                race_name = race_labels.get(race_idx, 'Unknown')
                race_counts[race_name] += 1
                region_results[region] = race_name
                total_valid_regions += 1
    
    # 根据特征统计确定最终种族
    final_race = "Uncertain"
    if total_valid_regions > 0:
        most_common_race, count = race_counts.most_common(1)[0]
        ratio = count / total_valid_regions
        if ratio >= 0.5:  # 如果某个种族的特征占比超过50%
            final_race = most_common_race
    
    # 生成结构化的JSON格式总结报告
    summary = {
        "model_prediction": {
            "race": label.split('\n')[1].replace('Predicted Race: ', '') if label else None
        },
        "feature_analysis": {
            "final_race": final_race,
            "statistics": {
                race: {
                    "count": count,
                    "total": total_valid_regions,
                    "percentage": round(count/total_valid_regions * 100, 2)
                }
                for race, count in race_counts.most_common()
            }
        },
        "region_analysis": {
            region.lower(): {
                "name": region.replace('_', ' ').title(),
                "race": region_results.get(region)
            }
            for region in region_order if region in region_results
        },
        "metadata": {
            "total_regions_analyzed": total_valid_regions,
            "confidence_threshold": 0.5,
            "timestamp": datetime.datetime.now().isoformat()
        }
    }
    
    # 输出结构化报告
    print("\n=== Face Analysis Summary ===")
    print(json.dumps(summary, indent=2))
    print("=========================")
    
    # 处理分析结果
    if llm_processor is not None:
        llm_processor.process_analysis(summary)
        
    return summary
