from llama_cpp import Llama
import os
import json

#llm = Llama.from_pretrained(
#    repo_id="TheBloke/phi-2-GGUF",
#    filename="*phi-2.Q4_K_M.gguf",
#    verbose=False
#)

class FaceAnalysisLLM:
    def __init__(self, model_path=None):
        os.environ["LLAMA_CPP_LOG_LEVEL"] = "ERROR"
        if model_path is None:
            model_path = "C:/Users/Luca/.cache/huggingface/hub/models--TheBloke--phi-2-GGUF/snapshots/5a454d977c6438bb9fb2df233c8ca70f21c87420/phi-2.Q4_K_M.gguf"
        
        self.llm = Llama(
            model_path=model_path,
            chat_format="chatml",
            n_ctx=512,
            verbose=False
        )

    def _format_features(self, analysis_json):
        """将JSON分析结果转换为人类可读的字符串"""
        features = []
        
        # 添加主要预测结果
        if analysis_json["feature_analysis"]["final_race"]:
            main_race = analysis_json["feature_analysis"]["final_race"]
            stats = analysis_json["feature_analysis"]["statistics"]
            if main_race in stats:
                percentage = stats[main_race]["percentage"]
                features.append(f"{percentage}% Chance {main_race}")

        # 添加各个区域的分析
        region_mapping = {
            "left_eye_area": "Eyes",
            "right_eye_area": "Eyes",
            "nose": "Nose",
            "mouth": "Mouth",
            "forehead": "Forehead",
            "jaw": "Jaw",
            "left_cheek": "Cheeks",
            "right_cheek": "Cheeks"
        }

        region_results = {}
        for region_key, region_data in analysis_json["region_analysis"].items():
            mapped_name = region_mapping.get(region_key.lower())
            if mapped_name:
                if mapped_name not in region_results:
                    region_results[mapped_name] = region_data["race"]

        # 将区域结果添加到特征列表
        for region, race in region_results.items():
            if race and race != "Uncertain":
                features.append(f"{region}: {race}")

        return ", ".join(features)

    def get_description(self, analysis_json):
        """处理面部分析结果并返回LLM的描述"""
        features = self._format_features(analysis_json)
        
        response = self.llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a mirror that describes people's features with warmth and respect. "
                        "Speak directly to the person as if having a casual conversation. "
                        "Focus on observations and be natural in your response."
                    )
                },
                {
                    "role": "user",
                    "content": f"Hi! These are my features: {features}. What do you see?"
                }
            ],
            temperature=0.6,
            max_tokens=200,
            top_p=0.9
        )
        
        return response["choices"][0]["message"]["content"]

# 使用示例
if __name__ == "__main__":
    # 测试数据
    test_json = {
        "model_prediction": {"race": "Asian"},
        "feature_analysis": {
            "final_race": "Asian",
            "statistics": {"Asian": {"count": 5, "total": 9, "percentage": 55.56}}
        },
        "region_analysis": {
            "left_eye_area": {"name": "Left Eye Area", "race": "Asian"},
            "right_eye_area": {"name": "Right Eye Area", "race": "Asian"},
            "nose": {"name": "Nose", "race": "Uncertain"},
            "mouth": {"name": "Mouth", "race": "White"}
        }
    }
    
    analyzer = FaceAnalysisLLM()
    result = analyzer.get_description(test_json)
    print(result)
