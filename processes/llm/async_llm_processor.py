from llama_cpp import Llama
import os
import json
from queue import Queue
from threading import Thread
import time
import pyttsx3  # 添加语音引擎

class AsyncFaceAnalysisLLM:
    def __init__(self, model_path=None, enable_voice=True):
        os.environ["LLAMA_CPP_LOG_LEVEL"] = "ERROR"
        if model_path is None:
            model_path = "C:/Users/Luca/.cache/huggingface/hub/models--TheBloke--phi-2-GGUF/snapshots/5a454d977c6438bb9fb2df233c8ca70f21c87420/phi-2.Q4_K_M.gguf"
        
        # 初始化语音引擎
        self.enable_voice = enable_voice
        self.engine = None
        if enable_voice:
            self._init_voice_engine()
        
        self.llm = Llama(
            model_path=model_path,
            chat_format="chatml",
            n_ctx=512,
            verbose=False
        )
        
        self.request_queue = Queue()
        self.worker_thread = Thread(target=self._process_queue, daemon=True)
        self.worker_thread.start()
        
    def _format_features(self, analysis_json):
        """将JSON分析结果转换为人类可读的字符串"""
        features = []
        
        if analysis_json["feature_analysis"]["final_race"]:
            main_race = analysis_json["feature_analysis"]["final_race"]
            stats = analysis_json["feature_analysis"]["statistics"]
            if main_race in stats:
                percentage = stats[main_race]["percentage"]
                features.append(f"{percentage}% Chance {main_race}")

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

        for region, race in region_results.items():
            if race and race != "Uncertain":
                features.append(f"{region}: {race}")

        return ", ".join(features)

    def _process_queue(self):
        """后台线程处理队列中的请求"""
        while True:
            try:
                analysis_json = self.request_queue.get()
                if analysis_json is None:  # 退出信号
                    break
                    
                features = self._format_features(analysis_json)
                # 分析特征的多样性
                unique_races = set()
                for feature in features.split(', '):
                    if ':' in feature:
                        race = feature.split(': ')[1]
                        unique_races.add(race)
                diversity_level = len(unique_races)

                # 根据多样性调整提示
                if diversity_level >= 3:
                    context = "diverse and unique blend of features"
                    example_response = ("Through my observation, I notice a fascinating diversity in your features. Your face shows an intriguing blend of different characteristics, making your appearance uniquely multicultural. Let me share what I see in detail...")
                elif diversity_level == 2:
                    context = "interesting combination of features"
                    example_response = ("Through my observation, I've discovered an interesting combination in your features. You show a distinct blend of different characteristics that create a unique harmony. Let me share what I see...")
                else:
                    context = "distinctive features"
                    example_response = ("Through my careful observation, I've discovered some distinctive features in your face. Let me share what I see in detail...")

                response = self.llm.create_chat_completion(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                f"You are a friendly AI having a casual chat about someone's {context}. Talk like you're having a relaxed conversation with a friend:"
                                "\n- Use casual, everyday language (like 'You know what's cool?' or 'Hey, can I tell you what I notice?')"
                                "\n- Make observations in a chatty, friendly way"
                                "\n- Keep it light and natural, like you're talking to a friend"
                                "\n- Don't use formal or academic language"
                                "\n- React with genuine enthusiasm, but stay real"
                                "\n- Share your observations like you're making cool discoveries"
                            )
                        },
                        {
                            "role": "user",
                            "content": "Example input: 50% Chance East Asian, Eyes: East Asian, Nose: East Asian, Mouth: White"
                        },
                        {
                            "role": "assistant",
                            "content": "Hey, you know what's really cool? As I look at your features, I can see this amazing mix! Your eyes and nose have this lovely East Asian look, while your mouth has more of a White appearance. It's like a perfect blend that makes you uniquely you. Want me to tell you more about what I see?"
                        },
                        {
                            "role": "user",
                            "content": f"Tell me what you notice about my features! Here are the details: {features}"
                        }
                    ],
                    temperature=0.8,
                    max_tokens=300,
                    top_p=0.9
                )
                
                description = response["choices"][0]["message"]["content"]
                print("\n=== AI Mirror Description ===")
                print(description)
                print("=========================\n")
                
                # 如果启用了语音，重新初始化引擎并朗读描述内容
                if self.enable_voice:
                    try:
                        # 每次处理新的输入都重新初始化引擎
                        self._init_voice_engine()
                        if self.engine:
                            print("[INFO] Starting new voice synthesis...")
                            self.engine.say(description)
                            self.engine.runAndWait()
                            print("[INFO] Voice synthesis completed")
                    except Exception as e:
                        print(f"[WARNING] Error in voice synthesis: {e}")
                        self.engine = None  # 清除引擎实例，下次将重新创建
                
            except Exception as e:
                print(f"\n[WARNING] Error in LLM processing: {e}")
            finally:
                self.request_queue.task_done()

    def process_analysis(self, analysis_json):
        """异步处理面部分析结果"""
        self.request_queue.put(analysis_json)

    def _init_voice_engine(self):
        """初始化或重新初始化语音引擎"""
        try:
            # 如果已存在引擎实例，先完全停止并清除
            if self.engine:
                try:
                    self.engine.stop()
                except:
                    pass
                self.engine = None
            
            print("[INFO] Initializing new voice engine...")
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', 150)    # 语速
            self.engine.setProperty('volume', 0.9)  # 音量
        except Exception as e:
            print(f"[WARNING] Error initializing voice engine: {e}")
            self.engine = None

    def shutdown(self):
        """关闭处理器"""
        self.request_queue.put(None)  # 发送退出信号
        self.worker_thread.join()
        if self.enable_voice and self.engine:
            self.engine.stop()

# 使用示例
if __name__ == "__main__":
    # 测试数据
    test_json = {
    "model_prediction": {
        "race": "East Asian"
    },
    "feature_analysis": {
        "final_race": "East Asian",
        "statistics": {
        "Uncertain": {
            "count": 0,
            "total": 9,
            "percentage": 50
        }
        }
    },
    "region_analysis": {
        "left_eye_area": {
        "name": "Left Eye Area",
        "race": "White"
        },
        "right_eye_area": {
        "name": "Right Eye Area",
        "race": "East Asian"
        },
        "mouth": {
        "name": "Mouth",
        "race": "White"
        },
        "nose": {
        "name": "Nose",
        "race": "Black"
        },
        "philtral_region": {
        "name": "Philtral Region",
        "race": "Lation"
        },
        "jaw": {
        "name": "Jaw",
        "race": "East Asian"
        },
        "forehead": {
        "name": "Forehead",
        "race": "Uncertain"
        },
        "left_cheek": {
        "name": "Left Cheek",
        "race": "East Asian"
        },
        "right_cheek": {
        "name": "Right Cheek",
        "race": "Uncertain"
        }
    },
    "metadata": {
        "total_regions_analyzed": 9,
        "confidence_threshold": 0.5,
        "timestamp": "2025-08-12T13:43:21.291873"
    }
    }
    
    analyzer = AsyncFaceAnalysisLLM()
    analyzer.process_analysis(test_json)
    analyzer.request_queue.join()  # 等待所有任务处理完毕
    analyzer.shutdown()
