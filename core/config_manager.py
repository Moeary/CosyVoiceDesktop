import json
import os
from typing import Dict, Any

class ConfigManager:
    """配置管理器，用于持久化保存应用设置"""
    
    def __init__(self, config_path: str = "app_config.json"):
        self.config_path = config_path
        self.config: Dict[str, Any] = {
            "theme": "Light",
            "voice_config_path": "",
            "project_name": "project",
            "output_dir": "./output",
            "cosyvoice_model_path": "./pretrained_models",
            "wetext_model_path": "./pretrained_models",
            "llm_base_url": "",
            "llm_api_key": "",
            "llm_model": "",
            "llm_timeout_sec": 60,
            "llm_auto_apply": False,
            "llm_agent_mode": True,
            "llm_agent_review_rounds": 2,
            "llm_agent_review_steps": 10,
            "llm_agent_auto_cast": True,
            # 校对后先弹出角色名单让用户确认或提意见重跑，再生成角色表
            "llm_agent_interactive": True,
            # 语气导演：名单确认后逐句细分语气，角色表按语气生成指令控制变体（每个角色多一次调用，默认关闭）
            "llm_agent_tone_direction": False,
            # 自动匹配参考音频时上次使用的目录
            "voice_library_dir": "",
            # 留空使用 core/role_agent/skills/novel-role-assign/SKILL.md
            "llm_agent_skill_path": "",
            "default_speaker_name": "",
            "api_port": 9880,
            "api_host": "127.0.0.1",
            "min_text_length": 5,
            "auto_load_model": False,
        }
        self.load_config()

    def load_config(self):
        """加载配置"""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    saved_config = json.load(f)
                    self.config.update(saved_config)
            except Exception as e:
                print(f"Error loading config: {e}")

    def save_config(self):
        """保存配置"""
        try:
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving config: {e}")

    def get(self, key: str, default: Any = None) -> Any:
        return self.config.get(key, default)

    def set(self, key: str, value: Any):
        self.config[key] = value
        self.save_config()
