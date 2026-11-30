from pydantic import BaseModel


class AiBatchMode(BaseModel):
    enabled: bool
    """识别和汇总是否改用百炼 Batch 异步推理。"""
