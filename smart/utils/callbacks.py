import torch
from pytorch_lightning.callbacks import Callback


class EmptyCacheCallback(Callback):
    # 배치 1 + 씬마다 텐서 크기가 달라 캐시가 조각나 VRAM 물리 용량을 넘기면, 드라이버가 초과분을
    # 시스템 메모리로 넘겨줘서(OOM 없이) 스텝이 수 배 느려짐 — 주기적으로 캐시를 비워서 방지.
    def __init__(self, every_n_steps: int = 1):
        self.every_n_steps = max(1, int(every_n_steps))

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if batch_idx % self.every_n_steps == 0:
            torch.cuda.empty_cache()
