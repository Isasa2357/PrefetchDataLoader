
from dataclasses import dataclass
from enum import Enum
from typing import Any
from queue import Queue

import threading

import torch
from torch.utils.data import DataLoader

from .util import upload_list_tensor

@dataclass(slots=True, eq=False)
class DataSlot:
    data_id:int
    batch: list[torch.Tensor]

    uploaded_done: torch.Event
    compute_done: torch.Event

def upload_worker(
        dataloader: DataLoader,
        device: torch.device,  
        dst_queue: Queue[DataSlot], 
        slot_pool: Queue[DataSlot], 
        max_dst_queue_size: int, 
        consume_cv: threading.Condition, 
        eoit: bool) -> None:
    '''
    データローダーから取り出したバッチをdst_queueに入れるワーカー

    Args:
        dataloader: アップロードするバッチを取り出すデータローダー
        dst_queue: アップロード後にバッチを格納するキュー
        slot_pool: データスロットのプール．
        consume_cv: バッチの消費シグナル．
        eoit: end of iterator．データローダーを消費し終わったときにtrueになる
    '''

    next_data_id = 0
    for batch in dataloader:

        # dst_queueが満杯になるまで繰り返す
        if dst_queue.qsize() < max_dst_queue_size:
            slot = slot_pool.get()
            
            slot.data_id = next_data_id
            slot.batch = upload_list_tensor(batch, device, non_blocking=True)
            
            dst_queue.put(slot)

            next_data_id += 1

        # 消費の通知がされるまで待機
        consume_cv.wait()

    eoit = True

class DevicePrefetchDataLoader:
    def __init__(self, dataloader: DataLoader, prefetch_size: int, device:torch.device):

        self._loader = dataloader
        self._prefetch_size = prefetch_size
        self._device = device
        self._stream = torch.Stream(self._device)

        self._slots: Queue[DataSlot]
        self._slots_pool: Queue[DataSlot]
        self._in_used_slot: DataSlot

        self._consume_cv = threading.Condition()
        self._eoit = False
        self._uplader = threading.Thread(
            target=upload_worker, 
            args=(
                self._loader, 
                self._device, 
                self._slots, 
                self._slots_pool, 
                self._prefetch_size, 
                self._consume_cv, 
                self._eoit), 
            daemon=True)

    def __iter__(self):
        return self

    def __next__(self):
        pass



