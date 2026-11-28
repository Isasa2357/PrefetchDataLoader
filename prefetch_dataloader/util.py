
import torch

def empty_like_list_tensor(src: list[torch.Tensor], device: torch.device) -> list[torch.Tensor]:
    ret: list[torch.Tensor] = list()

    for t in src:
        ret.append(torch.empty_like(t))

    return ret

def upload_list_tensor(src: list[torch.Tensor], device: torch.device, non_blocking: bool) -> list[torch.Tensor]:
    '''
    list[torch.Tensor]のテンソルをデバイスへ転送する

    Args:
        lst: 転送されるテンソルが格納されたリスト
        device: 転送先デバイス
    '''
    uploaded_lst = empty_like_list_tensor(src, device)
    for i in range(len(src)):
        uploaded_lst[i] = src[i].to(device=device, non_blocking=non_blocking)

    return uploaded_lst

