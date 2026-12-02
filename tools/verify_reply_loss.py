"""验证分块交叉熵与完整交叉熵的值、梯度和提示词掩码一致。"""
import json
import torch
from train_local_native_adapter import checkpointed_head_loss


def main():
    torch.set_num_threads(1)
    torch.manual_seed(20261202)
    results = []
    for length in [1, 32, 33, 80]:
        head = torch.nn.Linear(16, 101)
        head.requires_grad_(False)
        hidden = torch.randn(1, length + 6, 16, requires_grad=True)
        labels = torch.randint(0, 101, (1, length + 6))
        labels[:, :6] = -100
        shifted = labels[:, 1:]
        mask = shifted != -100
        full = torch.nn.functional.cross_entropy(head(hidden[:, :-1]).reshape(-1, 101), shifted.reshape(-1), ignore_index=-100)
        full.backward()
        expected = hidden.grad.clone()
        hidden.grad = None
        chunked = checkpointed_head_loss(head, hidden[:, :-1][mask], shifted[mask])
        chunked.backward()
        assert torch.allclose(full, chunked, atol=1e-6, rtol=1e-6)
        assert torch.allclose(expected, hidden.grad, atol=1e-6, rtol=1e-6)
        results.append({'回复token数': length, 'loss差': float(abs(full.detach()-chunked.detach())),
                        '最大梯度差': float((expected-hidden.grad).abs().max())})
    print(json.dumps({'验证': 'CPU值、梯度和掩码一致；不替代真实GPU显存试跑', 'cases': results}, ensure_ascii=False))


if __name__ == '__main__':
    main()
