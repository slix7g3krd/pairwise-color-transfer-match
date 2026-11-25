# pairwise-color-transfer-match

## 领域

游戏、图形与多媒体

## 主题

色彩迁移匹配

## 说明

区域统计、色度限幅与原位深写回。

初始状态下 `imaging/color_transfer_match.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
