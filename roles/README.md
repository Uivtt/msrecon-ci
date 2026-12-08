# 团队流水线

## 角色与产物

| 角色 | 职责 | 产物 | 分支 |
|---|---|---|---|
| 采集员 ×3（每 lane） | 抓 bg/pz | `raw/bg`,`raw/pz`,`meta.jsonl` | `lane{N}/collect-{a,b,c}` |
| 整理员 ×1（每 lane） | 三路合并去重 | 同上（去重后） | `lane{N}/merge` |
| 重建员 ×1（每 lane） | 对齐重建原图+真值 | `groups/*/` | `lane{N}/rebuild` |
| 重组整理员 ×1 | 两 lane 合并去重 | `groups/*/`（全集） | `merge-rebuild` |
| 校准师 ×1 | 像素级校准+质量门限 | `dataset/*` | `calibrate` |
| 训练师 ×1 | 训练模型 | `runs/model.pt` | `train` |
| 主仓 | 最终汇总 | — | `main` |

## 流转

```
lane1: collect-a/b/c ──PR──> merge ──PR──> rebuild ─┐
                                                    ├─PR─> merge-rebuild ──PR──> calibrate ──PR──> train ──PR──> main
lane2: collect-a/b/c ──PR──> merge ──PR──> rebuild ─┘
```

每个角色只读上游分支的产物，写自己的分支，PR 由下游角色触发时自动合并。

## 去重原则

- 采集：按 bg 的 md5 去重
- 整理：三路合并，同 md5 保留首个
- 重建：按组的成员集合去重（成员重合 >50% 视为同组）
- 重组整理：两 lane 的组按成员集合合并
- 校准：按 (bg_md5, x, y) 去重
- 训练：按 dataset 版本号幂等
