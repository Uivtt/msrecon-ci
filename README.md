# captcha pipeline

阿里云 AliyunCaptcha 2.0（INPAINTING）验证码的采集与定位研究。

## 结构

| 文件 | 作用 |
|---|---|
| `collect_long.py` | 批量采集 bg/pz，断点续采，支持 `COLLECT_DEADLINE_H` |
| `calibrate.py` | 用标准图做差，alpha 混合重建，像素级定位真值 |
| `build_dataset.py` | 三元组转训练集，带 overlap / recon_err 校验 |
| `train_cnn.py` | 一维 x 定位模型（y 已知，300 类分类） |
| `.github/workflows/collect.yml` | CI 采集 |
| `.github/workflows/train.yml` | CI 训练 |

## 已确认的结论

- 验证码为阿里云 AliyunCaptcha 2.0，`CaptchaType=INPAINTING`
- 初始化接口 `POST https://183lxic.captcha-open-southeast.aliyuncs.com/`，`SceneId=17d1r5bup`
- 图片 CDN 无签名：`https://static-captcha-sgp.aliyuncs.com/qst/aigc/online/2/<uuid>/*.png`
- 滑块的 y 偏移 == 目标 y，因此位置问题是一维的
- 前端为 alpha 混合渲染，硬阈值贴图会有 1-4 灰度级系统误差
- 位置校验极宽松，随机落点 93%-100% 通过
- 单图无纹理信号：梯度比判据下真值排 251/260
