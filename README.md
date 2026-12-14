# FaceRoPE-FlashVSR

单张人脸照片引导的全画幅 4× 视频超分。目标环境为单机 4 张 RTX PRO 5000 72 GB 训练、单张 GPU 推理。

冻结 FlashVSR+ Turbo 和人脸模型。适配器在 TCDecoder 最后一次时间展开后，按可见的规范人脸表面检索参考图高频细节。默认 67,940 个可训练参数。每帧由原解码器生成整幅画面，支持多个人物各用一张照片。实际画质和显存待真机验证。

| 入口 | 用途 |
|---|---|
| [运行指南](GUIDE.md) | 环境、权重、CSV、四卡训练、续训、单卡推理、私有发布 |
| [回答记录](LAST_ANSWER.md) | 本次交付说明与上一轮方案回顾 |
| [研究设计](docs/DESIGN.md) | 规范几何、频带、门控监督和消融 |
| [验证记录](docs/VALIDATION.md) | 已跑测试、待运行项目和验收条件 |
| [外部依赖](THIRD_PARTY.md) | 权重来源和代码边界 |

## 首次运行

在项目根目录按 [GUIDE.md](GUIDE.md) 设置环境和路径。准备好真实数据、权重与一段已配对的低分辨率视频后，可运行小规模流程。

```bash
bash scripts/run_experiment.sh
```

默认每个划分尝试 16 条记录，执行 20 次训练更新、独立测试和单卡推理。这是接入检查。正式实验应更换输出目录并按指南扩大缓存。仓库不附带训练数据、参考照片、第三方模型或训练后的适配器权重。

纯 CPU 核心测试只依赖 Python、NumPy、SciPy、Pillow 和 FFmpeg。安装 PyTorch 和 torchvision 后可进一步执行 `bash scripts/smoke.sh` 和 `bash scripts/smoke_ddp.sh`。

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest tests.test_pipeline tests.test_portable -v
```
