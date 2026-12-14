# 依赖与来源

本工程基于前一版 FaceRoPE-FlashVSR 继续开发。参考了用户的 TIGER + FACE_RoPE 研究项目和 [TIGER](https://github.com/PixCtrol/Tiger) 的条件设计。按已有权重及数据格式新写了检测解码、身份对齐、三维投影、数据采样和两阶段退化。仓库不附带原项目、第三方源码树、模型、数据集或身份特征。

| 组件 | 外部来源与使用范围 |
|---|---|
| FlashVSR+ Turbo | [源码固定版本](https://github.com/OpenImagingLab/FlashVSR_Plus/tree/b515ffc6dba57fdc9ad84c66cadd87d05f27590a) 与 [模型](https://huggingface.co/ruchangyao/FlashVSR_plus)，运行时通过 FLASH_ROOT 导入 |
| 三维人脸 | [3DDFA-V3](https://github.com/wang-zidu/3DDFA-V3) 的 [资产和 ResNet50 权重](https://huggingface.co/datasets/Zidu-Wang/3DDFA-V3)，通过 torchvision 读取骨干与所需系数头 |
| 检测及身份 | [InsightFace](https://github.com/deepinsight/insightface) 的 Buffalo-L 输入和关键点约定，兼容原项目所用的 [ONNX 文件](https://huggingface.co/immich-app/buffalo_l)，由 ONNX Runtime 在 CPU 运行 |
| 栅格化 | [nvdiffrast](https://github.com/NVlabs/nvdiffrast/tree/253ac4fcea7de5f396371124af597e6cc957bfae) 负责 CUDA 网格可见性 |
| 其他 | [PyTorch](https://pytorch.org/)、[FFmpeg](https://ffmpeg.org/)、OpenCV、NumPy、SciPy、Pillow 等通过外部环境提供 |

代码与模型权重各自适用来源方的使用条件。请按授权使用人脸素材和资产。缓存能包含可恢复的人物特征和目标图像，禁止将运行目录作为项目源码上传。项目没有为自有部分设定公开分发许可证。
