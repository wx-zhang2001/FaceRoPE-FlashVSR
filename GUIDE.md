# FaceRoPE-FlashVSR 运行指南

适用于 Linux 单机 4 张 RTX PRO 5000 72 GB。四卡提取缓存时，每个进程在自己的 GPU 上运行一份冻结主干。训练时每张卡回放局部特征并同步适配器梯度。部署只用一个进程与一张卡。单个样本的显存上限仍取决于单卡容量。

## 1. 创建 GitHub 私有仓库

仅限初次下载的 ZIP。先将它解压到其他 Git 项目之外，在项目根目录运行。需要 Git、GitHub CLI 和 Python 3。可在 Mac 上完成发布，再从服务器克隆仓库。

```bash
bash scripts/publish_private.sh
```

输入目标账号的 GitHub 用户名。若尚未登录，脚本会打开 GitHub 官方登录流程。首次提交含 GitHub Actions 工作流，因此登录请求包含 workflow 权限。已有账号若缺少该权限，可以执行 `gh auth refresh -h github.com -s workflow`。如需切换，使用 `gh auth switch`。只在 GitHub 官方页面授权，不要把密码或令牌写进脚本。

脚本先核对发布清单和登录名，仅创建名为 `FaceRoPE-FlashVSR` 的私有仓库，也可接管本人同名空私有仓库。若仓库公开、归属不符或已有内容，会停止。提交只包含清单内文件。推送后复查可见性并比对远端与本地 main 的提交。中途推送失败时，先检查远端状态，勿强推或清空现有仓库。若远端已成功而本地未确认，用 `gh repo view --json visibility,url` 和 `git ls-remote origin refs/heads/main` 核实。

## 2. 运行环境和路径

从项目根目录运行下列命令。使用独立环境，以免影响原 TIGER 工程。示例使用 Python 3.11、PyTorch 2.7.1 cu128、torchvision 0.22.1 和 CUDA 12.8 编译工具链，沿用原项目记录的 Blackwell 环境。需要兼容的 NVIDIA 驱动、C++ 编译器、Git、FFmpeg 和 ffprobe。先用 `nvidia-smi`、`nvcc --version` 确认目标节点。

```bash
conda create -n facerope4 -c conda-forge python=3.11 pip ffmpeg -y
conda activate facerope4
# 如果节点没有 CUDA 开发工具，再在这个环境内安装
# conda install -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-driver-dev=12.8
export PRETRAIN_ROOT="$HOME/ZWX/pretrain"
export FLASH_ROOT="$PRETRAIN_ROOT/FlashVSR_Plus"
export FACE_ROOT="$PRETRAIN_ROOT/TIGER"
export FVSR="$HOME/data/FVSR"
export CACHE="$HOME/scratch/facerope-pilot"
export RUN="$PWD/runs/pilot"
export LR_VIDEO="$HOME/data/example/lr.mp4"
export REF_IMAGE="$HOME/data/example/ref.png"
bash scripts/bootstrap.sh
```

把上述路径改为实际路径。优先将 CACHE 放在同一台服务器四个进程都能访问的本地 SSD。已有 FACE_ROOT 可直接指向旧项目的人脸权重根目录。FLASH_ROOT 应为尚不存在的目录或指定版本的独立仓库。脚本固定 FlashVSR+ 和 nvdiffrast 的 Git 提交，遇到不同版本的现有仓库会停止。可选感知损失另装 `python -m pip install lpips`。

## 3. 权重

| 根目录 | 必需文件 |
|---|---|
| FLASH_ROOT | `ckpts/turbo/dit.safetensors`、`ckpts/turbo/lq_proj_in.safetensors`、`ckpts/TCDecoder.ckpt` |
| FLASH_ROOT | `prompt_tensor/posi_prompt.pth`，随上游源码提供 |
| FACE_ROOT | `DDFAV3/net_recon.pth`、`DDFAV3/face_model.npy`、`DDFAV3/similarity_Lm3D_all.mat` |
| FACE_ROOT | `insightface_models/models/buffalo_l/det_10g.onnx`、`insightface_models/models/buffalo_l/w600k_r50.onnx` |

若本地已有文件，可直接运行检查。缺文件时可先检查下载计划，确认来源与使用条件后再下载。仅缺主干时，下载命令只传 `--flash-root`。网络端仓库布局若改变，脚本会报告无法唯一定位的文件。也可参考 [来源表](THIRD_PARTY.md) 手动放置。下载会保留已有文件，记录下载版本和 SHA256，Hugging Face 缓存和目标路径均需要磁盘空间。三维模型的 NPY 包含 pickle 数据，仅使用可信文件。

```bash
python fetch_weights.py --flash-root "$FLASH_ROOT" --face-root "$FACE_ROOT" --plan
python fetch_weights.py --flash-root "$FLASH_ROOT" --face-root "$FACE_ROOT"
python check_setup.py --flash-root "$FLASH_ROOT" --face-root "$FACE_ROOT" --load
```

## 4. 接入检查

先验证梯度和检查点，再测真实模型。CPU 合成测试不需要 GPU 或权重。设置 FLASH_ROOT 时会额外验证上游 TCDecoder 随机权重的缓存回放。

```bash
bash scripts/smoke.sh
bash scripts/smoke_ddp.sh
# 手工分配四张卡时再设置。Slurm 已经设置时保留原值
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3}"
DEVICE=cuda bash scripts/smoke_ddp.sh
python verify_gpu.py --flash-root "$FLASH_ROOT" --face-root "$FACE_ROOT" \
  --input-video "$LR_VIDEO" --reference-image "$REF_IMAGE" --scale 4 --frames 17
```

最后一步使用匹配的一人视频和参考照片。若输入已插值至目标尺寸，改用 `--scale 1`。它用输入作为诊断目标，检查局部回放与原始解码、旋转尺度梯度和在线写入，不保存训练权重。17 帧用于跨过第一段 13 帧的边界。若只在首段检测到人脸，应换一段跨段可见的视频。诊断阈值 4 为 8 位像素平均误差的粗略排错值。

已有 FVSR 视频与参考图时，可运行真实媒体冒烟流程。该入口不会调用 `make_smoke_cache.py`，也不会修改原始媒体；它只选取现有片段并生成一个小型 CSV 清单，支持 `genvideo/FSR_xxx_xxx/` 千条分片布局。默认使用 2 个训练身份、1 个验证身份和 2 个测试身份，依次完成预检、真实特征提取、两步训练、续训到第三步、正确/错误参考与零强度测试、Oracle，以及带参考图和训练检查点的 4× 单卡视频推理。推理探测会从入选视频截取少量帧并缩小为临时 LR 输入，该文件仅用于验证完整推理链路，不替代原始数据集。输出检查包括帧数、宽高和实际人脸写入次数。请为缓存和输出使用新目录。

```bash
export FVSR="$HOME/data/FVSR"
export CACHE="$HOME/scratch/facerope-existing-smoke"
export RUN="$PWD/runs/existing-smoke"
DEVICE=cuda:0 bash scripts/smoke_existing.sh
```

## 5. FVSR 数据格式

默认在 FVSR 根目录读取 `face_ref_pairs_100k.csv`，路径相对 FVSR。视频为 HQ 或伪 HQ。若由生成模型提供目标，请在实验中注明伪真值。每张参考照片应只有一个清晰人脸。多个参考路径使用分号分隔，单次随机选一张，验证与测试固定第一张可用照片。

```csv
id,identity,output_video,reference_images
clip001,person_a,video/001.mp4,ref/a1.png;ref/a2.png
clip002,person_b,video/002.mp4,ref/b.png
```

该片段仅演示格式。身份字符串的 SHA256 前八位取十六进制整数后对 100 取余，0–1 为验证，2–3 为测试，其他训练。小数据集可能产生空划分。训练错配需要至少两个训练身份，错参考测试需要至少两个测试身份。视频或参考文件被标注为多个身份时拒绝读取，同一视频重复行只保留第一条可用记录。请确保同一人没有多个身份编号。

```bash
python prepare_data.py --data-root "$FVSR" --cache "$CACHE" --split train --preflight --limit 2
```

检查 `$CACHE/qa` 下的首帧与退化参数。默认输出 1344×768、9 帧、4×。FFmpeg 解码后按相同比例缩放并复制边缘补齐，保留画幅。先模拟模糊、缩放与 JPEG，再加入可选二次模糊、LR 传感器噪声与 JPEG，最后双三次插值到目标尺寸。参数在片段内共享，噪声逐帧采样。此实现与旧项目的退化分布有区别，做对照时应使用相同输入。若希望尽量减小补边，应将宽高配置为源视频相近的长宽比。

## 6. 四卡训练

**小规模接入**。以下命令在新 RUN 下自动执行环境、合成四卡、真实回放、提取、上限诊断、训练、三组独立测试和单卡推理。要求前面的路径均已设置，LR_VIDEO 为真实低分辨率视频。训练和测试的身份数量须满足上一节要求。

```bash
LIMIT=16 STEPS=20 bash scripts/run_experiment.sh
```

**在线训练（大数据、少量轮次）**。`train_online.py` 直接从现有视频和参考图现场退化并提取冻结特征，随后立即训练适配器，不保存全量训练片段的 `.pt` 特征缓存。输出目录只包含检查点、配置和指标。多卡无匹配位置会同步跳过，续训保存统一的 `online_cursor`。小验证/测试缓存仍用于重复评估和消融。

先为分片视频布局生成一次修正后的完整清单。训练和验证都在线提取，不需要评估缓存：

```bash
export CSV="$PWD/runs/dataset-main/available_pairs.csv"
python scripts/build_available_manifest.py --data-root "$FVSR" --output "$CSV"
export RUN="$PWD/runs/online-main"
bash scripts/online_gpu.sh
```

`online_gpu.sh` 默认四卡、梯度累积 2、每次更新 8 段、5000 步，验证直接在线进行并记录无匹配数量。NCCL 异常时可显式追加 `--backend gloo`，但应记录通信后端及性能差异。续训时追加 `--resume "$RUN/last.pt" --max-steps 7500`，必须使用同一清单和提取配置，不能在续训中增加数据。当前仅 SDPA 后端时建议先用 `640×384` 做链路测试；原始 `1344×768` 可使用已验证的 `triton_block_sparse` 后端。缓存版流程仍适用于多轮回放和多组消融。

**正式分步执行（缓存版）**。为正式数据另选目录，先按 64 条候选预估磁盘，再分批扩大。下列 `--limit` 是四卡合计候选数量。训练分片独立写盘，进程启动时检查数据快照。验证与测试使用相同提取配置。

```bash
export CACHE="$HOME/scratch/facerope-main"
export RUN="$PWD/runs/main"
for part in train val test; do
  bash scripts/four_gpu.sh prepare "$part" --limit 64
done
du -sh "$CACHE"
python oracle.py --cache "$CACHE" --limit 3 --steps 50 --out runs/oracle.json
# 评估缓存体积和写入上限后再扩大训练规模
bash scripts/four_gpu.sh prepare train --offset 64 --limit 960
bash scripts/four_gpu.sh train --max-steps 5000
```

设 `--limit 0` 遍历指定划分。更换配置、数据版本或权重时另建缓存目录。用 `--view 1` 生成额外训练视图。提取按 `--offset` 和 `--limit` 先取片段再分四份，已有文件跳过。坏视频默认报错，显式加 `--skip-broken` 后记录失败并跳过。每进程的计数和提取峰值显存在 `reports/`，分别统计新增、沿用、参考图失败、无匹配和坏片段。重跑时不要对多份有重叠的报告直接求和。

单张 256×256 的人脸区域仅 BF16 特征约占 4 MiB/帧，另有目标图像、邻居索引和参考信息。实际缓存大小随检测面积而变。先做小批试验，避免一次生成全数据集导致磁盘耗尽。修改训练缓存清单后应新开训练。

| 参数 | 四卡脚本默认值 |
|---|---|
| 训练对象 | 67,940 个适配器参数，默认 rank 8 |
| 优化器 | AdamW，学习率 0.0003，权重衰减 0.01，梯度裁剪 1.0 |
| 每次更新 | 每卡每微步 1 段，累积 2 次，共 8 段，每段至多 3 个有效观测 |
| 采样 | 每轮打乱，四卡分配不同索引，尾部不足 4 条丢弃。当总样本不足 4 条时允许重复 |
| 负样本 | 默认 10% 换成错误身份，目标为冻结基线 |
| 数值精度 | 主干 BF16，缓存回放、优化和适配器 FP32 |
| 验证 | 每 250 步及末步验证，固定抽最多 64 条，分卡求和后按片段平均 |
| 保存 | rank 0 写入 best.pt、last.pt、step-*.pt、config.json 和 metrics.jsonl |

验证依据为可见脸部高频 MAE。查看 `val_hf_mae` 与 `val_base_hf_mae`，同时记录 `gate`、`rope_grad_l1`、`valid_frames` 和四卡最大训练显存 `peak_train_mib`。该峰值不含验证或其他进程。四张卡不能保证固定显存余量。训练显存紧张时先减小 `--frames-per-step`，提取阶段则减小 `--height` 和 `--width`，并更换缓存目录。长度需为 4n+1，宽高应为 16 和倍率的倍数。

```bash
# 从 last.pt 继续，总步数须高于已有步数
bash scripts/four_gpu.sh resume --max-steps 7500
# Slurm 场景用下面的提交方式替代直接启动，按集群要求补分区
sbatch scripts/train.slurm train --max-steps 5000
```

续训检查模型配置、冻结尾部签名、提取元数据、缓存文件列表、卡数、学习率、帧数、负样本比例和梯度累积。不要在续训期间增加样本。单节点 Slurm 示例申请四卡和 28 个 CPU 核心，分区和配额以实际调度系统为准。不要叠加四个 Slurm task 和每个 task 四个 torchrun 进程。

## 7. 独立测试和单卡推理

```bash
export CHECKPOINT="$RUN/best.pt"
CUDA_VISIBLE_DEVICES=0 python test.py --cache "$CACHE" --checkpoint "$CHECKPOINT" --out "$RUN/eval"
CUDA_VISIBLE_DEVICES=0 python test.py --cache "$CACHE" --checkpoint "$CHECKPOINT" --out "$RUN/wrong" --wrong-reference
CUDA_VISIBLE_DEVICES=0 python test.py --cache "$CACHE" --checkpoint "$CHECKPOINT" --out "$RUN/off" --strength 0
CUDA_VISIBLE_DEVICES=0 bash scripts/infer_one.sh "$LR_VIDEO" "$REF_IMAGE" "$RUN/guided.mp4" \
  --png-dir "$RUN/png_guided"
CUDA_VISIBLE_DEVICES=0 python infer.py --flash-root "$FLASH_ROOT" --input-video "$LR_VIDEO" \
  --scale 4 --output "$RUN/baseline.mp4" --png-dir "$RUN/png_base"
```

未训练适配器对照必须显式使用 `--untrained`，并同时提供 `--face-root` 与 `--reference-image`，不能传 `--checkpoint`。输出统计中的 `adapter_mode` 应为 `untrained`。`scripts/make_four_way_comparison.py` 可按低清输入、GT、官方 Turbo、Ours 未训练适配器的顺序生成四联视频。

如果 Slurm 已分配其他编号，请保留原掩码并选择其中一张卡。推理脚本默认选当前可见的第一张卡，可追加 `--reference-image second.png` 为第二个人提供参考。没有可靠匹配时使用冻结基线。默认检测匹配余弦阈值 0.32、双向分数差 0.06，需要验证集校准。仅在确认同一人且画面始终是单人时使用 `--trust-single`。测试错身份时禁用此选项。

视频默认输出静音 MP4 和统计 JSON。输出路径和 PNG 目录须为新路径。已预先放大的输入应加 `--scale 1`。超长视频按时间流式处理，`--decode-every` 默认为 4 个 latent。大画幅仍受单卡空间显存限制。推理吞吐包含视频读取、检测、超分和写帧，不含初始化、参考编码和文件最终封装。

单个缓存只包括检测成功的局部区域。`test.py` 输出 `per_clip.csv` 与 `summary.json`，错参考测试保留查询几何并重算近邻。系统级错配需要另用错误参考图运行推理。若有逐帧对齐的 GT 及白色人脸掩码，使用同名 PNG 做全帧评估。

```bash
python evaluate.py --target gt_png --base "$RUN/png_base" --pred "$RUN/png_guided" \
  --masks mask_png --out "$RUN/full.json"
```

无掩码时省略 `--masks`。比较正常参考、错误参考和零强度，并检查背景变化与相邻帧误差。输出相邻帧误差没有使用光流。参见 [研究设计](docs/DESIGN.md) 和 [验证范围](docs/VALIDATION.md)。
