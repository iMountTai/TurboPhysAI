# Kairos 3.2 LIBERO 后训练

## 1. 配置环境

按[安装指南](../../docs/zh/get_started/installation.md)创建容器并安装当前分支的 TurboPhysAI。以下示例将 TurboPhysAI 仓库挂载到 `/workspace/TurboPhysAI`。

### 训练依赖

在 `hcu-aitraining:torch2.13.0-dtk26.10-py3.12` 容器中安装 TurboPhysAI 后，保留镜像中的 PyTorch、DeepSpeed 和 PyAV，使用 Accelerate 1.8.1。使用独立目录安装 [LIBERO 训练依赖](requirements.txt)。官方源码使用 Transformers 5.2.0 的 `Qwen2_5_VisionRotaryEmbedding` 接口。

```bash
cd /workspace/TurboPhysAI
export KAIROS_DEPS=/workspace/kairos-deps
python -m pip install --no-deps --target "$KAIROS_DEPS" -r model_examples/Kairos3.2/requirements.txt
export PYTHONPATH="$KAIROS_DEPS:${PYTHONPATH:-}"
python -c 'import megatron.core, mmengine, peft, transformers; print(transformers.__version__)'
```

此清单用于上述镜像的 LIBERO 训练路径。Megatron Core 的分布式检查点、MMEngine 的可视化和 Transformers 命令行工具等功能需要额外依赖。

在 BW（`gfx936`）上，如果 Qwen3.5 前向在 `causal_conv1d_cuda.causal_conv1d_fwd` 处报 `hipErrorNoBinaryForGpu`，可在 Kairos 专用容器中卸载该可选扩展并重新启动训练。Transformers 会使用 PyTorch 的深度卷积和 SiLU。扩展可正常运行时无需处理。

```bash
python -m pip uninstall -y causal-conv1d
```

## 2. 准备模型源码

```bash
mkdir -p /workspace/model
cd /workspace/model
git clone https://github.com/kairos-agi/kairos32.git
cd /workspace/model/kairos32
git checkout --detach 76533f053ffa0d284df6c231f618b607c5f3b3ab
```

## 3. 准备数据与预训练权重

参考官方仓库 [docs/TRAINING_zh.md](https://github.com/kairos-agi/kairos32/blob/76533f053ffa0d284df6c231f618b607c5f3b3ab/docs/TRAINING_zh.md) 完成以下准备：

1. 下载预训练权重（`Kairos3.2-WAM-14B-Base`、`Qwen3.5-9B`、`Wan2.2_VAE.pth` 以及用于数据预处理的 `CD-LAM`）并放置在本地目录。
2. 按官方流程完成 LIBERO / LeRobot v2.x 数据转换、UAS 统计量与 CD-LAM 潜在动作提取（`tools/convert_libero.py`、`tools/compute_uas_stats.py`、`tools/extract_latents.py`、`tools/compute_latent_stats.py`）。
3. 使用随附的 [libero_hcu.py](libero_hcu.py) 加载上游 LIBERO 配置，数据和权重路径通过下方环境变量传入。


## 4. 单机八卡 ZeRO-2 训练

每卡微批为 4，梯度累积 2 次，全局批量为 64。默认训练 15,000 步。将 `DATA` 和 `WEIGHTS` 替换为容器内的数据和权重目录。

```bash
cd /workspace/model/kairos32
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export EXAMPLE=/workspace/TurboPhysAI/model_examples/Kairos3.2
DATA=/data/kairos32/data_full
WEIGHTS=/data/kairos32/checkpoints
export KAIROS_DATA="$DATA/libero_spatial_kairos,$DATA/libero_object_kairos,$DATA/libero_goal_kairos,$DATA/libero_10_kairos"
export KAIROS_STATS="$DATA/libero_uas_stats.json"
export KAIROS_LATENT_STATS="$DATA/libero_latent_stats.json"
export KAIROS_PRETRAINED="$WEIGHTS/Kairos3.2-WAM-14B-Base/model.safetensors"
export KAIROS_TEXT_ENCODER="$WEIGHTS/Qwen3.5-9B"
export KAIROS_VAE="$WEIGHTS/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
export KAIROS_MICRO_BATCH=4 KAIROS_GRAD_ACCUM=2 KAIROS_ZERO_STAGE=2
export KAIROS_LIBERO_FAST_ENCODE=1 KAIROS_EMA_CPU_OFFLOAD=1
export KAIROS_DEFER_FINITE_CHECK=1
export KAIROS_SAVE_STEPS=15000 KAIROS_SAVE_STEPS_OPT=15000

turbo-physai run --model kairos32 --log-report \
  --set KAIROS_GRAD_CKPT_LAYERS=0 \
  accelerate launch --use_deepspeed --zero_stage "$KAIROS_ZERO_STAGE" --mixed_precision bf16 \
    --gradient_accumulation_steps "$KAIROS_GRAD_ACCUM" --gradient_clipping 1.0 \
    --num_processes 8 --num_machines 1 --main_process_port 29500 \
    "$EXAMPLE/train.py" --config "$EXAMPLE/libero_hcu.py" --work_dir work/libero_zero2
```

容器未开放内存绑定权限时，在 `turbo-physai run` 后加 `--disable-numa`。

如需短程试跑，启动前设置 `export KAIROS_MAX_STEPS=300 KAIROS_SKIP_END_SAVE=1`。正式训练前执行 `unset KAIROS_MAX_STEPS KAIROS_SKIP_END_SAVE`，并使用独立的输出目录。通过 `--log-report` 确认优化组的状态为 `applied`。

## 5. 闭环评测

按[上游 LIBERO 说明](https://github.com/kairos-agi/kairos32/blob/76533f053ffa0d284df6c231f618b607c5f3b3ab/docs/EXAMPLES_zh.md#libero)准备仿真环境。沿用上述数据和权重变量，评测四个套件，每个套件 500 个 episode。注意直接运行 `eval_libero.sh` 时不会继承 `turbo-physai run` 子进程的环境变量，在 PyTorch 2.13 环境下需显式设置 `KAIROS_INDUCTOR_ATOMIC_AUTOTUNE_CACHE=0`：

```bash
KAIROS_INDUCTOR_ATOMIC_AUTOTUNE_CACHE=0 \
LIBERO_PYTHON=/opt/libero/bin/python bash tools/eval_libero.sh \
  work/libero_zero2/step-15000-ema.safetensors eval/libero_zero2_ema
```
