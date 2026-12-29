# OpenWAM 训练

## 1. 配置环境

使用 `hcu-aitraining:torch2.13.0-dtk26.10-py3.12` 镜像，按[安装指南](../../docs/zh/get_started/installation.md)创建容器并安装 TurboPhysAI。单机运行时，在 `docker run` 中加入 `--add-host "$(hostname):127.0.0.1"`。

## 2. 安装 OpenWAM

将 TurboPhysAI 源码放在 `/workspace/TurboPhysAI`。在容器内沿用已有的训练环境，仅补充 OpenWAM 所需的依赖。

```bash
cd /workspace
python -m pip install -r TurboPhysAI/model_examples/OpenWAM/requirements.txt

git clone https://github.com/OpenWAM-Official/OpenWAM.git
cd OpenWAM
git checkout --detach 0c9ed80d80af1d0c5f4148afe65cc7f462ec3995
python -m pip install --no-build-isolation -e . --no-deps
```

## 3. 准备数据与权重

按[上游指南](https://github.com/OpenWAM-Official/OpenWAM/blob/0c9ed80d80af1d0c5f4148afe65cc7f462ec3995/README.md#assets-preparation)将以下资源放在 `/workspace/OpenWAM` 下。

- RoboTwin 2.0 `clean_50` 数据与归一化统计：`assets/benchmark_data/robotwin2.0/dataset`
- OpenWAM-Alpha Foundation（step 154000）：`assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model`

## 4. 训练

在 `/workspace/OpenWAM` 下启动单机八卡在线训练。示例运行 300 步，不保存检查点。

```bash
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
turbo-physai run --model openwam --log-report \
  torchrun --nproc_per_node=8 scripts/train.py \
    training.speed_preset=null \
    training.gradient_checkpointing_layers=18 \
    dataloader=robotwin \
    dataloader.dataset_dir=assets/benchmark_data/robotwin2.0/dataset \
    dataloader.variant=clean_50 \
    training.finetune_ckpt_path=assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model \
    training.num_epochs=null training.max_steps=300 training.batch_size=16 \
    training.gradient_accumulation_steps=1 training.save_steps=0 \
    training.output_path=outputs/hcu_openwam_online \
    project.wandb.project=null project.seed=42
```

通过 `--log-report` 确认优化组的状态为 `applied`。
