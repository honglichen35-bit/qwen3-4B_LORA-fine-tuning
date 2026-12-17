# Qwen3-4B LoRA 聊天微调工程

本项目供 Windows 本地开发、Git 同步代码、单张 RTX 4090 正式训练使用。支持 Linux，以及通过 `--allow-windows-training` 显式启用的 Windows 原生训练。学生模型固定为 `Qwen/Qwen3-4B`。可选的独立教师流程使用 `Qwen/Qwen3.8-27B`。

## 27B 教师微调与离线蒸馏

在服务器项目根目录逐段执行，每段成功后继续。复用已有的 `qwen-lora` 学生环境、根目录 `.env` 的 `TRAIN_FILE` 和 `VAL_FILE`。原始文件各行应为包含 system、user、assistant 的 messages 对话。教师和学生统一使用 `configs/virtual_boyfriend.txt`。第一步离线检查数据并统计可用问题。

```powershell
Set-Location "$env:USERPROFILE\qwen3-lora"
conda run --no-capture-output -n qwen-lora python -u scripts/distill.py prepare
```

### 1. 安装独立教师环境并验证显存

以下命令沿用 Windows 服务器的 CUDA 11.8 PyTorch 构建。首次下载需要联网。教师固定到官方模型提交 `37561816e66b5b9153b1b64c10968c18c1e6f4a0`，推理和训练均在加载时进行 NF4 双重量化。完整权重缓存需要约 55 GB，另留空间给依赖和检查点。可以将 HF_HOME 改到空余空间充足的盘。

```powershell
conda create -n qwen-teacher python=3.12 pip -y
conda run --no-capture-output -n qwen-teacher python -m pip install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
conda run --no-capture-output -n qwen-teacher python -m pip install -r requirements-teacher.txt
conda run -n qwen-teacher python -m pip check
$env:HF_HOME = "$PWD/cache/huggingface"
$env:HF_HUB_OFFLINE = "0"
conda run --no-capture-output -n qwen-teacher python -u scripts/distill.py preflight
```

预检只需要教师分词器。检查每轮回答和 EOS 的训练标签，按完整轮次拆分超长样本，单轮超过 1024 时会报错。可用 `--teacher-tokenizer` 指向本地官方分词器。随后下载权重并在最长的训练样本上跑一次真实训练步。下载中断可重复同一条下载命令。

```powershell
conda run --no-capture-output -n qwen-teacher hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --include "*.json" "*.safetensors" "*.jinja" --max-workers 1
$env:HF_HUB_OFFLINE = "1"
nvidia-smi
conda run --no-capture-output -n qwen-teacher python -u scripts/distill.py probe --allow-windows-training
```

看到 `One-step probe passed` 后再训练。24 GB 能否容纳 27B 取决于可用显存、量化后实际占用和序列长度。单步通过也需留意后续验证时的显存。显存不足时可下调 `configs/distill.yaml` 中的 max_length 再预检，若模型加载本身就超出显存，可在更大显存机器上完成教师阶段。Linux 使用对应 CUDA 构建并去掉 Windows 开关。

### 2. 训练教师并生成候选

```powershell
conda run --no-capture-output -n qwen-teacher python -u scripts/distill.py train --allow-windows-training
conda run --no-capture-output -n qwen-teacher python -u scripts/distill.py generate --limit 300
```

教师训练只更新语言层 LoRA，默认 rank 8、学习率 2e-5、1 轮，按验证损失导出 `outputs/distill_v1/teacher/best_adapter`。按轮保存，恢复时在 train 后加 `--resume outputs/distill_v1/teacher/checkpoint-实际步数`。生成时关闭思考模式，优先使用 `configs/distill_questions.txt` 和真实训练集开场问题，再补充其他用户消息。每个问题单独生成，已排除与验证问题规范化后相同的输入。私有问题请另存到 data 目录并调整 data.prompts。

在 `outputs/distill_v1/candidates` 检查每个 JSON 的 question、answer、complete。把跑题、缺上下文、风格失真或编造经历的样本加上 `"exclude": true`。自动规则只能筛出部分重复、未完成、控制标记和虚构行为。生成中断可重跑，已存在的候选会保留。可以先用 `generate --base --limit 300` 做未微调对照，结果在 base_candidates。扩大候选数量时提高 limit 或用 0 处理全部候选。正式混合前确定数量，mix 和 generate 使用相同的 limit 及 base 选项。

### 3. 混合数据并训练 4B

```powershell
$env:HF_HOME = "$PWD/cache/huggingface"
$env:HF_HUB_OFFLINE = "1"
conda run --no-capture-output -n qwen-lora python -u scripts/distill.py mix --limit 300
conda run --no-capture-output -n qwen-lora python -u scripts/train.py --config configs/student.yaml --preflight-only
conda run --no-capture-output -n qwen-lora python -u scripts/train.py --config configs/student.yaml --allow-windows-training
```

按样本数约 20% 真实、80% 合成混合，真实数据不足时会重复采样。合成样本为单轮，真实样本保留多轮。只用真实数据验证。检查 `outputs/distill_v1/student/report.json` 的接收数、拒绝原因和源文件指纹。mix 要求全新目录。做其他对照时复制 student.yaml，为 data 的两个文件和 training.output_dir 设置独立路径，再给 mix 传 `--student-config`，训练及聊天传相应的 `--config`。学生从原始 4B 权重训练，默认学习率 1e-5，2 轮。

```powershell
conda run --no-capture-output -n qwen-lora python -u scripts/chat.py --config configs/student.yaml --system-file configs/virtual_boyfriend.txt --rag-dir .\data\rag_memory_output --rag-answer --rag-show-evidence --context-limit 4096 --diagnostics
```

用同一组留出问题和相同解码参数比较原有 LoRA 与蒸馏版，检查语气、重复、虚构现实行为和多轮连贯性。用 `/memory` 单独核查检索回答和引用。RAG 仍在聊天阶段检索，生成训练样本时不读取记忆库。

多人共用、暂时不能重启的 Windows GPU 服务器，可直接使用下方“Windows 原生训练”流程；不需要 WSL2。共享 GPU 仍需按课题组约定安排使用时间。

## 环境和目录

建议 Python 3.12。已固定 Transformers 4.56.2、TRL 0.23.1、PEFT 0.17.1；Linux/default 依赖使用 PyTorch 2.8.0，Windows CUDA 11.8 依赖使用 PyTorch 2.7.1+cu118。变更版本后必须重跑测试和 Smoke Test。服务器驱动、GPU、PyTorch CUDA 版本由环境脚本实际检查，不能沿用本地结论。

```text
configs/        local/server.example.yaml 为可提交模板
                local.yaml、server.yaml、windows.yaml 为忽略的实际配置
src/            数据、模型、Trainer、逐轮指标、评估
scripts/        检查、训练、Smoke Test、绘图、评估
tests/          数据/Mask/Token 加权 Loss 的独立测试
outputs/        本地检查报告与正式训练产物（忽略）
logs/           运行日志（忽略）
cache/          Tokenizer 和 HF 缓存（忽略）
.env            实际路径（忽略）
```

所有命令在本工程根目录执行。父目录的 Android 项目与聊天原始数据不属于本 Git 仓库。

## Windows 本地检查

本次已在 `.venv` 安装完整依赖用于 CPU 测试。后续可直接运行 `.venv\Scripts\python.exe`。新环境：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item configs/local.example.yaml configs/local.yaml
Copy-Item configs/server.example.yaml configs/server.yaml
Copy-Item .env.example .env
```

编辑忽略的 `.env`，将 TRAIN_FILE、VAL_FILE 改成本机真实数据路径。路径建议使用 `/`。环境变量优先于 `.env`。仅检查数据和 Tokenizer 可安装 `requirements-local.txt`；完整 Loss/Trainer 测试和 Smoke Test 需要完整依赖，包括 CPU PyTorch。

```powershell
python scripts/prepare_tokenizer.py
$env:TOKENIZER_PATH = Join-Path (Get-Location) 'cache/qwen3-4b-tokenizer'
$env:HF_HUB_OFFLINE = '1'
$env:MPLCONFIGDIR = Join-Path (Get-Location) 'cache/matplotlib'
python scripts/check_environment.py
python scripts/inspect_dataset.py --config configs/local.yaml
python scripts/analyze_token_length.py --config configs/local.yaml
python scripts/verify_assistant_mask.py --config configs/local.yaml
python scripts/train.py --config configs/local.yaml --preflight-only
python -m pytest -q
ruff check src scripts tests
python -m compileall -q src scripts tests
python scripts/smoke_test.py --config configs/local.yaml
```

Tokenizer 下载脚本只请求官方仓库的 metadata 和两个 JSON 文件，按仓库 revision 下载。代理不可用时可尝试 `--no-proxy`。本次网络无法直连 Hugging Face，因此使用已缓存 tokenizer.json，并对照 **Qwen3-4B 官方 LFS SHA256** 验证字节一致；tokenizer_config.json 从 Qwen3-4B 官方完整 JSON 重建。来源、哈希在本地 `cache/qwen3-4b-tokenizer/provenance.json`。模型始终固定为 4B。

Smoke Test 使用随机初始化的微型 Qwen3 架构、公开构造句子，在 CPU 上执行 LoRA、验证、TensorBoard、逐轮产物和恢复测试。临时结果自动清理，不能作为 Qwen3-4B 的训练结果。正式 Loss 文件只在远程真实训练后生成。

## Assistant-only Loss 的实现约定

Qwen3 官方模板没有 `{% generation %}` 标记，因此不能直接依赖 TRL 的原生 `assistant_only_loss=True`。本项目显式预处理标签并使用自定义 Collator，SFTConfig 中 `assistant_only_loss=False` 仅关闭 TRL 原生掩码生成；**实际损失始终只计算 Assistant 回复和其 EOS**。

1. 使用 `apply_chat_template(enable_thinking=False)`，保持官方渲染字节和 Token IDs。
2. 按角色边界定位每一轮 Assistant 内容；使用 fast tokenizer 的字符 offset 构造标签。
3. System、User、角色头、padding、空 thinking 脚手架全部标记 `-100`。
4. 每轮 Assistant 标签必须完整解码回原回复加 EOS；不允许跨角色边界的 Token。
5. 所有 Assistant 轮次参与；不接受工具调用、reasoning 或注入控制标记。
6. 超过 max_length 立即失败；无自动截断、过滤或切换全 Token Loss。

官方模板在末轮 Assistant 前会保留空 `<think>…</think>` 脚手架；空脚手架不产生 Loss。推理时也必须传 `enable_thinking=False`。若需要新的数据格式或官方模板改变，先扩展验证和测试。

Train Loss = 当前 Epoch 实际前向计算得到的 Assistant causal NLL 总和 / 有效 Assistant Token 总数。Validation Loss 用相同标签和函数，遍历完整验证集后以 Token 总量加权。训练损失是在参数持续更新时观测，验证损失来自 Epoch 末参数；二者使用相同监督范围，测量时机不同。

梯度累积按整个累积组的有效 Token 总数归一化，包含最后一个不足整组的 Batch。正式配置 Batch 2 × 累积 8，单 GPU 有效 Batch 为 16。Trainer 自带的优化步骤平均 Loss 在日志中重命名为 `optimizer_step_loss` / `trainer_summary_loss`；实验应读取 `epoch_metrics/*` 和 CSV。

## Git 提交

代码仓库：https://github.com/honglichen35-bit/qwen3-4B_LORA-fine-tuning 。后续变更先完成检查，再提交可审阅代码：

```powershell
git status --short
git add .gitignore .env.example requirements.txt requirements-local.txt pytest.ini README.md configs/*.example.yaml src scripts tests
git diff --cached --stat
git diff --cached --name-only
git commit -m "Build Qwen3-4B assistant-only LoRA training project"
git branch -M main
git remote add origin <你的私有仓库地址>
git push -u origin main
```

只提交代码、文档和配置模板。实际 `.env`、实际配置、JSONL、聊天记录、权重、Checkpoint、输出、缓存均被忽略。后续不要 `git add -f` 这些私密文件。

## Windows 原生训练：无需 WSL / 重启

适用于课题组 Windows 4090 服务器。所有以下命令在 **4090 机器的普通 PowerShell** 执行，使用用户自己的目录和新 Conda 环境；无需管理员权限，不修改系统驱动。保留现有驱动 546.17，选择官方提供的 PyTorch 2.7.1+cu118 wheel（CUDA 11.8）；CUDA 11.8 对应 Windows GA 驱动 522.06，546.17 更新。驱动兼容不等同于完整训练已验证，必须通过实际 BF16 GPU 预检。

```powershell
conda create -n qwen-lora python=3.12 -y
conda activate qwen-lora

Set-Location $HOME
git clone https://github.com/honglichen35-bit/qwen3-4B_LORA-fine-tuning.git qwen3-lora
Set-Location qwen3-lora
python -m pip install --upgrade pip
python -m pip install -r requirements-windows.txt
python -m pip check
python scripts/check_environment.py --require-gpu --gpu-test
```

已有该仓库时进入原目录执行 `git pull --ff-only`。不要在现有 `(base)` 或他人环境中直接安装依赖。不要再执行 Linux 的 `requirements.txt`，以免覆盖 Windows PyTorch 版本。无需安装单独的 CUDA Toolkit、FlashAttention、bitsandbytes 或 DeepSpeed。

环境检查必须显示 `cuda_available=true`、`bf16=true`、`gpu_probe.passed=true`。预检真正执行 BF16 矩阵乘法、SDPA、交叉熵和反向传播，无模型权重。如果失败，保留 `outputs/environment.json` 和错误信息排查；不能跳过、改成 CPU 或假定 CUDA 可用。训练入口也会重新执行同样的 GPU 检查。

将 **train.jsonl 和 validation.jsonl** 通过远程桌面文件复制、映射磁盘或现有文件传输方式放到本仓库 `data/`。先创建目录：

```powershell
New-Item -ItemType Directory -Force data | Out-Null
Copy-Item configs/windows.example.yaml configs/windows.yaml
```

默认 Windows 配置采用 Batch 1、梯度累积 16、独立输出目录 `outputs/qwen3_4b_lora_windows`，有效 Batch 仍为 16。其余模型、BF16、SDPA、LoRA 和 Loss 口径与 Linux 配置一致。

文件复制完成后，在仓库根目录生成本机 `.env`：

```powershell
$repoRoot = (Get-Location).Path.Replace('\', '/')
@"
TRAIN_FILE=$repoRoot/data/train.jsonl
VAL_FILE=$repoRoot/data/validation.jsonl
HF_HOME=$repoRoot/cache/huggingface
TOKENIZER_PATH=$repoRoot/cache/qwen3-4b-tokenizer
MPLCONFIGDIR=$repoRoot/cache/matplotlib
"@ | Set-Content -Encoding utf8 .env

$env:TOKENIZER_PATH = "$repoRoot/cache/qwen3-4b-tokenizer"
$env:MPLCONFIGDIR = "$repoRoot/cache/matplotlib"

python scripts/prepare_tokenizer.py
python scripts/inspect_dataset.py --config configs/windows.yaml
python scripts/analyze_token_length.py --config configs/windows.yaml
python scripts/verify_assistant_mask.py --config configs/windows.yaml
python scripts/train.py --config configs/windows.yaml --preflight-only
python -m pytest -q
ruff check src scripts tests
python scripts/smoke_test.py --config configs/windows.yaml
```

Windows PowerShell 5.1 的 `Set-Content -Encoding utf8` 会写 BOM，项目读取 `.env` 时使用 `utf-8-sig` 兼容该格式。若当前 PowerShell 已设置 TRAIN_FILE/VAL_FILE 等环境变量，它们优先于 `.env`；确保没有指向其他实验。

在课题组允许使用 GPU 的时间启动正式训练：

```powershell
python -u scripts/train.py --config configs/windows.yaml --allow-windows-training
```

也可通过隐藏后台进程运行。先激活专用 Conda 环境、进入仓库，然后执行（日志放在 `logs/`，不会触发训练输出目录非空保护）：

```powershell
New-Item -ItemType Directory -Force logs | Out-Null
$trainingPython = (Get-Command python).Source
$trainingProcess = Start-Process -FilePath $trainingPython -WorkingDirectory (Get-Location).Path -ArgumentList @('-u', 'scripts/train.py', '--config', 'configs/windows.yaml', '--allow-windows-training') -RedirectStandardOutput 'logs/train.stdout.log' -RedirectStandardError 'logs/train.stderr.log' -WindowStyle Hidden -PassThru
$trainingProcess.Id
```

记录自己的 PID。远程桌面仅“断开连接”通常保留用户会话和进程；“注销”会结束进程。实验室的会话超时策略、系统重启也可能结束任务，后台启动不能绕过这些限制，需确认服务器会话策略。

查看日志：

```powershell
Get-Content logs/train.stderr.log -Tail 30 -Wait
# 以下文件在第一轮结束后出现：
Get-Content outputs/qwen3_4b_lora_windows/epoch_metrics.csv
tensorboard --logdir outputs/qwen3_4b_lora_windows/tensorboard --host 127.0.0.1
```

只有使用后台启动命令时才有 `logs/train.stderr.log`。前台运行时可另开窗口查看 `outputs/qwen3_4b_lora_windows/training.log`。在远程服务器浏览器打开 `http://127.0.0.1:6006` 查看 TensorBoard。

恢复时先激活专用环境，使用实际完整 Checkpoint 目录：

```powershell
python -u scripts/train.py --config configs/windows.yaml --allow-windows-training --resume outputs/qwen3_4b_lora_windows/checkpoint-44
```

不要将 Linux 实验恢复到新的 Windows 配置；保留同一实验的数据、配置、依赖及输出目录。完成后把输出目录通过远程桌面文件传输下载。不要将聊天数据、实际 `.env`、实际配置或产物上传到 Git。

Windows 路径的 CPU 测试与随机微型模型 Smoke Test 在本地执行；真实 4090 的 CUDA 11.8/BF16、显存占用和完整训练需要在服务器验证。相关依据：[PyTorch 2.7.1 官方安装包](https://pytorch.org/get-started/previous-versions/#v271)、[CUDA 11.8 驱动要求](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-toolkit-release-notes/index.html)。

## 训练完成后直接聊天

等待训练命令退出、回到 PowerShell 提示符，且最佳/最终 Adapter 导出完成，再启动聊天。训练仍占用 GPU 时额外加载一个 4B 模型可能显存不足。LoRA 不需要先合并或量化；聊天脚本使用基础 Qwen3-4B + Adapter，BF16/SDPA，并关闭 Thinking 模式。

Windows 服务器在仓库根目录执行。若代码刚更新，先 `git pull --ff-only`；使用已经下载的缓存：

```powershell
$env:HF_HOME = "$PWD/cache/huggingface"
$env:HF_HUB_OFFLINE = "1"
conda run --no-capture-output -n qwen-lora python -u scripts/chat.py --config configs/windows.yaml
```

默认读取 `output_dir/best_checkpoint`，使用最低 Validation Loss 的 Adapter。若训练记录里有基础模型 commit，会按训练时的版本加载。默认 System Prompt 来自训练集第一条样本的 System 消息，避免测试时使用完全不同的人设。聊天不会将对话写入数据集或上传服务。

启动后输入中文直接对话；支持多轮上下文和逐步输出：

```text
You> 今天工作有点累，想和你聊聊。
Assistant> ...实际模型生成...
You> /reset
You> /base
You> 今天工作有点累，想和你聊聊。
You> /lora
You> 今天工作有点累，想和你聊聊。
You> /exit
```

`/reset` 清空历史；`/base` 临时关闭 Adapter，`/lora` 重新启用，两种切换都会清空历史以便公平比较；`/exit` 退出并释放本进程显存。命令切换使用同一个已加载的模型，不同时加载两个 4B 模型。

测试最后一轮的 Adapter：

```powershell
conda run --no-capture-output -n qwen-lora python -u scripts/chat.py --config configs/windows.yaml --adapter outputs/qwen3_4b_lora_windows/final_adapter
```

可用 `--greedy` 进行确定性解码，使用相同问题比较基础模型与 LoRA。默认采样 temperature=0.7、top_p=0.8、top_k=20，最多生成 256 Token。默认总上下文预算为训练 max_length（1024），超出预算时明确提示并删除最旧的完整轮次，保留 System 和当前问题；单条输入超长则报错。可通过 `--context-limit` / `--max-new-tokens` 调整。

若训练数据移走或需要自定义人设，将纯文本 System Prompt 保存成 UTF-8 文件，并增加 `--system-file 路径`。若包含私人信息，放入忽略的 `data/` 目录。Linux 激活环境后也可使用 `python scripts/chat.py --config configs/server.yaml`。本地测试只使用随机微型模型验证生成、Adapter 切换、历史管理和版本选择；真实微调效果需训练结束后人工比较。

在现有聊天启动命令中加 `--system-file configs/virtual_boyfriend.txt`，普通对话就会使用随仓库提供的虚拟男友人设。提示词要求用亲昵的口语聊天，并避免声称做饭、接人等需要现实行动的事。该设置在推理时加载，使用已有权重即可。

## 接入本地聊天记忆（RAG）

给 `scripts/chat.py` 加 `--rag-dir`，可在推理时检索已有的 BGE 对话和事件索引，适用于基础模型和 LoRA。BGE 在 CPU 上编码查询，采用索引构建时的查询前缀、CLS pooling 和 L2 归一化。程序校验导出格式、文件哈希、向量行和来源字段，再用余弦相似度查找片段，并按事件和原消息去重。

本机目录可以直接使用。若在 Windows GPU 服务器运行，将下面的文件按原相对路径复制到服务器仓库下的 `data/rag_memory_output`，保留完整的 BGE 模型目录。通过远程桌面或课题组的私有文件传输渠道复制。

```text
data/rag_memory_output/
  models/embedding_config.json
  models/bge-small-zh-v1.5/
  embeddings/dialogue_vectors.f32
  embeddings/event_vectors.f32
  processed/memory_chunks.jsonl
  processed/event_embeddings.jsonl
  intermediate/sorted_messages.jsonl
```

仓库根目录下先验证索引，可附加测试问题。检查只运行 BGE，输出分数和事件 ID。

```powershell
$ragDir = (Resolve-Path .\data\rag_memory_output).Path
conda run --no-capture-output -n qwen-lora python -u scripts/chat.py --rag-dir "$ragDir" --rag-check "还记得我们以前聊过吃什么吗？"
```

使用已有的 Qwen 缓存和 LoRA，启动带记忆的聊天。

```powershell
$env:HF_HOME = "$PWD/cache/huggingface"
$env:HF_HUB_OFFLINE = "1"
conda run --no-capture-output -n qwen-lora python -u scripts/chat.py --config configs/windows.yaml --rag-dir "$ragDir" --diagnostics
```

本机数据目录可以用 `--rag-dir "D:/c++项目/手机agent/聊天记录/rag_memory_output"`；服务器改用该机器上的实际路径。用 `--config` 和 `--adapter` 选择已有实验。Linux 环境可直接运行 `python -u scripts/chat.py` 并传入相同参数。

出现 `You>` 后，可以输入 `/memory 我们以前聊过哪些周末安排？` 强制检索。“你还记得……”“我们去过海南吗”“我们去年去过哪里玩”等回忆问题也会自动触发。普通闲聊由 Qwen 回复。`--diagnostics` 的 `memory.sources` 列出显示的摘录对应的引用编号、事件 ID、消息 ID 和相似度。可按消息 ID 在私有 `sorted_messages.jsonl` 中核对。

回忆查询默认直接显示来源消息的 `semantic_content`、说话人和归档时间。此路径绕开 Qwen 生成和对话历史，诊断中显示 `generated_tokens: 0`。对于“我们去过某地吗”一类简单问题，要求原话确实提到该地点。年份和明确月份按消息归档时间筛选，“去年”等相对年份基于运行机器的日期计算。“暑假”默认按 7–8 月筛选，也可以在问题中明确指定月份。归档时间是消息发送时间。原话提到地点或聊到计划，只能说明曾聊过这些内容，实际是否去过仍要看原话。缺少可显示的证据时，程序会请用户补充关键词。地点识别是规则式的，其他问法可使用 `/memory`。

默认 `--rag-top-k 10 --rag-min-score 0.45 --rag-token-budget 4096`。按相似度最多返回 10 个不同事件。展示时会回查同一事件的对话索引，为每条命中消息补充前后各最多 3 条原话，按档案顺序排列，并继续应用时间筛选。超过展示预算时优先保留命中原话并为后续事件留出额度。阈值和时间筛选可能使实际命中数少于 10。摘录额度按 Qwen Tokenizer 计算，与普通聊天的 `--context-limit` 独立。索引、原话、模型文件和这些运行产物保存在 Git 忽略的目录中。

### 试用 Qwen 参与回忆对话

启动时加 `--rag-answer`。回忆问题和 `/memory` 会让当前 Qwen 模型从本轮最多 30 条候选原话中选择最多 10 条。随后 Qwen 读取选中的证据，生成带引用的自然语言回答，终端同时显示引用对应的原话。两步都只使用当前问题和本轮证据。引用不存在或格式不符合要求时，程序回退到档案摘录。证据不足时会说明无法确认，由 Qwen 根据问题选择一条安全的追问，例如询问时间或关键词。用 `/memory-raw 问题` 查看检索到的原话。该模式默认最多检索 30 个事件，可用 `--rag-top-k` 调整事件上限。

```powershell
conda run --no-capture-output -n qwen-lora python -u scripts/chat.py --config configs/windows.yaml --rag-dir "$ragDir" --rag-answer --rag-show-evidence --context-limit 4096 --diagnostics
```

`memory.synthesis=generated` 表示终端显示的是 Qwen 的生成回答。回答阶段接受句末带 `[Q编号]` 的自然语言，也兼容带引用的 JSON。格式或编号校验失败时，会在预算允许的情况下要求模型重新回答一次。若仍失败，终端会说明已回退到原话，`memory.synthesis_error` 会记录原因。

`memory.candidate_quotes`、`memory.selected_quotes` 和 `memory.answer_evidence_count` 分别记录候选数、选中数和实际送入回答阶段的证据数，`memory.cited_message_ids` 将回答引用映射到消息 ID。默认只显示实际引用的原话。加 `--rag-show-evidence` 可展开模型看过的所有原话，其中没被引用的会单独标注，显示条数记在 `memory.shown_evidence_count`。实际数量受命中结果和 `--context-limit` 限制。程序校验引用编号是否有效，原话是否支持模型的具体表述仍需对照判断。

调试时可加 `--rag-preview`，查看因缺少引用而被拦下的模型草稿。草稿会明确标为未通过引用校验，并列出模型参考的档案原话。`memory.synthesis=preview_only` 表示该输出是草稿。最终生成包含不存在的引用时，仍回退到档案摘录。`memory.synthesis=insufficient_evidence` 表示本轮资料不足，回复会说明无法确认并给出追问。若启用了 `--rag-show-evidence`，也会列出回答阶段看过的原话供核对。可用 `/base` 和 `/lora` 对照两种模型的表现。

## 对话重复的定位

先用原始采样设置排查：退出聊天后拉取最新代码，使用 `--no-stream --diagnostics --max-new-tokens 64`。非流式模式只打印一次最终解码内容；诊断输出实际生成 Token 数、EOS ID、是否因 EOS 结束、是否达到长度上限。`hit_token_limit=true` 且没有 EOS 表示这次生成未主动停止，不等于 EOS 配置必然错误。

```powershell
conda run --no-capture-output -n qwen-lora python -u scripts/chat.py --config configs/windows.yaml --no-stream --diagnostics --max-new-tokens 64
```

使用 `/base` 和 `/lora`，分别从空历史问相同的新问题；为减少随机采样影响，分别测试多个问题。若原模型正常、LoRA 重复，优先调查 Adapter、训练数据分布和训练过程；如果两者都重复，进一步比较 System Prompt、Tokenizer/模板、模型文件及数值计算。每次异常后 `/reset`，避免把已退化的上下文继续作为生成条件。

脚本现在会标记长连续重复或至少四行连续相同短句（启发式检测），展示原回复但不把这轮加入历史；它只能防止异常回复污染后续上下文，不能证明 Adapter 质量已修复。`degenerate_repetition_detected=false` 也不代表回复质量正常：语义复读可能无法由字符串规则识别。默认不启用重复惩罚，避免更改 baseline 的采样口径。

需要缓解重复时，可另开对话增加 `--repetition-penalty 1.1 --no-repeat-ngram-size 4`。这是解码约束，可能影响正常叠词和回复自然度，需与无约束结果分别报告。`repetition_penalty` 与部分服务框架中的 `presence_penalty` 不是同一个参数，不能直接互换。Loss 下降也不能替代实际生成评测。

## Linux RTX 4090 部署

```bash
git clone <你的私有仓库地址> qwen3_4b_lora_project
cd qwen3_4b_lora_project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# 示例 CUDA 12.8 wheel，须先检查服务器驱动是否兼容。
nvidia-smi
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
cp configs/server.example.yaml configs/server.yaml
mkdir -p /srv/private/qwen /srv/cache/huggingface
```

`nvidia-smi` 的 CUDA Version 是驱动支持上限；`torch.version.cuda` 才是 wheel 使用的 CUDA。若驱动不能支持上述 wheel，选择 [PyTorch 官方安装矩阵](https://pytorch.org/get-started/previous-versions/) 中适配驱动的 2.8.0 wheel，随后重跑检查。无需假设服务器安装了 CUDA Toolkit；若使用自定义 Toolkit，另记录 `nvcc --version`。

在本地终端通过 SCP/SFTP 单独上传数据，替换用户名和主机：

```powershell
scp "D:/c++项目/手机agent/聊天记录/lora_dataset_output/dataset/train.jsonl" user@host:/srv/private/qwen/train.jsonl
scp "D:/c++项目/手机agent/聊天记录/lora_dataset_output/dataset/validation.jsonl" user@host:/srv/private/qwen/validation.jsonl
```

服务器上设置路径，路径需对训练用户可写/可读。可以把 export 写入忽略的 `.env`（不带 export 也可）；避免继承 Windows `.env`。

```bash
export TRAIN_FILE=/srv/private/qwen/train.jsonl
export VAL_FILE=/srv/private/qwen/validation.jsonl
export HF_HOME=/srv/cache/huggingface
export MPLCONFIGDIR="$PWD/cache/matplotlib"
python scripts/check_environment.py --require-gpu
python scripts/prepare_tokenizer.py
export TOKENIZER_PATH="$PWD/cache/qwen3-4b-tokenizer"
python scripts/inspect_dataset.py --config configs/server.yaml
python scripts/analyze_token_length.py --config configs/server.yaml
python scripts/verify_assistant_mask.py --config configs/server.yaml
python scripts/train.py --config configs/server.yaml --preflight-only
python -m pytest -q
ruff check src scripts tests
python scripts/smoke_test.py --config configs/server.yaml
```

环境报告必须显示 RTX 4090、CUDA available=true、BF16=true。输出会记录 Python、系统、依赖版本、驱动信息和 GPU。正式训练另外保存完整实际配置、数据文件哈希、模板、模型解析后的 commit revision。需要严格复现实验时，把 `model.revision: main` 改成实际记录的 commit ID，并在训练前重新预检。

检查通过后再启动正式训练。推荐 tmux，先进入会话再激活环境并设置环境变量：

```bash
tmux new -s qwen-lora
source .venv/bin/activate
# 如使用 export，在本会话中重复设置上面的环境变量。
python -u scripts/train.py --config configs/server.yaml
# Ctrl+B 再 D 离开会话；训练继续。
# 重新连接：tmux attach -t qwen-lora
```

首次正式训练会从官方仓库下载 Qwen3-4B 权重。默认 BF16、SDPA、LoRA rank16/alpha32/dropout0.05、梯度检查点、AdamW、Cosine、warmup0.05、weight_decay0.01、seed42、3 Epoch、packing=false。

显存不足时先结束失败运行，将实际 server.yaml 中 Batch 改为 1、梯度累积改为 16，保持有效 Batch 16，然后使用**新的 output_dir 开始实验**。本工程拒绝更改配置后恢复旧实验，避免指标混杂；不自动改精度、模型或截断长度。

查看日志和 TensorBoard：

```bash
tail -f outputs/qwen3_4b_lora/training.log
cat outputs/qwen3_4b_lora/epoch_metrics.csv
tensorboard --logdir outputs/qwen3_4b_lora/tensorboard --host 127.0.0.1
```

在本地用 `ssh -L 6006:127.0.0.1:6006 user@host` 转发后打开浏览器 `http://127.0.0.1:6006`。终端及文件每轮打印 Train Loss、Validation Loss、Learning Rate、耗时和 GPU 峰值。CSV/JSON/PNG/报告每轮更新，JSONL 日志每次追加并 fsync。GPU 数值为 PyTorch 当前进程峰值 allocated 显存，非 nvidia-smi 的整卡占用。

## 中断、恢复、最佳和最终 Adapter

每轮保存训练状态（optimizer/scheduler/RNG）和该轮指标快照；仅从完整 Epoch Checkpoint 恢复，中断轮从上一个完整 Epoch 重新执行。根目录指标会从 Checkpoint 快照恢复，避免重复/混入中断后记录；追加 JSONL 保留历史尝试，可按 global_step 和恢复时间区分。

```bash
python -u scripts/train.py --config configs/server.yaml \
  --resume outputs/qwen3_4b_lora/checkpoint-44
```

`checkpoint-44` 只是命名示例，必须替换为实际目录。确保其中存在 `trainer_state.json`、optimizer、scheduler、RNG、adapter 和 `epoch_metrics.json`。恢复时使用原配置、原数据和原 output_dir。默认最多保留 3 个常规 Checkpoint，框架轮换保护最佳和最新；`best_checkpoint` 是最终导出的最佳 Adapter，`final_adapter` 是最后一轮 Adapter。不会在保存 final_adapter 前加载最佳模型。

训练完成后产物：

```text
outputs/qwen3_4b_lora/
  epoch_metrics.csv / epoch_metrics.json
  training_log.jsonl / training.log
  loss_curve.png                  300 dpi，每轮更新
  experiment_report.md            趋势、差距、最佳是否为最后一轮
  tensorboard/
  checkpoint-*/                   可恢复的完整训练状态
  best_checkpoint/                最低 token-weighted eval_loss 的 Adapter
  final_adapter/                  最后 Epoch 的 Adapter
  checkpoint_selection.json
  environment.json / run_manifest.json / model_provenance.json
```

连续两次 Validation 上升且 Train 下降才提示可能过拟合。额外差距阈值 0.5 是人工检查提示，不能单凭它认定过拟合。报告不生成模拟结果。

离线重画曲线、GPU 上评估最佳 Adapter：

```bash
python scripts/plot_loss.py --metrics outputs/qwen3_4b_lora/epoch_metrics.json
python scripts/evaluate.py --config configs/server.yaml \
  --adapter outputs/qwen3_4b_lora/best_checkpoint
```

评估只给出完整验证集的 Assistant Token Loss 和 Perplexity，聊天质量仍需独立人工评测。模型合并和手机量化部署不在本阶段执行。

本地下载结果：

```powershell
scp -r user@host:/path/to/qwen3_4b_lora_project/outputs/qwen3_4b_lora ./downloaded_results
```

官方依据：[Qwen3-4B 模型](https://huggingface.co/Qwen/Qwen3-4B)、[官方模板](https://huggingface.co/Qwen/Qwen3-4B/blob/main/tokenizer_config.json)、[Tokenizer LFS 哈希](https://huggingface.co/Qwen/Qwen3-4B/raw/main/tokenizer.json)、[TRL 0.23.1 SFTTrainer](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/sft_trainer.py)、[Transformers 4.56.2 Trainer](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py)。
