# star-cover · AI 群星翻唱工作站

> 🚧 Work in progress：这是一个本地实验项目，当前版本还很粗糙。仓库只放代码与安装脚本，不直接打包歌手模型、歌曲素材、分离权重、生成音频或训练数据。
>
> ⚠️ 仅建议用于本地学习与私下试听。不要把生成内容标成真人演唱，不要公开传播或商用未经授权的声音/歌曲。

把任意一首歌，换成你指定歌手的音色来唱；后续还能**一首歌里每句换一个歌手**，做出"群星合唱"的效果。本地运行，自己听着玩。

- 运行平台（可插拔后端）：**Windows + RTX 3080 Ti**（本地 CUDA，批量主力）/ **Mac**（本地 mps，免费试水）/ **Replicate 云 GPU**（备胎）
- 引擎：RVC v2（社区现成歌手模型）+ BS-Roformer（人声分离）
- 设计：人声分离与混音永远在本地，只有最吃 GPU 的"音色转换"可切 `--backend local|replicate`
- 当前进度：**Phase 1（整首单歌手转换）已就绪**，Phase 2/3 见末尾路线图

---

## 链路原理（先看懂再装）

```
原曲 MP3
  │  ① 人声分离 (BS-Roformer)
  ├──────────────► 伴奏 instrumental ─────────────┐
  │                人声 vocal                      │
  │  ② RVC 换音色（指定歌手模型 + 变调）            │
  │                converted_vocal                 │
  │  ③ 混音                                        │
  └────────────────────────────────────────► 人声叠回伴奏 ─► 成品 cover.wav
```

> 关键认知：AI **不会凭空创作演唱**。它需要一段"已经唱好的人声"作为源，只是把音色换成目标歌手。所以必须先分离出原唱人声，再换音色。

> 💡 **三种算力后端，一套代码**：分离与混音始终在本地；只有"音色转换"可切换——
> `local`（本机，自动 cuda/mps/cpu）｜ `replicate`（云 GPU）。
> 有 3080 Ti 就主力用 Windows 本地（免费/快）；想先在 Mac 试水见 **第七节**；云后端见 **第八节**。

---

## 🚀 零基础三步走（Windows，推荐）

1. 把压缩包解压到任意位置（建议英文路径，如 `D:\star-cover`），双击 **第1步-安装.bat**。
   全自动装好 Python 3.10、ffmpeg、全部依赖，并下载默认示例模型、自检。需联网，约 10-30 分钟。
   **中途失败或断网：再双击一次即可续装，不用从头来。**
2. 把想翻唱的歌（mp3 / flac / wav 都行）放进 `input` 文件夹。
3. 双击 **第2步-开始翻唱.bat**，按中文菜单选歌、选歌手，等它唱完 → 成品在 `output` 文件夹。

> 下面所有章节都是手动安装与命令行用法。双击党可以不看，出问题时再回来查。

---

## 一、前置软件（手动路线参考；「第1步-安装.bat」已自动处理）

1. **Python 3.10**（强烈建议 3.10，RVC 生态对它最稳；3.12+ 容易踩坑）
   官网下载时勾选 "Add Python to PATH"。
2. **Git**（可选，用于拉取模型）。
3. **ffmpeg**（音频处理必需）：
   ```powershell
   winget install Gyan.FFmpeg
   ```
   装完**重开终端**，`ffmpeg -version` 能输出即成功。
4. **NVIDIA 驱动**：保证较新即可（`nvidia-smi` 能看到 3080 Ti）。

---

## 二、安装 star-cover

**一键安装(推荐)**：双击 `第1步-安装.bat`（内部以 Bypass 策略调用 `install_windows.ps1`，自动装 Python/ffmpeg/依赖/模型并自检）。

或手动逐步来，在项目目录打开 PowerShell：

```powershell
# 1. 建虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 先单独装 CUDA 版 PyTorch（这一步最容易出错，务必用下面的索引）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
# （Mac 不用这条，见第七节：直接 pip install torch torchaudio 即可）

# 3. 先装 fairseq 预编译包（PyPI 没有 Windows 包，直接装会现场编译报错）
pip install https://huggingface.co/Jmica/rvc/resolve/01b388e059df1218a5a7b48b91305b2e06fed030/fairseq-0.12.2-cp310-cp310-win_amd64.whl

# 4. 装其余依赖
pip install -r requirements.txt
```

> ⚠️ 千万别直接 `pip install torch`——那会装成 CPU 版，3080 Ti 完全用不上，转换会奇慢。

---

## 三、自检（出问题先看这里）

```powershell
python check_env.py
```

期望看到：`CUDA 可用: True`、GPU 是 3080 Ti、显存 ~12GB，且关键库全是 `[ok]`。
任何一项不对，按脚本提示修，**别带着错误往下走**。

---

## 四、下载一个歌手模型（Phase 1 只要 1 个就够验证）

**最快**：直接跑 `python download_models.py`，自动下好默认示例模型(`jaychou.pth`/`jaychou.index`)到 `models/`。

想多几个示例歌手，可以在新版网页 UI 里点 **下载示例歌手包**，或手动运行：

```powershell
python download_extra_models.py
```

这会从公开 Hugging Face 仓库下载若干 `.pth/.index` 到本地 `models/`。模型文件不直接放进 GitHub 仓库：一是单个 `.index` 可能超过 100MB，二是会让 clone 极慢，三是真人音色模型的授权边界并不总是清晰。

想自己找别的歌手，社区现成 RVC 模型主要来源：

- **weights.gg**（最大的 RVC 模型站，按歌手搜）
- huggingface 上各类 RVC 模型合集

一个歌手模型通常是一对文件：

- `xxx.pth` —— 音色权重（必需）
- `xxx.index` —— 检索文件（可选，但**强烈建议一起下**，音色相似度高很多）

下载后放进 `models/` 目录，例如：

```
models/
  jay.pth
  jay.index
```

> 版权提醒：这些是模仿音色的模型，仅供你本地自娱、不分发。商用或公开传播有法律风险，自己拿捏。

---

## 五、跑通最小闭环 🎯

把一首歌放进 `input/`，然后：

```powershell
python cli_phase1.py --song input/test.mp3 --model models/jaychou.pth --index models/jaychou.index --transpose 0
```

成品在 `output/test_cover.wav`。Windows 上 `--backend` 默认 `local` 会自动用 CUDA，无需额外指定。

**切换后端：**

```bash
# Mac 本地试水（自动走 mps/cpu，免费离线，较慢）
python cli_phase1.py --song input/test.mp3 --model models/jaychou.pth --index models/jaychou.index --backend local

# 云 GPU（备胎，需先按第八节配置；--model 传模型 zip 的下载 URL）
python cli_phase1.py --song input/test.mp3 --model https://.../jay.zip --backend replicate
```

**调参速查：**

| 现象 | 调整 |
|------|------|
| 男声模型唱女歌、声音发闷/破 | `--transpose 12`（升一个八度） |
| 女声模型唱男歌 | `--transpose -12` |
| 音色不够像 | 确认带了 `--index`；或换更高质量的模型 |
| 咬字怪、有电音 | 换 `--f0method crepe` 试试 |

---

## 七、在 Mac 上试水（可选，免费离线）

没 N 卡、或暂时不想碰 Windows 时，用手边的 Mac 先验证好不好玩：

1. 装 ffmpeg：`brew install ffmpeg`
2. 建环境、装依赖（torch 用普通版即可，Apple 自动走 MPS）：
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install torch torchaudio
   pip install -r requirements.txt
   ```
3. 自检 `python check_env.py`（Mac 上 `CUDA 可用` 会是 False，正常；走 mps/cpu）
4. 跑转换时加 `--backend local`，设备自动选 mps。

> ⚠️ 现实预期：Mac 上 `rvc-python` 部分算子可能回退 CPU，**比 3080 Ti 慢一个数量级**（一首歌可能几分钟）。试水够用，批量产出还是回 Windows。

## 八、用云后端 Replicate（可选，备胎）

本地实在跑不动再用。按量付费，群星分句会持续花钱，自己掂量。

1. `pip install replicate`，设环境变量 `REPLICATE_API_TOKEN`
2. 选一个**纯 voice-conversion** 的 Replicate RVC 模型，把它的 `owner/name:版本hash` 设到环境变量 `REPLICATE_RVC_MODEL`
3. 把歌手模型打包成 zip（含 .pth + .index）传到可下载 URL（如 huggingface）
4. 跑：`--backend replicate --model <zip的URL>`

> ⚠️ 我在 Mac 无 token 没法实测此后端，`core/convert.py` 里的输入字段名（`input_audio` / `pitch_change` 等）按主流模型 schema 写的，首跑若报字段错，对照你选的模型 schema 改那几行，或把 schema 贴给我。

---

## 六、常见故障排查

- **装依赖时报 `Microsoft Visual C++ 14.0 is required` / fairseq 编译错** → fairseq 在 PyPI 上没有 Windows 包，pip 在现场编译。先用第二节第 3 步的预编译 wheel 装 fairseq 再装其余依赖（`第1步-安装.bat` 已自动处理）。
- **下载卡住 / huggingface 连不上** → 国内网络问题。`第1步-安装.bat` 会自动切到镜像 hf-mirror.com；手动操作时设环境变量 `HF_ENDPOINT=https://hf-mirror.com` 再跑。
- **`CUDA available: False`** → torch 装成 CPU 版了。`pip uninstall torch torchaudio -y` 后用第二步的 cu121 索引重装。
- **`ffmpeg not found`** → ffmpeg 没进 PATH，重装并重开终端。
- **首次运行卡在下载** → BS-Roformer 权重在自动下载（几百 MB），等它。
- **`rvc-python` 报参数错误** → 不同版本 API 略有差异。`core/convert.py` 已做兼容兜底；若仍报错，把报错贴给我，我按你装到的版本改 `load_model` / `set_params` 的调用。
- **显存不足 (OOM)** → 一般 12GB 够；若分离超长音频爆显存，先用别的软件把歌切成 5 分钟内。
- **(Mac) MPS 算子不支持 / 报错** → 设环境变量 `PYTORCH_ENABLE_MPS_FALLBACK=1` 让不支持的算子回退 CPU 再跑；仍不行把报错贴给我。

---

## 九、Phase 2：群星分句（一首歌每句换一个歌手）

两步式工作流——先生成方案、你来分配歌手、再渲染：

**① 转录分句**，生成可编辑方案：
```powershell
python cli_phase2.py transcribe --song input\张敬轩-樱花树下.flac
```
生成 `output\张敬轩-樱花树下_plan.json`，每句带 `start`/`end`/`text`，`model` 默认填周杰伦。

**② 编辑方案**：打开那个 json，把每句的 `"model"`/`"index_file"` 改成你想要的歌手（对应模型先放进 `models\`），`"transpose"` 按需变调。比如主歌用林俊杰、副歌用周杰伦。

**③ 渲染群星**：
```powershell
python cli_phase2.py render --plan output\张敬轩-樱花树下_plan.json
```
→ `output\张敬轩-樱花树下_群星版.wav`

> 机制：相同歌手的句子会分组、模型只加载一次；每句独立变调；拼接做淡入淡出防爆音、自动对齐伴奏长度。`render` 也支持 `--backend replicate`（云）。

---

## 十、训练自己的音色（一条龙，可选）

不想只用社区现成模型？可以自己上传素材，训练出专属音色（比如某歌手某时期的现场嗓、或你自己的声音），训完**自动出现在翻唱页的歌手列表**，无缝接上前面的整首/群星翻唱。

> ⚠️ 训练最吃显卡，只在有 N 卡（CUDA）时有意义。3080 Ti 上一个音色约 1 小时。没 N 卡时数据准备能做，训练那步会极慢，不建议。

**① 装训练功能（一次性）**：双击 **第3步-安装训练.bat**。它会下载训练内核 Applio、建一套**独立环境**（约 5-8GB），**和翻唱环境完全隔离，装坏也不影响已能用的翻唱**。

**② 用网页训练（傻瓜一键）**：双击「第2步」打开网页 → 切到第 3 个标签 **训练音色**，从上到下三步：
1. 给这个声音起个名字（会成为歌手列表里的名字，如 `周杰伦巅峰`）。
2. 把演唱会视频 / 清唱录音拖进来（mp4/mkv/mp3/wav… 都行，可多选）。
3. 点 **🚀 开始训练** —— 就这一个按钮。它会自动分离人声、切片、训练，你只看一个进度条。

训完切回 **单歌手翻唱**，新音色就在歌手列表里，选它翻唱一首试听。训练轮数等参数都在「高级设置」里折叠着，默认就挺好，不用管。

**素材建议**：20-40 分钟**干净人声**，现场独唱 / 返场清唱最佳；避开观众欢呼、多人合唱、主持说话。**质量比时长更重要**，别把录音室温柔唱腔和现场破音混在一个模型里。华语歌手嵌入器保持默认 `chinese-hubert-base`（咬字更准）。

> 命令行党也可以：`python cli_train.py prepare --name 周杰伦巅峰 --src input/live.mp4` 然后 `python cli_train.py train --name 周杰伦巅峰 --epochs 300`。
>
> 版权与伦理：训练模仿音色仅供本地自娱与私下试听。**不要**标成真人演唱、不要公开发布或商用未经授权的声音。

---

## 路线图

- [x] **Phase 1**：整首单歌手转换（本文档）—— 先证明链路跑通
- [x] **Phase 2**：群星分句（`cli_phase2.py`，两步式 transcribe/render）—— 已完成
- [x] **Phase 3**：网页 GUI（`web_app.py`，整首 / 群星 / 训练三合一）—— 已完成
- [x] **Phase 4**：一条龙训练自己的音色（`core/train.py` + `cli_train.py` + 训练页）—— 已完成
- [ ] **Phase 5**：群星预设保存、批量队列、和声叠加

---

## 目录结构

```
star-cover/
├── README.md          # 本文档
├── 第1步-安装.bat      # 双击：全自动装环境（调用 install_windows.ps1）
├── 第2步-开始翻唱.bat   # 双击：中文菜单选歌选歌手（调用 start.py）
├── start.py           # 交互菜单入口
├── requirements.txt
├── check_env.py       # 环境自检
├── web_app.py         # 当前主界面（整首 / 群星 / 训练三合一，被第2步.bat 调用）
├── cli_phase1.py      # Phase 1：整首单歌手转换
├── cli_phase2.py      # Phase 2：群星分句（transcribe / render）
├── cli_train.py       # Phase 4：训练命令行（prepare / train）
├── download_models.py # 一键下歌手模型
├── install_windows.ps1      # Windows 全自动装环境（被第1步.bat 调用）
├── install_train_windows.ps1 # 装训练内核 Applio + 独立环境（被第3步.bat 调用）
├── 第3步-安装训练.bat  # 双击：装训练功能（可选）
├── core/
│   ├── separate.py    # 人声/伴奏分离 (BS-Roformer)
│   ├── transcribe.py  # Whisper 分句（Phase 2）
│   ├── segment.py     # 切分 + 群星拼接（Phase 2）
│   ├── convert.py     # RVC 音色转换（可插拔：local/replicate）
│   ├── train.py       # 训练封装：数据准备 + 调 Applio 四步 + 产物进 models/
│   └── mix.py         # 混音
├── models/            # 歌手模型：下载的 + 你训练出的（不进版本库）
├── datasets/          # 训练素材与切好的人声（不进版本库）
├── training/          # 训练内核 Applio 及其独立环境（不进版本库）
├── input/             # 放原曲
├── tmp/               # 中间文件
└── output/            # 成品
```
