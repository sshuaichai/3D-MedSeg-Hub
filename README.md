<div align="center">

<img src="assets/icon.png" alt="3D MedSeg Hub" width="84" />

<h1>3D MedSeg Hub</h1>

<p><strong>临床级多模态医学影像 3D 智能分割、电影级 PBR 重建与批量定量工作站（Windows 10/11 64-bit）</strong></p>

<p>
  <a href="https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/v3.0.0"><img src="https://img.shields.io/badge/Release-v3.0.0-6ED4E4?style=flat&labelColor=0F161D" alt="Release v3.0.0" /></a>
  <a href="https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/v3.0.0"><img src="https://img.shields.io/badge/Platform-Windows%20x64-2DD4BF?style=flat&labelColor=0F161D" alt="Windows x64" /></a>
  <a href="https://sshuaichai.github.io/3D-MedSeg-Hub/#models"><img src="https://img.shields.io/badge/Public%20Models-75%2B%20(%E2%89%A48GB)-3B82F6?style=flat&labelColor=0F161D" alt="75+ Public Models" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-94A3B8?style=flat&labelColor=0F161D" alt="MIT License" /></a>
</p>

<p>
  <a href="https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/v3.0.0"><strong>⬇️ Windows 一键安装包</strong></a>
  &nbsp;·&nbsp;
  <a href="https://sshuaichai.github.io/3D-MedSeg-Hub/"><strong>🌐 在线 3D 交互文档</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-v1.0"><strong>📦 核心公开权重</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-backup-v1.0"><strong>🛡️ 22 项备份镜像权重</strong></a>
</p>

<br />

<a href="https://sshuaichai.github.io/3D-MedSeg-Hub/#showcase" title="点击进入在线 WebGL2 交互 3D 解剖剖切体验">
  <img src="assets/demo_3d_turntable.gif" alt="3D MedSeg Hub 360° 电影级 PBR 解剖重建演示" width="96%" />
</a>

<sub>👆 真实公开 CT 92 结构与 Couinaud 肝八段 360° SDF + ACES 电影级 PBR 重建 · <strong>点击上方动图进入在线 WebGL2 实时剖切体验</strong></sub>

</div>

<br />

> [!NOTE]
> **临床与科研声明**：本软件及所有集成公开预训练模型仅供**科研、教学与临床辅助参考**，不作为独立医疗器械或临床诊断依据。所有权重均源自公开学术数据集，协议与出处详见 [`WEIGHTS_LICENSES.md`](WEIGHTS_LICENSES.md)。

---

## ✨ 设计亮点与核心工作流

| 🧬 **01 · 75+ 公开多模态智能分割** | 🎬 **02 · 电影级 3D PBR 与实时剖切** | 📊 **03 · 多例长廊与批量队列浏览** |
| :--- | :--- | :--- |
| <img src="assets/public_samples/public_ct_kits23_fusion.png" alt="KiTS23 CT 分割融合" width="100%" /> | <img src="assets/renders/surgical_3d_showcase.png" alt="电影级 PBR 3D 渲染" width="100%" /> | <img src="assets/public_samples/public_mri_brats_3d.png" alt="多模态 3D 对比" width="100%" /> |
| 覆盖 **CT / MRI / 超声** 全模态，统一集成 TotalSegmentator v3、CADS 167、MIC-DKFZ nnU-Net v2、MONAI Zoo 与超声 ONNX，全部 ≤8GB 显存可跑，支持**多模型联合推理融合**与自动去重。 | VTK 9.7 + Three.js WebGL2 电影级表面重建，支持 **Radiology / Nature NPG / Okabe-Ito** 等 5 套色盲友好配色、自由改色、VR 三轴实时剖切与 1×/1.5×/2× 切面电影播片。 | **3D 渲染长廊**支持 4 / 6 / 8 例并排同步旋转与双屏/四屏对比；右侧病例列表支持 **1,000+ 例分页与秒搜**，无需重跑即可纯浏览已有影像与标签目录。 |

### 🔬 专为影像科医生与医学 AI 研究者打磨的细节

- **🎯 真实物理体素比例 MPR & 双屏/四屏切换**：轴/冠/矢三平面按真实体素间距重采样，彻底杜绝厚层 CT 冠/矢状面压缩变形；一键在**四屏**与**双屏（轴+3D / 冠+3D / 矢+3D）**间切换，支持鼠标拖动调窗宽窗位/缩放/平移及**期刊级画框放大镜**（右上角高亮插图）。
- **🎨 五套专业临床主题（默认 Darcula）**：内置 **Darcula 临床暗色**、**GitHub Dark**、**GitHub Light** 以及精调低饱和的 **樱花粉（瓷粉玫瑰木）** 与 **薰衣草（淡紫鸢尾）**，所有主题均严格保持诊断影像视口为纯黑 `#000000`。
- **🛡️ 双通道自动权重下载与备份回退**：一键推理时自动按需拉取缺失权重并执行 **SHA-256 完整性校验 + 隔离暂存原子安装**；当 Hugging Face / Zenodo / 上游主源网络异常时，自动回退至本仓库 [`weights-backup-v1.0`](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-backup-v1.0) GitHub Releases 备份镜像！
- **🧼 隐私脱敏与干净批量模式**：原生拖拽单文件或目录即可启动批量推理（默认仅扫描第一级目录、断点续跑跳过已有标签）；干净模式仅输出脱敏 `.nii.gz` 透明掩膜，严格保护原始 DICOM / NIfTI 图像只读。
- **🐳 双模式隔离运行**：推荐配合 **Docker Desktop + NVIDIA GPU** 实现零宿主机污染的容器隔离推理，同时支持本机 Python/GPU 环境自动回退。

---

## 🚀 快速安装（Windows 10 / 11 64-bit）

### 方式一：图形化一键安装包（推荐，零 Python 环境依赖）

1. 前往 [**GitHub Releases (`v3.0.0`)**](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/v3.0.0) 下载 **`3D-MedSeg-Hub-Setup-v3.0.0-Win64.exe`**。
2. 双击运行安装向导，可自由选择安装路径并自动创建桌面与开始菜单快捷方式：
   > 💡 **磁盘空间提示**：后续按需下载与更新多套公开 3D 分割权重会占用数 GB 至数十 GB 空间，**强烈建议安装在非 C 盘目录**（如 `D:\3D-MedSeg-Hub`，安装器已自动优先推荐非系统盘并在选择 `C:\` 时弹窗提醒）。若安装在 `Program Files` 等只读目录，程序会自动将权重与输出安全重定向至 `%LOCALAPPDATA%\3D-MedSeg-Hub`。
3. 启动 **3D MedSeg Hub**：
   - **⚡ 开箱即用体验**：内置 18 组公开 CT / MRI / 超声脱敏演示案例，安装完成即可零等待体验 2D MPR、双屏/四屏与 3D PBR 渲染。
   - **🤖 执行自动分割**：启动 [Docker Desktop](https://www.docker.com/products/docker-desktop/)（或本机 Python GPU 环境），勾选解剖结构与模型点击「开始分割」，缺失权重自动下载并校验安装。

### 方式二：源码开发与自定义打包

```powershell
# 1. 克隆仓库并安装依赖
git clone https://github.com/sshuaichai/3D-MedSeg-Hub.git
cd 3D-MedSeg-Hub
pip install -e ".[dev,packaging]"

# 2. 启动桌面工作站
python app/run_desktop.py

# 3. 自行构建独立 Win64 EXE 与 Inno Setup 6 安装器
python scripts/build_exe.py --install-root
python scripts/build_installer.py
```

---

## 📦 公开模型权重与双源备份镜像

本仓库 Git 源码严格保持轻量干净（不含大体积模型权重），所有已适配与搜集的公开数据集权重均托管于 GitHub Releases，推理时自动按需拉取并校验 SHA-256：

| Release 标签 | 定位 | 包含模型范围 | 自动拉取策略 |
| :--- | :--- | :--- | :--- |
| [**`weights-v1.0`**](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-v1.0) | 核心适配 nnU-Net v2 主源 | **5 项**（KiTS23 肾肿瘤、Synapse 13 脏器、BraTS 2020 脑胶质瘤、BUSI 乳腺超声、CAMUS 心脏超声） | 勾选推理即自动下载主源 |
| [**`weights-backup-v1.0`**](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-backup-v1.0) | 公开权重备份镜像仓库 | **22 项**（MIC-DKFZ 肺结节 ×3 + BrainSSL ×1 + 超声公开权重 ×8 + MONAI Zoo ×10） | 上游主源（HF/GitHub）失败时**全自动回退**，也支持手动下载离线 `.segpkg.zip` 导入 |

- 每个模型的训练数据集来源、样本量、公开基准指标与开源协议均已在软件内及 [`WEIGHTS_LICENSES.md`](WEIGHTS_LICENSES.md) 完整标注。

---

## 🗂️ 仓库目录结构

```text
3D-MedSeg-Hub/
├── app/                # PySide6 + QWebEngineView 原生桌面壳入口
├── backend/            # 本地工作站服务、多引擎适配器、物理比例 MPR、VTK 9.7 PBR、双源权重管理
├── frontend/           # 5 主题临床工作站前端 + Three.js WebGL2 PBR + 3D 渲染长廊
├── docs/               # GitHub Pages 交互式 3D 使用文档与模型检索站
├── registry/           # 75+ 项公开模型注册表（含主源 + 备份镜像 URL & SHA-256）
├── subprojects/        # TotalSegmentator / CADS / MONAI / nnU-Net v2 / Ultrasound 子项目清单
├── assets/             # 3D 图标、360° 演示动图、电影级展图与 18 组公开脱敏演示案例
├── docker/             # 分引擎 Dockerfiles 与 docker-compose.yml
├── scripts/            # EXE 打包、Inno Setup 安装器构建、主源/备份权重打包工具
└── tests/              # 全量 pytest 自动化测试套件
```

## 📄 License

本仓库代码基于 **MIT License** 开源（详见 [`LICENSE`](LICENSE)）。所集成的第三方公开模型权重及其上游生态项目均受各自开源/科研许可协议约束，详见 [`WEIGHTS_LICENSES.md`](WEIGHTS_LICENSES.md)。
