# 3D MedSeg Hub

**多引擎临床医学影像 3D 智能分割、电影级 PBR 渲染与定量分析桌面工作站（Windows 10/11 64-bit）**

**[📖 在线交互 3D 使用文档与下载站 (GitHub Pages)](https://sshuaichai.github.io/3D-MedSeg-Hub/)** · **[⬇ 下载 Windows 一键安装包 (v3.0.0)](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/v3.0.0)** · **[📦 公开权重 Releases (weights-v1.0)](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-v1.0)**

![3D MedSeg Hub Hero](assets/hero_3d.png)

> **临床与科研声明**：本软件及所有公开预训练模型仅供**科研、教学与临床辅助参考**，不作为独立医疗器械或临床诊断依据。所有集成权重均来自公开学术数据集，详见 [`WEIGHTS_LICENSES.md`](WEIGHTS_LICENSES.md)。

---

## 核心特性

- **Windows 一键图形化安装（无需配置 Python 环境）**：提供独立安装包 `3D-MedSeg-Hub-Setup-v3.0.0-Win64.exe`，支持自由选择安装目录（如 `D:\3D-MedSeg-Hub` 或默认用户目录）、自动创建桌面/开始菜单快捷方式与标准卸载；安装于 `Program Files` 等只读目录时自动将权重、输出与缓存安全重定向至 `%LOCALAPPDATA%\3D-MedSeg-Hub`。
- **75+ 项 ≤8GB 显存公开分割模型自动按需下载**：
  - 统一整合 **TotalSegmentator v3/v2**（全身 117 CT 结构 / 57 MRI 结构 / 肺结节 / 肝八段 / 肝血管与肿瘤 / 头颈精细结构）、**CADS 167**、**MIC-DKFZ nnU-Net v2**（LIDC-IDRI / MSD-Lung / NSCLC-Radiomics）、**MONAI Model Zoo**（全脑 133 分区 / 前列腺 / 胰腺 / 肾脏精细结构 / BraTS）、**KiTS23** 与 **公开超声 ONNX/nnU-Net**（乳腺 BUSI / 心脏 CAMUS & EchoNet / 产科胎头）。
  - 勾选模型后点击「开始分割」，缺失权重自动从官方上游（GitHub / Zenodo / Hugging Face）或本仓库 [Releases (`weights-v1.0`)](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-v1.0) 下载、**SHA-256 校验**并原子安装到隔离 `weights/` 目录，支持自定义代理镜像加速。
  - 支持**多模型联合推理与标签融合**（独立 ID / 同类病灶求并集 OR / 多模型共识投票）及跨模型重复结构自动优选去重。
- **临床级 2D MPR + 电影级 3D PBR 渲染**：
  - 真实物理体素比例 2D 三平面（轴/冠/矢无压缩失真），支持**四屏**与**双屏（轴+3D / 冠+3D / 矢+3D）**一键切换、鼠标滑动调窗宽窗位/缩放/平移、**期刊级画框放大镜**（右上角高亮放大插图）。
  - WebGL2 + VTK 电影级 3D 表面建模，支持 5 套色盲友好学术配色（Radiology / Nature NPG / Okabe-Ito / Paul Tol / 高对比）、单器官改色、纯白/纯黑/自定义 3D 背景、VR 三平面实时剖切与 1×/1.5×/2× 切面电影播片。
  - **3D 渲染长廊**：支持 4 / 6 / 8 格并排多病例对比，同步旋转、同步切面播片、单格双屏/四屏联动比对。
- **大规模批量队列与右侧实时浏览**：
  - 原生拖拽或选择目录批量分割（默认仅扫描第一级目录，自动跳过已有输出断点续跑、支持干净模式仅保留 `.nii.gz` 标签与隐私脱敏透明导出）。
  - **右侧病例浏览列表**：分割时实时显示已分割病例，也支持**不分割直接纯浏览已有影像+标签目录**；1,000+ 例支持「最近 10/20/50/100 例」与「全部（每页 100 例分页）」+ 秒搜定位，点击任意病例立刻加载 2D+3D 视图。
- **双模式隔离执行**：支持 **Docker 容器化 GPU/CPU 隔离推理**（推荐，零宿主机污染）与本机 GPU/Python 环境自动回退。

---

## 快速安装（Windows 10 / 11）

### 方式一：一键安装包（推荐，像常规软件一样安装）

1. 前往 [GitHub Releases](https://github.com/sshuaichai/3D-MedSeg-Hub/releases) 下载最新版 **`3D-MedSeg-Hub-Setup-v3.0.0-Win64.exe`**。
2. 双击运行安装向导，**自由选择安装路径**（例如 `D:\3D-MedSeg-Hub` 或默认 `%LOCALAPPDATA%\Programs\3D-MedSeg-Hub`），勾选创建桌面快捷方式并点击安装。
3. 启动 **3D MedSeg Hub**：
   - **纯浏览 / 示例体验**：内置 18 组公开 CT / MRI / 超声脱敏示例，安装完即可直接体验 2D MPR、双屏/四屏与 3D 渲染。
   - **执行自动分割（推荐配合 Docker Desktop + NVIDIA GPU）**：安装并启动 [Docker Desktop](https://www.docker.com/products/docker-desktop/) 后，在软件内勾选模型点击「开始分割」即可自动拉取权重并完成推理；若已配置本机 Python GPU 环境（含 `totalsegmentator` / `nnunetv2` / `monai` / `onnxruntime`），软件也会自动识别回退。

### 方式二：源码运行与二次开发

```powershell
git clone https://github.com/sshuaichai/3D-MedSeg-Hub.git
cd 3D-MedSeg-Hub
pip install -e ".[dev,packaging]"
python app/run_desktop.py
```

### 方式三：自行构建独立 EXE 与 Windows 一键安装包

```powershell
# 1. 构建独立桌面版（dist/3D_MedSeg_Hub 与根目录 3D_MedSeg_Hub.exe）
python scripts/build_exe.py --install-root

# 2. 编译 Inno Setup 6 一键安装程序（输出至 installer_out/）
python scripts/build_installer.py
```

---

## 公开模型权重与协议

- 本仓库不向 Git 提交大体积权重文件，全部权重均在首次使用或点击下载时自动拉取并校验 SHA-256。
- 本地适配完成的 5 套公开 nnU-Net v2 权重（KiTS23、Synapse、BraTS 2020、BUSI 乳腺超声、CAMUS 心脏超声）托管于 [Releases (`weights-v1.0`)](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-v1.0)，勾选对应模型推理时全自动下载。
- 完整的模型来源、训练集规模、公开指标与开源协议清单见 [`WEIGHTS_LICENSES.md`](WEIGHTS_LICENSES.md) 与 [`registry/models.json`](registry/models.json)。

---

## 目录结构

```text
3D-MedSeg-Hub/
├── app/                # PySide6 + QWebEngineView 原生桌面壳入口
├── backend/            # 本地工作站服务、多引擎适配器、物理比例 MPR、3D VTK 渲染、权重管理
├── frontend/           # Astra 现代化暗色/浅色/樱花粉/薰衣草多主题前端 + Three.js PBR + 渲染长廊
├── registry/           # 75+ 项公开模型注册表与 Schema
├── subprojects/        # TotalSegmentator / CADS / MONAI / nnU-Net v2 / Ultrasound 子项目清单与双语标签表
├── assets/             # 真实 3D 图标、渲染展图与 18 组公开脱敏演示案例
├── sample_cases/       # 公开演示清单（demo_*_manifest.json）
├── docker/             # 分引擎 Dockerfiles 与 docker-compose.yml
├── scripts/            # EXE 打包、Inno Setup 安装器构建、权重 Release 打包与快捷方式脚本
└── tests/              # 全量 pytest 自动化测试套件
```

## License

Code in this repository is licensed under the **MIT License** (see [`LICENSE`](LICENSE)). Third-party model weights and upstream ecosystems remain governed by their respective open-source licenses documented in [`WEIGHTS_LICENSES.md`](WEIGHTS_LICENSES.md).
