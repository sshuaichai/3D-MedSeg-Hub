<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/masthead-dark.svg" />
    <img width="100%" src="assets/readme/masthead-light.svg" alt="3D MedSeg Hub — 三维医学影像分割与可视化" />
  </picture>
</p>

<p align="center">
  <a href="https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/v3.0.0"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/install-dark.svg" /><img width="49%" src="assets/readme/install-light.svg" alt="下载 Windows 安装包 · v3.0.0 · 469.7 MB" /></picture></a>&nbsp;<a href="https://sshuaichai.github.io/3D-MedSeg-Hub/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/atlas-dark.svg" /><img width="49%" src="assets/readme/atlas-light.svg" alt="在线三维交互演示 · WebGL2" /></picture></a>
  <br />
  <a href="https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-v1.0"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/weights-dark.svg" /><img width="49%" src="assets/readme/weights-light.svg" alt="核心适配权重 · 5 Models" /></picture></a>&nbsp;<a href="https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-backup-v1.0"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/mirror-dark.svg" /><img width="49%" src="assets/readme/mirror-light.svg" alt="公开权重备份 · 22 Models" /></picture></a>
</p>

<br />

<p align="center">
  <a href="https://sshuaichai.github.io/3D-MedSeg-Hub/#explorer">
    <img width="100%" src="assets/demo_3d_turntable.gif" alt="Fig. 1 | Three-dimensional reconstruction of 92 CT structures and Couinaud liver segments" />
  </a>
</p>

<p><strong>Fig. 1 | Three-dimensional reconstruction.</strong> CT 92 个解剖结构与肝脏 Couinaud 八段重建，360° 旋转展示。点击图像进入在线 WebGL2 三维交互剖切。</p>

<br />

<p align="center">
  <img width="32.4%" src="assets/readme/fig2_a_ct.png" alt="a CT KiTS23 three-dimensional reconstruction" />&nbsp;
  <img width="32.4%" src="assets/readme/fig2_b_mri.png" alt="b MRI BraTS three-dimensional reconstruction" />&nbsp;
  <img width="32.4%" src="assets/readme/fig2_c_us.png" alt="c Ultrasound CAMUS cardiac fusion" />
</p>

<p><strong>Fig. 2 | Multimodal imaging.</strong> <strong>a</strong>, CT · KiTS23 肾肿瘤三维重建。<strong>b</strong>, MRI · BraTS 脑胶质瘤三维重建。<strong>c</strong>, US · CAMUS 心脏融合影像。</p>

---

### Technical summary

| Item | Specification |
| :--- | :--- |
| 影像模态 | CT、MRI 与超声，共 75 项 ≤8 GB 公开分割模型 |
| 三维展示 | 电影级、实体、透壳、血管骨与网格五模式，支持三轴剖切 |
| 核心适配权重 | 5 项 nnU-Net v2 权重托管于 [`weights-v1.0`](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-v1.0) |
| 公开备份权重 | 22 项公开权重备份于 [`weights-backup-v1.0`](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-backup-v1.0)，主源异常自动回退 |

### Quick start

1. 下载并安装 Windows 64-bit 安装包（`3D-MedSeg-Hub-Setup-v3.0.0-Win64.exe`）。
2. 建议选择非 C 盘目录（如 `D:\3D-MedSeg-Hub`），预留公开权重下载空间。
3. 启动软件后可直接浏览内置示例，或导入影像并勾选模型自动下载权重运行分割。

---

<details>
<summary><strong>Source, build &amp; surgical presets</strong></summary>

<br />

<p align="center">
  <img width="32%" src="assets/renders/surgical_3d_showcase.png" alt="Cinematic PBR preset" />&nbsp;
  <img width="32%" src="assets/renders/surgical_shell.png" alt="Translucent shell preset" />&nbsp;
  <img width="32%" src="assets/renders/surgical_vascular.png" alt="Vascular and bone preset" />
</p>

<p><strong>Extended Data Fig. 1 | Surface material presets.</strong> 离线 VTK 9.7 渲染展示电影级、透壳与血管骨三种表面材质。</p>

源码运行与独立安装器构建：

```powershell
git clone https://github.com/sshuaichai/3D-MedSeg-Hub.git
cd 3D-MedSeg-Hub
pip install -e ".[dev,packaging]"
python app/run_desktop.py

# 构建独立 Win64 EXE 与 Inno Setup 6 安装包
python scripts/build_exe.py --install-root
python scripts/build_installer.py
```

目录结构：`app/` 桌面壳、`backend/` 引擎与 3D 重建、`frontend/` 交互工作台、`docs/` GitHub Pages 文档站、`registry/` 模型注册表、`subprojects/` 子项目清单、`docker/` 容器配置、`tests/` 自动化测试。

</details>

---

### Research use &amp; license

本项目仅供科研与教学使用，不用于临床诊断或治疗决策。仓库代码采用 **MIT License**（见 [`LICENSE`](LICENSE)），所集成的第三方公开模型权重均遵循各自上游协议，详见 [`WEIGHTS_LICENSES.md`](WEIGHTS_LICENSES.md)。
