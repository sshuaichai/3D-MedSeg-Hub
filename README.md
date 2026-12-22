<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/masthead-dark.svg" />
    <img width="100%" src="assets/readme/masthead-light.svg" alt="3D MedSeg Hub — 三维医学影像分割与电影级重建工作站" />
  </picture>
</p>

<!-- Compact 1-Row Small-Icon Action Pills -->
<p align="center">
  <a href="https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/v3.1.0"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/install-dark.svg" /><img width="24%" src="assets/readme/install-light.svg" alt="Windows 安装包 · v3.1.0" /></picture></a>&nbsp;<a href="https://sshuaichai.github.io/3D-MedSeg-Hub/"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/atlas-dark.svg" /><img width="24%" src="assets/readme/atlas-light.svg" alt="在线三维图谱 · WebGL2" /></picture></a>&nbsp;<a href="https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-v1.0"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/weights-dark.svg" /><img width="24%" src="assets/readme/weights-light.svg" alt="核心适配权重 · 5 Models" /></picture></a>&nbsp;<a href="https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-backup-v1.0"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/mirror-dark.svg" /><img width="24%" src="assets/readme/mirror-light.svg" alt="公开备份镜像 · 22 Models" /></picture></a>
</p>

<!-- Compact 58% / 42% Editorial Cover Spread -->
<table>
  <tr>
    <td width="58%" valign="middle">
      <a href="https://sshuaichai.github.io/3D-MedSeg-Hub/">
        <img width="100%" src="assets/demo_3d_turntable.gif" alt="Fig. 1 | CT 92 anatomical structures and Couinaud liver segments 360-degree PBR reconstruction" />
      </a>
    </td>
    <td width="42%" valign="middle">
      <a href="https://sshuaichai.github.io/3D-MedSeg-Hub/">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="assets/readme/cover-note-dark.svg" />
          <img width="100%" src="assets/readme/cover-note-light.svg" alt="Fig. 1 立体解剖重建摘要：75 项公开模型、3.9× 三维加速、27 项镜像托管" />
        </picture>
      </a>
    </td>
  </tr>
</table>

<br />

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/sec-interface-dark.svg" />
    <img width="100%" src="assets/readme/sec-interface-light.svg" alt="Fig. 2 Workstation interface" />
  </picture>
</p>

<p align="center">
  <img width="100%" src="assets/readme/ui_workspace_liver8.png" alt="a Desktop workstation with Couinaud 8-segment liver MPR and WebGL2 PBR 3D rendering" />
</p>

<p align="center">
  <img width="49.3%" src="assets/readme/ui_home_models.png" alt="b Modality model hub with 75 public CT, MRI, and ultrasound models" />&nbsp;
  <img width="49.3%" src="assets/readme/ui_gallery_8up.png" alt="c 8-up 3D rendering gallery with automatic per-class Radiology journal palette" />
</p>

<p>🖥️ <strong>a</strong>, 四视图交互工作台：肝脏 Couinaud 八段（S1–S8）自动按类别分配 RSNA <em>Radiology</em> 期刊色，2D 三平面切片、WebGL2 三维模型与右侧定量体积表实时联动。<strong>b</strong>, CT / MRI / 超声分模态总览页（75 项 ≤8 GB 公开模型、同目标多模型联合分支与一键实测案例）。<strong>c</strong>, 3D 渲染长廊：支持 4 / 6 / 8 病例并行对比、同步旋转、剖切播片与按类别自动分色。</p>

<br />

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/sec-multimodal-dark.svg" />
    <img width="100%" src="assets/readme/sec-multimodal-light.svg" alt="Fig. 3 Multimodal imaging" />
  </picture>
</p>

<p align="center">
  <img width="32.4%" src="assets/readme/fig2_a_ct.png" alt="a CT KiTS23 three-dimensional reconstruction" />&nbsp;
  <img width="32.4%" src="assets/readme/fig2_b_mri.png" alt="b MRI BraTS three-dimensional reconstruction" />&nbsp;
  <img width="32.4%" src="assets/readme/fig2_c_us.png" alt="c Ultrasound CAMUS cardiac fusion" />
</p>

<p>🔬 <strong>a</strong>, CT · KiTS23 肾肿瘤三维重建。<strong>b</strong>, MRI · BraTS 脑胶质瘤三维重建。<strong>c</strong>, US · CAMUS 心脏融合影像。</p>

<br />

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/sec-summary-dark.svg" />
    <img width="100%" src="assets/readme/sec-summary-light.svg" alt="Technical summary" />
  </picture>
</p>

| Feature | Specification |
| :--- | :--- |
| 🩺 影像模态 | CT、MRI 与超声，共 **75 项** ≤8 GB 公开分割模型 |
| 🎨 三维渲染 | **13 种**即时切换 WebGL2 渲染风格 + **RSNA *Radiology* 期刊色盲友好自动按类分色**，支持三轴实时剖切与 4/6/8 病例 3D 长廊 |
| ⚡ 批量续跑 | 默认干净模式 + 毫秒级 O(1) 跳过已有标签 + 确定性 nnU-Net 命名（避免重复推理） |
| 🧬 核心权重 | 5 项 nnU-Net v2 权重托管于 [`weights-v1.0`](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-v1.0) |
| ☁️ 备份镜像 | 22 项公开权重备份于 [`weights-backup-v1.0`](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/weights-backup-v1.0)，主源异常自动回退 |

<br />

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/sec-quickstart-dark.svg" />
    <img width="100%" src="assets/readme/sec-quickstart-light.svg" alt="Quick start" />
  </picture>
</p>

1. 📥 下载并运行 Windows 64-bit 安装包（[`3D-MedSeg-Hub-Setup-v3.1.0-Win64.exe`](https://github.com/sshuaichai/3D-MedSeg-Hub/releases/tag/v3.1.0)），后续版本支持**页内自动提醒 + SHA-256 校验一键原地升级**。
2. 💾 建议安装至**非 C 盘**目录（如 `D:\3D-MedSeg-Hub`），预留多套公开权重下载空间。
3. 🚀 启动后可直接体验内置 3D 案例，或导入单文件 / 文件夹一键按需拉取权重运行分割。

<details>
<summary>✨ <strong>Source, build &amp; surface presets（源码构建与三维材质对照）</strong></summary>

<br />

<p align="center">
  <img width="32.4%" src="assets/readme/ext_fig1_a_solid.png" alt="a Cinematic solid preset" />&nbsp;
  <img width="32.4%" src="assets/readme/ext_fig1_b_shell.png" alt="b Translucent shell preset" />&nbsp;
  <img width="32.4%" src="assets/readme/ext_fig1_c_vascular.png" alt="c Vascular and bone preset" />
</p>

<p><strong>Extended Data Fig. 1 | Surface material presets.</strong> 离线 VTK 9.7 同视角等比渲染：<strong>a</strong> 实体电影级、<strong>b</strong> 透明外壳、<strong>c</strong> 血管骨骼剥离。</p>

```powershell
git clone https://github.com/sshuaichai/3D-MedSeg-Hub.git
cd 3D-MedSeg-Hub
pip install -e ".[dev,packaging]"
python app/run_desktop.py

# 构建独立 Win64 EXE 与 Inno Setup 6 安装包
python scripts/build_exe.py --install-root
python scripts/build_installer.py
```

📦 目录结构：`app/` 桌面壳、`backend/` 引擎与三维重建、`frontend/` 交互工作台、`docs/` GitHub Pages 图谱站、`registry/` 模型目录、`subprojects/` 子项目清单、`docker/` 容器配置、`tests/` 测试套件。

</details>

<br />

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/sec-license-dark.svg" />
    <img width="100%" src="assets/readme/sec-license-light.svg" alt="Research use and license" />
  </picture>
</p>

⚖️ 本项目仅供科研与教学使用，不用于临床诊断或治疗决策。仓库代码采用 **MIT + NO CLAUDE License (`MITNC-1.0`)**（见 [`LICENSE`](LICENSE)），第三方公开模型权重遵循各自上游许可协议，详见 [`WEIGHTS_LICENSES.md`](WEIGHTS_LICENSES.md)。
