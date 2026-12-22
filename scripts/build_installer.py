"""Build the Windows One-Click GUI App Installer (`3D-MedSeg-Hub-Setup-v<ver>-Win64.exe`)
using Inno Setup 6 (`ISCC.exe`) from a clean `dist/3D_MedSeg_Hub` build.

Features:
- User-selectable installation directory (e.g. D:\\3D-MedSeg-Hub or %LOCALAPPDATA%\\Programs\\3D-MedSeg-Hub)
- Non-admin per-user install by default (`PrivilegesRequired=lowest`) with optional system-wide dialog
- Stable AppId, graceful upgrade over running app (`CloseApplications=yes`), clean Add/Remove Programs uninstaller
- Preserves user-downloaded `weights/`, `outputs/`, `records/`, `cache/` across upgrades & uninstalls
- Generates `.sha256` sidecar for GitHub Releases verification

Usage:
  python scripts/build_installer.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def find_iscc() -> Path:
    candidates = [
        Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
        Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
    ]
    which = shutil.which("ISCC") or shutil.which("iscc")
    if which:
        candidates.insert(0, Path(which))
    for p in candidates:
        if p and p.is_file():
            return p.resolve()
    raise FileNotFoundError(
        "未找到 Inno Setup 6 (ISCC.exe)。请运行 `winget install JRSoftware.InnoSetup` 或从 jrsoftware.org 安装。"
    )


def render_iss(
    version: str,
    dist_dir: Path,
    out_dir: Path,
    icon_path: Path,
    license_path: Path,
    iscc_dir: Path,
) -> str:
    # Auto-detect Simplified Chinese .isl if present in Inno Setup installation
    lang_lines = ['Name: "english"; MessagesFile: "compiler:Default.isl"']
    zh_candidates = [
        iscc_dir / "Languages" / "ChineseSimplified.isl",
        iscc_dir / "Languages" / "Unofficial" / "ChineseSimplified.isl",
    ]
    for zp in zh_candidates:
        if zp.is_file():
            rel_name = zp.relative_to(iscc_dir).as_posix()
            lang_lines.insert(0, f'Name: "chinesesimplified"; MessagesFile: "compiler:{rel_name}"')
            break

    base_name = f"3D-MedSeg-Hub-Setup-v{version}-Win64"
    return f"""; 3D MedSeg Hub — Windows One-Click GUI App Installer (Inno Setup 6)
#define MyAppName "3D MedSeg Hub"
#define MyAppVersion "{version}"
#define MyAppPublisher "3D MedSeg Hub Contributors"
#define MyAppURL "https://github.com/sshuaichai/3D-MedSeg-Hub"
#define MyAppExeName "3D_MedSeg_Hub.exe"

[Setup]
AppId={{{{8E9B7D4C-3F2A-4B61-9C8E-3D005E67B001}}}}
AppName={{#MyAppName}}
AppVersion={{#MyAppVersion}}
AppVerName={{#MyAppName}} v{{#MyAppVersion}}
AppPublisher={{#MyAppPublisher}}
AppPublisherURL={{#MyAppURL}}
AppSupportURL={{#MyAppURL}}/issues
AppUpdatesURL={{#MyAppURL}}/releases
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
DefaultDirName={{code:GetDefaultInstallDir}}
DefaultGroupName={{#MyAppName}}
DisableProgramGroupPage=yes
DisableDirPage=no
UsePreviousAppDir=yes
DirExistsWarning=auto
AllowNoIcons=yes
LicenseFile={license_path}
SetupIconFile={icon_path}
UninstallDisplayIcon={{app}}\\{{#MyAppExeName}}
UninstallDisplayName={{#MyAppName}} v{{#MyAppVersion}}
OutputDir={out_dir}
OutputBaseFilename={base_name}
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
CloseApplicationsFilter={{#MyAppExeName}},QtWebEngineProcess.exe
RestartApplications=no

[Languages]
{chr(10).join(lang_lines)}

[Tasks]
Name: "desktopicon"; Description: "{{cm:CreateDesktopIcon}}"; GroupDescription: "{{cm:AdditionalIcons}}"

[Files]
Source: "{dist_dir}\\*"; DestDir: "{{app}}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{{autoprograms}}\\{{#MyAppName}}"; Filename: "{{app}}\\{{#MyAppExeName}}"; WorkingDir: "{{app}}"; IconFilename: "{{app}}\\assets\\icon_v33.ico"
Name: "{{autodesktop}}\\{{#MyAppName}}"; Filename: "{{app}}\\{{#MyAppExeName}}"; WorkingDir: "{{app}}"; IconFilename: "{{app}}\\assets\\icon_v33.ico"; Tasks: desktopicon

[Run]
Filename: "{{app}}\\{{#MyAppExeName}}"; WorkingDir: "{{app}}"; Description: "{{cm:LaunchProgram,{{#StringChange(MyAppName, '&', '&&')}}}}"; Flags: nowait postinstall skipifsilent runasoriginaluser
Filename: "{{app}}\\{{#MyAppExeName}}"; WorkingDir: "{{app}}"; Flags: nowait skipifnotsilent runasoriginaluser

[Code]
const
  DRIVE_FIXED = 3;

function GetDriveType(lpRootPathName: String): UINT;
  external 'GetDriveTypeW@kernel32.dll stdcall';

function GetDefaultInstallDir(Param: String): String;
var
  Drives: array[0..3] of String;
  I: Integer;
begin
  Drives[0] := 'D:\\';
  Drives[1] := 'E:\\';
  Drives[2] := 'F:\\';
  Drives[3] := 'G:\\';
  for I := 0 to 3 do
  begin
    if (GetDriveType(Drives[I]) = DRIVE_FIXED) and DirExists(Drives[I]) then
    begin
      Result := Drives[I] + '3D-MedSeg-Hub';
      Exit;
    end;
  end;
  Result := ExpandConstant('{{autopf}}\\3D-MedSeg-Hub');
end;

procedure InitializeWizard();
var
  NoteLbl: TNewStaticText;
begin
  NoteLbl := TNewStaticText.Create(WizardForm.SelectDirPage);
  NoteLbl.Parent := WizardForm.SelectDirPage;
  NoteLbl.Left := WizardForm.DirEdit.Left;
  NoteLbl.Top := WizardForm.DirEdit.Top + WizardForm.DirEdit.Height + ScaleY(14);
  NoteLbl.Width := WizardForm.SelectDirPage.Width - WizardForm.DirEdit.Left * 2;
  NoteLbl.WordWrap := True;
  NoteLbl.AutoSize := True;
  NoteLbl.Font.Color := $001455B8;
  NoteLbl.Caption :=
    '强烈建议安装在非 C 盘目录（例如 D:\\3D-MedSeg-Hub）：' + #13#10 +
    '随着后续按需下载 TotalSegmentator / CADS / MONAI / nnU-Net 等多套公开分割模型权重，权重目录可能占用 10–30 GB 磁盘空间。' + #13#10 +
    '(Tip: Installing on a non-C: drive such as D:\\3D-MedSeg-Hub is strongly recommended because downloaded model weights can grow to 10-30 GB.)';
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  SelectedDir: String;
  Msg: String;
begin
  Result := True;
  if (CurPageID = wpSelectDir) and (not WizardSilent) then
  begin
    SelectedDir := Trim(WizardDirValue);
    if (Length(SelectedDir) >= 2) and (UpperCase(Copy(SelectedDir, 1, 2)) = 'C:') then
    begin
      Msg :=
        '您当前选择了 C 盘目录：' + SelectedDir + #13#10 + #13#10 +
        '后续自动下载多套公开医学分割模型权重（TotalSegmentator / CADS / MONAI / nnU-Net）后，权重目录可能占用 10–30 GB 以上磁盘空间。' + #13#10 +
        '强烈建议安装在非 C 盘（例如 D:\\3D-MedSeg-Hub）。' + #13#10 + #13#10 +
        '是否仍要继续安装在 C 盘？（点击「否」可返回重新选择磁盘目录）';
      if MsgBox(Msg, mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDNO then
      begin
        Result := False;
        Exit;
      end;
    end;
  end;
end;
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Windows One-Click GUI Installer for 3D MedSeg Hub")
    parser.add_argument("--dist-dir", default=str(PROJECT_ROOT / "dist" / "3D_MedSeg_Hub"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "installer_out"))
    args = parser.parse_args()

    cfg = json.loads((PROJECT_ROOT / "config" / "app_config.json").read_text(encoding="utf-8"))
    version = str(cfg.get("version") or "3.0.0").strip()
    dist_dir = Path(args.dist_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    exe_p = dist_dir / "3D_MedSeg_Hub.exe"
    if not exe_p.is_file():
        raise FileNotFoundError(f"未找到编译产物 {exe_p}，请先运行 `python scripts/build_exe.py --install-root`。")

    # Safety gate: ensure NO private/local outputs leaked into dist_dir before packaging
    forbidden_dirs = [
        dist_dir / "assets" / "dicom_labels",
        dist_dir / "sample_cases" / "real_ct_demo_output",
        dist_dir / "weights",
        dist_dir / "outputs",
        dist_dir / "records",
        dist_dir / "cache",
    ]
    for fd in forbidden_dirs:
        if fd.exists():
            raise RuntimeError(f"打包安全检查失败：dist 目录包含不应打包的本地运行目录: {fd}")

    icon_path = PROJECT_ROOT / "assets" / "icon_v33.ico"
    if not icon_path.is_file():
        icon_path = PROJECT_ROOT / "assets" / "icon.ico"
    license_path = PROJECT_ROOT / "LICENSE"

    iscc = find_iscc()
    iss_dir = PROJECT_ROOT / "packaging"
    iss_dir.mkdir(parents=True, exist_ok=True)
    iss_path = iss_dir / "3D_MedSeg_Hub.iss"
    iss_path.write_text(
        render_iss(version, dist_dir, out_dir, icon_path, license_path, iscc.parent),
        encoding="utf-8-sig",
    )

    print(f"使用 Inno Setup 编译安装程序: {iscc}")
    proc = subprocess.run([str(iscc), str(iss_path)], cwd=str(PROJECT_ROOT))
    if proc.returncode != 0:
        return proc.returncode

    installer_exe = out_dir / f"3D-MedSeg-Hub-Setup-v{version}-Win64.exe"
    if not installer_exe.is_file():
        raise FileNotFoundError(f"预期安装程序未生成: {installer_exe}")

    digest = sha256_file(installer_exe)
    size_mb = round(installer_exe.stat().st_size / (1024 * 1024), 1)
    sha_file = out_dir / f"{installer_exe.name}.sha256"
    sha_file.write_text(f"{digest}  {installer_exe.name}\n", encoding="utf-8")
    print(f"INSTALLER_READY={installer_exe} ({size_mb} MB, sha256={digest[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
