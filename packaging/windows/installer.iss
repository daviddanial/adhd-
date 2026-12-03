; Inno Setup script: turns dist\MWStudy\ into one installer, MWStudy-Setup.exe.
; Installs per user (no administrator rights needed) with a Start menu entry.
; Build: ISCC.exe packaging\windows\installer.iss   (build_windows.ps1 does it)

#define AppName "MW Reading Study"
#define AppVersion "0.1.0"

[Setup]
AppId={{6B3E4F0A-8C2D-4E59-9A71-3D2C5B8E7F14}
AppName={#AppName}
AppVersion={#AppVersion}
DefaultDirName={autopf}\MWStudy
DefaultGroupName={#AppName}
PrivilegesRequired=lowest
OutputDir=..\..\dist
OutputBaseFilename=MWStudy-Setup
Compression=lzma2
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayName={#AppName}

[Files]
Source: "..\..\dist\MWStudy\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\MWStudy.exe"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\{#AppName}"; Filename: "{app}\MWStudy.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

; Study data in %LOCALAPPDATA%\MWStudy is deliberately NOT deleted on
; uninstall: the researcher must export or delete it under the study's
; data management plan.
