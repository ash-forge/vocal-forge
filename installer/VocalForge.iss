; Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
; SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial
;
; Vocal Forge Windows Desktop Installer (Inno Setup 6.6+ / 7.x)
; Build via:
;   pwsh -File installer\build-installer-license.ps1
;   iscc /DAppVersion=0.3.0 /DStageDir=..\dist\win-x64 /DOutDir=..\dist installer\VocalForge.iss

#ifndef AppVersion
  #define AppVersion "0.3.0"
#endif
#ifndef StageDir
  #define StageDir "..\dist\win-x64"
#endif
#ifndef OutDir
  #define OutDir "..\dist"
#endif

[Setup]
AppId={{C9F4B7E2-51A8-4D93-8E6F-2B9A7C1D4F08}
AppName=Vocal Forge
AppVersion={#AppVersion}
AppVerName=Vocal Forge {#AppVersion}
AppPublisher=Barrer Software (Grey Liquid Labs)
AppPublisherURL=https://grey-liquid.com
AppSupportURL=https://github.com/ash-forge/vocal-forge/issues
AppUpdatesURL=https://github.com/ash-forge/vocal-forge/releases
VersionInfoCompany=Barrer Software (Grey Liquid Labs)
VersionInfoDescription=Vocal Forge Setup - Sovereign Voice, Neural TTS & Singing Timbre Studio
VersionInfoCopyright=Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
VersionInfoProductName=Vocal Forge
VersionInfoProductTextVersion={#AppVersion}
VersionInfoVersion={#AppVersion}.0
DefaultDirName={autopf}\Vocal Forge
DefaultGroupName=Vocal Forge
AllowNoIcons=yes
DisableWelcomePage=no
LicenseFile=INSTALLER_LICENSE.txt
OutputDir={#OutDir}
OutputBaseFilename=VocalForge-Setup-v{#AppVersion}-win-x64
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern dark
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesEnvironment=yes
ChangesAssociations=yes
SetupIconFile=..\assets\vocal-forge.ico
UninstallDisplayIcon={app}\VocalForge.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
BeveledLabel=Grey Liquid Labs | Barrer Software (grey-liquid.com)
WelcomeLabel1=Welcome to [name] Setup
WelcomeLabel2=This will install [name/ver] by Barrer Software on your computer.%n%nVocal Forge is a zero-NuGet .NET 10 Sovereign Voice, Studio Neural TTS (Kokoro-82M ONNX), Visual Voice Blender, Singing Timbre & Dataset Foundry desktop studio with an embedded OpenAI-compatible /v1/audio/speech server for Haven Server CS.%n%nNo external .NET or Python installation is required.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "addtopath"; Description: "Add vocal-forge CLI & OpenAI TTS server to PATH"; GroupDescription: "System Integration:"
Name: "associateproj"; Description: "Associate .vfproj.json project files with Vocal Forge"; GroupDescription: "System Integration:"

[Files]
Source: "{#StageDir}\VocalForge.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\vocal-forge.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\NOTICE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\COMMERCIAL_LICENSE.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\RESELL_COMMERCIAL_LICENSE.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\SECURITY.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\Vocal Forge"; Filename: "{app}\VocalForge.exe"; WorkingDir: "{userdocs}\VocalForge"; Comment: "Vocal Forge Sovereign Voice & Neural TTS Desktop Studio"
Name: "{group}\Vocal Forge Web Studio (OpenAI TTS :18940)"; Filename: "{app}\vocal-forge.exe"; Parameters: "serve --open"; WorkingDir: "{userdocs}\VocalForge"; Comment: "Launch Vocal Forge Headless Web Studio & OpenAI /v1/audio/speech Server"
Name: "{group}\Uninstall Vocal Forge"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Vocal Forge"; Filename: "{app}\VocalForge.exe"; WorkingDir: "{userdocs}\VocalForge"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.vfproj"; ValueType: string; ValueName: ""; ValueData: "VocalForge.Project"; Flags: uninsdeletekey; Tasks: associateproj
Root: HKA; Subkey: "Software\Classes\VocalForge.Project"; ValueType: string; ValueName: ""; ValueData: "Vocal Forge Project"; Flags: uninsdeletekey; Tasks: associateproj
Root: HKA; Subkey: "Software\Classes\VocalForge.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\VocalForge.exe,0"; Tasks: associateproj
Root: HKA; Subkey: "Software\Classes\VocalForge.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\VocalForge.exe"" ""%1"""; Tasks: associateproj

[Run]
Filename: "{app}\VocalForge.exe"; WorkingDir: "{userdocs}\VocalForge"; Description: "Launch Vocal Forge Studio"; Flags: nowait postinstall skipifsilent runasoriginaluser

[Code]
procedure EnvAddPath(PathToAdd: string);
var
  RootKey: Integer;
  SubKey, Paths: string;
begin
  if IsAdminInstallMode then begin
    RootKey := HKEY_LOCAL_MACHINE;
    SubKey := 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';
  end else begin
    RootKey := HKEY_CURRENT_USER;
    SubKey := 'Environment';
  end;
  if not RegQueryStringValue(RootKey, SubKey, 'Path', Paths) then Paths := '';
  if Pos(';' + Uppercase(PathToAdd) + ';', ';' + Uppercase(Paths) + ';') > 0 then Exit;
  if (Length(Paths) > 0) and (Paths[Length(Paths)] <> ';') then Paths := Paths + ';';
  Paths := Paths + PathToAdd;
  RegWriteExpandStringValue(RootKey, SubKey, 'Path', Paths);
end;

procedure EnvRemovePath(PathToRemove: string);
var
  RootKey, P: Integer;
  SubKey, Paths, UpperPath, UpperTarget: string;
begin
  if IsAdminInstallMode then begin
    RootKey := HKEY_LOCAL_MACHINE;
    SubKey := 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';
  end else begin
    RootKey := HKEY_CURRENT_USER;
    SubKey := 'Environment';
  end;
  if not RegQueryStringValue(RootKey, SubKey, 'Path', Paths) then Exit;
  UpperPath := ';' + Uppercase(Paths) + ';';
  UpperTarget := ';' + Uppercase(PathToRemove) + ';';
  P := Pos(UpperTarget, UpperPath);
  if P = 0 then Exit;
  Delete(Paths, P, Length(PathToRemove) + 1);
  if (Length(Paths) > 0) and (Paths[Length(Paths)] = ';') then Delete(Paths, Length(Paths), 1);
  if (Length(Paths) > 0) and (Paths[1] = ';') then Delete(Paths, 1, 1);
  RegWriteExpandStringValue(RootKey, SubKey, 'Path', Paths);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('addtopath') then
    EnvAddPath(ExpandConstant('{app}'));
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    EnvRemovePath(ExpandConstant('{app}'));
end;
