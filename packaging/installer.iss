; Inno Setup 6 script: turns the standalone build (dist\<app>, from
; scripts/build_windows.py) into one installer:
;   iscc /DAppVersion=1.0.0 packaging\installer.iss
;   iscc /DAppName=okFPV /DAppVersion=0.1.0 packaging\installer.iss
; Installs per user by default (no admin rights needed), or for all users. It also
; installs an uninstaller: Windows Settings > Apps > the app > Uninstall, or
; "Uninstall ..." in the Start menu. The two apps install side by side: each has its own
; id, folder, shortcuts, data and settings, and neither installer touches the other's.

#ifndef AppName
  #define AppName "FPVEdit"
#endif
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
; Windows knows each app by its id: an installer with the same id upgrades it (FPVEdit's is
; also from before the rename, as "FPV Editor"). Tests build with another id
; (/DAppGuid=...), so they never touch a real installation.
#ifndef AppGuid
  #if AppName == "okFPV"
    #define AppGuid "{{B1D7E2C4-93A6-4C58-8E0F-5A7C1D3F9B26}"
  #else
    #define AppGuid "{{6F0B5C2E-4D7A-4E7B-9A51-2C3E8F1D7A40}"
  #endif
#endif

[Setup]
AppId={#AppGuid}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Dominic Salas
AppPublisherURL=https://dvsalas.com
AppSupportURL=https://github.com/dominic-salas/FPVEdit/issues
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
OutputDir=..\dist
OutputBaseFilename={#AppName}-{#AppVersion}-setup
SetupIconFile=..\src\fpvedit\app\icons\{#LowerCase(AppName)}.ico
WizardImageFile=..\build\windows\installer\panel-*.bmp
WizardSmallImageFile=..\build\windows\installer\corner-*.bmp
VersionInfoVersion={#AppVersion}
VersionInfoProductName={#AppName}
VersionInfoDescription={#AppName} setup
UninstallDisplayIcon={app}\{#AppName}.exe
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\dist\{#AppName}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; The program's own folders, so that an update leaves no old library or FFmpeg behind.
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\ffmpeg"
Type: filesandordirs; Name: "{app}\licenses"
#if AppName == "FPVEdit"
; Left over from versions called "FPV Editor" (an upgrade installs into the same folder).
Type: files; Name: "{app}\FPV Editor.exe"
Type: files; Name: "{app}\fpv-editor.exe"
Type: files; Name: "{app}\licenses\FPV-Editor-LICENSE.txt"
Type: files; Name: "{group}\FPV Editor.lnk"
Type: files; Name: "{autodesktop}\FPV Editor.lnk"
#endif

[Icons]
; The app id is the one the window gives itself, so both share one taskbar button.
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppName}.exe"; AppUserModelID: "{#AppName}.App"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppName}.exe"; Tasks: desktopicon; AppUserModelID: "{#AppName}.App"

[Run]
Filename: "{app}\{#AppName}.exe"; Description: "Start {#AppName}"; Flags: nowait postinstall skipifsilent

[Code]
// The app keeps the user's shot ratings, saved measurements (to find shots again
// quickly), picture scores and a log in the local app-data folder, and its settings in
// the registry. Uninstalling removes the program; these are offered for removal too
// (asked, never silently; No is the default). Videos and montages are never touched.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Data, OldData, Settings: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    Data := ExpandConstant('{localappdata}\{#AppName}');
    Settings := 'Software\{#AppName}';
    OldData := '';
#if AppName == "FPVEdit"
    OldData := ExpandConstant('{localappdata}\fpv-editor');  // before the rename
#endif
    if (DirExists(Data) or ((OldData <> '') and DirExists(OldData))) and (not UninstallSilent) then
      if MsgBox('Also remove your shot ratings, saved measurements, settings and log (' +
                Data + ')? Your videos and montages are not affected.',
                mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      begin
        DelTree(Data, True, True, True);
        if OldData <> '' then
          DelTree(OldData, True, True, True);
        RegDeleteKeyIncludingSubkeys(HKEY_CURRENT_USER, Settings);
      end;
  end;
end;
