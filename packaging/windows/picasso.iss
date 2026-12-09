; Inno Setup script for the Windows installer; scripts\release-windows.ps1
; passes Version and Source (the staged release folder).
; Installs for the current user only: no administrator rights needed.

[Setup]
AppId={{6E1C2F4B-8A57-4D1F-9C3E-5B0A7D2E9F41}
AppName=Picasso
AppVersion={#Version}
AppPublisher=Picasso
DefaultDirName={localappdata}\Programs\Picasso
DefaultGroupName=Picasso
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=picasso.ico
UninstallDisplayIcon={app}\picasso.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
LicenseFile={#Source}\LICENSE

[Files]
Source: "{#Source}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs

[Icons]
Name: "{userprograms}\Picasso"; Filename: "{app}\picasso.exe"
Name: "{userdesktop}\Picasso"; Filename: "{app}\picasso.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Put Picasso on the desktop"; Flags: unchecked

[Run]
Filename: "{app}\picasso.exe"; Description: "Open Picasso"; Flags: nowait postinstall skipifsilent
