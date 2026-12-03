@echo off
rem Start Schem Gen without installing anything by hand: double-click this file.
rem
rem The first start fetches uv (https://docs.astral.sh/uv/), which in turn fetches Python and
rem the libraries Schem Gen needs. Everything lands inside this folder (.tools and .venv), so
rem deleting the folder removes it all. Later starts take a second and work offline.
rem
rem Your builds go to "Documents\Schem Gen\out"; saved projects and palettes to %USERPROFILE%\.schemgen.
setlocal
title Schem Gen
set "HERE=%~dp0"
set "UV=%HERE%.tools\uv\uv.exe"

echo Schem Gen
echo.

where uv >nul 2>nul
if not errorlevel 1 set "UV=uv"
if "%UV%"=="uv" goto have_uv
if exist "%UV%" goto have_uv
echo First start: fetching uv, the tool that sets up Python for Schem Gen...
set "UV_UNMANAGED_INSTALL=%HERE%.tools\uv"
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
set "UV_UNMANAGED_INSTALL="
if exist "%UV%" goto have_uv
echo.
echo Could not set up uv. Check your internet connection and start Schem Gen again.
pause
exit /b 1

:have_uv
if not exist "%HERE%.venv" echo Setting up. This downloads about 150 MB once and takes a minute or two...
if not exist "%HERE%.venv" echo.

if defined SCHEMGEN_LAUNCH_CHECK (
  "%UV%" run --no-dev --project "%HERE%." schemgen --version
  exit /b
)

if defined SCHEMGEN_WORKDIR (set "WORK=%SCHEMGEN_WORKDIR%") else (set "WORK=%USERPROFILE%\Documents\Schem Gen")
if not exist "%WORK%" mkdir "%WORK%"

rem once: a shortcut on the Desktop, so the download folder does not have to be found again
rem (set SCHEMGEN_NO_SHORTCUT=1 to skip it)
if defined SCHEMGEN_NO_SHORTCUT goto start
if exist "%HERE%.tools\shortcut-made" goto start
if not exist "%HERE%.tools" mkdir "%HERE%.tools"
set "SG_SELF=%~f0"
powershell -NoProfile -Command "$d=[Environment]::GetFolderPath('Desktop'); if ($d -and -not (Test-Path (Join-Path $d 'Schem Gen.lnk'))) { $s=(New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d 'Schem Gen.lnk')); $s.TargetPath=$env:SG_SELF; $s.WorkingDirectory=$env:HERE; $s.Save(); 'Added a shortcut to your Desktop: Schem Gen' }" 2>nul
type nul > "%HERE%.tools\shortcut-made"

:start
echo Your builds are saved in: %WORK%\out
echo.
cd /d "%WORK%"
"%UV%" run --no-dev --project "%HERE%." schemgen %*
if errorlevel 1 (
  echo.
  echo Schem Gen stopped with an error. The lines above say why.
  pause
)
