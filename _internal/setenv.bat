@echo off
chcp 65001 >nul
rem DFL-PT-WEBUI project-local environment. Preserve Windows user directories.
for %%D in ("%~dp0..") do set "DFL_PT_ROOT=%%~fD"
set "INTERNAL=%DFL_PT_ROOT%\_internal"
set "PYTHON_PATH=%DFL_PT_ROOT%\.venv\Scripts"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHON_EXECUTABLE=%PYTHON_PATH%\python.exe"
set "PYTHONEXECUTABLE=%PYTHON_EXECUTABLE%"
set "PYTHONW_EXECUTABLE=%PYTHON_PATH%\pythonw.exe"
set "PYTHONWEXECUTABLE=%PYTHONW_EXECUTABLE%"
set "PYTHON_BIN_PATH=%PYTHON_EXECUTABLE%"
set "PYTHON_LIB_PATH=%DFL_PT_ROOT%\.venv\Lib\site-packages"
set "NODE_BIN_PATH=%INTERNAL%\node\bin"
set "FFMPEG_PATH=%INTERNAL%\ffmpeg"
set "PATH=%PYTHON_PATH%;%NODE_BIN_PATH%;%FFMPEG_PATH%;%PATH%"
rem The resolver also checks DFL_MENU_PROJECT_ID inherited from menu.ps1.
rem A stale menu must leave WORKSPACE empty and fail before invoking a tool.
set "WORKSPACE="
set "DFL_ACTIVE_PROJECT_ID="
set "DFL_WORKSPACE="
set "DFL_ROOT=%INTERNAL%\DeepFaceLab"
rem The WebUI manager performs offline relocation before starting a project.
rem Never pass an inherited project to its recovery or status/stop commands.
if /i "%~1"=="--webui" exit /b 0
for /f "usebackq tokens=1,* delims=|" %%I in (`""%PYTHON_EXECUTABLE%" -I "%DFL_PT_ROOT%\launcher\resolve-active-project.py" --root "%DFL_PT_ROOT%" --field bat"`) do (
  set "DFL_ACTIVE_PROJECT_ID=%%I"
  set "WORKSPACE=%%J"
)
if not defined WORKSPACE (
  echo [ERROR] Project changed or unavailable. Check the current project and select the tool again.
  exit /b 2
)
set "DFL_WORKSPACE=%WORKSPACE%"
echo [DFL-PT-WEBUI] Project: %DFL_ACTIVE_PROJECT_ID%  Workspace: "%WORKSPACE%"
exit /b 0
