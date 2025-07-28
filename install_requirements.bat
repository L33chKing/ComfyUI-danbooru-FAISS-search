@echo off
REM Install all required Python packages for this custom node using ComfyUI's embedded Python

REM Set the path to ComfyUI's embedded python explicitly
set PYTHON_PATH=..\..\python_embeded\python.exe

"%PYTHON_PATH%" -m pip install --upgrade pip
"%PYTHON_PATH%" -m pip install -r requirements.txt

echo.
echo All dependencies installed using: %PYTHON_PATH%
pause
