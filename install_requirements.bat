@echo off
echo Installing dependencies for Danbooru FAISS Search...

REM Try to detect ComfyUI embedded Python from the current custom_nodes directory
setlocal
set PYTHON_PATH=..\..\..\python_embeded\python.exe

if not exist "%PYTHON_PATH%" (
    echo ComfyUI embedded Python not found at %PYTHON_PATH%.
    echo Trying system Python instead...
    
    where python > nul 2>&1
    if %ERRORLEVEL% neq 0 (
        echo ERROR: Could not find Python in PATH.
        echo Please make sure Python is installed and in your PATH,
        echo or run this from inside your ComfyUI/custom_nodes directory.
        pause
        exit /b 1
    )
    
    set PYTHON_PATH=python
)

echo Using Python: %PYTHON_PATH%
echo.

if "%PYTHON_PATH%"=="python" (
    echo Installing with system Python...
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
) else (
    echo Installing with ComfyUI's Python...
    "%PYTHON_PATH%" -m pip install --upgrade pip
    "%PYTHON_PATH%" -m pip install -r requirements.txt
)

echo.
echo Creating directories for downloaded resources...
mkdir danbooru_indexes 2>nul
mkdir clip_models 2>nul

echo.
echo Dependencies installed successfully!
echo.
echo The extension will automatically download required models and index files when first used.
echo.
pause
