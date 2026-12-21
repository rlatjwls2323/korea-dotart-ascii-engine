@echo off
setlocal EnableExtensions
chcp 65001 >nul

set "PY_EXE="
set "PY_ARGS="
set "OUT_DIR=%~dp0..\output"
set "DROP_SEC=5.0"
if not "%~2"=="" set "DROP_SEC=%~2"

if exist "%~dp0..\.venv\Scripts\python.exe" set "PY_EXE=%~dp0..\.venv\Scripts\python.exe"
if not defined PY_EXE call :try_py py -3
if not defined PY_EXE call :try_py python
if not defined PY_EXE call :try_py "%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
if not defined PY_EXE call :try_py "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not defined PY_EXE call :try_py "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY_EXE call :try_py "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"

if not defined PY_EXE goto :no_python
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

if not "%~1"=="" goto :with_audio

echo [3D Aurora Snow Globe 2K] 1440x2560(2K QHD) 18초 북극 오로라 스노우볼 릴스 렌더링 (drop=%DROP_SEC%s)...
"%PY_EXE%" %PY_ARGS% "%~dp0..\src\snowglobe_3d_ascii.py" --drop %DROP_SEC% --seconds 18 --mp4 "%OUT_DIR%\snowglobe_3d_ascii_reels_18s.mp4"
if errorlevel 1 goto :fail
goto :done

:with_audio
echo [3D Aurora Snow Globe 2K + BGM] 오디오 합성 18초 릴스 렌더링 (drop=%DROP_SEC%s): %~nx1
"%PY_EXE%" %PY_ARGS% "%~dp0..\src\snowglobe_3d_ascii.py" --drop %DROP_SEC% --seconds 18 --mp4 "%OUT_DIR%\snowglobe_3d_ascii_reels_18s_bgm.mp4" --audio "%~1" --audio-start 0
if errorlevel 1 goto :fail

:done
echo.
echo [완료] 저장 폴더: %OUT_DIR%
echo (팁: --drop 4.2 등 원하는 초 단위로 비트 드롭 타이밍을 자유롭게 바꿀 수 있습니다!)
if not defined NO_PAUSE pause
endlocal
exit /b 0

:try_py
set "CAND=%~1"
set "CARG=%~2"
if "%CAND%"=="" exit /b 1
if not "%CAND%"=="py" if not "%CAND%"=="python" if not exist "%CAND%" exit /b 1
"%CAND%" %CARG% --version >nul 2>nul
if errorlevel 1 exit /b 1
set "PY_EXE=%CAND%"
set "PY_ARGS=%CARG%"
exit /b 0

:no_python
echo [오류] Python 환경을 찾을 수 없습니다. 먼저 setup_env.bat을 실행해주세요.
if not defined NO_PAUSE pause
endlocal
exit /b 1

:fail
echo.
echo [오류] 렌더링 중 문제가 발생했습니다.
if not defined NO_PAUSE pause
endlocal
exit /b 1
