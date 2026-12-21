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

echo [1/1] 1080x1920 2:1 크리스마스 트리 점등 리빌 16초 릴스 렌더링 (drop=%DROP_SEC%s)...
"%PY_EXE%" %PY_ARGS% "%~dp0..\src\christmas_reveal.py" --drop %DROP_SEC% --seconds 16 --mp4 "%OUT_DIR%\christmas_window_reels_16s.mp4"
if errorlevel 1 goto :fail
goto :done

:with_audio
echo [1/1] 오디오 합성 크리스마스 리빌 16초 릴스 렌더링 (drop=%DROP_SEC%s): %~nx1
"%PY_EXE%" %PY_ARGS% "%~dp0..\src\christmas_reveal.py" --drop %DROP_SEC% --seconds 16 --mp4 "%OUT_DIR%\christmas_window_reels_16s_bgm.mp4" --audio "%~1" --audio-start 0
if errorlevel 1 goto :fail

:done
echo.
echo [완료] 저장 폴더: %OUT_DIR%
echo (노래 하이라이트 초 변경 예시: christmas_reveal.py --drop 4.5 --seconds 16 --mp4 output\christmas_4.5s.mp4)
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
