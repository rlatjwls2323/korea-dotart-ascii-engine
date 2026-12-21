@echo off
setlocal EnableExtensions
chcp 65001 >nul

set "PY_EXE="
set "PY_ARGS="
set "OUT_DIR=%~dp0..\output"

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

echo [1/2] 1080x1920 2:1 롯데월드타워 20초 릴스 MP4 렌더링...
"%PY_EXE%" %PY_ARGS% "%~dp0..\src\hangang_sunset.py" --spot lotte --mp4 "%OUT_DIR%\hangang_lotte_reels_20s.mp4" --seconds 20
if errorlevel 1 goto :fail
echo [2/2] 1080x1920 2:1 여의도 63빌딩 20초 릴스 MP4 렌더링...
"%PY_EXE%" %PY_ARGS% "%~dp0..\src\hangang_sunset.py" --spot yeouido --mp4 "%OUT_DIR%\hangang_yeouido_reels_20s.mp4" --seconds 20
if errorlevel 1 goto :fail
goto :done

:with_audio
echo [1/2] 오디오 합성 롯데월드타워 20초 릴스 MP4 렌더링: %~nx1
"%PY_EXE%" %PY_ARGS% "%~dp0..\src\hangang_sunset.py" --spot lotte --mp4 "%OUT_DIR%\hangang_lotte_reels_20s_bgm.mp4" --seconds 20 --audio "%~1" --audio-start 0
if errorlevel 1 goto :fail
echo [2/2] 오디오 합성 여의도 20초 릴스 MP4 렌더링: %~nx1
"%PY_EXE%" %PY_ARGS% "%~dp0..\src\hangang_sunset.py" --spot yeouido --mp4 "%OUT_DIR%\hangang_yeouido_reels_20s_bgm.mp4" --seconds 20 --audio "%~1" --audio-start 0
if errorlevel 1 goto :fail

:done
echo.
echo [완료] 저장 폴더: %OUT_DIR%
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
