@echo off
setlocal EnableExtensions
chcp 65001 >nul
echo ========================================================
echo   k_dotart (김서울) 새 데스크탑 파이썬 환경 자동 설치 (.venv)
echo ========================================================
echo.

set "PY_EXE="
set "PY_ARGS="
set "VENV_DIR=%~dp0..\.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

call :try_py py -3
if not defined PY_EXE call :try_py python
if not defined PY_EXE call :try_py "%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
if not defined PY_EXE call :try_py "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not defined PY_EXE call :try_py "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY_EXE call :try_py "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined PY_EXE call :try_py "C:\Program Files\Python314\python.exe"
if not defined PY_EXE call :try_py "C:\Program Files\Python313\python.exe"
if not defined PY_EXE call :try_py "C:\Program Files\Python312\python.exe"
if not defined PY_EXE call :try_py "C:\Program Files\Python311\python.exe"

if not defined PY_EXE goto :no_python

echo [확인] 기준 Python: "%PY_EXE%" %PY_ARGS%
"%PY_EXE%" %PY_ARGS% --version
echo.

if exist "%VENV_PY%" goto :venv_ready
echo [생성] 프로젝트 전용 가상환경(.venv)을 만듭니다...
"%PY_EXE%" %PY_ARGS% -m venv "%VENV_DIR%"
if errorlevel 1 goto :venv_fail
goto :install_deps

:venv_ready
echo [확인] 기존 가상환경(.venv)을 재사용합니다.

:install_deps
echo.
echo [설치] 필요한 라이브러리(numpy, pygame-ce, pillow, imageio-ffmpeg)를 설치합니다...
"%VENV_PY%" -m pip install --upgrade pip
"%VENV_PY%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 goto :pip_fail

echo.
echo [검증] 핵심 라이브러리 로드 확인 중...
"%VENV_PY%" -c "import numpy, pygame, PIL, imageio_ffmpeg; print('OK:', numpy.__version__, pygame.version.ver, PIL.__version__)"
if errorlevel 1 goto :verify_fail

echo.
echo [완료] .venv 환경 준비가 끝났습니다!
echo 이제 run_hangang_sunset.bat 또는 export_reels_20s.bat 을 바로 실행할 수 있습니다.
if not defined NO_PAUSE pause
endlocal
exit /b 0

:try_py
set "CAND=%~1"
set "CARG=%~2"
if "%CAND%"=="" exit /b 1
if not "%CAND%"=="py" if not "%CAND%"=="python" if not exist "%CAND%" exit /b 1
"%CAND%" %CARG% -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 2)" >nul 2>nul
if errorlevel 1 exit /b 1
set "PY_EXE=%CAND%"
set "PY_ARGS=%CARG%"
exit /b 0

:no_python
echo [오류] Python 3.11 이상이 설치되어 있지 않습니다.
echo 아래 방법 중 하나로 설치한 뒤 다시 실행해주세요:
echo   1) 터미널에서: winget install -e --id Python.Python.3.12
echo   2) 공식 사이트: https://www.python.org/downloads/
echo      (설치 시 반드시 "Add python.exe to PATH" 체크!)
echo.
if not defined NO_PAUSE pause
endlocal
exit /b 1

:venv_fail
echo [오류] 가상환경 생성에 실패했습니다.
if not defined NO_PAUSE pause
endlocal
exit /b 1

:pip_fail
echo.
echo [오류] 패키지 설치 중 문제가 발생했습니다. 인터넷 연결을 확인해주세요.
if not defined NO_PAUSE pause
endlocal
exit /b 1

:verify_fail
echo [오류] 라이브러리 로드 확인에 실패했습니다.
if not defined NO_PAUSE pause
endlocal
exit /b 1
