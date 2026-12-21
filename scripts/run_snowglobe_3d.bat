@echo off
setlocal EnableExtensions
chcp 65001 >nul

set "PY_EXE="
set "PY_ARGS="

if exist "%~dp0..\.venv\Scripts\python.exe" set "PY_EXE=%~dp0..\.venv\Scripts\python.exe"
if not defined PY_EXE call :try_py py -3
if not defined PY_EXE call :try_py python
if not defined PY_EXE call :try_py "%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
if not defined PY_EXE call :try_py "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not defined PY_EXE call :try_py "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY_EXE call :try_py "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"

if not defined PY_EXE goto :no_python

"%PY_EXE%" %PY_ARGS% "%~dp0..\src\snowglobe_3d_ascii.py" %*
if errorlevel 1 goto :run_fail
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

:run_fail
if not defined NO_PAUSE pause
endlocal
exit /b 1
