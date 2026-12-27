@echo off
rem tela-rocm (new file): configure + build the HIP backend on Windows.
rem Usage: native\hip\build.cmd [extra cmake -D options]
rem Needs: ROCm 10.2 or later (unpack it and set HIP_PATH to that folder), Visual Studio 2022 Build Tools (C++),
rem        CMake 3.28+.
setlocal EnableDelayedExpansion
rem A stray double quote in PATH breaks vcvars64.bat parsing; strip quotes for this script only.
set "PATH=!PATH:"=!"
setlocal DisableDelayedExpansion
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" >nul || (echo vcvars64.bat not found & exit /b 1)
if "%HIP_PATH%"=="" (echo Set HIP_PATH to the ROCm 10.2 folder & exit /b 1)
set "ROCM=%HIP_PATH:\=/%"
if not "%ROCM:~-1%"=="/" set "ROCM=%ROCM%/"
set "LLVM=%ROCM%lib/llvm/bin/"
if not exist "%LLVM%clang++.exe" (echo No ROCm 10.2 under "%ROCM%": set HIP_PATH to its folder & exit /b 1)
rem clang also reads these; one left over from another version would mix the two.
set "HIP_PATH=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "HIP_DEVICE_LIB_PATH="
set "SRC=%~dp0.."
set "BUILD=%~dp0..\build\hip"
if exist "%BUILD%\CMakeCache.txt" (
  findstr /I /L /C:"=%LLVM%clang++.exe" "%BUILD%\CMakeCache.txt" >nul || (
    echo "%BUILD%" was configured for another ROCm folder. Delete it and run this again.
    exit /b 1
  )
)
cmake -S "%SRC%" -B "%BUILD%" -G Ninja -DTELA_HIP=ON -DCMAKE_BUILD_TYPE=Release ^
  "-DCMAKE_CXX_COMPILER=%LLVM%clang++.exe" "-DCMAKE_HIP_COMPILER=%LLVM%clang++.exe" ^
  "-DROCM_PATH=%ROCM%" %* || exit /b 1
cmake --build "%BUILD%" -- -k 0
