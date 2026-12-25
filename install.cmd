@echo off
rem One-command installer for Windows.
rem Usage: install.cmd [wheel.whl] [--no-deps]
python "%~dp0install.py" %*
