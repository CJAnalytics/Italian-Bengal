@echo off
cd /d "%~dp0"

echo ============================================
echo  Wiping all database files for a clean run
echo ============================================

rem --- Main application database (SQLite WAL files included)
if exist prudence_v6.db       del /f /q prudence_v6.db
if exist prudence_v6.db-shm   del /f /q prudence_v6.db-shm
if exist prudence_v6.db-wal   del /f /q prudence_v6.db-wal

rem --- Data layer databases (created at runtime under data\data_layer\)
if exist data\data_layer\catalog.db    del /f /q data\data_layer\catalog.db
if exist data\data_layer\raw.db        del /f /q data\data_layer\raw.db
if exist data\data_layer\conformed.db  del /f /q data\data_layer\conformed.db
if exist data\data_layer\published.db  del /f /q data\data_layer\published.db

rem --- Knowledge base (created at runtime under data\knowledge\)
if exist data\knowledge\insurance_kb.db  del /f /q data\knowledge\insurance_kb.db

echo Databases cleared. Starting application...
echo.

call "%~dp0run.bat"
