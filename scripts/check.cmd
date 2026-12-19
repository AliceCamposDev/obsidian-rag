@echo off
setlocal enabledelayedexpansion

echo === 1/5 Formatting (cargo fmt --check) ===
cargo fmt --all --check
if errorlevel 1 exit /b %errorlevel%

echo.
echo === 2/5 Linting (cargo clippy --workspace --all-targets) ===
cargo clippy --workspace --all-targets -- -D warnings
if errorlevel 1 exit /b %errorlevel%

echo.
echo === 3/5 Tests (cargo test --workspace) ===
cargo test --workspace
if errorlevel 1 exit /b %errorlevel%

echo.
echo === 4/5 Documentation (cargo doc --workspace --no-deps) ===
set RUSTDOCFLAGS=-D warnings
cargo doc --workspace --no-deps
if errorlevel 1 exit /b %errorlevel%

echo.
echo === 5/5 Coverage Gate (^>= 90%% lines) ===
cargo llvm-cov --workspace --fail-under-lines 90
if errorlevel 1 exit /b %errorlevel%

echo.
echo Todos os quality gates concluidos com sucesso!
exit /b 0
