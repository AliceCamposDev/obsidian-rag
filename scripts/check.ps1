<#
.SYNOPSIS
    Executa todos os quality gates do AGRAG (fmt, clippy, tests, rustdoc e coverage >= 90%).
.PARAMETER SkipCoverage
    Pula a etapa do cargo-llvm-cov (útil para feedback rápido durante o ciclo Red-Green).
.PARAMETER HtmlReport
    Gera também relatório visual de cobertura em target/llvm-cov/html/index.html.
.PARAMETER Offline
    Passa --offline para comandos Cargo (útil em ambientes sem acesso à rede).
#>
[CmdletBinding()]
param(
    [switch]$SkipCoverage,
    [switch]$HtmlReport,
    [switch]$Offline
)

$ErrorActionPreference = "Stop"
$offlineArgs = if ($Offline) { @("--offline") } else { @() }

function Invoke-Gate {
    param(
        [string]$Label,
        [scriptblock]$Action
    )
    Write-Host "`n=== $Label ===" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] $Label (exit code $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "[PASS] $Label" -ForegroundColor Green
}

Invoke-Gate "1/5 Formatting (cargo fmt --check)" {
    cargo fmt --all --check
}

Invoke-Gate "2/5 Linting (cargo clippy --workspace --all-targets)" {
    cargo clippy --workspace --all-targets @offlineArgs -- -D warnings
}

Invoke-Gate "3/5 Tests (cargo test --workspace)" {
    cargo test --workspace @offlineArgs
}

Invoke-Gate "4/5 Documentation (cargo doc --workspace --no-deps)" {
    $previousFlags = $env:RUSTDOCFLAGS
    try {
        $env:RUSTDOCFLAGS = "-D warnings"
        cargo doc --workspace --no-deps @offlineArgs
    }
    finally {
        $env:RUSTDOCFLAGS = $previousFlags
    }
}

if (-not $SkipCoverage) {
    $hasLlvmCov = (cargo --list | Select-String -Pattern "^\s+llvm-cov\b")
    if (-not $hasLlvmCov) {
        Write-Host "`n[WARN] cargo-llvm-cov nao esta instalado neste ambiente." -ForegroundColor Yellow
        Write-Host "Instale uma unica vez com:" -ForegroundColor Yellow
        Write-Host "  rustup component add llvm-tools-preview" -ForegroundColor White
        Write-Host "  cargo install cargo-llvm-cov --locked" -ForegroundColor White
        exit 1
    }

    Invoke-Gate "5/5 Coverage Gate (>= 90% lines)" {
        if ($HtmlReport) {
            cargo llvm-cov --workspace --html --fail-under-lines 90 @offlineArgs
        }
        else {
            cargo llvm-cov --workspace --fail-under-lines 90 @offlineArgs
        }
    }
}
else {
    Write-Host "`n=== 5/5 Coverage Gate (SKIPPED via -SkipCoverage) ===" -ForegroundColor Yellow
}

Write-Host "`nTodos os quality gates concluidos com sucesso!" -ForegroundColor Green
