<#
.SYNOPSIS
Configures and builds chaiNNer-C Experimental (native Win32/Vulkan UI + CPU-only tests)
under ignored native\build-app using native\toolchain.cmake (clang-cl 23.1.2, lld-link, Ninja)
and Vulkan SDK 1.4.328.1.
#>
param(
    [ValidateSet('Debug', 'Release')][string]$Configuration = 'Release',
    [string]$BuildDirectory = (Join-Path (Split-Path -Parent $PSScriptRoot) 'build-app'),
    [string]$VulkanSdk = $(if ($env:VULKAN_SDK) { $env:VULKAN_SDK } else { 'C:\VulkanSDK\1.4.328.1' }),
    [string]$Ninja = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe',
    [string[]]$Define = @()
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Ninja -PathType Leaf)) {
    throw "Ninja not found: $Ninja"
}
$toolchain = Join-Path (Split-Path -Parent $PSScriptRoot) 'toolchain.cmake'
$vulkanNorm = $VulkanSdk.Replace('\', '/')

$arguments = @(
    '-S', $PSScriptRoot,
    '-B', $BuildDirectory,
    '-G', 'Ninja',
    "-DCMAKE_MAKE_PROGRAM=$Ninja",
    "-DCMAKE_BUILD_TYPE=$Configuration",
    "-DCHAINNER_C_VULKAN_SDK=$vulkanNorm"
) + @($Define | ForEach-Object { "-D$_" })

if (-not (Test-Path -LiteralPath (Join-Path $BuildDirectory 'CMakeCache.txt'))) {
    $arguments += "-DCMAKE_TOOLCHAIN_FILE=$toolchain"
}

& cmake @arguments
if ($LASTEXITCODE -ne 0) { throw "CMake configuration failed ($LASTEXITCODE)" }

& cmake --build $BuildDirectory
if ($LASTEXITCODE -ne 0) { throw "Build failed ($LASTEXITCODE)" }
