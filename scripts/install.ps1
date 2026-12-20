$ErrorActionPreference = 'Stop'

$arch = if ($env:PROCESSOR_ARCHITEW6432) {
  $env:PROCESSOR_ARCHITEW6432
} else {
  $env:PROCESSOR_ARCHITECTURE
}

switch ($arch) {
  'AMD64' { $target = 'x86_64-pc-windows-msvc' }
  'ARM64' { $target = 'aarch64-pc-windows-msvc' }
  default {
    throw "Unsupported architecture: $arch"
  }
}

$baseUrl = if ($env:THETASPOOL_DOWNLOAD_URL) {
  $env:THETASPOOL_DOWNLOAD_URL.TrimEnd('/')
} else {
  'https://github.com/thetaplex/thetaspool/releases/latest/download'
}
$archive = "thetaspool-$target.zip"

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ('thetaspool-install-' + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

try {
  $archivePath = Join-Path $tmpDir $archive
  $sumsPath = Join-Path $tmpDir 'SHA256SUMS'

  Invoke-WebRequest -UseBasicParsing -Uri "$baseUrl/$archive" -OutFile $archivePath
  Invoke-WebRequest -UseBasicParsing -Uri "$baseUrl/SHA256SUMS" -OutFile $sumsPath

  $actual = (Get-FileHash -Algorithm SHA256 -Path $archivePath).Hash.ToLowerInvariant()
  $expected = $null
  foreach ($line in Get-Content -Path $sumsPath) {
    if ($line -match '^\s*([0-9a-fA-F]{64})\s+(.+?)\s*$') {
      if ($Matches[2] -eq $archive) {
        $expected = $Matches[1].ToLowerInvariant()
        break
      }
    }
  }

  if (-not $expected -or $actual -ne $expected) {
    throw "checksum mismatch for $archive"
  }

  $extractDir = Join-Path $tmpDir 'extract'
  Expand-Archive -Path $archivePath -DestinationPath $extractDir -Force

  $installDir = if ($env:THETASPOOL_INSTALL_DIR) {
    $env:THETASPOOL_INSTALL_DIR
  } else {
    Join-Path (Join-Path $env:LOCALAPPDATA 'Programs') 'thetaspool'
  }
  New-Item -ItemType Directory -Force -Path $installDir | Out-Null

  $destExe = Join-Path $installDir 'thetaspool.exe'
  Copy-Item -Path (Join-Path $extractDir 'thetaspool.exe') -Destination $destExe -Force

  $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
  $entries = @()
  if ($userPath) {
    $entries = @($userPath -split ';' | Where-Object { $_ -ne '' })
  }
  $normInstall = $installDir.TrimEnd('\')
  $hasEntry = $false
  foreach ($entry in $entries) {
    if ($entry.TrimEnd('\').Equals($normInstall, [System.StringComparison]::OrdinalIgnoreCase)) {
      $hasEntry = $true
      break
    }
  }
  if (-not $hasEntry) {
    $newPath = if ($entries.Count -gt 0) { ($entries + $installDir) -join ';' } else { $installDir }
    [Environment]::SetEnvironmentVariable('Path', $newPath, 'User')
    Write-Output "Added $installDir to your user PATH. Open a new terminal to use thetaspool."
  }

  $version = (& $destExe --version).Trim()
  Write-Output "Installed $version to $destExe"
} finally {
  Remove-Item -Recurse -Force -Path $tmpDir -ErrorAction SilentlyContinue
}
