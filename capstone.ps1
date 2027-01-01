# ==================================================
# SCRIPT CONFIGURATION
# ==================================================

[CmdletBinding(SupportsShouldProcess)]

Param (
    [ValidateSet("Initialize", "Update", "Debug", "Remove")]
    [String]$TaskMode = "Update",
    [Switch]$RemoveMode
)

$ErrorActionPreference = "Continue"
$WarningPreference = "Continue"


# ==================================================
# SCRIPT VARIABLES
# ==================================================

$CapstoneRoot = $PSScriptRoot
$ConfigHome = Join-Path $CapstoneRoot ".xdg"
$VenvHome = Join-Path $CapstoneRoot ".venv"
$ConfigurationsDir = Join-Path $CapstoneRoot "configurations"
$EnvironmentsDir = Join-Path $CapstoneRoot "environments"
$ProgramsDir = Join-Path $CapstoneRoot "programs"
$ScriptsDir = Join-Path $CapstoneRoot "scripts"

$ScoopDir = Join-Path $ProgramsDir "apps\scoop\current"
$CodeDir = Join-Path $ProgramsDir "apps\vscode\current"
$TexDir = Join-Path $ProgramsDir "apps\miktex\current"

$StateFile = Join-Path $ConfigHome "capstone.json"
$ScoopFile = Join-Path $ScriptsDir "scoop.ps1"
$ProjectFile = Join-Path $CapstoneRoot "pyproject.toml"
$LockFile = Join-Path $CapstoneRoot "uv.lock"

$CapstoneUrl = "https://github.com/hashcat26/capstone.git"
$BucketUrl = "https://github.com/hashcat26/bucket"
$AgentUrl = "https://github.com/Grid2op/grid2op-milp-agent.git"
$MirrorUrl = "https://mirror.freedif.org/CTAN/systems/win32/miktex/tm/packages"
$BaseUrl = "https://raw.githubusercontent.com/hashcat26"
$FileUrl = "capstone/master/configs/dependency.json"

# ==================================================
# CAPSTONE SETUP
# ==================================================

Function Set-Directories {
    $CapstoneDirs = @(
        (Join-Path $CapstoneRoot "actions")
        (Join-Path $CapstoneRoot "diagrams")
        (Join-Path $CapstoneRoot "documents")
        (Join-Path $CapstoneRoot "outputs")
        $ConfigHome
        $VenvHome
        $ConfigurationsDir
        $EnvironmentsDir
        $ProgramsDir
        $ScriptsDir
    )

    ForEach ($CapstoneDir In $CapstoneDirs) {
        New-Item $CapstoneDir -ItemType "Directory" -Force | Out-Null
    }

    (Get-Item $ConfigHome).Attributes += "Hidden"
    (Get-Item $VenvHome).Attributes += "Hidden"
}

Function Set-Dependencies {
    $DependencyUrl = "$BaseUrl/$FileUrl"
    $DependencyFile = Join-Path $ConfigurationsDir "dependency.json"

    If (-Not (Test-Path -LiteralPath $DependencyFile -PathType "Leaf")) {
        Invoke-WebRequest $DependencyUrl -OutFile $DependencyFile
    }

    $DependencyText = Get-Content $DependencyFile -Raw
    $DependencyData = $DependencyText.Replace("`$BucketUrl", $BucketUrl)
    $DependencyData = $DependencyData.Replace("`$AgentUrl", "git+$AgentUrl")
    $DependencyList = $DependencyData | ConvertFrom-Json

    $Script:BktList = $DependencyList.Buckets
    $Script:AppList = @($DependencyList.Utilities; $DependencyList.Applications)
    $Script:PkgList = $DependencyList.Packages
    $Script:ExtList = $DependencyList.Extensions
    $Script:EnvList = $DependencyList.Environments
}

Function Set-Variables {
    $Env:CAPSTONE_ROOT = $CapstoneRoot
    $Env:XDG_CONFIG_HOME = $ConfigHome
    $Env:NODE_OPTIONS = "--no-deprecation"

    [Environment]::SetEnvironmentVariable("CAPSTONE_ROOT", $CapstoneRoot, "User")
    [Environment]::SetEnvironmentVariable("XDG_CONFIG_HOME", $ConfigHome, "User")
}


# ==================================================
# COMPONENT INSTALLATION
# ==================================================

Function Install-Scoop {
    Invoke-WebRequest "https://get.scoop.sh" -OutFile $ScoopFile
    & $ScoopFile -ScoopDir $ProgramsDir

    Invoke-Expression "scoop config use_isolated_path true"
    Invoke-Expression "scoop config aria2-warning-enabled false"

    Remove-Item $ScoopFile -Force
}

Function Install-Buckets {
    Write-Host "Adding Scoop buckets..."

    $BktList | ForEach-Object -Begin {
        Invoke-Expression "scoop install 7zip git" *> $Null
    } -Process {
        Invoke-Expression "scoop bucket add $_"
    } -End {
        Invoke-Expression "scoop uninstall --purge 7zip git" *> $Null
    }
}

Function Install-Applications {
    ForEach ($AppName In $AppList) {
        Invoke-Expression "scoop install hashcat/$AppName"
    }
}

Function Install-Project {
    Invoke-Expression "uv python pin 3.14"
    Invoke-Expression "uv init --bare"
    Invoke-Expression "uv lock"
}

Function Install-Packages {
    ForEach ($PkgName In $PkgList) {
        Invoke-Expression "uv add $PkgName"
    }
}

Function Install-Extensions {
    ForEach ($ExtName In $ExtList) {
        Invoke-Expression "code --install-extension $ExtName"
    }
}

Function Install-Document {
    Invoke-Expression "mpm --set-repository=$MirrorUrl/"
    Invoke-Expression "initexmf --set-config-value=[MPM]AutoInstall=yes"
    Invoke-Expression "initexmf --default-paper-size=letter"
}

Function Install-Repository {
    Invoke-Expression "git init --initial-branch master"
    Invoke-Expression "git remote add origin $CapstoneUrl"
    Invoke-Expression "git fetch origin"
    Invoke-Expression "git checkout --force master"

    $UserName = Read-Host "Enter your GitHub username"
    $UserEmail = Read-Host "Enter your GitHub email"

    Invoke-Expression "git config --local user.name $UserName"
    Invoke-Expression "git config --local user.email $UserEmail"
}

Function Install-Environments {
    $DestDir = Join-Path $HOME "data_grid2op"
    New-Item $DestDir -ItemType "Directory" -Force | Out-Null

    ForEach ($EnvName In $EnvList) {
        $SrcFile = Join-Path $EnvironmentsDir "$EnvName.zip"
        Expand-Archive $SrcFile -DestinationPath $DestDir -Force
    }
}


# ==================================================
# COMPONENT TESTING
# ==================================================

Function Test-Scoop {
    $PrefixDir = Invoke-Expression "scoop prefix scoop"
    $ConfigList = Invoke-Expression "scoop config"

    [PSCustomObject]@{
        ScoopInstalled = $PrefixDir -Eq $ScoopDir
        PathIsolated = $ConfigList."use_isolated_path" -Eq $True
        WarningDisabled = $ConfigList."aria2-warning-enabled" -Eq $False
    }
}

Function Test-Buckets {
    $ActList = Invoke-Expression "scoop bucket list"

    ForEach ($BktName In $BktList) {
        $BktEntry = $ActList | Where-Object {$_.Name -Eq @($BktName)[0]}

        [PSCustomObject]@{
            BktName = @($BktName)[0]
            BktInstalled = $Null -Ne $BktEntry
        }
    }
}

Function Test-Applications {
    $ActList = Invoke-Expression "scoop list" 6> $Null

    ForEach ($AppName In $AppList) {
        $AppEntry = $ActList | Where-Object {$_.Name -Eq $AppName}

        [PSCustomObject]@{
            AppName = $AppName
            AppInstalled = $Null -Ne $AppEntry -And $AppEntry.Info -NotLike "*failed"
        }
    }
}

Function Test-Project {
    Invoke-Expression "uv python pin" *> $Null
    $PinState = $LASTEXITCODE -Eq 0

    Invoke-Expression "uv lock --check" *> $Null
    $LockState = $LASTEXITCODE -Eq 0

    Invoke-Expression "uv sync --check" *> $Null
    $VenvState = $LASTEXITCODE -Eq 0

    [PSCustomObject]@{
        VersionPinned = $PinState
        ProjectCreated = Test-Path -LiteralPath $ProjectFile -PathType "Leaf"
        LockCreated = Test-Path -LiteralPath $LockFile -PathType "Leaf"
        LockValidated = $LockState
        VenvSynced = $VenvState
    }
}

Function Test-Packages {
    $ActList = Invoke-Expression "uv pip list"

    ForEach ($PkgName In $PkgList) {
        $PkgEntry = $ActList | Where-Object {$_ -Like "$PkgName *"}

        [PSCustomObject]@{
            PkgName = $PkgName
            PkgInstalled = $Null -Ne $PkgEntry
        }
    }
}

Function Test-Extensions {
    $ActList = Invoke-Expression "code --list-extensions"

    ForEach ($ExtName In $ExtList) {
        $ExtEntry = $ActList | Where-Object {$_ -Eq $ExtName}

        [PSCustomObject]@{
            ExtName = $ExtName
            ExtInstalled = $Null -Ne $ExtEntry
        }
    }
}

Function Test-Document {
    $CfgFile = Join-Path $TexDir "texmfs\config\pdftex\config\pdftex.cfg"
    $CfgText = Get-Content $CfgFile -Raw

    $WidthData = [Regex]::Match($CfgText, "(?m)^.*width\s+(\S+)\s+true\s+(\S+)")
    $HeightData = [Regex]::Match($CfgText, "(?m)^.*height\s+(\S+)\s+true\s+(\S+)")

    $RepoUrl = Invoke-Expression "initexmf --show-config-value=[MPM]RemoteRepository"
    $AutoState = Invoke-Expression "initexmf --show-config-value=[MPM]AutoInstall"
    $PaperWidth = "$($WidthData.Groups[1].Value) $($WidthData.Groups[2].Value)"
    $PaperHeight = "$($HeightData.Groups[1].Value) $($HeightData.Groups[2].Value)"

    [PSCustomObject]@{
        MirrorSelected = $RepoUrl -Eq "$MirrorUrl/"
        AutoEnabled = $AutoState -Eq "yes"
        SizeConfigured = $PaperWidth -Eq "8.5 in" -And $PaperHeight -Eq "11 in"
    }
}

Function Test-Repository {
    $RemoteList = Invoke-Expression "git remote"
    $RemoteUrl = Invoke-Expression "git remote get-url origin"
    $UserName = Invoke-Expression "git config --local --get user.name"
    $UserEmail = Invoke-Expression "git config --local --get user.email"

    Invoke-Expression "git rev-parse --resolve-git-dir .git" *> $Null
    $GitState = $LASTEXITCODE -Eq 0

    Invoke-Expression "git rev-parse --verify origin/master" *> $Null
    $RemoteState = $LASTEXITCODE -Eq 0

    $NameState = -Not [String]::IsNullOrWhiteSpace($UserName)
    $EmailState = -Not [String]::IsNullOrWhiteSpace($UserEmail)

    [PSCustomObject]@{
        GitInitialized = $GitState
        RemoteAdded = $RemoteList -Contains "origin"
        RemoteConfigured = $RemoteUrl -Eq $CapstoneUrl
        RemoteFetched = $RemoteState
        NameRegistered = $NameState
        EmailRegistered = $EmailState
    }
}

Function Test-Environments {
    $DataDir = Join-Path $HOME "data_grid2op"

    ForEach ($EnvName In $EnvList) {
        $EnvDir = Join-Path $DataDir $EnvName

        [PSCustomObject]@{
            EnvName = $EnvName
            EnvInstalled = Test-Path -LiteralPath $EnvDir -PathType "Container"
        }
    }
}


# ==================================================
# COMPONENT REPAIR
# ==================================================

Function Repair-Scoop {
    $ScoopState = Test-Scoop

    If (-Not $ScoopState.ScoopInstalled) {
        Install-Scoop
    }
    If (-Not $ScoopState.PathIsolated) {
        Invoke-Expression "scoop config use_isolated_path true"
    }
    If (-Not $ScoopState.WarningDisabled) {
        Invoke-Expression "scoop config aria2-warning-enabled false"
    }
}

Function Repair-Buckets {
    $BktState = Test-Buckets
    $BktEntries = $BktState | Where-Object {-Not $_.BktInstalled}

    ForEach ($BktEntry In $BktEntries) {
        $BktName = $BktList | Where-Object {@($_)[0] -Eq $BktEntry.BktName}
        Invoke-Expression "scoop bucket add $BktName"
    }
}

Function Repair-Applications {
    $AppState = Test-Applications
    $AppEntries = $AppState | Where-Object {-Not $_.AppInstalled}

    ForEach ($AppEntry In $AppEntries) {
        Invoke-Expression "scoop install hashcat/$($AppEntry.AppName)"
    }
}

Function Repair-Project {
    $ProjectState = Test-Project

    If (-Not $ProjectState.VersionPinned) {
        Invoke-Expression "uv python pin 3.14"
    }
    If (-Not $ProjectState.ProjectCreated) {
        Invoke-Expression "uv init --bare"
    }
    If (-Not $ProjectState.LockCreated -Or -Not $ProjectState.LockValidated) {
        Invoke-Expression "uv lock"
    }
    If (-Not $ProjectState.VenvSynced) {
        Invoke-Expression "uv sync"
    }
}

Function Repair-Packages {
    $PkgState = Test-Packages
    $PkgEntries = $PkgState | Where-Object {-Not $_.PkgInstalled}

    ForEach ($PkgEntry In $PkgEntries) {
        Invoke-Expression "uv add $($PkgEntry.PkgName)"
    }
}

Function Repair-Extensions {
    $ExtState = Test-Extensions
    $ExtEntries = $ExtState | Where-Object {-Not $_.ExtInstalled}

    ForEach ($ExtEntry In $ExtEntries) {
        Invoke-Expression "code --install-extension $($ExtEntry.ExtName)"
    }
}

Function Repair-Document {
    $DocumentState = Test-Document

    If (-Not $DocumentState.MirrorSelected) {
        Invoke-Expression "mpm --set-repository=$MirrorUrl/"
    }
    If (-Not $DocumentState.AutoEnabled) {
        Invoke-Expression "initexmf --set-config-value=[MPM]AutoInstall=yes"
    }
    If (-Not $DocumentState.SizeConfigured) {
        Invoke-Expression "initexmf --default-paper-size=letter"
    }
}

Function Repair-Repository {
    $RepositoryState = Test-Repository

    If (-Not $RepositoryState.GitInitialized) {
        Invoke-Expression "git init --initial-branch master"
    }
    If (-Not $RepositoryState.RemoteAdded) {
        Invoke-Expression "git remote add origin $CapstoneUrl"
    }
    ElseIf (-Not $RepositoryState.RemoteConfigured) {
        Invoke-Expression "git remote set-url origin $CapstoneUrl"
    }
    If (-Not $RepositoryState.RemoteFetched) {
        Invoke-Expression "git fetch origin"
    }
    If (-Not $RepositoryState.NameRegistered) {
        $UserName = Read-Host "Enter your GitHub username"
        Invoke-Expression "git config --local user.name $UserName"
    }
    If (-Not $RepositoryState.EmailRegistered) {
        $UserEmail = Read-Host "Enter your GitHub email"
        Invoke-Expression "git config --local user.email $UserEmail"
    }
}

Function Repair-Environments {
    $EnvState = Test-Environments
    $EnvEntries = $EnvState | Where-Object {-Not $_.EnvInstalled}

    $DestDir = Join-Path $HOME "data_grid2op"
    New-Item $DestDir -ItemType "Directory" -Force | Out-Null

    ForEach ($EnvEntry In $EnvEntries) {
        $SrcFile = Join-Path $EnvironmentsDir "$($EnvEntry.EnvName).zip"
        Expand-Archive $SrcFile -DestinationPath $DestDir -Force
    }
}


# ==================================================
# COMPONENT UPDATE
# ==================================================

Function Update-Components {
    Invoke-Expression "scoop update scoop"
    Invoke-Expression "scoop update --all"
    Invoke-Expression "scoop cleanup --all"
    Invoke-Expression "scoop cache rm --all"

    Invoke-Expression "uv sync --upgrade"
    Invoke-Expression "code --update-extensions"

    Invoke-Expression "miktex packages update-package-database"
    Invoke-Expression "miktex packages update"

    # Invoke-Expression "git pull --ff-only"
}

Function Update-Configurations {
    $ConfigFiles = @{
        "gitconfig" = "git\config"
        "wezterm.lua" = "wezterm\wezterm.lua"
        "config.nu" = "nushell\config.nu"
        "env.nu" = "nushell\env.nu"
        "prompt.nu" = "nushell\prompt.nu"
    }

    ForEach ($ConfigFile In $ConfigFiles.GetEnumerator()) {
        $SrcFile = Join-Path $ConfigurationsDir $ConfigFile.Key
        $DestFile = Join-Path $ConfigHome $ConfigFile.Value

        New-Item (Split-Path $DestFile) -ItemType "Directory" -Force | Out-Null
        New-Item $DestFile -Target $SrcFile -ItemType "HardLink" -Force | Out-Null
    }

    $UserDir = Join-Path $CodeDir "data\user-data\User"
    $CodeFiles = "keybindings.json", "settings.json", "tasks.json"

    ForEach ($CodeFile In $CodeFiles) {
        $SrcFile = Join-Path $ConfigurationsDir $CodeFile
        $DestFile = Join-Path $UserDir $CodeFile

        New-Item (Split-Path $DestFile) -ItemType "Directory" -Force | Out-Null
        New-Item $DestFile -Target $SrcFile -ItemType "HardLink" -Force | Out-Null
    }
}


# ==================================================
# STATE MANAGEMENT
# ==================================================

Function Import-Tests {
    [Ordered]@{
        Scoop = {Test-Scoop}
        Buckets = {@(Test-Buckets)}
        Applications = {@(Test-Applications)}
        Project = {Test-Project}
        Packages = {@(Test-Packages)}
        Extensions = {@(Test-Extensions)}
        Document = {Test-Document}
        Repository = {Test-Repository}
        Environments = {@(Test-Environments)}
    }
}

Function Read-State {
    Write-Host "Checking capstone state..."
    $CapstoneState = [Ordered]@{}

    (Import-Tests).GetEnumerator() | ForEach-Object {
        $CapstoneState[$_.Key] = & $_.Value
    }

    [PSCustomObject]$CapstoneState
}

Function Write-State {
    Read-State | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $StateFile
    Write-Host "Capstone state saved to $StateFile"
}


# ==================================================
# CLEANUP UTILITIES
# ==================================================

Function Protect-Action {
    [CmdletBinding(SupportsShouldProcess)]

    Param (
        [Parameter(Mandatory)][String]$ActionMessage,
        [Parameter(Mandatory)][String]$ActionTarget,
        [Parameter(Mandatory)][ScriptBlock]$ActionBlock
    )

    If ($PSCmdlet.ShouldProcess($ActionTarget, $ActionMessage)) {
        & $ActionBlock
    }
}

Function Search-Processes {
    Param (
        [Parameter(Mandatory)][String]$AppName
    )

    $AppDir = Join-Path $ProgramsDir "apps\$AppName\"
    $ProcList = Get-CimInstance "Win32_Process"

    $ProcMap, $ChildMap = @(@{}, @{})
    $ParentQueue = [System.Collections.Generic.Queue[Object]]::New()

    ForEach ($ProcName In $ProcList) {
        $ParentId = [Int]$ProcName.ParentProcessId

        If (-Not $ChildMap.Contains($ParentId)) {
            $ChildMap[$ParentId] = [System.Collections.Generic.List[Object]]::New()
        }

        $ChildMap[$ParentId].Add($ProcName)
    }

    ForEach ($ProcName In $ProcList) {
        If ($ProcName.ExecutablePath -Like "$AppDir*") {
            $ProcId = [Int]$ProcName.ProcessId
            $ProcMap[$ProcId] = 0
            $ParentQueue.Enqueue($ProcName)
        }
    }

    While ($ParentQueue.Count -Gt 0) {
        $ParentProc = $ParentQueue.Dequeue()
        $ParentId = [Int]$ParentProc.ProcessId

        If ($ChildMap.Contains($ParentId)) {
            ForEach ($ChildProc In $ChildMap[$ParentId]) {
                $ChildId = [Int]$ChildProc.ProcessId

                If (-Not $ProcMap.Contains($ChildId)) {
                    $ProcMap[$ChildId] = $ProcMap[$ParentId] + 1
                    $ParentQueue.Enqueue($ChildProc)
                }
            }
        }
    }

    $TargetList = $ProcList | Where-Object {$ProcMap.Contains([Int]$_.ProcessId)}
    $TargetList | Sort-Object {-$ProcMap[[Int]$_.ProcessId]}
}


# ==================================================
# TASK LISTING
# ==================================================

Function Initialize-Capstone {
    Set-Directories
    Set-Dependencies
    Set-Variables

    Install-Scoop
    Install-Buckets
    Install-Applications
    Install-Project
    Install-Packages
    Install-Extensions
    Install-Document
    # Install-Repository
    Install-Environments

    Update-Configurations
    Write-State
}

Function Update-Capstone {
    If (-Not (Test-Path -LiteralPath $StateFile -PathType "Leaf")) {
        Initialize-Capstone
        Return
    }

    Set-Directories
    Set-Dependencies
    Set-Variables

    Repair-Scoop
    Repair-Buckets
    Repair-Applications
    Repair-Project
    Repair-Packages
    Repair-Extensions
    Repair-Document
    # Repair-Repository
    Repair-Environments

    Update-Components
    Update-Configurations
    Write-State
}

Function Debug-Capstone {
    Write-Host "Testing capstone components..." -ForegroundColor "Red"

    Set-Directories
    Set-Dependencies
    Set-Variables

    ForEach ($TestSection In (Import-Tests).GetEnumerator()) {
        $TestResult = & $TestSection.Value
        Write-Host "`n$($TestSection.Key.ToUpper())" -ForegroundColor "Cyan"

        $OutputFormat = If ($TestResult -Is [Array]) {"Table"} Else {"List"}
        $OutputLines = ($TestResult | & "Format-$OutputFormat" | Out-String).Trim()

        ForEach ($OutputLine In $OutputLines -Split "\r?\n") {
            $OutputColor = If ($OutputLine -Match "\bFalse\b") {"Red"} Else {"Gray"}
            Write-Host $OutputLine -ForegroundColor $OutputColor
        }
    }
}

Function Remove-Capstone {
    $ProcessArguments = @(
        "-NoProfile"
        "-ExecutionPolicy", "Bypass"
        "-File", "`"$PSCommandPath`""
        "-RemoveMode"
        $(If ($WhatIfPreference) {"-WhatIf"})
    )

    $ProcessParameters = @{
        FilePath = "powershell.exe"
        WindowStyle = "Maximized"
        ArgumentList = $ProcessArguments
    }

    Start-Process @ProcessParameters
}


# ==================================================
# TASK DISPATCH
# ==================================================

If ($RemoveMode) {
    $AppList = Invoke-Expression "scoop list" 6> $Null
    $AppList += [PSCustomObject]@{Name = "scoop"}

    $VarList = "CAPSTONE_ROOT", "XDG_CONFIG_HOME", "NODE_OPTIONS"
    $VarList += "SCOOP_PATH"

    $ItemFilter = "capstone.ps1", "outputs"
    $ItemList = Get-ChildItem $CapstoneRoot -Exclude $ItemFilter -Force

    ForEach ($AppEntry In $AppList) {
        Search-Processes -AppName $AppEntry.Name | ForEach-Object {
            Protect-Action "Terminate Process" "$($_.Name):$($_.ProcessId)" {
                Stop-Process $_.ProcessId -ErrorAction "SilentlyContinue" -Force
            }
        }

        Protect-Action "Purge Application" $AppEntry.Name {
            Invoke-Expression "scoop uninstall --purge $($AppEntry.Name)"
        }
    }

    ForEach ($VarEntry In $VarList) {
        Protect-Action "Unset Variable" $VarEntry {
            [Environment]::SetEnvironmentVariable($VarEntry, $Null, "User")
            [Environment]::SetEnvironmentVariable($VarEntry, $Null, "Process")
        }
    }

    ForEach ($ItemEntry In $ItemList) {
        Protect-Action "Remove Item" $ItemEntry.FullName {
            Remove-Item $ItemEntry.FullName -Recurse -Force
        }
    }

    Write-Host "`nPress any key to close this window..." -ForegroundColor "Yellow"
    $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown") | Out-Null; Exit
}

Switch ($TaskMode) {
    "Initialize" {Initialize-Capstone}
    "Update" {Update-Capstone}
    "Debug" {Debug-Capstone}
    "Remove" {Remove-Capstone}
}
