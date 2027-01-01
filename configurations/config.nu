# CONFIGURATION OVERRIDES
source $"($nu.cache-dir)/carapace.nu"

$env.config.show_banner = "none"
$env.config.buffer_editor = "notepad"

$env.config.history.file_format = "sqlite"
$env.config.history.isolation = true

$env.config.footer_mode = "auto"
$env.config.table.missing_value_symbol = "---"

$env.config.rm.always_trash = true
$env.config.use_kitty_protocol = true
$env.config.shell_integration.osc133 = false

$env.config.filesize.precision = 2

$env.config.abbreviations = {
    ls: "ls -s",
    la: "ls -a",
    ll: "ls -al",
    lr: "ls -a **/*",
    mt: "maintain",
    cl: "clear",
    ex: "exit",
    sc: "scoop",
    py: "python"
}


# ADDITIONAL COMMANDS
use std null-device

alias activate = overlay use .venv/Scripts/activate.nu
alias maintain = powershell ./capstone.ps1
alias list = scoop list

def clean [] {scoop cache rm --all; scoop cleanup --all}
def install [...apps] {for $app in $apps {scoop install $app}}
def remove [...apps] {for $app in $apps {scoop uninstall --purge $app}}
def refresh [...apps] {for $app in $apps {scoop uninstall --purge $app; scoop install $app}}
