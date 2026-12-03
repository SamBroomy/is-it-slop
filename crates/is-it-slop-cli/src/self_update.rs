//! Self-update functionality for standalone binaries.
//!
//! This module is only compiled when the `self-update` feature is enabled,
//! which should only be used for standalone binary distributions (CI-built releases).
//! Package manager installations (pip, homebrew, cargo install) should not enable this feature.

use std::process::{Command, ExitCode};

use anyhow::{Context, Result, bail};
use serde::Deserialize;

#[cfg(not(windows))]
const INSTALL_SCRIPT_URL: &str =
    "https://raw.githubusercontent.com/SamBroomy/is-it-slop/main/install.sh";
#[cfg(windows)]
const INSTALL_PS1_URL: &str =
    "https://raw.githubusercontent.com/SamBroomy/is-it-slop/main/install.ps1";
const GITHUB_API_LATEST: &str = "https://api.github.com/repos/SamBroomy/is-it-slop/releases/latest";

#[derive(Deserialize)]
struct ReleaseInfo {
    tag_name: String,
}

fn is_valid_release_tag(tag: &str) -> bool {
    let Some(rest) = tag.strip_prefix('v') else {
        return false;
    };
    !rest.is_empty()
        && rest
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+'))
}

fn print_manual_upgrade(tag: Option<&str>) {
    eprintln!("You can manually upgrade by running:");
    #[cfg(not(windows))]
    match tag {
        Some(tag) => eprintln!(
            "  curl --proto '=https' --tlsv1.2 -fsSL {INSTALL_SCRIPT_URL} | sh -s -- {tag}"
        ),
        None => eprintln!("  curl --proto '=https' --tlsv1.2 -fsSL {INSTALL_SCRIPT_URL} | sh"),
    }
    #[cfg(windows)]
    match tag {
        Some(tag) => eprintln!(
            "  $env:ISITSLOP_VERSION='{tag}'; Invoke-RestMethod {INSTALL_PS1_URL} | Invoke-Expression"
        ),
        None => eprintln!("  Invoke-RestMethod {INSTALL_PS1_URL} | Invoke-Expression"),
    }
}

/// Run the self-update command.
///
/// Fetches the latest release tag from GitHub, compares to the current version,
/// and runs the install script to upgrade if a newer version is available.
pub fn run_update() -> ExitCode {
    let current_version = env!("CARGO_PKG_VERSION");
    println!("Checking for updates...");
    println!("Current version: v{current_version}");

    let latest_tag = match fetch_latest_tag() {
        Ok(tag) => tag,
        Err(e) => {
            eprintln!("Failed to check for updates: {e:#}");
            eprintln!();
            print_manual_upgrade(None);
            return ExitCode::FAILURE;
        }
    };

    let latest_version = latest_tag.strip_prefix('v').unwrap_or(&latest_tag);

    if latest_version == current_version {
        println!("Already up to date (v{current_version})");
        return ExitCode::SUCCESS;
    }

    println!();
    println!("Upgrading from v{current_version} to {latest_tag}...");
    println!();

    let status = run_installer(&latest_tag);

    match status {
        Ok(exit_status) if exit_status.success() => {
            println!();
            println!("Upgraded to {latest_tag}");
            ExitCode::SUCCESS
        }
        Ok(exit_status) => {
            eprintln!("Upgrade failed with exit code: {exit_status}");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("Error running upgrade: {e}");
            eprintln!();
            print_manual_upgrade(Some(&latest_tag));
            ExitCode::FAILURE
        }
    }
}

#[cfg(not(windows))]
fn run_installer(latest_tag: &str) -> std::io::Result<std::process::ExitStatus> {
    Command::new("sh")
        .args([
            "-c",
            "curl --proto '=https' --tlsv1.2 -fsSL \"$1\" | sh -s -- \"$2\"",
            "--",
            INSTALL_SCRIPT_URL,
            latest_tag,
        ])
        .status()
}

#[cfg(windows)]
fn run_installer(latest_tag: &str) -> std::io::Result<std::process::ExitStatus> {
    Command::new("powershell")
        .args([
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            &format!("Invoke-RestMethod {INSTALL_PS1_URL} | Invoke-Expression"),
        ])
        .env("ISITSLOP_VERSION", latest_tag)
        .status()
}

fn fetch_latest_tag() -> Result<String> {
    let output = Command::new("curl")
        .args([
            "--proto",
            "=https",
            "--tlsv1.2",
            "-sSL",
            "-w",
            "\n%{http_code}",
            GITHUB_API_LATEST,
        ])
        .output()
        .context("Failed to run curl")?;

    if !output.status.success() {
        let code = output.status.code().unwrap_or(-1);
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("curl failed ({code}): {stderr}");
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let (body, status_str) = stdout
        .rsplit_once('\n')
        .context("Unexpected curl output: missing HTTP status line")?;
    let http_status: u16 = status_str
        .trim()
        .parse()
        .with_context(|| format!("Invalid HTTP status code: {status_str:?}"))?;

    if http_status == 403 {
        bail!("GitHub API rate limit exceeded (HTTP 403; try again later)");
    }
    if !(200..300).contains(&http_status) {
        bail!("GitHub API request failed with HTTP {http_status}");
    }

    let release: ReleaseInfo =
        serde_json::from_str(body).context("Failed to parse GitHub API response")?;
    if !is_valid_release_tag(&release.tag_name) {
        bail!(
            "Unexpected release tag from GitHub API: {:?}",
            release.tag_name
        );
    }
    Ok(release.tag_name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_tag_validation_rejects_shell_metacharacters() {
        assert!(is_valid_release_tag("v0.7.0"));
        assert!(is_valid_release_tag("v0.7.0-alpha.1"));
        assert!(!is_valid_release_tag("0.7.0"));
        assert!(!is_valid_release_tag("v"));
        assert!(!is_valid_release_tag("v0.7.0; rm -rf /"));
        assert!(!is_valid_release_tag("v0.7.0$(whoami)"));
    }
}
