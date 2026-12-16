//! `self update`: replace the binary only when dist's installer put it there; otherwise name the
//! package manager that owns it and the command that updates it.

use std::{cmp::Ordering, process::Command};

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use crate::install_source::InstallSource;

const RELEASES_URL: &str = "https://github.com/SamBroomy/is-it-slop/releases";
// GitHub's "latest" skips pre-releases but is otherwise the newest release of any kind; if other
// artifacts (bindings) ever get their own release tags, filter by tag here instead.
const GITHUB_API_LATEST: &str = "https://api.github.com/repos/SamBroomy/is-it-slop/releases/latest";
/// The installer `dist` attaches to every release; it installs that release's binary.
#[cfg(not(windows))]
const INSTALLER: &str = "is-it-slop-cli-installer.sh";
#[cfg(windows)]
const INSTALLER: &str = "is-it-slop-cli-installer.ps1";

/// URL of the installer for `tag`, or for the latest release when `tag` is `None`.
fn installer_url(tag: Option<&str>) -> String {
    tag.map_or_else(
        || format!("{RELEASES_URL}/latest/download/{INSTALLER}"),
        |tag| format!("{RELEASES_URL}/download/{tag}/{INSTALLER}"),
    )
}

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
    let url = installer_url(tag);
    eprintln!("You can manually upgrade by running:");
    #[cfg(not(windows))]
    eprintln!("  curl --proto '=https' --tlsv1.2 -LsSf {url} | sh");
    #[cfg(windows)]
    eprintln!("  powershell -ExecutionPolicy Bypass -c \"irm {url} | iex\"");
}

/// What `self update` should do with the latest release tag.
#[derive(Debug, PartialEq, Eq)]
enum UpdateDecision {
    /// The latest release is the installed version.
    UpToDate,
    /// The latest release is newer: install it.
    Upgrade,
    /// The latest release is older: install only with `--allow-downgrade`.
    Downgrade,
}

/// Compare the installed version with the latest release tag.
fn decide(current: &str, latest_tag: &str) -> Result<UpdateDecision> {
    let latest = semver::Version::parse(latest_tag.strip_prefix('v').unwrap_or(latest_tag))
        .with_context(|| format!("release tag {latest_tag:?} is not a valid version"))?;
    let current = semver::Version::parse(current)
        .with_context(|| format!("installed version {current:?} is not a valid version"))?;
    Ok(match latest.cmp(&current) {
        Ordering::Greater => UpdateDecision::Upgrade,
        Ordering::Less => UpdateDecision::Downgrade,
        Ordering::Equal => UpdateDecision::UpToDate,
    })
}

/// Run `self update` for an install of the given `source`.
///
/// Only a [`InstallSource::Standalone`] install updates itself. A package-manager install prints
/// that manager's command, and an unknown one prints the installer to run by hand. Both exit
/// with failure, since nothing was updated. Returns the exit code.
#[must_use]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "the CLI's --allow-downgrade flag maps directly onto this switch"
)]
pub(crate) fn run_update(source: InstallSource, allow_downgrade: bool) -> u8 {
    match source {
        InstallSource::Standalone => update_standalone(allow_downgrade),
        InstallSource::Managed(manager) => {
            eprintln!(
                "is-it-slop was installed with {}, which also updates it:",
                manager.name()
            );
            eprintln!("  {}", manager.update_command());
            1
        }
        InstallSource::Unknown => {
            eprintln!(
                "Could not tell how is-it-slop was installed, so it will not replace itself."
            );
            eprintln!(
                "Update it with the tool you installed it with, or install the latest release:"
            );
            print_manual_upgrade(None);
            1
        }
    }
}

/// Fetch the latest release tag from GitHub and compare it to the current version: a newer
/// release upgrades, an older one installs only when `allow_downgrade` is set, so an install
/// ahead of the releases (or a pre-release) is never quietly rolled back.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "the CLI's --allow-downgrade flag maps directly onto this switch"
)]
fn update_standalone(allow_downgrade: bool) -> u8 {
    let current_version = env!("CARGO_PKG_VERSION");
    println!("Checking for updates...");
    println!("Current version: v{current_version}");

    let latest_tag = match fetch_latest_tag() {
        Ok(tag) => tag,
        Err(e) => {
            eprintln!("Failed to check for updates: {e:#}");
            eprintln!();
            print_manual_upgrade(None);
            return 1;
        }
    };

    let decision = match decide(current_version, &latest_tag) {
        Ok(decision) => decision,
        Err(e) => {
            eprintln!("Failed to compare versions: {e:#}");
            eprintln!();
            print_manual_upgrade(None);
            return 1;
        }
    };

    match decision {
        UpdateDecision::UpToDate => {
            println!("Already up to date (v{current_version})");
            return 0;
        }
        UpdateDecision::Downgrade if !allow_downgrade => {
            eprintln!(
                "Latest release {latest_tag} is older than the installed version v{current_version}."
            );
            eprintln!("Refusing to downgrade; re-run with --allow-downgrade to install it anyway.");
            return 1;
        }
        UpdateDecision::Downgrade => {
            println!();
            println!("Downgrading from v{current_version} to {latest_tag}...");
            println!();
        }
        UpdateDecision::Upgrade => {
            println!();
            println!("Upgrading from v{current_version} to {latest_tag}...");
            println!();
        }
    }

    let status = run_installer(&latest_tag);

    match status {
        Ok(exit_status) if exit_status.success() => {
            println!();
            println!("Installed {latest_tag}");
            0
        }
        Ok(exit_status) => {
            eprintln!("Update failed with exit code: {exit_status}");
            1
        }
        Err(e) => {
            eprintln!("Error running update: {e}");
            eprintln!();
            print_manual_upgrade(Some(&latest_tag));
            1
        }
    }
}

#[cfg(not(windows))]
fn run_installer(latest_tag: &str) -> std::io::Result<std::process::ExitStatus> {
    // Download to a temporary file first so a curl failure cannot be hidden by the
    // pipeline's final command (POSIX sh has no pipefail).
    Command::new("sh")
        .args([
            "-c",
            "tmp=$(mktemp) || exit 1; trap 'rm -f \"$tmp\"' 0; trap 'rm -f \"$tmp\"; exit 1' 1 2 15; curl --proto '=https' --tlsv1.2 -LsSf -o \"$tmp\" \"$1\" || exit 1; sh \"$tmp\"",
            "--",
            &installer_url(Some(latest_tag)),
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
            &format!(
                "$ErrorActionPreference = 'Stop'; Invoke-RestMethod {} | Invoke-Expression",
                installer_url(Some(latest_tag))
            ),
        ])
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

    #[test]
    fn version_decisions() {
        assert_eq!(decide("0.7.0", "v0.7.0").unwrap(), UpdateDecision::UpToDate);
        assert_eq!(decide("0.6.0", "v0.7.0").unwrap(), UpdateDecision::Upgrade);
        assert_eq!(
            decide("0.7.0", "v0.6.0").unwrap(),
            UpdateDecision::Downgrade
        );
        // A pre-release sorts below its release, so moving an alpha onto the older stable is
        // a downgrade.
        assert_eq!(
            decide("0.7.0-alpha.1", "v0.6.0").unwrap(),
            UpdateDecision::Downgrade
        );
        assert_eq!(
            decide("0.7.0-alpha.1", "v0.7.0-alpha.2").unwrap(),
            UpdateDecision::Upgrade
        );
        assert!(decide("not-a-version", "v0.7.0").is_err());
        // The tag charset allows two-part versions, which are not semver.
        assert!(decide("0.7.0", "v1.2").is_err());
    }
}
