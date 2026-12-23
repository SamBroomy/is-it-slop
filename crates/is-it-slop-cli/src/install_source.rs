//! How this executable was installed, so `self update` can name the right way to update it.
//!
//! A binary built by dist is repackaged unchanged for Homebrew, Scoop, the `.deb`, the AUR and
//! the MSI, so the path of the running executable is the only thing that tells them apart.

use std::{
    path::{Component, Path, PathBuf},
    process::Command,
};

/// A package manager that owns the installed files and so does the updating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Manager {
    /// Homebrew, from the tap.
    Homebrew,
    /// Scoop, from the bucket.
    Scoop,
    /// The MSI, installed directly or through `WinGet`.
    WindowsInstaller,
    /// The `.deb` package.
    Apt,
    /// The AUR package, through pacman.
    Pacman,
    /// `cargo install` or `cargo binstall`.
    Cargo,
    /// A Nix profile or store path.
    Nix,
    /// pip.
    Pip,
    /// pipx.
    Pipx,
    /// `uv tool install`.
    Uv,
    /// `uvx`, which runs the tool from a cached environment.
    Uvx,
    /// A uv project, with the package in its locked `.venv`.
    UvProject,
    /// A virtual environment made by `uv venv` and filled with `uv pip`.
    UvPip,
    /// npm.
    Npm,
}

impl Manager {
    /// The name to show the user.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Homebrew => "Homebrew",
            Self::Scoop => "Scoop",
            Self::WindowsInstaller => "the Windows installer",
            Self::Apt => "a .deb package",
            Self::Pacman => "pacman (AUR)",
            Self::Cargo => "Cargo",
            Self::Nix => "Nix",
            Self::Pip => "pip",
            Self::Pipx => "pipx",
            Self::Uv => "uv tool",
            Self::Uvx => "uvx",
            Self::UvProject => "a uv project",
            Self::UvPip => "uv pip",
            Self::Npm => "npm",
        }
    }

    /// The command that updates an install made with this manager.
    #[must_use]
    pub const fn update_command(self) -> &'static str {
        match self {
            Self::Homebrew => "brew upgrade is-it-slop",
            Self::Scoop => "scoop update is-it-slop",
            Self::WindowsInstaller => "winget upgrade SamBroomy.IsItSlop",
            Self::Apt => {
                "download the latest .deb from https://github.com/SamBroomy/is-it-slop/releases and run: sudo apt install ./<file>.deb"
            }
            Self::Pacman => "yay -Syu is-it-slop-bin",
            Self::Cargo => "cargo install is-it-slop-cli --locked --force",
            Self::Nix => "nix profile upgrade is-it-slop",
            Self::Pip => "pip install --upgrade is-it-slop",
            Self::Pipx => "pipx upgrade is-it-slop",
            Self::Uv => "uv tool upgrade is-it-slop",
            Self::Uvx => "uvx is-it-slop@latest",
            Self::UvProject => "uv sync --upgrade-package is-it-slop",
            Self::UvPip => "uv pip install --upgrade is-it-slop",
            Self::Npm => "npm update --global is-it-slop",
        }
    }
}

/// What the files beside a Python environment say about who made it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Venv {
    /// Not made by `uv`, or unreadable.
    Other,
    /// Made by `uv` (its `pyvenv.cfg` has a `uv` entry).
    Uv,
    /// Made by `uv`, with a `uv.lock` beside it.
    UvProject,
}

/// Where the running executable came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InstallSource {
    /// Put in dist's install directory by its shell or PowerShell installer, which `self update`
    /// can run again.
    Standalone,
    /// Owned by a package manager.
    Managed(Manager),
    /// Anywhere else: a hand-copied binary, a build from source.
    Unknown,
}

/// The directories dist's installers may put the binary in: every entry of `install-path` in
/// `dist-workspace.toml` whose variable is set. The installer takes the first, but a binary
/// installed before a variable was set still sits in a later one.
fn standalone_dirs(home: Option<&Path>) -> Vec<PathBuf> {
    let var = |name| std::env::var_os(name).filter(|value| !value.is_empty());
    [
        var("XDG_BIN_HOME").map(PathBuf::from),
        var("XDG_DATA_HOME").map(|data| PathBuf::from(data).join("../bin")),
        home.map(|home| home.join(".local/bin")),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn canonical(path: PathBuf) -> PathBuf {
    simplify(path.canonicalize().unwrap_or(path))
}

impl InstallSource {
    /// Classify the running executable.
    #[must_use]
    pub fn detect() -> Self {
        let Ok(exe) = std::env::current_exe() else {
            return Self::Unknown;
        };
        let exe = canonical(exe);
        let home = dirs::home_dir().map(canonical);
        let cargo_home = std::env::var_os("CARGO_HOME")
            .map(PathBuf::from)
            .or_else(|| home.as_ref().map(|home| home.join(".cargo")))
            .map(canonical);
        let standalone: Vec<PathBuf> = standalone_dirs(home.as_deref())
            .into_iter()
            .map(canonical)
            .collect();
        Self::classify(&exe, &standalone, cargo_home.as_deref(), system_owner)
    }

    /// The source of a Python console script, whose executable is the interpreter: told apart
    /// by the environment `sys.prefix` points into.
    #[must_use]
    pub fn python(prefix: &Path) -> Self {
        let made_by_uv = std::fs::read_to_string(prefix.join("pyvenv.cfg"))
            .is_ok_and(|config| config.lines().any(|line| line.starts_with("uv =")));
        let venv = if !made_by_uv {
            Venv::Other
        } else if prefix
            .parent()
            .is_some_and(|project| project.join("uv.lock").is_file())
        {
            Venv::UvProject
        } else {
            Venv::Uv
        };
        Self::python_in(prefix, venv)
    }

    /// [`Self::python`] with what it reads from disk given.
    fn python_in(prefix: &Path, venv: Venv) -> Self {
        let has = |name: &str| has_component(prefix, name);
        // uvx builds its environments under `<uv cache>/environments-v<N>/`.
        let uvx_cache = prefix.components().any(|component| {
            matches!(component, Component::Normal(part)
                if part.to_string_lossy().starts_with("environments-v"))
        });
        Self::Managed(if has("uv") && has("tools") {
            Manager::Uv
        } else if uvx_cache && has("uv") {
            Manager::Uvx
        } else if has("pipx") {
            Manager::Pipx
        } else if venv == Venv::UvProject {
            Manager::UvProject
        } else if venv == Venv::Uv {
            Manager::UvPip
        } else {
            Manager::Pip
        })
    }

    /// `owner` names the system package manager that owns a file under `/usr` or `/opt`.
    fn classify(
        exe: &Path,
        standalone: &[PathBuf],
        cargo_home: Option<&Path>,
        owner: impl Fn(&Path) -> Option<Manager>,
    ) -> Self {
        let has = |name: &str| has_component(exe, name);

        if exe.starts_with("/nix/store") {
            Self::Managed(Manager::Nix)
        } else if has("Cellar") {
            Self::Managed(Manager::Homebrew)
        } else if has("scoop") && has("apps") {
            Self::Managed(Manager::Scoop)
        } else if has("node_modules") {
            Self::Managed(Manager::Npm)
        } else if has("site-packages") {
            // A binary inside a virtualenv; the Python entry point passes its own source.
            Self::python(exe)
        } else if has("Program Files") || has("Program Files (x86)") {
            Self::Managed(Manager::WindowsInstaller)
        } else if cargo_home.is_some_and(|cargo| exe.starts_with(cargo.join("bin"))) {
            Self::Managed(Manager::Cargo)
        } else if exe
            .parent()
            .is_some_and(|dir| standalone.iter().any(|s| s == dir))
        {
            Self::Standalone
        } else if exe.starts_with("/usr") || exe.starts_with("/opt") {
            owner(exe).map_or(Self::Unknown, Self::Managed)
        } else {
            Self::Unknown
        }
    }
}

/// Strip the `\\?\` prefix that Windows canonicalization adds, so canonical paths compare
/// equal to `dirs::home_dir()` and `CARGO_HOME` paths.
#[cfg(windows)]
fn simplify(path: PathBuf) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    if let Some(rest) = text.strip_prefix(r"\\?\") {
        return PathBuf::from(rest);
    }
    path
}

#[cfg(not(windows))]
const fn simplify(path: PathBuf) -> PathBuf {
    path
}

fn has_component(path: &Path, name: &str) -> bool {
    path.components().any(|component| match component {
        Component::Normal(part) => part.eq_ignore_ascii_case(name),
        _ => false,
    })
}

/// Ask the system's package managers which one installed `path`.
fn system_owner(path: &Path) -> Option<Manager> {
    let owns = |program: &str, flag: &str| {
        Command::new(program)
            .arg(flag)
            .arg(path)
            .output()
            .is_ok_and(|output| output.status.success())
    };
    if owns("dpkg", "-S") {
        Some(Manager::Apt)
    } else if owns("pacman", "-Qo") {
        Some(Manager::Pacman)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classify(exe: &str) -> InstallSource {
        InstallSource::classify(
            Path::new(exe),
            &[PathBuf::from("/home/me/.local/bin")],
            Some(Path::new("/home/me/.cargo")),
            |_| Some(Manager::Apt),
        )
    }

    fn managed(manager: Manager) -> InstallSource {
        InstallSource::Managed(manager)
    }

    #[test]
    fn package_managers_are_told_apart_by_path() {
        assert_eq!(
            classify("/opt/homebrew/Cellar/is-it-slop/0.7.0/bin/is-it-slop"),
            managed(Manager::Homebrew)
        );
        assert_eq!(
            classify("/nix/store/abc-is-it-slop/bin/is-it-slop"),
            managed(Manager::Nix)
        );
        assert_eq!(
            classify("/home/me/scoop/apps/is-it-slop/current/is-it-slop"),
            managed(Manager::Scoop)
        );
        assert_eq!(
            classify("/home/me/proj/node_modules/is-it-slop/bin/is-it-slop"),
            managed(Manager::Npm)
        );
        assert_eq!(
            classify("/home/me/.cargo/bin/is-it-slop"),
            managed(Manager::Cargo)
        );
        // Files under /usr are attributed through the system package manager.
        assert_eq!(classify("/usr/bin/is-it-slop"), managed(Manager::Apt));
    }

    #[test]
    fn dist_installer_directory_is_standalone() {
        assert_eq!(
            classify("/home/me/.local/bin/is-it-slop"),
            InstallSource::Standalone
        );
    }

    #[test]
    fn any_dist_install_directory_is_standalone() {
        let dirs = [
            PathBuf::from("/home/me/bin-xdg"),
            PathBuf::from("/home/me/.local/bin"),
        ];
        let classify = |exe: &str| InstallSource::classify(Path::new(exe), &dirs, None, |_| None);
        assert_eq!(
            classify("/home/me/bin-xdg/is-it-slop"),
            InstallSource::Standalone
        );
        assert_eq!(
            classify("/home/me/.local/bin/is-it-slop"),
            InstallSource::Standalone
        );
    }

    #[test]
    fn anything_else_is_unknown() {
        assert_eq!(classify("/tmp/is-it-slop"), InstallSource::Unknown);
        assert_eq!(classify("/home/me/bin/is-it-slop"), InstallSource::Unknown);
        let unowned =
            InstallSource::classify(Path::new("/usr/local/bin/is-it-slop"), &[], None, |_| None);
        assert_eq!(unowned, InstallSource::Unknown);
    }

    #[test]
    fn python_environments_are_told_apart() {
        let python = |prefix: &str| InstallSource::python(Path::new(prefix));
        assert_eq!(
            python("/home/me/.local/share/uv/tools/is-it-slop"),
            managed(Manager::Uv)
        );
        assert_eq!(
            python("/home/me/.local/share/pipx/venvs/is-it-slop"),
            managed(Manager::Pipx)
        );
        assert_eq!(python("/home/me/proj/.venv"), managed(Manager::Pip));
    }

    #[test]
    fn uvx_environments_live_in_the_uv_cache() {
        for prefix in [
            "/home/me/.cache/uv/environments-v2/is-it-slop-abc/73d595b0",
            "/Users/me/Library/Caches/uv/environments-v2/abc/def",
        ] {
            let prefix = Path::new(prefix);
            assert_eq!(
                InstallSource::python_in(prefix, Venv::Uv),
                managed(Manager::Uvx),
                "{}",
                prefix.display()
            );
        }
    }

    #[test]
    fn uv_environments_outside_the_cache_and_tools_are_projects_or_uv_pip() {
        let venv = Path::new("/home/me/proj/.venv");
        assert_eq!(
            InstallSource::python_in(venv, Venv::UvProject),
            managed(Manager::UvProject)
        );
        assert_eq!(
            InstallSource::python_in(venv, Venv::Uv),
            managed(Manager::UvPip)
        );
        assert_eq!(
            InstallSource::python_in(venv, Venv::Other),
            managed(Manager::Pip)
        );
    }

    #[test]
    fn python_reads_the_environment_from_disk() {
        let project = tempfile::tempdir().unwrap();
        let venv = project.path().join(".venv");
        std::fs::create_dir(&venv).unwrap();
        std::fs::write(venv.join("pyvenv.cfg"), "home = /usr/bin\nuv = 0.13.10\n").unwrap();
        assert_eq!(InstallSource::python(&venv), managed(Manager::UvPip));
        std::fs::write(project.path().join("uv.lock"), "").unwrap();
        assert_eq!(InstallSource::python(&venv), managed(Manager::UvProject));
        std::fs::write(venv.join("pyvenv.cfg"), "home = /usr/bin\n").unwrap();
        assert_eq!(InstallSource::python(&venv), managed(Manager::Pip));
    }
}
