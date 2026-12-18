# Shell hook that installs the given space-separated Rust targets with rustup when they are missing.
targets: ''
  required_targets="${targets}"
  installed_targets="$(rustup target list --installed 2>/dev/null | tr '\n' ' ' || true)"
  missing_targets=""
  for target in $required_targets; do
    case " $installed_targets " in
      *" $target "*) ;;
      *) missing_targets="$missing_targets $target" ;;
    esac
  done
  if [ -n "$missing_targets" ]; then
    echo "Installing missing Rust targets:$missing_targets"
    rustup target add $missing_targets
  fi
''
