pkgs:
pkgs.mkShell {
  packages = [
    pkgs.just
    pkgs.pqrs
    pkgs.uv
    # Expose only the Hub CLI so its Nix Python stays private to the tool.
    (pkgs.writeShellScriptBin "hf" ''
      exec ${pkgs.python3Packages.huggingface-hub}/bin/hf "$@"
    '')
  ];
}
