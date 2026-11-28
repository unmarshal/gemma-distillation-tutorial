{
  description = "Development shell for the Gemma distillation tutorial";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      systems = [
        "aarch64-linux"
        "aarch64-darwin"
        "x86_64-linux"
      ];
      forAll = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAll (pkgs: {
        default = import ./nix/devshell.nix pkgs;
      });

      formatter = forAll (
        pkgs:
        pkgs.writeShellApplication {
          name = "gemma-distillation-nix-fmt";
          text = ''
            exec ${pkgs.nixfmt}/bin/nixfmt "$@" flake.nix nix/*.nix
          '';
        }
      );
    };
}
