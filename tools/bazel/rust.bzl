"""One macro per rust/crates crate: its library, cdylib or binary, and its tests."""

load("@rules_rust//rust:defs.bzl", "rust_binary", "rust_library", "rust_shared_library", "rust_test")

def pq_crate(crate, edition, kind, srcs, deps = [], dev_deps = [], integration = [], compile_data = []):
    """Declare the Bazel targets of rust/crates/<crate>.

    Args:
      crate: the directory and Cargo package name.
      edition: the package's Rust edition.
      kind: "cdylib", "lib", "bin" or "lib+bin", as Cargo builds it.
      srcs: the files under src/, main.rs included for a binary.
      deps: dependency labels, usually from the crate's own crate_universe hub.
      dev_deps: dependencies of the tests only.
      integration: the files under tests/; each one is a test that runs the binary.
      compile_data: files under src/ that the sources include.
    """
    name = crate.replace("-", "_")
    src = ["//:rust/crates/%s/src/%s" % (crate, path) for path in srcs]
    root = lambda path: "//:rust/crates/%s/src/%s" % (crate, path)
    data = ["//:rust/crates/%s/src/%s" % (crate, path) for path in compile_data]
    library = [path for path in src if not path.endswith("/main.rs")]
    if kind != "bin":
        rule = rust_shared_library if kind == "cdylib" else rust_library
        rule(name = name, srcs = library, crate_root = root("lib.rs"), edition = edition, deps = deps,
             compile_data = data)
        rust_test(name = name + "_test", srcs = library, crate_root = root("lib.rs"), edition = edition,
                  deps = deps + dev_deps, compile_data = data)
    if kind in ("bin", "lib+bin"):
        binary = name if kind == "bin" else name + "_bin"
        main = src if kind == "bin" else [root("main.rs")]
        rust_binary(name = binary, srcs = main, crate_root = root("main.rs"), edition = edition,
                    deps = deps + ([":" + name] if kind == "lib+bin" else []), compile_data = data)
        if kind == "bin":
            rust_test(name = name + "_test", srcs = main, crate_root = root("main.rs"), edition = edition,
                      deps = deps + dev_deps, compile_data = data)
        for path in integration:
            test = "//:rust/crates/%s/tests/%s" % (crate, path)
            rust_test(
                name = name + "_" + path.removesuffix(".rs"),
                srcs = [test],
                crate_root = test,
                edition = edition,
                deps = deps + dev_deps + ([":" + name] if kind == "lib+bin" else []),
                data = [":" + binary],
                # Cargo sets this for an integration test; the test starts the binary.
                rustc_env = {"CARGO_BIN_EXE_" + crate: "$(rootpath :%s)" % binary},
            )
