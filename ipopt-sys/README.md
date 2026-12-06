# `ipopt-sys`

This package provides unsafe Rust bindings to the [Ipopt](https://projects.coin-or.org/Ipopt)
non-linear optimization library.
Unlike most other wrappers for Ipopt, we link against a custom C interface called CNLP, which
mimics Ipopt's own C++ TNLP interface. This serves two purposes:

  1. It helps users who are already familiar with Ipopt's C++ interface to transition into Rust.
  2. It persists the Ipopt solver instance between subsequent solves, which eliminates unnecessary
     additional allocations for initial data and bounds.

This also means that you will need a working C++ compiler and a C++ standard library implementation
available since the CNLP shim currently uses it in the implementation.

Contributions are welcome!

## Building

We provide a number of options for building Ipopt from source as well as different methods for
retrieving binaries.
Building also requires the `openssl` and `libclang` system libraries.
Currently supported methods for getting the Ipopt library:

  1. Using pkg-config to find a system installed static or dynamic library.
  2. Manually check system lib directories for a dynamic library.
  3. Build Ipopt from source. You will need fortran compiler libs installed (e.g. `libgfortran`) and
     one of the following options for linear solvers:

     a. Linking against MKL. (set `MKLROOT` environment variable to specify a custom MKL installation
        path or if the system path is not found.)

     b. Building with MUMPS/METIS and linking against a system installed OpenBLAS library (Linux) or
        Accelerate framework (macOS). If no system BLAS/LAPACK libraries are found, then the default
        netlib implementations will be pulled and built.

  4. Download a prebuilt dynamic Ipopt library from JuliaOpt.

The Unix source-build paths are tested on Linux and macOS. Windows support targets the MSVC Rust
toolchain and uses an installed Ipopt package or the pinned official Windows binary fallback.

### Selecting a build method

By default, the build tries the methods above in order. Set `IPOPT_BUILD_METHOD` to require a
specific method; if it fails, the build stops instead of trying a fallback.

| Method | Platforms | Required installation |
| --- | --- | --- |
| `auto` (default) | Linux, macOS, Windows MSVC | Automatically discover, build, or download Ipopt |
| `pkg-config` | Linux, macOS | Ipopt registered with pkg-config |
| `system` | Linux, macOS | Ipopt in a standard system library/header directory |
| `source` | Linux, macOS | Fortran compiler; OpenBLAS on Linux, Accelerate on macOS; builds MUMPS/METIS |
| `source-netlib` | Linux | Fortran compiler; builds MUMPS/METIS and netlib BLAS/LAPACK |
| `source-mkl` | Linux, macOS Intel | MKL static libraries and TBB, located using `MKLROOT` and `TBBROOT` |
| `installed` | Windows MSVC | Ipopt package specified by `IPOPT_DIR` |
| `prebuilt` | Linux x86_64, macOS Intel, Windows MSVC | Download the pinned binary package |

GitHub Actions tests these paths in debug and release mode, including both Linux pkg-config
link modes and both crates' test suites. macOS ARM tests pkg-config and MUMPS/Accelerate source
builds; the legacy JuliaOpt binaries and MKL packages are Intel-only.

### Windows (MSVC)

Install the Visual Studio C++ build tools, CMake, and LLVM/libclang. Then either install Ipopt and
set `IPOPT_DIR` to the directory containing its `include`, `lib`, and `bin` folders, or let the build
download the official `Ipopt-3.13.3-win64-msvs2019-md` package automatically.

For an installed package, PowerShell can be used as follows:

```powershell
$env:IPOPT_DIR = 'C:\path\to\Ipopt-3.13.3-win64-msvs2019-md'
$env:PATH = "$env:IPOPT_DIR\bin;$env:PATH"
cargo test
```

The `bin` directory must remain on `PATH` when running applications that dynamically link Ipopt.
The automatic fallback copies its Ipopt DLL beside Cargo debug and test binaries.


### MacOS

Since macOS doesn't ship with the fortran library, you would need to install it manually.
Using homebrew you may either install `gcc` or `gfortran` directly with

```
$ brew install gcc
```

or

```
$ brew cask install gfortran
```

respectively. Since homebrew doesn't link these automatically from `/usr/local/lib`, you will have
to create the symlink manually with

```
$ ln -s /usr/local/Cellar/gcc/8.3.0_2/lib/gcc/8/libgfortran.dylib /usr/local/lib/libgfortran.dylib
```

if you have `libgfortran` from the gcc set (mind the gcc version). Otherwise create the symlink with

```
$ ln -s /usr/local/gfortran/lib/libgfortran.dylib /usr/local/lib/libgfortran.dylib
```

if you installed `gfortran` directly.

Ultimately, no matter which method you choose, `libgfortran.dylib` must be available through the linker search paths.

### Troubleshooting

* Error compiling `Mumps`:
  * Set the environment variable `export ADD_FFLAGS="-fallow-argument-mismatch"`
  * See https://github.com/coin-or-tools/ThirdParty-Mumps/issues/4 for more discussion, it affects GCC 10 and higher
  

* If you see an error message when trying to build `ipopt-sys` like the following:

  ```verbatim
  = note: ld.lld: error: undefined symbol: MKLMPI_Get_wrappers
          >>> referenced by mkl_get_mpi_wrappers.c
          >>>               mkl_get_mpi_wrappers_static.o:(mkl_serv_get_mpi_wrappers) in archive
          >>>               <mkl_root>/lib/libmkl_core.a
          clang: error: linker command failed with exit code 1 (use -v to see invocation)
  ```

  It is most likely that downstream builds will succeed if they don't use that symbol. To test if that
is the case try to build `ipopt-rs` directly.


# License

This repository is licensed under either of 

  * Apache License, Version 2.0 ([LICENSE-APACHE](../LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
  * MIT License ([LICENSE-MIT](../LICENSE-MIT) or https://opensource.org/licenses/MIT)

at your option.

