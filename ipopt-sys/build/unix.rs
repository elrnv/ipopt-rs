//   Copyright 2018 Egor Larionov
//
//   Licensed under the Apache License, Version 2.0 (the "License");
//   you may not use this file except in compliance with the License.
//   You may obtain a copy of the License at
//
//       http://www.apache.org/licenses/LICENSE-2.0
//
//   Unless required by applicable law or agreed to in writing, software
//   distributed under the License is distributed on an "AS IS" BASIS,
//   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//   See the License for the specific language governing permissions and
//   limitations under the License.

use crate::unix_pins::*;
use crate::{
    download_verified_file, link_info_path, load_link_info, save_link_info, Error, InstallMethod,
    LibKind, LinkInfo, DOWNLOAD_CONNECT_TIMEOUT_SECS, DOWNLOAD_LOW_SPEED_TIME_SECS,
    DOWNLOAD_MIN_BYTES_PER_SEC,
};
use flate2::read::GzDecoder;
use log::*;
use std::env;
use std::fs::{self, File};
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;
use tar::Archive;

const LIBRARY: &str = "ipopt";
const PREBUILT: PrebuiltArchive = if cfg!(target_os = "macos") {
    MACOS_PREBUILT
} else {
    LINUX_PREBUILT
};

#[derive(Clone, Debug, PartialEq)]
pub(super) enum InstallError {
    PkgConfigNotFound,
    MKLInstallNotFound,
    UnsupportedPlatform,
}

pub(super) const AUTO_METHODS: &[(&str, InstallMethod)] = &[
    ("Failed to find Ipopt using pkg-config", try_pkg_config),
    (
        "Failed to find Ipopt installed on the system",
        try_system_install,
    ),
    ("Failed to build Ipopt from source", || {
        build_and_install_ipopt(SourceBackend::Auto)
    }),
    (
        "Failed to download and install Ipopt binaries",
        download_and_install_prebuilt_binary,
    ),
];

pub(super) fn install_method(method: &str) -> Option<InstallMethod> {
    Some(match method {
        "pkg-config" => try_pkg_config,
        "system" => try_system_install,
        "source" => || build_and_install_ipopt(SourceBackend::Default),
        "source-mkl" => || build_and_install_ipopt(SourceBackend::Mkl),
        "source-netlib" if cfg!(target_os = "linux") => {
            || build_and_install_ipopt(SourceBackend::Netlib)
        }
        "prebuilt" => download_and_install_prebuilt_binary,
        _ => return None,
    })
}

// The following convenience functions produce the correct library filename for the corresponding
// platform when downloading the binaries. We always download dynamic libs.

fn library_name() -> String {
    format!("lib{}.{}", LIBRARY, host::DYNAMIC_LIB_EXT)
}

fn versioned_library_name() -> String {
    if cfg!(target_os = "macos") {
        format!(
            "lib{}.{}.{}.{}",
            LIBRARY,
            LIB_MAJ_VER,
            LIB_MIN_VER,
            host::DYNAMIC_LIB_EXT
        )
    } else {
        format!(
            "lib{}.{}.{}.{}",
            LIBRARY,
            host::DYNAMIC_LIB_EXT,
            LIB_MAJ_VER,
            LIB_MIN_VER
        )
    }
}

fn major_versioned_library_name() -> String {
    if cfg!(target_os = "macos") {
        format!("lib{}.{}.{}", LIBRARY, LIB_MAJ_VER, host::DYNAMIC_LIB_EXT)
    } else {
        format!("lib{}.{}.{}", LIBRARY, host::DYNAMIC_LIB_EXT, LIB_MAJ_VER)
    }
}

fn try_pkg_config() -> Result<LinkInfo, Error> {
    match pkg_config::Config::new()
        .atleast_version(MIN_INSTALLED_IPOPT_VERSION)
        .cargo_metadata(false) // We are linking to cnlp, not to the rust lib
        .probe(LIBRARY)
    {
        Ok(lib) => {
            let link_info = pkg_config_link_info(LIBRARY, lib);
            save_link_info(&link_info, None)?;

            Ok(link_info)
        }
        Err(_) => Err(Error::Unix(InstallError::PkgConfigNotFound)),
    }
}

// A vector of system lib/include path pairs to search for libraries in.
fn system_install_paths() -> Vec<(PathBuf, PathBuf)> {
    vec![
        ("/usr/lib", "/usr/include"),
        ("/usr/local/lib", "/usr/local/include"),
        ("/usr/lib/x86_64-linux-gnu", "/usr/include/x86_64-linux-gnu"),
    ]
    .into_iter()
    .map(|(l, i)| (PathBuf::from(l), PathBuf::from(i)))
    .collect()
}

// Just check system libs. There may be something there.
fn try_system_install() -> Result<LinkInfo, Error> {
    // Check standard prefixes
    for (lib, include) in system_install_paths().into_iter() {
        // Try to find a Dynamic lib. We don't try to find static libs here, because we don't know
        // how they should be linked without something like pkg-config.

        let lib_ipopt = lib.join(major_versioned_library_name());
        let include_ipopt = include.join("coin").join("IpIpoptApplication.hpp");

        if lib_ipopt.exists() && include_ipopt.exists() {
            let link_info = LinkInfo {
                libs: vec![(LibKind::Dynamic, "ipopt".to_string())],
                search_paths: vec![lib],
                include_paths: vec![include],
            };
            save_link_info(&link_info, None)?;
            return Ok(link_info);
        }
    }
    Err(Error::SystemLibNotFound)
}

/// Download the ipopt prebuilt binary from JuliaOpt and install it.
fn download_and_install_prebuilt_binary() -> Result<LinkInfo, Error> {
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64") {
        return Err(Error::Unix(InstallError::UnsupportedPlatform));
    }
    info!("Download and install prebuilt Ipopt binary");

    let file_name = format!("IpoptBuilder.v{}.{}", PREBUILT_VERSION, PREBUILT.suffix);
    let binary_url = format!(
        "{}v{}{}/{}",
        PREBUILT_URL_BASE, PREBUILT_VERSION, PREBUILT_RELEASE_SUFFIX, file_name
    );
    let cache_key = format!("prebuilt:{binary_url}:{PREBUILT:?}:{LIB_MAJ_VER}.{LIB_MIN_VER}");

    // Extract the filename from the URL
    let mut base_name = file_name.clone();
    remove_suffix(&mut base_name, ".tar.gz");
    debug!("base_name = {}", &base_name);

    // Create download directory if it doesn't yet exist
    let crate_dir = PathBuf::from(&env::var("CARGO_MANIFEST_DIR").unwrap());
    let target_dir = crate_dir.join("target");
    debug!("target_dir = {:?}", &target_dir);
    if !target_dir.exists() {
        fs::create_dir(&target_dir).unwrap();
    }

    let download_dir = target_dir.join(format!("ipopt-{}-binaries", PREBUILT_VERSION));
    debug!("download_dir = {:?}", &download_dir);
    if !download_dir.exists() {
        fs::create_dir(&download_dir).unwrap();
    }

    // Download and extract the tarball if the library isn't there.
    let unpacked_dir = download_dir.join(base_name);
    let output = PathBuf::from(&env::var("OUT_DIR").unwrap());
    let install_dir = output.clone();
    let library_file = versioned_library_name();
    let lib_dir = install_dir.join("lib");
    let library_path = lib_dir.join(&library_file);
    debug!("library_path = {:?}", &library_path);

    if library_path.exists() && cached_install_matches(&cache_key) {
        // Nothing to be done, library is already installed
        return Ok(load_link_info()?);
    }

    fs::remove_file(lib_dir.join(major_versioned_library_name())).ok();
    fs::remove_file(lib_dir.join(library_name())).ok();

    // Build destination path
    let tarball_path = download_dir.join(file_name);
    debug!("tarball_path = {:?}", &tarball_path);

    download_tarball(&tarball_path, &binary_url, &PREBUILT.hashes)?;

    // Remove previously extracted files if any
    debug!("unpacked_dir = {:?}", &unpacked_dir);
    fs::remove_dir_all(&unpacked_dir).ok();

    extract_tarball(tarball_path, &unpacked_dir);

    // Copy lib
    if !lib_dir.exists() {
        fs::create_dir(&lib_dir)?;
    }

    let downloaded_lib_path = unpacked_dir.join("lib").join(&library_file);

    info!("Creating symlinks for dynamic libraries...");
    symlink(&library_path, lib_dir.join(major_versioned_library_name()))?;
    symlink(&library_path, lib_dir.join(library_name()))?;

    // Copy headers
    let install_include_dir = install_dir.join("include").join("coin");
    if !install_include_dir.exists() {
        fs::create_dir_all(&install_include_dir)?;
    }

    let include_dir = unpacked_dir.join("include").join("coin");
    for entry in fs::read_dir(include_dir)? {
        let file = entry?;
        fs::copy(file.path(), install_include_dir.join(file.file_name())).unwrap();
    }

    // Copy the actual library last because we use its existence to check if everything above has
    // already been done correctly.
    info!(
        "Copying {} to {}",
        downloaded_lib_path.display(),
        library_path.display()
    );
    fs::copy(downloaded_lib_path, &library_path)?;

    let link_info = LinkInfo {
        libs: vec![(LibKind::Dynamic, "ipopt".to_string())],
        search_paths: vec![lib_dir],
        include_paths: vec![install_dir.join("include")],
    };

    save_link_info(&link_info, Some(&cache_key))?;

    Ok(link_info)
}

fn check_tarball_hashes(tarball_path: &Path, md5: &str, sha1: &str) -> Result<(), Error> {
    use md5::{Digest, Md5};
    use sha1::Sha1;
    use std::io::Read;

    {
        let mut f = File::open(tarball_path)?;
        let mut buffer = Vec::new();
        f.read_to_end(&mut buffer)?;
        let mut hasher = Md5::new();
        hasher.update(&buffer);
        let dl_hex = format!("{:x}", hasher.finalize());
        if md5 != dl_hex {
            return Err(Error::HashMismatch);
        }
    }
    {
        let mut f = File::open(tarball_path)?;
        let mut buffer = Vec::new();
        f.read_to_end(&mut buffer)?;
        let mut hasher = Sha1::new();
        hasher.update(&buffer);
        let dl_hex = format!("{:x}", hasher.finalize());
        if sha1 != dl_hex {
            return Err(Error::HashMismatch);
        }
    }

    Ok(())
}

/// Use a cached tarball if its checksums match. Otherwise download and verify it.
fn download_tarball(
    tarball_path: &Path,
    binary_url: &str,
    hashes: &TarballHashes,
) -> Result<(), Error> {
    download_verified_file(tarball_path, binary_url, |path| {
        check_tarball_hashes(path, hashes.md5, hashes.sha1)
    })
}

/// Build Ipopt statically linked to MKL if possible. Return the path to the ipopt library.
fn build_and_install_ipopt(backend: SourceBackend) -> Result<LinkInfo, Error> {
    let netlib_pin = (
        NETLIB_LAPACK.version,
        NETLIB_LAPACK.url_base,
        NETLIB_LAPACK.sha256,
    );
    let cache_key = format!(
        "source:{backend:?}:{IPOPT_SOURCE:?}:{MUMPS:?}:{METIS:?}:{METIS_SOURCE_DIR}:{COIN_BLAS:?}:{COIN_LAPACK:?}:{netlib_pin:?}"
    );
    let file_name = format!("{}.tar.gz", IPOPT_SOURCE.version);
    let binary_url = format!("{}{}", IPOPT_SOURCE.url_base, file_name);
    debug!("binary_url = {}", &binary_url);

    // Create download directory if it doesn't yet exist
    let crate_dir = PathBuf::from(&env::var("CARGO_MANIFEST_DIR").unwrap());
    let target_dir = crate_dir.join("target");
    debug!("target_dir = {:?}", &target_dir);
    if !target_dir.exists() {
        fs::create_dir(&target_dir).unwrap();
    }

    let download_dir = target_dir.join(format!("ipopt-{}-source", IPOPT_SOURCE.version));
    debug!("download_dir = {:?}", &download_dir);
    if !download_dir.exists() {
        fs::create_dir(&download_dir).unwrap();
    }

    // Download, extract and compile the tarball if the library isn't there.
    let unpacked_dir = download_dir.join(&format!("Ipopt-releases-{}", IPOPT_SOURCE.version));
    let output = PathBuf::from(&env::var("OUT_DIR").unwrap());
    let install_dir = output.clone();
    let library_file = format!("lib{}.a", LIBRARY);
    let library_path = install_dir.join("lib").join(&library_file);
    if library_path.exists() && cached_install_matches(&cache_key) {
        // Library is already installed, retrieve link info and return.
        return Ok(load_link_info()?);
    }

    // Build destination path
    let tarball_path = download_dir.join(file_name);
    debug!("tarball_path = {:?}", &tarball_path);

    download_tarball(&tarball_path, &binary_url, &IPOPT_SOURCE.hashes)?;

    // Remove previously extracted files if any
    debug!("unpacked_dir = {:?}", &unpacked_dir);
    fs::remove_dir_all(&unpacked_dir).ok();

    extract_tarball(tarball_path, &download_dir);

    // Configure and compile
    // We shall compile ipopt in the same mode we build the sys library. This will allow users
    // to debug the internals of ipopt more easily.
    let debug: bool = env::var("DEBUG").unwrap().parse().unwrap();
    debug!("debug build? {}", debug);

    let build_dir = unpacked_dir
        .join("build")
        .join(if debug { "debug" } else { "release" });

    if !build_dir.exists() {
        fs::create_dir_all(&build_dir).unwrap();
    }

    // Remember project root directory
    let proj_root_dir = env::current_dir().unwrap();
    env::set_current_dir(build_dir).unwrap();

    // Build a static lib for ipopt.
    let res = match backend {
        SourceBackend::Auto => build_with_mkl(&install_dir, debug)
            .or_else(|_| build_with_default_blas(&install_dir, debug, SourceBackend::Auto)),
        SourceBackend::Mkl => build_with_mkl(&install_dir, debug),
        SourceBackend::Default | SourceBackend::Netlib => {
            build_with_default_blas(&install_dir, debug, backend)
        }
    };

    // Restore current directory
    env::set_current_dir(proj_root_dir).unwrap();

    let libs_info = res?; // Propagate any errors after we have restored the current dir.

    save_link_info(&libs_info, Some(&cache_key))?;

    Ok(libs_info)
}

/// Linear algebra backend for Unix source builds.
#[derive(Clone, Copy, Debug)]
enum SourceBackend {
    Auto,
    Mkl,
    Default,
    Netlib,
}

// Build Ipopt static lib with MKL in the current directory.
fn build_with_mkl(install_dir: &Path, debug: bool) -> Result<LinkInfo, Error> {
    let mkl_libs = ["mkl_intel_lp64", "mkl_tbb_thread", "mkl_core"];

    // Look for intel MKL and link to its libraries if found.
    let mkl_root = env::var("MKLROOT");
    debug!("mkl_root = {:?}", &mkl_root);
    let mkl_libs_path = if let Ok(mkl_root) = mkl_root {
        let libs_path = PathBuf::from(mkl_root).join("lib");
        let intel64_libs_path = libs_path.clone().join("intel64");
        if intel64_libs_path.exists() {
            intel64_libs_path
        } else {
            libs_path
        }
    } else {
        let opt_path = PathBuf::from("/opt/intel/mkl/lib");
        let opt_path_intel64 = opt_path.clone().join("intel64");
        if opt_path_intel64.exists() {
            // directory exists
            opt_path_intel64
        } else if opt_path.exists() {
            opt_path
        } else {
            let usr_lib_path = PathBuf::from("/usr/lib/x86_64-linux-gnu");
            if mkl_libs
                .iter()
                .all(|lib| usr_lib_path.join(format!("lib{}.a", lib)).exists())
            {
                usr_lib_path
            } else {
                PathBuf::from("NOTFOUND")
            }
        }
    };

    // Look for intel TBB and link to its libraries if found.
    let tbb_root = env::var("TBBROOT");
    debug!("tbb_root = {:?}", &tbb_root);
    let tbb_libs_path = if let Ok(tbb_root) = tbb_root {
        let libs_path = PathBuf::from(tbb_root).join("lib");
        let intel64_libs_path = libs_path.clone().join("intel64");
        Some(if intel64_libs_path.exists() {
            intel64_libs_path
        } else {
            libs_path
        })
    } else {
        // Check if tbb exists alongside the mkl installation. Otherwise use system tbb.
        let get_opt_path = || {
            let opt_path = mkl_libs_path.parent()?.parent()?.join("tbb").join("lib");
            let opt_path_intel64 = opt_path.clone().join("intel64");
            if opt_path_intel64.exists() {
                // directory exists
                Some(opt_path_intel64)
            } else if opt_path.exists() {
                Some(opt_path)
            } else {
                None
            }
        };
        get_opt_path()
    };

    debug!("mkl_libs_path = {:?}", &mkl_libs_path);
    debug!("tbb_libs_path = {:?}", &tbb_libs_path);

    let mut link_libs = vec![(LibKind::Static, "ipopt".to_string())];

    let blas = {
        if !mkl_libs_path.exists() {
            return Err(Error::Unix(InstallError::MKLInstallNotFound));
        } else {
            let tbb = tbb_libs_path
                .map(|libs_path| format!("-L{}", libs_path.display()))
                .unwrap_or_else(String::new);

            let lib_prefix = format!("{}/lib", mkl_libs_path.display());
            let aux_libs = format!(
                "-L{mkl} {tbb} -ltbb -lpthread -lm -ldl",
                mkl = mkl_libs_path.display(),
                tbb = tbb,
            );

            let mut mkl_libs_str = String::new();
            for mkl_lib in mkl_libs.iter() {
                mkl_libs_str.push_str(&lib_prefix);
                mkl_libs_str.push_str(mkl_lib);
                mkl_libs_str.push_str(".a ");
            }
            if cfg!(target_os = "macos") {
                format!(
                    "--with-pardiso={mkl} {aux} -lc++",
                    mkl = mkl_libs_str,
                    aux = aux_libs
                )
            } else if cfg!(target_os = "linux") {
                // Only forward the libs to cnlp on linux because we build ipopt statically here.
                let mkl_group = format!("-Wl,--start-group {} -Wl,--end-group", mkl_libs_str);
                let all_libs = format!("{mkl} {aux} -lstdc++", mkl = mkl_group, aux = aux_libs);
                format!("--with-blas={}", all_libs)
            } else {
                // Currently only support building Ipopt with MKL on macOS.
                return Err(Error::Unix(InstallError::UnsupportedPlatform));
            }
        }
    };

    run(
        env::current_dir()?
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("configure")
            .to_str()
            .unwrap(),
        |cmd| {
            let cmd = cmd
                .arg(format!("--prefix={}", install_dir.display()))
                .args(host::BUILD_FLAGS)
                .arg(blas.clone());

            if debug {
                cmd.arg(format!("--enable-debug-ipopt"))
            } else {
                cmd
            }
        },
    );

    let num_cpus = env::var("NUM_JOBS").unwrap_or(1.to_string());
    run("make", |cmd| cmd.arg(format!("-j{}", num_cpus)));
    //run("make", |cmd| cmd.arg("test")); // Ensure everything is working
    run("make", |cmd| cmd.arg("install")); // Install to install_dir

    if cfg!(unix) {
        // Strip extraneous modules from the archive. This is an Ipopt artifact.
        let libipopt_a = format!("{}/lib/libipopt.a", install_dir.display());
        run("ar", |cmd| {
            cmd.arg("-d")
                .arg(&libipopt_a)
                .arg("libmkl_intel_lp64.a")
                .arg("libmkl_tbb_thread.a")
                .arg("libmkl_core.a")
                .arg("libmkl_intel_lp64.a")
                .arg("libmkl_tbb_thread.a")
                .arg("libmkl_core.a")
        });
        if !cfg!(target_os = "macos") {
            run("ar", |cmd| {
                cmd.arg("-d")
                    .arg(&libipopt_a)
                    .arg("libmkl_intel_lp64.a")
                    .arg("libmkl_tbb_thread.a")
                    .arg("libmkl_core.a")
                    .arg("lt1-libmkl_intel_lp64.a")
                    .arg("lt2-libmkl_tbb_thread.a")
                    .arg("lt3-libmkl_core.a")
            });
        }
    }

    for mkl_lib in mkl_libs.iter() {
        link_libs.push((LibKind::Static, mkl_lib.to_string()));
    }
    link_libs.push((LibKind::Dynamic, "tbb".to_string()));

    Ok(LinkInfo {
        libs: link_libs,
        search_paths: vec![mkl_libs_path, install_dir.join("lib")],
        include_paths: vec![install_dir.join("include")],
    })
}

fn pkg_config_link_info(primary_lib: &str, lib: pkg_config::Library) -> LinkInfo {
    let pkg_config::Library {
        libs,
        link_paths,
        include_paths,
        ..
    } = lib;
    let primary_kind = check_pkg_config_lib_type(primary_lib, &link_paths);
    // Let shared dependencies load their own dependencies. For example,
    // Ubuntu's ipopt.pc lists MUMPS but omits the libraries its archive needs.
    let libs = libs
        .into_iter()
        .map(|name| {
            let kind = if name == primary_lib {
                primary_kind
            } else {
                LibKind::Dynamic
            };
            (kind, name)
        })
        .collect();
    LinkInfo {
        libs,
        search_paths: link_paths,
        include_paths,
    }
}

fn check_pkg_config_lib_type(lib_name: &str, link_paths: &[PathBuf]) -> LibKind {
    use std::io::Read;

    if !cfg!(target_os = "linux") {
        return LibKind::Dynamic;
    }

    // An .a file can be a linker script. Rust can only bundle real archives.
    let static_lib = format!("lib{}.a", lib_name);
    let magic = link_paths.iter().find_map(|dir| {
        let mut file = File::open(dir.join(&static_lib)).ok()?;
        let mut magic = [0; 8];
        file.read_exact(&mut magic).ok()?;
        Some(magic)
    });
    match magic.as_ref() {
        Some(b"!<arch>\n" | b"!<thin>\n") => LibKind::Static,
        _ => LibKind::Dynamic,
    }
}

fn download_and_unpack_thirdparty(
    third_party: &Path,
    cache_dir: &Path,
    name: &str,
    release: &SourceRelease,
) -> Result<(), Error> {
    info!(
        "Downloading and unpacking the Third Party {} builder.",
        name
    );
    let version = release.version;
    let file_name = format!("{}.tar.gz", version);

    let tarball_path = cache_dir.join(format!("ThirdParty-{}-{}", name, file_name));
    debug!("tarball_path = {:?}", &tarball_path);

    let binary_url = format!("{}{}", release.url_base, file_name);

    download_tarball(&tarball_path, &binary_url, &release.hashes)?;

    let unpacked_dir = third_party.join(name);

    // Remove previously extracted files if any
    debug!("unpacked_dir = {:?}", &unpacked_dir);

    extract_tarball(tarball_path, &third_party);

    // Move unpacked dir to the expected destination.
    let dest_dir = format!("ThirdParty-{}-releases-{}", name, version);
    fs::remove_dir_all(&unpacked_dir).ok();
    fs::rename(third_party.join(dest_dir), &unpacked_dir)?;

    Ok(())
}

// The pinned third-party builders predate HTTPS and assume wget is installed.
fn prepare_thirdparty_script(path: &Path) -> Result<(), Error> {
    let script = fs::read_to_string(path)?;
    let download_command = format!(
        "wgetcmd=\"curl -f -L -O --connect-timeout {DOWNLOAD_CONNECT_TIMEOUT_SECS} --speed-limit {DOWNLOAD_MIN_BYTES_PER_SEC} --speed-time {DOWNLOAD_LOW_SPEED_TIME_SECS} --retry 2 --retry-max-time 180\""
    );
    let script = script
        .lines()
        .map(|line| {
            if line.trim_start().starts_with("wgetcmd=") {
                download_command.clone()
            } else if line.starts_with("wgetcount=") {
                // We use curl even when wget is absent on Linux.
                "wgetcount=1".to_string()
            } else {
                line.replace("http://", "https://")
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(path, format!("{}\n", script))?;
    Ok(())
}

// Build Ipopt static lib with Default libs.
fn build_with_default_blas(
    install_dir: &Path,
    debug: bool,
    backend: SourceBackend,
) -> Result<LinkInfo, Error> {
    let build_dir = env::current_dir().unwrap();
    let root_dir = build_dir.parent().unwrap().parent().unwrap();
    let mut link_info = LinkInfo {
        libs: vec![(LibKind::Static, LIBRARY.to_string())],
        search_paths: vec![install_dir.join("lib")],
        include_paths: vec![install_dir.join("include")],
    };

    // Build prepackaged solvers.
    let third_party = root_dir.join("ThirdParty");
    let cache_dir = root_dir.parent().ok_or(Error::IOError)?;
    let metis_dir = third_party.join("Metis");
    let mumps_dir = third_party.join("Mumps");

    download_and_unpack_thirdparty(&third_party, cache_dir, "Metis", &METIS)?;
    download_and_unpack_thirdparty(&third_party, cache_dir, "Mumps", &MUMPS)?;

    env::set_current_dir(metis_dir).unwrap();
    prepare_thirdparty_script(Path::new("get.Metis"))?;
    run(
        env::current_dir()?.join("get.Metis").to_str().unwrap(),
        |cmd| cmd,
    );

    // METIS 4 comments out this variadic prototype. Apart from failing on
    // current Clang, that passes varargs incorrectly on macOS ARM. Use void*
    // for the first pointer so callers need no incompatible pointer casts.
    let metis_lib = Path::new(METIS_SOURCE_DIR).join("Lib");
    let prototype = metis_lib.join("proto.h");
    fs::write(
        &prototype,
        fs::read_to_string(&prototype)?
            .replace("/*void GKfree(void **,...); */", "void GKfree(void *,...);"),
    )?;
    let implementation = metis_lib.join("util.c");
    fs::write(
        &implementation,
        fs::read_to_string(&implementation)?
            .replace(
                "void GKfree(void **ptr1,...)\n{",
                "void GKfree(void *first,...)\n{\n  void **ptr1 = (void **)first;",
            )
            .replace("va_start(plist, ptr1);", "va_start(plist, first);"),
    )?;

    env::set_current_dir(mumps_dir).unwrap();
    prepare_thirdparty_script(Path::new("get.Mumps"))?;
    run(
        env::current_dir()?.join("get.Mumps").to_str().unwrap(),
        |cmd| cmd,
    );

    link_info
        .libs
        .push((LibKind::Static, "coinmumps".to_string()));
    link_info
        .libs
        .push((LibKind::Static, "coinmetis".to_string()));
    let netlib = host::configure_blas(&mut link_info, backend, &third_party, cache_dir)?;

    env::set_current_dir(&build_dir).unwrap();

    run(root_dir.join("configure").to_str().unwrap(), |cmd| {
        let cmd = cmd
            .arg(format!("--prefix={}", install_dir.display()))
            .args(host::BUILD_FLAGS);

        if netlib {
            cmd.arg("--with-blas=BUILD").arg("--with-lapack=BUILD");
        }

        if debug {
            cmd.arg(format!("--enable-debug-ipopt"))
        } else {
            cmd
        }
    });

    let num_cpus = env::var("NUM_JOBS").unwrap_or(1.to_string());
    run("make", |cmd| cmd.arg(format!("-j{}", num_cpus)));
    //run("make", |cmd| cmd.arg("test")); // Ensure everything is working
    run("make", |cmd| cmd.arg("install")); // Install to install_dir

    Ok(link_info)
}

fn remove_suffix(value: &mut String, suffix: &str) {
    if value.ends_with(suffix) {
        let n = value.len();
        value.truncate(n - suffix.len());
    }
}

fn extract_tarball<P: AsRef<Path> + std::fmt::Debug, P2: AsRef<Path> + std::fmt::Debug>(
    archive_path: P,
    extract_to: P2,
) {
    info!(
        "Extracting tarball {:?} to {:?}",
        &archive_path, &extract_to
    );

    let file = File::open(archive_path).unwrap();
    let mut a = Archive::new(GzDecoder::new(file));
    a.unpack(extract_to).unwrap();
}

fn run<F>(name: &str, mut configure: F)
where
    F: FnMut(&mut Command) -> &mut Command,
{
    let mut command = Command::new(name);
    let configured = configure(&mut command);
    info!("Executing {:?}", configured);
    if !configured.status().unwrap().success() {
        panic!("failed to execute {:?}", configured);
    }
    info!("Command {:?} finished successfully", configured);
}

fn cached_install_matches(key: &str) -> bool {
    fs::read_to_string(link_info_path().with_file_name("ipopt_install_key"))
        .map(|cached| cached == key)
        .unwrap_or(false)
}

#[cfg(target_os = "linux")]
mod host {
    use super::*;

    pub(super) const BUILD_FLAGS: &[&str] = &["--disable-shared", "--with-pic"];
    pub(super) const DYNAMIC_LIB_EXT: &str = "so";

    pub(super) fn configure_blas(
        info: &mut LinkInfo,
        backend: SourceBackend,
        third_party: &Path,
        cache_dir: &Path,
    ) -> Result<bool, Error> {
        let openblas = if matches!(backend, SourceBackend::Netlib) {
            Err(Error::SystemLibNotFound)
        } else {
            find_linux_lib("openblas", "cblas.h")
        };
        let netlib = match openblas {
            Ok(mut openblas) => {
                info.libs.append(&mut openblas.libs);
                info.search_paths.append(&mut openblas.search_paths);
                info.include_paths.append(&mut openblas.include_paths);
                false
            }
            Err(err) if matches!(backend, SourceBackend::Default) => return Err(err),
            Err(_) => {
                // The Ipopt archive leaves these third-party directories empty.
                download_and_unpack_thirdparty(third_party, cache_dir, "Blas", &COIN_BLAS)?;
                download_and_unpack_thirdparty(third_party, cache_dir, "Lapack", &COIN_LAPACK)?;
                prepare_netlib_sources(third_party, cache_dir)?;
                info.libs.push((LibKind::Static, "coinlapack".to_string()));
                info.libs.push((LibKind::Static, "coinblas".to_string()));
                true
            }
        };
        info.libs.push((LibKind::Dynamic, "gfortran".to_string()));
        Ok(netlib)
    }

    // TODO: This should be handled with an external *-sys crate.
    // library is the name of the library to search for and header is an associated header to determine
    // that the include path is also valid.
    fn find_linux_lib(library: &str, header: &str) -> Result<LinkInfo, Error> {
        // Try with pkg-config
        if let Ok(lib) = pkg_config::Config::new()
            .cargo_metadata(false)
            .probe(library)
        {
            debug!("lib = {:?}", &lib);
            return Ok(pkg_config_link_info(library, lib));
        }

        info!("Couldn't find {} with pkg-config", library);

        // Try searching in system paths
        for (lib, include) in system_install_paths().into_iter() {
            // Try to find a Dynamic lib. We don't try to find static libs here, because we don't know
            // how they should be linked without something like pkg-config.

            let lib_path = lib.join(format!("lib{}.so", library));
            let include_path = include.join(header);
            info!(
                "Checking existence of {} and {}",
                lib_path.to_str().unwrap(),
                include_path.to_str().unwrap()
            );
            debug!("lib_path exists? {}", lib_path.exists());
            debug!("include_path exists? {}", include_path.exists());

            if lib_path.exists() && include_path.exists() {
                let link_info = LinkInfo {
                    libs: vec![(LibKind::Dynamic, library.to_string())],
                    search_paths: vec![lib],
                    include_paths: vec![include],
                };
                return Ok(link_info);
            }
        }
        Err(Error::SystemLibNotFound)
    }

    fn prepare_netlib_sources(third_party: &Path, cache_dir: &Path) -> Result<(), Error> {
        // The legacy COIN-OR makefiles expect fixed-form BLAS files such as dnrm2.f.
        // Newer standalone BLAS tarballs ship some of those routines as .f90 files.
        let directory = format!("lapack-{}", NETLIB_LAPACK.version);
        let file_name = format!("{}.tgz", directory);
        let archive_path = cache_dir.join(&file_name);
        let binary_url = format!("{}{}", NETLIB_LAPACK.url_base, file_name);
        download_verified_file(&archive_path, &binary_url, |path| {
            crate::check_sha256(path, NETLIB_LAPACK.sha256)
        })?;
        Archive::new(GzDecoder::new(File::open(archive_path)?)).unpack(third_party)?;

        let sources = third_party.join(directory);
        let blas = third_party.join("Blas");
        for entry in fs::read_dir(sources.join("BLAS/SRC"))? {
            let entry = entry?;
            if entry.path().extension().and_then(|ext| ext.to_str()) == Some("f") {
                fs::copy(entry.path(), blas.join(entry.file_name()))?;
            }
        }
        fs::rename(sources, third_party.join("Lapack/LAPACK"))?;
        Ok(())
    }
}

#[cfg(target_os = "macos")]
mod host {
    use super::{Error, LibKind, LinkInfo, Path, SourceBackend};

    pub(super) const BUILD_FLAGS: &[&str] = &["--disable-shared"];
    pub(super) const DYNAMIC_LIB_EXT: &str = "dylib";

    pub(super) fn configure_blas(
        info: &mut LinkInfo,
        _: SourceBackend,
        _: &Path,
        _: &Path,
    ) -> Result<bool, Error> {
        info.libs.push((LibKind::Dynamic, "gfortran".to_string()));
        info.libs
            .push((LibKind::Framework, "Accelerate".to_string()));
        Ok(false)
    }
}
