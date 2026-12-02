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

use curl::easy::Easy;
use log::*;
use serde::{Deserialize, Serialize};
#[cfg(any(target_os = "linux", target_os = "windows"))]
use sha2::{Digest, Sha256};
#[cfg(not(target_os = "windows"))]
use {flate2::read::GzDecoder, lazy_static::lazy_static, std::process::Command, tar::Archive};

/**
 * # Goals
 *
 * 1. Make this library build without external dependencies on all major platforms.
 * 2. Use all available local dependencies to build this library if any to make the build process
 *    as fast as possible. This also allows developers with optimized/personalized blas/lapack
 *    environments to use their configuration without needing to customize this build process.
 *
 *
 * This build file is responsible for:
 *
 * 1. Finding or building the Ipopt library.
 * 2. Building the custom ipopt_cnlp interface linking to the found/built Ipopt in step 1.
 * 3. Building this Rust library and linking in all necessary dependencies.
 *
 */
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::{env, fs};

#[cfg(not(target_os = "windows"))]
const LIBRARY: &str = "ipopt";
#[cfg(not(target_os = "windows"))]
const SOURCE_URL: &str = "https://github.com/coin-or/Ipopt/archive/releases/";
const VERSION: &str = "3.12.13";
#[cfg(not(target_os = "windows"))]
const MIN_VERSION: &str = "3.11.9";
#[cfg(not(target_os = "windows"))]
const BINARY_DL_URL: &str = "https://github.com/JuliaOpt/IpoptBuilder/releases/download/";
#[cfg(not(target_os = "windows"))]
const BINARY_VERSION: &str = "3.12.10";
// hashes For 3.13.0:
//const SOURCE_MD5: &str = "e6a8d1626b38a816b3ea381b85dfabb6";
//const SOURCE_SHA1: &str = "73c427ce4cae1081f2b3fd9007fba3180c3c6f9d";
#[cfg(not(target_os = "windows"))]
const SOURCE_MD5: &str = "9c054d4a4ce1b012a8ca168d9cbef6c6";
#[cfg(not(target_os = "windows"))]
const SOURCE_SHA1: &str = "decf7e30acceb7cd80b6cd582ab6ea6c924ac6f9";

#[cfg(not(target_os = "windows"))]
const MUMPS_VERSION: &str = "1.6.2";
#[cfg(not(target_os = "windows"))]
const MUMPS_URL: &str = "https://github.com/coin-or-tools/ThirdParty-Mumps/archive/releases/";
#[cfg(not(target_os = "windows"))]
const MUMPS_MD5: &str = "22cb30f1f79489095d290e6a27832c0e";
#[cfg(not(target_os = "windows"))]
const MUMPS_SHA1: &str = "bd4c8d3f941940c509c76e9420e1523c24b3ae99";
#[cfg(not(target_os = "windows"))]
const METIS_VERSION: &str = "1.3.9";
#[cfg(not(target_os = "windows"))]
const METIS_URL: &str = "https://github.com/coin-or-tools/ThirdParty-Metis/archive/releases/";
#[cfg(not(target_os = "windows"))]
const METIS_MD5: &str = "1811597f87787dcf996c0ae41f4416c9";
#[cfg(not(target_os = "windows"))]
const METIS_SHA1: &str = "a2cc549be601bc78543e5cf5f21ee1438a66fd24";

#[cfg(target_os = "macos")]
mod platform {
    // For some reason I couldn't build and link to Ipopt as a static lib on macos, so this is here.
    pub static BUILD_FLAGS: [&str; 1] = ["--disable-shared"];
    pub static LIB_EXT: &str = "a";
    pub static DYNAMIC_LIB_EXT: &str = "dylib";
    pub static BINARY_SUFFIX: &str = "x86_64-apple-darwin14-gcc8.tar.gz";
    pub static BINARY_MD5: &str = "d092e85a0ea2d8e58ca0f42c24b8dc9e";
    pub static BINARY_SHA1: &str = "e4939dc8a118832803abe86735e4b7acd95679d2";
}

#[cfg(target_os = "linux")]
mod platform {
    pub static BUILD_FLAGS: [&str; 2] = ["--disable-shared", "--with-pic"];
    pub static LIB_EXT: &str = "a";
    pub static DYNAMIC_LIB_EXT: &str = "so";
    pub static BINARY_SUFFIX: &str = "x86_64-linux-gnu-gcc8.tar.gz";
    pub static BINARY_MD5: &str = "9c406cb1b54918b56945548e64b8e9ca";
    pub static BINARY_SHA1: &str = "a940b1f70021ddbd057643a056b61228d68f26e6";
}

#[cfg(target_family = "unix")]
mod family {
    pub static LIB_MAJ_VER: &str = "1";
    pub static LIB_MIN_VER: &str = "10.10";
}

#[cfg(target_os = "windows")]
mod platform {
    pub static WINDOWS_BINARY_URL: &str =
        "https://github.com/coin-or/Ipopt/releases/download/releases%2F3.13.3/Ipopt-3.13.3-win64-msvs2019-md.zip";
    pub static WINDOWS_BINARY_NAME: &str = "Ipopt-3.13.3-win64-msvs2019-md";
    pub static WINDOWS_BINARY_SHA256: &str =
        "b7e54608ced9022d6700641f9a105be42f339c6b65a580a149bc62c18395a1ec";
}

#[cfg(target_family = "unix")]
use crate::family::*;
use crate::platform::*;

#[cfg(not(target_os = "windows"))]
lazy_static! {
    static ref BINARY_NAME: String = format!(
        "IpoptBuilder.v{ver}.{suffix}",
        ver = BINARY_VERSION,
        suffix = BINARY_SUFFIX
    );
    static ref BINARY_URL: String = format!(
        "{dl}v{ver}-1-static/{name}",
        dl = BINARY_DL_URL,
        ver = BINARY_VERSION,
        name = BINARY_NAME.as_str()
    );
}

fn init_logger() {
    let mut builder = env_logger::Builder::from_default_env();
    builder.format_timestamp(None).format_module_path(false);
    builder.init();
}

fn main() {
    init_logger();
    println!("cargo:rerun-if-env-changed=IPOPT_DIR");
    println!("cargo:rerun-if-env-changed=IPOPT_BUILD_METHOD");
    println!("cargo:rerun-if-env-changed=MKLROOT");
    println!("cargo:rerun-if-env-changed=TBBROOT");
    println!("cargo:rerun-if-changed=cnlp/CMakeLists.txt");
    println!("cargo:rerun-if-changed=cnlp/src/c_api.cpp");
    println!("cargo:rerun-if-changed=cnlp/src/c_api.h");
    println!("cargo:rerun-if-changed=cnlp/src/nlp.cpp");
    println!("cargo:rerun-if-changed=cnlp/src/nlp.hpp");

    // Explicit selection makes each acquisition path independently testable: a failed
    // source build must not silently turn a source-build CI job into a download test.
    let method = env::var("IPOPT_BUILD_METHOD").unwrap_or_else(|_| "auto".to_string());
    if method != "auto" {
        let result = match method.as_str() {
            #[cfg(target_os = "windows")]
            "installed" => try_windows_install(),
            #[cfg(not(target_os = "windows"))]
            "pkg-config" => try_pkg_config(),
            #[cfg(not(target_os = "windows"))]
            "system" => try_system_install(),
            #[cfg(not(target_os = "windows"))]
            "source" => build_and_install_ipopt(SourceBackend::Default),
            #[cfg(not(target_os = "windows"))]
            "source-mkl" => build_and_install_ipopt(SourceBackend::Mkl),
            #[cfg(target_os = "linux")]
            "source-netlib" => build_and_install_ipopt(SourceBackend::Netlib),
            "prebuilt" => download_and_install_prebuilt_binary(),
            _ => panic!(
                "Unsupported IPOPT_BUILD_METHOD {:?} on this platform",
                method
            ),
        };
        let link_info =
            result.unwrap_or_else(|err| panic!("IPOPT_BUILD_METHOD={} failed: {:?}", method, err));
        link(build_cnlp(&link_info.include_paths), link_info)
            .expect("Failed to create bindings for Ipopt library.");
        return;
    }

    let mut msg = String::from("\n\n");

    #[cfg(target_os = "windows")]
    match try_windows_install() {
        Ok(link_info) => {
            link(build_cnlp(&link_info.include_paths), link_info)
                .expect("Failed to create bindings for Ipopt library.");
            return;
        }
        Err(err) => {
            msg.push_str(&format!(
                "Failed to find Ipopt using IPOPT_DIR: {:?}\n\n",
                err
            ));
        }
    }

    // Try to find Ipopt preinstalled on Unix systems.
    #[cfg(not(target_os = "windows"))]
    match try_pkg_config() {
        Ok(link_info) => {
            link(build_cnlp(&link_info.include_paths), link_info)
                .expect("Failed to create bindings for Ipopt library.");
            return;
        }
        Err(err) => {
            msg.push_str(&format!(
                "Failed to find Ipopt using pkg-config: {:?}\n\n",
                err
            ));
        }
    }

    // Check if Ipopt has been installed as a local system lib, but for some reason pkg-config is
    // missing.
    #[cfg(not(target_os = "windows"))]
    match try_system_install() {
        Ok(link_info) => {
            link(build_cnlp(&link_info.include_paths), link_info)
                .expect("Failed to create bindings for Ipopt library.");
            return;
        }
        Err(err) => {
            msg.push_str(&format!(
                "Failed to find Ipopt installed on the system: {:?}\n\n",
                err
            ));
        }
    }

    #[cfg(not(target_os = "windows"))]
    match build_and_install_ipopt(SourceBackend::Auto) {
        Ok(link_info) => {
            link(build_cnlp(&link_info.include_paths), link_info)
                .expect("Failed to create bindings for Ipopt library.");
            return;
        }
        Err(err) => {
            msg.push_str(&format!("Failed to build Ipopt from source: {:?}\n\n", err));
        }
    }

    match download_and_install_prebuilt_binary() {
        Ok(link_info) => {
            link(build_cnlp(&link_info.include_paths), link_info)
                .expect("Failed to create bindings for Ipopt library.");
            return;
        }
        Err(err) => {
            msg.push_str(&format!(
                "Failed to download and install Ipopt binaries: {:?}\n\n",
                err
            ));
        }
    }

    panic!("{}", msg);
}

#[derive(Clone, Debug, PartialEq)]
enum Error {
    SystemLibNotFound,
    #[cfg(not(target_os = "windows"))]
    PkgConfigNotFound,
    #[cfg(not(target_os = "windows"))]
    MKLInstallNotFound,
    DownloadFailure {
        response_code: u32,
        url: String,
    },
    UrlFailure,
    #[cfg(not(target_os = "windows"))]
    UnsupportedPlatform,
    IOError,
    HashMismatch,
}

impl From<std::io::Error> for Error {
    fn from(_: std::io::Error) -> Error {
        Error::IOError
    }
}

impl From<curl::Error> for Error {
    fn from(_: curl::Error) -> Error {
        Error::UrlFailure
    }
}

// The following convenience functions produce the correct library filename for the corresponding
// platform when downloading the binaries. We always download dynamic libs.

#[cfg(not(target_os = "windows"))]
fn library_name() -> String {
    format!("lib{}.{}", LIBRARY, DYNAMIC_LIB_EXT)
}

#[cfg(target_family = "unix")]
fn versioned_library_name() -> String {
    if cfg!(target_os = "macos") {
        format!(
            "lib{}.{}.{}.{}",
            LIBRARY, LIB_MAJ_VER, LIB_MIN_VER, DYNAMIC_LIB_EXT
        )
    } else {
        format!(
            "lib{}.{}.{}.{}",
            LIBRARY, DYNAMIC_LIB_EXT, LIB_MAJ_VER, LIB_MIN_VER
        )
    }
}

#[cfg(target_family = "unix")]
fn major_versioned_library_name() -> String {
    if cfg!(target_os = "macos") {
        format!("lib{}.{}.{}", LIBRARY, LIB_MAJ_VER, DYNAMIC_LIB_EXT)
    } else {
        format!("lib{}.{}.{}", LIBRARY, DYNAMIC_LIB_EXT, LIB_MAJ_VER)
    }
}

#[cfg(target_os = "windows")]
fn ipopt_header_path(root: &Path) -> Option<PathBuf> {
    [
        root.join("include")
            .join("coin")
            .join("IpIpoptApplication.hpp"),
        root.join("include")
            .join("coin-or")
            .join("IpIpoptApplication.hpp"),
        root.join("include").join("IpIpoptApplication.hpp"),
    ]
    .iter()
    .find(|path| path.exists())
    .cloned()
}

#[cfg(target_os = "windows")]
fn try_windows_install() -> Result<LinkInfo, Error> {
    let root = env::var_os("IPOPT_DIR")
        .map(PathBuf::from)
        .ok_or(Error::SystemLibNotFound)?;
    let _header = ipopt_header_path(&root).ok_or(Error::SystemLibNotFound)?;
    let lib_dir = root.join("lib");
    let import_libraries = [lib_dir.join("ipopt.dll.lib"), lib_dir.join("ipopt.lib")];
    let import_library = import_libraries
        .iter()
        .find(|path| path.exists())
        .ok_or(Error::SystemLibNotFound)?;

    let include_dir = root.join("include");

    info!(
        "Using Ipopt installation at {} with import library {}",
        root.display(),
        import_library.display()
    );

    save_link_info(&LinkInfo {
        libs: vec![(LibKind::Dynamic, "ipopt".to_string())],
        search_paths: vec![stage_windows_import_library(import_library)?, lib_dir],
        include_paths: vec![include_dir],
    })?;

    Ok(load_link_info()?)
}

// Try to find ipopt install path from pkg_config.
#[cfg(not(target_os = "windows"))]
fn try_pkg_config() -> Result<LinkInfo, Error> {
    match pkg_config::Config::new()
        .atleast_version(MIN_VERSION)
        .cargo_metadata(false) // We are linking to cnlp, not to the rust lib
        .probe(LIBRARY)
    {
        Ok(lib) => {
            let link_info = pkg_config_link_info(LIBRARY, lib);
            save_link_info(&link_info)?;

            Ok(link_info)
        }
        Err(_) => Err(Error::PkgConfigNotFound),
    }
}

// A vector of system lib/include path pairs to search for libraries in.
#[cfg(not(target_os = "windows"))]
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
#[cfg(not(target_os = "windows"))]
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
            save_link_info(&link_info)?;
            return Ok(link_info);
        }
    }
    Err(Error::SystemLibNotFound)
}

/// Download the ipopt prebuilt binary from JuliaOpt and install it.
#[cfg(not(target_os = "windows"))]
fn download_and_install_prebuilt_binary() -> Result<LinkInfo, Error> {
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64") {
        return Err(Error::UnsupportedPlatform);
    }
    info!("Download and install prebuilt Ipopt binary");

    let file_name = BINARY_NAME.clone();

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

    let download_dir = target_dir.join(format!("ipopt-{}-binaries", VERSION));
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

    if library_path.exists() && cached_build_method_matches() {
        // Nothing to be done, library is already installed
        return Ok(load_link_info()?);
    }

    // On unix make sure all artifacts are removed to cleanup the environment
    if cfg!(unix) {
        fs::remove_file(lib_dir.join(major_versioned_library_name())).ok();
        fs::remove_file(lib_dir.join(library_name())).ok();
    }

    // Build destination path
    let tarball_path = download_dir.join(file_name);
    debug!("tarball_path = {:?}", &tarball_path);

    if !tarball_path.exists() {
        download_tarball(&tarball_path, &BINARY_URL, BINARY_MD5, BINARY_SHA1)?;
    }

    // Remove previously extracted files if any
    debug!("unpacked_dir = {:?}", &unpacked_dir);
    fs::remove_dir_all(&unpacked_dir).ok();

    extract_tarball(tarball_path, &unpacked_dir);

    // Copy lib
    if !lib_dir.exists() {
        fs::create_dir(&lib_dir)?;
    }

    let downloaded_lib_path = unpacked_dir.join("lib").join(&library_file);

    // Make links (on unix only)
    if cfg!(unix) {
        use std::os::unix::fs::symlink;
        info!("Creating symlinks for dynamic libraries...");
        symlink(&library_path, lib_dir.join(major_versioned_library_name()))?;
        symlink(&library_path, lib_dir.join(library_name()))?;
    }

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

    save_link_info(&link_info)?;

    Ok(link_info)
}

#[cfg(target_os = "windows")]
fn download_and_install_prebuilt_binary() -> Result<LinkInfo, Error> {
    info!("Download and install the official MSVC Ipopt binary");

    let crate_dir = PathBuf::from(&env::var("CARGO_MANIFEST_DIR").unwrap());
    let download_dir = crate_dir
        .join("target")
        .join(format!("ipopt-{}-binaries", VERSION));
    fs::create_dir_all(&download_dir)?;

    let archive_path = download_dir.join("Ipopt-3.13.3-win64-msvs2019-md.zip");
    download_file(&archive_path, WINDOWS_BINARY_URL, WINDOWS_BINARY_SHA256)?;

    let unpacked_dir = download_dir.join(WINDOWS_BINARY_NAME);
    if !unpacked_dir.exists() {
        extract_zip(&archive_path, &download_dir)?;
    }

    let source_root = if unpacked_dir.exists() {
        unpacked_dir
    } else {
        download_dir.clone()
    };
    let source_include = find_directory(&source_root, "include").ok_or(Error::SystemLibNotFound)?;
    let source_lib = find_file(&source_root, "ipopt.dll.lib")
        .or_else(|| find_file(&source_root, "ipopt.lib"))
        .ok_or(Error::SystemLibNotFound)?;
    let source_dll = find_file(&source_root, "ipopt.dll")
        .or_else(|| find_file(&source_root, "ipopt-3.dll"))
        .ok_or(Error::SystemLibNotFound)?;
    let source_bin = source_dll.parent().ok_or(Error::SystemLibNotFound)?;

    let install_dir = PathBuf::from(&env::var("OUT_DIR").unwrap());
    let install_include = install_dir.join("include");
    let install_lib = install_dir.join("lib");
    let install_bin = install_dir.join("bin");
    fs::create_dir_all(&install_include)?;
    fs::create_dir_all(&install_lib)?;
    fs::create_dir_all(&install_bin)?;
    copy_directory_contents(&source_include, &install_include)?;
    fs::copy(&source_lib, install_lib.join("ipopt.lib"))?;
    copy_windows_runtime_dlls(source_bin, &install_bin)?;

    // Keep the downloaded runtime available to executables launched directly.
    copy_runtime_to_profile(source_bin)?;

    let link_info = LinkInfo {
        libs: vec![(LibKind::Dynamic, "ipopt".to_string())],
        // Cargo adds native search paths under OUT_DIR to PATH for cargo test and cargo run.
        search_paths: vec![install_lib, install_bin],
        include_paths: vec![install_dir.join("include")],
    };
    save_link_info(&link_info)?;
    Ok(link_info)
}

#[cfg(target_os = "windows")]
fn stage_windows_import_library(source: &Path) -> Result<PathBuf, Error> {
    let destination_dir = PathBuf::from(&env::var("OUT_DIR").unwrap()).join("lib");
    fs::create_dir_all(&destination_dir)?;
    fs::copy(source, destination_dir.join("ipopt.lib"))?;
    Ok(destination_dir)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn download_file(path: &Path, url: &str, sha256: &str) -> Result<(), Error> {
    if check_sha256(path, sha256).is_ok() {
        return Ok(());
    }

    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or(Error::IOError)?;
    let temporary_path = path.with_file_name(format!("{file_name}.{}.tmp", std::process::id()));
    if temporary_path.exists() {
        fs::remove_file(&temporary_path)?;
    }

    let mut result = download_file_to_path(&temporary_path, url);
    for delay in [1, 2] {
        match result {
            Err(
                Error::UrlFailure
                | Error::DownloadFailure {
                    response_code: 429 | 500..=599,
                    ..
                },
            ) => {
                warn!("Retrying download from {} in {}s", url, delay);
                std::thread::sleep(std::time::Duration::from_secs(delay));
                result = download_file_to_path(&temporary_path, url);
            }
            _ => break,
        }
    }

    let result = result
        .and_then(|()| check_sha256(&temporary_path, sha256))
        .and_then(|()| {
            #[cfg(target_os = "windows")]
            if path.exists() {
                fs::remove_file(path)?;
            }
            fs::rename(&temporary_path, path)?;
            Ok(())
        });
    if result.is_err() {
        let _ = fs::remove_file(&temporary_path);
    }
    result
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn download_file_to_path(path: &Path, url: &str) -> Result<(), Error> {
    use std::time::Duration;

    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    let mut easy = Easy::new();
    easy.follow_location(true)?;
    easy.connect_timeout(Duration::from_secs(15))?;
    easy.low_speed_limit(1024)?;
    easy.low_speed_time(Duration::from_secs(30))?;
    easy.url(url).map_err(|_| Error::UrlFailure)?;
    easy.write_function(move |data| {
        writer
            .write_all(data)
            .map(|_| data.len())
            .map_err(|_| curl::easy::WriteError::Pause)
    })
    .map_err(|_| Error::UrlFailure)?;
    easy.perform().map_err(|err| {
        warn!("Download from {} failed: {}", url, err);
        Error::from(err)
    })?;
    if easy.response_code().map_err(|_| Error::UrlFailure)? != 200 {
        return Err(Error::DownloadFailure {
            response_code: easy.response_code().unwrap_or_default(),
            url: url.to_string(),
        });
    }
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn check_sha256(path: &Path, expected: &str) -> Result<(), Error> {
    use std::io::Read;

    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0; 8192];
    loop {
        let length = file.read(&mut buffer)?;
        if length == 0 {
            break;
        }
        hasher.update(&buffer[..length]);
    }
    let actual = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    if actual.eq_ignore_ascii_case(expected) {
        Ok(())
    } else {
        Err(Error::HashMismatch)
    }
}

#[cfg(target_os = "windows")]
fn extract_zip(archive_path: &Path, destination: &Path) -> Result<(), Error> {
    let file = File::open(archive_path)?;
    let mut archive = zip::ZipArchive::new(file).map_err(|_| Error::IOError)?;
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index).map_err(|_| Error::IOError)?;
        let relative = entry.mangled_name();
        let output = destination.join(relative);
        if entry.is_dir() {
            fs::create_dir_all(&output)?;
        } else {
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut file = File::create(output)?;
            std::io::copy(&mut entry, &mut file)?;
        }
    }
    Ok(())
}

#[cfg(target_os = "windows")]
fn find_file(root: &Path, name: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(root).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.file_name().and_then(|value| value.to_str()) == Some(name) {
            return Some(path);
        }
        if path.is_dir() {
            if let Some(found) = find_file(&path, name) {
                return Some(found);
            }
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn find_directory(root: &Path, name: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(root).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && path.file_name().and_then(|value| value.to_str()) == Some(name) {
            return Some(path);
        }
        if path.is_dir() {
            if let Some(found) = find_directory(&path, name) {
                return Some(found);
            }
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn copy_directory_contents(source: &Path, destination: &Path) -> Result<(), Error> {
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let source_path = entry.path();
        let destination_path = destination.join(entry.file_name());
        if source_path.is_dir() {
            fs::create_dir_all(&destination_path)?;
            copy_directory_contents(&source_path, &destination_path)?;
        } else {
            fs::copy(source_path, destination_path)?;
        }
    }
    Ok(())
}

#[cfg(target_os = "windows")]
fn copy_windows_runtime_dlls(source: &Path, destination: &Path) -> Result<(), Error> {
    fs::create_dir_all(destination)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let source_path = entry.path();
        if source_path.is_file()
            && source_path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("dll"))
        {
            fs::copy(source_path, destination.join(entry.file_name()))?;
        }
    }
    Ok(())
}

#[cfg(target_os = "windows")]
fn copy_runtime_to_profile(source_bin: &Path) -> Result<(), Error> {
    let out_dir = PathBuf::from(&env::var("OUT_DIR").unwrap());
    let profile_dir = out_dir
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .ok_or(Error::SystemLibNotFound)?;
    copy_windows_runtime_dlls(source_bin, profile_dir)?;
    let deps_dir = profile_dir.join("deps");
    copy_windows_runtime_dlls(source_bin, &deps_dir)?;
    Ok(())
}

fn link_info_path() -> PathBuf {
    let output = PathBuf::from(&env::var("OUT_DIR").unwrap());
    output.join("ipopt_config.json")
}

// Create Pkg-Config-like file to remember how the ipopt library was installed so we don't have to
// build it every time.
fn save_link_info(info: &LinkInfo) -> Result<(), Error> {
    let json = serde_json::to_string(info).expect("Failed to serialize link info.");
    let mut file = fs::File::create(link_info_path())?;
    write!(&mut file, "{}", json)?;
    let method = env::var("IPOPT_BUILD_METHOD").unwrap_or_else(|_| "auto".to_string());
    fs::write(
        link_info_path().with_file_name("ipopt_build_method"),
        method,
    )?;
    Ok(())
}

fn cached_build_method_matches() -> bool {
    let method = env::var("IPOPT_BUILD_METHOD").unwrap_or_else(|_| "auto".to_string());
    fs::read_to_string(link_info_path().with_file_name("ipopt_build_method"))
        .map(|cached| cached == method)
        .unwrap_or(false)
}

// Read the Pkg-Config-like file to check how the ipopt library was installed so we don't have to
// build it every time.
fn load_link_info() -> Result<LinkInfo, Error> {
    use std::io::Read;
    let mut file = fs::File::open(link_info_path())?;
    let mut info = String::new();
    file.read_to_string(&mut info)?;
    Ok(serde_json::from_str(&info).expect("Failed to deserialize link info."))
}

#[cfg(not(target_os = "windows"))]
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

/// Build the CNLP interface.
fn build_cnlp(ipopt_include_paths: &[PathBuf]) -> PathBuf {
    let ipopt_include_dirs = ipopt_include_paths
        .iter()
        .map(|path| path.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(";");
    cmake::Config::new("cnlp")
        .define("Ipopt_INCLUDE_DIRS:STRING", ipopt_include_dirs)
        .build()
}

/// Link ipopt-sys to our cnlp api. If ipopt is provided as a dynamic lib, we need to link it here.
/// The `dynamic` flags specifies if ipopt is being linked dynamically.
fn link(cnlp_install_path: PathBuf, link_info: LinkInfo) -> Result<(), Error> {
    // Link to cnlp
    println!(
        "cargo:rustc-link-search=native={}",
        cnlp_install_path.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=ipopt_cnlp");

    // Order is important here. The most core libs should appear last.
    for path in link_info.search_paths {
        println!("cargo:rustc-link-search=native={}", path.display());
    }
    for (dep_type, lib) in link_info.libs {
        let lib_type_str = match dep_type {
            LibKind::Dynamic => "dylib",
            LibKind::Static => "static",
            LibKind::Framework => "framework",
        };
        println!("cargo:rustc-link-lib={}={}", lib_type_str, lib);
    }

    // Add the C++ standard lib for linking against CNLP.
    if cfg!(target_os = "macos") {
        println!("cargo:rustc-link-lib=dylib=c++");
    } else if !cfg!(target_os = "windows") {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }

    // Generate raw bindings to CNLP interface
    let c_api_header = cnlp_install_path.join("include").join("c_api.h");

    let bindings = bindgen::builder()
        .header(c_api_header.to_str().unwrap())
        .generate()
        .expect("Unable to generate bindings!");

    let output = PathBuf::from(&env::var("OUT_DIR").unwrap());
    bindings
        .write_to_file(output.join("ipopt_cnlp.rs"))
        .expect("Couldn't write bindings!");

    Ok(())
}

/// Download a tarball if it doesn't already exist.
#[cfg(not(target_os = "windows"))]
fn download_tarball(
    tarball_path: &Path,
    binary_url: &str,
    md5: &str,
    sha1: &str,
) -> Result<(), Error> {
    if !tarball_path.exists() {
        info!("Tarball doesn't exist, downloading...");
        let f = File::create(tarball_path).unwrap();
        let mut writer = BufWriter::new(f);
        let mut easy = Easy::new();
        easy.follow_location(true)?;
        easy.url(binary_url).unwrap();
        easy.write_function(move |data| Ok(writer.write(data).unwrap()))
            .unwrap();
        easy.perform().unwrap();

        let response_code = easy.response_code().unwrap();
        if response_code != 200 {
            return Err(Error::DownloadFailure {
                response_code,
                url: binary_url.to_string(),
            });
        } else {
            info!("Download successful!");
        }
    }

    check_tarball_hashes(&tarball_path, md5, sha1)?;

    Ok(())
}

/// Build Ipopt statically linked to MKL if possible. Return the path to the ipopt library.
#[cfg(not(target_os = "windows"))]
fn build_and_install_ipopt(backend: SourceBackend) -> Result<LinkInfo, Error> {
    // Compile ipopt from source
    // Build URL to download from
    let binary_url = format!("{}{}.tar.gz", SOURCE_URL, VERSION);
    debug!("binary_url = {}", &binary_url);

    // Extract the filename from the URL
    let file_name = binary_url.split("/").last().unwrap();
    let mut base_name = file_name.to_string();
    remove_suffix(&mut base_name, ".tar.gz");
    debug!("base_name = {}", &base_name);

    // Create download directory if it doesn't yet exist
    let crate_dir = PathBuf::from(&env::var("CARGO_MANIFEST_DIR").unwrap());
    let target_dir = crate_dir.join("target");
    debug!("target_dir = {:?}", &target_dir);
    if !target_dir.exists() {
        fs::create_dir(&target_dir).unwrap();
    }

    let download_dir = target_dir.join(format!("ipopt-{}-source", VERSION));
    debug!("download_dir = {:?}", &download_dir);
    if !download_dir.exists() {
        fs::create_dir(&download_dir).unwrap();
    }

    // Download, extract and compile the tarball if the library isn't there.
    let unpacked_dir = download_dir.join(&format!("Ipopt-releases-{}", VERSION));
    let output = PathBuf::from(&env::var("OUT_DIR").unwrap());
    let install_dir = output.clone();
    let library_file = format!("lib{}.{}", LIBRARY, LIB_EXT);
    let library_path = install_dir.join("lib").join(&library_file);
    if library_path.exists() && cached_build_method_matches() {
        // Library is already installed, retrieve link info and return.
        return Ok(load_link_info()?);
    }

    // Build destination path
    let tarball_path = download_dir.join(file_name);
    debug!("tarball_path = {:?}", &tarball_path);

    download_tarball(&tarball_path, &binary_url, SOURCE_MD5, SOURCE_SHA1)?;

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
        SourceBackend::Default => build_with_default_blas(&install_dir, debug, backend),
        #[cfg(target_os = "linux")]
        SourceBackend::Netlib => build_with_default_blas(&install_dir, debug, backend),
    };

    // Restore current directory
    env::set_current_dir(proj_root_dir).unwrap();

    let libs_info = res?; // Propagate any errors after we have restored the current dir.

    save_link_info(&libs_info)?;

    Ok(libs_info)
}

/// Linear algebra backend for Unix source builds.
#[cfg(not(target_os = "windows"))]
#[derive(Clone, Copy)]
enum SourceBackend {
    Auto,
    Mkl,
    Default,
    #[cfg(target_os = "linux")]
    Netlib,
}

/// The kind of library being linked by rustc.
#[derive(Copy, Clone, Serialize, Deserialize, Debug)]
enum LibKind {
    Dynamic,
    Static,
    Framework, // macOS specific
}

#[derive(Serialize, Deserialize, Debug)]
struct LinkInfo {
    /// Libs to link in rustc.
    libs: Vec<(LibKind, String)>,
    /// Search paths for the specified libs.
    search_paths: Vec<PathBuf>,
    /// Include directories.
    include_paths: Vec<PathBuf>,
}

// Build Ipopt static lib with MKL in the current directory.
#[cfg(not(target_os = "windows"))]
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
            return Err(Error::MKLInstallNotFound);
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
                return Err(Error::UnsupportedPlatform);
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
                .args(&BUILD_FLAGS)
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

#[cfg(not(target_os = "windows"))]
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

#[cfg(not(target_os = "windows"))]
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

// TODO: This should be handled with an external *-sys crate.
// library is the name of the library to search for and header is an associated header to determine
// that the include path is also valid.
#[cfg(not(target_os = "windows"))]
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

#[cfg(not(target_os = "windows"))]
fn download_and_unpack_thirdparty(
    third_party: &Path,
    name: &str,
    url: &str,
    version: &str,
    md5: &str,
    sha1: &str,
) -> Result<(), Error> {
    info!(
        "Downloading and unpacking the Third Party {} builder.",
        name
    );
    let file_name = format!("{}.tar.gz", version);

    // Download Metis builder
    let tarball_path = third_party.join(&file_name);
    debug!("tarball_path = {:?}", &tarball_path);

    let binary_url = format!("{}{}", url, &file_name);

    if !tarball_path.exists() {
        download_tarball(&tarball_path, &binary_url, md5, sha1)?;
    }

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
#[cfg(not(target_os = "windows"))]
fn prepare_thirdparty_script(path: &Path) -> Result<(), Error> {
    let script = fs::read_to_string(path)?;
    let script = script
        .lines()
        .map(|line| {
            if line.trim_start().starts_with("wgetcmd=") {
                "wgetcmd=\"curl -f -L -O\"".to_string()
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

#[cfg(target_os = "linux")]
fn prepare_netlib_sources(third_party: &Path, cache_dir: &Path) -> Result<(), Error> {
    // The legacy COIN-OR makefiles expect fixed-form BLAS files such as dnrm2.f.
    // Newer standalone BLAS tarballs ship some of those routines as .f90 files.
    let archive_path = cache_dir.join("lapack-3.4.2.tgz");
    download_file(
        &archive_path,
        "https://netlib.org/lapack/lapack-3.4.2.tgz",
        "60a65daaf16ec315034675942618a2230521ea7adf85eea788ee54841072faf0",
    )?;
    Archive::new(GzDecoder::new(File::open(archive_path)?)).unpack(third_party)?;

    let sources = third_party.join("lapack-3.4.2");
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

// Build Ipopt static lib with Default libs.
#[cfg(not(target_os = "windows"))]
fn build_with_default_blas(
    install_dir: &Path,
    debug: bool,
    backend: SourceBackend,
) -> Result<LinkInfo, Error> {
    #[cfg(target_os = "linux")]
    let mut netlib = matches!(backend, SourceBackend::Netlib);
    #[cfg(not(target_os = "linux"))]
    let mut netlib = false;
    #[cfg(not(target_os = "linux"))]
    let _ = backend;
    let build_dir = env::current_dir().unwrap();
    let root_dir = build_dir.parent().unwrap().parent().unwrap();
    let mut link_libs = vec![(LibKind::Static, "ipopt".to_string())];
    let mut search_paths = vec![install_dir.join("lib")];
    let mut include_paths = vec![install_dir.join("include")];

    // Build prepackaged solvers.
    let third_party = root_dir.join("ThirdParty");
    let metis_dir = third_party.join("Metis");
    let mumps_dir = third_party.join("Mumps");

    download_and_unpack_thirdparty(
        &third_party,
        "Metis",
        METIS_URL,
        METIS_VERSION,
        METIS_MD5,
        METIS_SHA1,
    )?;
    download_and_unpack_thirdparty(
        &third_party,
        "Mumps",
        MUMPS_URL,
        MUMPS_VERSION,
        MUMPS_MD5,
        MUMPS_SHA1,
    )?;

    env::set_current_dir(metis_dir).unwrap();
    prepare_thirdparty_script(Path::new("get.Metis"))?;
    run(
        env::current_dir()?.join("get.Metis").to_str().unwrap(),
        |cmd| cmd,
    );

    // METIS 4 comments out this variadic prototype. Apart from failing on
    // current Clang, that passes varargs incorrectly on macOS ARM. Use void*
    // for the first pointer so callers need no incompatible pointer casts.
    let metis_lib = Path::new("metis-4.0/Lib");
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

    link_libs.push((LibKind::Static, "coinmumps".to_string()));
    link_libs.push((LibKind::Static, "coinmetis".to_string()));

    if cfg!(target_os = "linux") {
        let openblas = if netlib {
            Err(Error::SystemLibNotFound)
        } else {
            find_linux_lib("openblas", "cblas.h")
        };
        if matches!(backend, SourceBackend::Default) && openblas.is_err() {
            return Err(Error::SystemLibNotFound);
        }
        if let Ok(mut openblas_lib) = openblas {
            link_libs.append(&mut openblas_lib.libs);
            search_paths.append(&mut openblas_lib.search_paths);
            include_paths.append(&mut openblas_lib.include_paths);
        } else {
            netlib = true;
            // Couldn't find system installed openblas. Build the blas library included with Ipopt.
            // GitHub's Ipopt archive contains empty external directories, so fetch
            // the compatible autotools builders and their pinned source files.
            download_and_unpack_thirdparty(
                &third_party,
                "Blas",
                "https://github.com/coin-or-tools/ThirdParty-Blas/archive/releases/",
                "1.4.7",
                "8b1d87b992c0effa284b2889bb9796d0",
                "7ed3c0fcb42d41f1e494857ffe88e97d92d2562a",
            )?;
            download_and_unpack_thirdparty(
                &third_party,
                "Lapack",
                "https://github.com/coin-or-tools/ThirdParty-Lapack/archive/releases/",
                "1.5.5",
                "49e69317f0cb1d994aac5b34f7d42b97",
                "afc9a0caeb1f4611a9f904fbecaacfa6149695ba",
            )?;
            #[cfg(target_os = "linux")]
            prepare_netlib_sources(&third_party, root_dir.parent().ok_or(Error::IOError)?)?;
            link_libs.push((LibKind::Static, "coinlapack".to_string()));
            link_libs.push((LibKind::Static, "coinblas".to_string()));
        }
        // This is a prerequisite on linux systems
        link_libs.push((LibKind::Dynamic, "gfortran".to_string()));
    } else if cfg!(target_os = "macos") {
        // macOS ships with the Accelerate framework.
        link_libs.push((LibKind::Dynamic, "gfortran".to_string()));
        link_libs.push((LibKind::Framework, "Accelerate".to_string()));
    }

    env::set_current_dir(&build_dir).unwrap();

    run(root_dir.join("configure").to_str().unwrap(), |cmd| {
        let cmd = cmd
            .arg(format!("--prefix={}", install_dir.display()))
            .args(&BUILD_FLAGS);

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

    Ok(LinkInfo {
        libs: link_libs,
        search_paths,
        include_paths,
    })
}

#[cfg(not(target_os = "windows"))]
fn remove_suffix(value: &mut String, suffix: &str) {
    if value.ends_with(suffix) {
        let n = value.len();
        value.truncate(n - suffix.len());
    }
}

#[cfg(not(target_os = "windows"))]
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

#[cfg(not(target_os = "windows"))]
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
